// Diffusers' `AutoencoderOobleck` decoder (Stable Audio's VAE): latents at `sampling_rate / hop` frames
// a second to audio. Weight norm is folded on the host, and so are the Snake activations' exponentiated
// parameters: `x + sin²(exp(α) x) / (exp(β) + 1e-9)`. Long clips decode in windows that overlap by the
// decoder's receptive field (11 latent frames for ACE-Step's VAE), so the joined audio equals the
// unsplit decode Diffusers runs.
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { sourceBytesToFloat32 } from "../../utils/dtypes/float.ts";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { checkedWeightDtype, readComponentWeights, requireWeight, type ComponentWeightFiles } from "../../loaders/component-weights.ts";

/** `vae/config.json`. */
export interface AutoencoderOobleckConfig {
  readonly audio_channels: number;
  readonly channel_multiples: readonly number[];
  readonly decoder_channels: number;
  readonly decoder_input_channels: number;
  readonly downsampling_ratios: readonly number[];
  readonly sampling_rate: number;
}

const oobleckOps = kernelGroup({ conv: "ai.onnx.Conv", convTranspose: "ai.onnx.ConvTranspose", add: "ai.onnx.Add", snake: "com.xenova.Snake" });

/** Latent frames per decode window. The widest activation, `decoder_channels x WINDOW x hop` f32, stays
 *  within a 128 MiB binding. */
const WINDOW = 128;
const DILATIONS = [1, 3, 9];

/** The upsampling strides and the channels between blocks, as `OobleckDecoder` derives them. */
function decoderPlan(c: AutoencoderOobleckConfig) {
  const strides = [...c.downsampling_ratios].reverse();
  if (c.channel_multiples.length !== strides.length || strides.some((s) => !Number.isInteger(s) || s <= 0 || s % 2 !== 0)) {
    throw new Error("AutoencoderOobleck: expected one even downsampling ratio per channel multiple");
  }
  const channels = [1, ...c.channel_multiples].reverse().map((m) => m * c.decoder_channels);
  // Latent frames each side of an output sample that it depends on: the 7-tap convolutions, two input
  // frames per transposed convolution, and the dilated residual units at their block's rate. Even
  // strides keep it under 46, so a window's two overlaps always leave frames to keep.
  let overlap = 3, hop = 1;
  for (const stride of strides) {
    overlap += 2 / hop;
    hop *= stride;
    overlap += DILATIONS.reduce((sum, d) => sum + 3 * d, 0) / hop;
  }
  return { strides, channels, hop, overlap: Math.ceil(overlap + 3 / hop) };
}

/** Samples per latent frame. */
export function oobleckHopLength(c: AutoencoderOobleckConfig): number {
  return decoderPlan(c).hop;
}

/** The decoder's checkpoint tensors: weight-normed convolutions (`weight_v`, `weight_g` over the first axis,
 *  bias) and Snake parameters. */
export function autoencoderOobleckDecoderShapes(c: AutoencoderOobleckConfig): Record<string, readonly number[]> {
  const { strides, channels } = decoderPlan(c), shapes: Record<string, readonly number[]> = {};
  const conv = (name: string, shape: readonly number[], bias: number | null) => Object.assign(shapes, {
    [`${name}.weight_v`]: shape, [`${name}.weight_g`]: [shape[0]!, 1, 1], ...(bias !== null && { [`${name}.bias`]: [bias] }),
  });
  const snake = (name: string, dim: number) => Object.assign(shapes, { [`${name}.alpha`]: [1, dim, 1], [`${name}.beta`]: [1, dim, 1] });
  conv("decoder.conv1", [channels[0]!, c.decoder_input_channels, 7], channels[0]!);
  strides.forEach((stride, i) => {
    const p = `decoder.block.${i}`, input = channels[i]!, out = channels[i + 1]!;
    snake(`${p}.snake1`, input);
    conv(`${p}.conv_t1`, [input, out, 2 * stride], out);
    for (let r = 1; r <= DILATIONS.length; ++r) {
      snake(`${p}.res_unit${r}.snake1`, out);
      conv(`${p}.res_unit${r}.conv1`, [out, out, 7], out);
      snake(`${p}.res_unit${r}.snake2`, out);
      conv(`${p}.res_unit${r}.conv2`, [out, out, 1], out);
    }
  });
  snake("decoder.snake1", channels.at(-1)!);
  conv("decoder.conv2", [c.audio_channels, channels.at(-1)!, 7], null);
  return shapes;
}

/** Upload the decoder in f32: each convolution's `g * v / |v|` as `<name>.weight`, its bias, and each Snake's
 *  `exp(α)` and `1 / (exp(β) + 1e-9)`, rounded as torch computes them in float32. */
export function loadAutoencoderOobleckDecoder(context: KernelContext, files: ComponentWeightFiles,
  c: AutoencoderOobleckConfig): Promise<Record<string, KernelGpuTensor>> {
  const shapes = autoencoderOobleckDecoderShapes(c), f = Math.fround;
  return readComponentWeights(files, "vae", async (source) => {
    for (const [name, shape] of Object.entries(shapes)) checkedWeightDtype(source, name, shape, ["BF16"]);
    const host: Record<string, Float32Array> = {};
    await source.streamAll(({ bytes, tensors }) => {
      for (const { name, offset, length } of tensors) host[name] = sourceBytesToFloat32("BF16", bytes.subarray(offset, offset + length));
    }, { names: Object.keys(shapes) });
    const weights: Record<string, KernelGpuTensor> = {};
    try {
      for (const [name, data] of Object.entries(host)) {
        const shape = shapes[name]!;
        if (name.endsWith(".weight_v")) {
          const gains = host[`${name.slice(0, -2)}_g`]!, rows = shape[0]!, size = data.length / rows;
          for (let row = 0; row < rows; ++row) {
            let sum = 0;
            for (let i = row * size; i < (row + 1) * size; ++i) sum += data[i]! * data[i]!;
            const factor = f(gains[row]! / f(Math.sqrt(sum)));
            for (let i = row * size; i < (row + 1) * size; ++i) data[i] = data[i]! * factor;
          }
          weights[name.slice(0, -2)] = context.constant({ data, shape });
        } else if (name.endsWith(".alpha")) {
          weights[name] = context.constant({ data: data.map(Math.exp), shape });
        } else if (name.endsWith(".beta")) {
          weights[name] = context.constant({ data: data.map((b) => 1 / f(f(Math.exp(b)) + 1e-9)), shape });
        } else if (!name.endsWith(".weight_g")) {
          weights[name] = context.constant({ data, shape });
        }
      }
      return weights;
    } catch (error) {
      for (const tensor of Object.values(weights)) tensor.destroy();
      throw error;
    }
  });
}

/** Decode latents `[frames, decoder_input_channels]` to one Float32Array per audio channel, `frames * hop` long. */
export async function decodeOobleck(context: KernelContext, c: AutoencoderOobleckConfig,
  weights: Readonly<Record<string, KernelGpuTensor>>, latents: Float32Array): Promise<Float32Array[]> {
  const { strides, hop, overlap } = decoderPlan(c), dim = c.decoder_input_channels, frames = latents.length / dim;
  if (!Number.isInteger(frames) || frames <= 0) throw new Error("AutoencoderOobleck latents shape mismatch");
  const window = Math.min(frames, WINDOW), k = await oobleckOps();
  const graph = await compileGraph({
    context, precomputeConstants: false, inputs: { latents: { dtype: "float32", shape: [1, dim, window] } },
  }, (g, inputs) => {
    const weight = requireWeight(weights, "AutoencoderOobleck");
    const add = (a: KernelSymbolicTensor, b: KernelSymbolicTensor) => g.op(k.add, { a, b }).c;
    const snake = (name: string, x: KernelSymbolicTensor) =>
      g.op(k.snake, { x, alpha: weight(`${name}.alpha`), inv_beta: weight(`${name}.beta`) }).y;
    const conv = (name: string, x: KernelSymbolicTensor, dilation = 1) => {
      const w = weight(`${name}.weight`), pad = ((w.shape[2]! - 1) * dilation) / 2;
      return g.op(k.conv, { x, w, ...(weights[`${name}.bias`] && { b: weight(`${name}.bias`) }) },
        { attrs: { dilations: [dilation], pads: [pad, pad] } }).y;
    };
    let x = conv("decoder.conv1", inputs.latents!);
    strides.forEach((stride, i) => {
      const p = `decoder.block.${i}`, pad = stride / 2;
      x = g.op(k.convTranspose, { x: snake(`${p}.snake1`, x), w: weight(`${p}.conv_t1.weight`), b: weight(`${p}.conv_t1.bias`) },
        { attrs: { strides: [stride], pads: [pad, pad] } }).y;
      DILATIONS.forEach((dilation, r) => {
        const unit = `${p}.res_unit${r + 1}`;
        x = add(x, conv(`${unit}.conv2`, snake(`${unit}.snake2`, conv(`${unit}.conv1`, snake(`${unit}.snake1`, x), dilation))));
      });
    });
    return { audio: conv("decoder.conv2", snake("decoder.snake1", x)) };
  });
  const audio = Array.from({ length: c.audio_channels }, () => new Float32Array(frames * hop));
  const input = new Float32Array(dim * window), span = window * hop;
  try {
    // Each window keeps the frames at least `overlap` from its inner edges; the last one is shifted back
    // to end with the clip, so every window has the same length.
    for (let i = 0, done = 0; done < frames; ++i) {
      const start = Math.min(i * (window - 2 * overlap), frames - window);
      const end = start + window === frames ? frames : start + window - overlap;
      for (let t = 0; t < window; ++t) for (let ch = 0; ch < dim; ++ch) input[ch * window + t] = latents[(start + t) * dim + ch]!;
      await graph.run({ latents: input });
      const decoded = await graph.outputs.audio.read() as Float32Array;
      for (let ch = 0; ch < c.audio_channels; ++ch) {
        audio[ch]!.set(decoded.subarray(ch * span + (done - start) * hop, ch * span + (end - start) * hop), done * hop);
      }
      done = end;
    }
  } finally {
    graph.destroy();
  }
  return audio;
}
