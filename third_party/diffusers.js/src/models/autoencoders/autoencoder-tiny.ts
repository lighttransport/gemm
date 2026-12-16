/** madebyollin's tiny autoencoders (TAESD): the 16x form (`F16Encoder`/`F16Decoder` in taesd.py),
 *  which TAEQI2.1 uses for Qwen-Image 2.1's latents, and Diffusers' 8x `AutoencoderTiny` (TAESD,
 *  TAESDXL), which DreamLite ships as its VAE. Both state dicts use Diffusers' `AutoencoderTiny`
 *  names (`encoder.layers.<index>`, `decoder.layers.<index>`; taesd.py's decoder counts its leading clamp as
 *  layer 0), and the decoders differ only in the 16x one's final pixel shuffle. The 16x 128- and
 *  256-channel stages are taesd's `Block`, or in the `_tinier` checkpoints its `SuperBlock`; the
 *  loaded weights say which. */
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { getPipelineIo } from "../../pipelines/pipeline-runtime.ts";
import { assertSourceDtype, sourceBytesToFloat32 } from "../../utils/dtypes/float.ts";
import { ComponentBase, readJson, resolvePretrained, resolveSnapshot } from "../../loaders/hub.ts";
import { kernelGroup, pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { allowedFile } from "../../loaders/registry.ts";
import { SessionPool } from "../../utils/session-cache.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";

/** The latent API of the VAE a tiny autoencoder stands in for. Its latents are already
 *  normalized, so the statistics are 0 and 1, as madebyollin's Diffusers wrapper sets them;
 *  `scaling_factor` and `shift_factor` are a Diffusers checkpoint's (1 and 0 for the 16x files). */
export interface AutoencoderTinyConfig {
  readonly z_dim: number;
  readonly out_channels: number;
  readonly scale_factor_spatial: 8 | 16;
  readonly latents_mean: readonly number[];
  readonly latents_std: readonly number[];
  readonly scaling_factor: number;
  readonly shift_factor: number;
}

/** The fields of Diffusers' `AutoencoderTiny` config.json this port checks. */
interface DiffusersTinyConfig {
  readonly _class_name: string;
  readonly latent_channels: number;
  readonly out_channels: number;
  readonly act_fn: string;
  readonly upsample_fn: string;
  readonly upsampling_scaling_factor: number;
  readonly num_decoder_blocks: readonly number[];
  readonly decoder_block_out_channels: readonly number[];
  readonly scaling_factor: number;
  readonly shift_factor?: number | null;
}

/** An 8× Diffusers autoencoder or a 16× TAEQI2.1 checkpoint. */
export class AutoencoderTiny extends ComponentBase<AutoencoderTinyConfig, { readonly root: string; readonly file: string }> {
  /** Pass `subfolder` for an 8× autoencoder in a pipeline snapshot. For a 16× checkpoint,
   *  `weight_name` selects a safetensors file and defaults to the first file in a registered repo.
   *  This reads only the configuration or tensor header. */
  static async from_pretrained(pretrained_model_name_or_path: string,
    options: { subfolder?: string; weight_name?: string; revision?: string } = {}): Promise<AutoencoderTiny> {
    if (options.subfolder !== undefined) return AutoencoderTiny.#fromDiffusers(pretrained_model_name_or_path, options.subfolder, options);
    const resolved = await resolvePretrained(pretrained_model_name_or_path, { kind: "vae", revision: options.revision });
    const file = resolved.model?.kind === "vae"
      ? allowedFile(resolved.repoId!, "weight_name", resolved.model.weight_names, options.weight_name)
      : options.weight_name;
    if (!file || file.includes("/") || !file.endsWith(".safetensors")) throw new Error("weight_name must name a .safetensors file");
    const source = await getPipelineIo().openSafeTensorsResource(resolved.root, file);
    try {
      const shape = (name: string) => {
        if (!source.has(name)) throw new Error(`${file} is not a 16x tiny autoencoder (no ${name})`);
        return source.info(name).shape;
      };
      const z = shape("decoder.layers.0.weight")[1], image = shape("encoder.layers.1.weight")[1] / 4;
      if (shape("encoder.layers.16.weight")[0] !== z || shape("decoder.layers.18.weight")[0] !== 4 * image) {
        throw new Error(`${file}: encoder and decoder disagree on the latent or image channels`);
      }
      return new AutoencoderTiny({ z_dim: z, out_channels: image, scale_factor_spatial: 16,
        latents_mean: new Array(z).fill(0), latents_std: new Array(z).fill(1), scaling_factor: 1, shift_factor: 0 }, { root: resolved.root, file });
    } finally {
      await source.close();
    }
  }

  /** Diffusers' `from_pretrained(path, subfolder=...)`, for the decoder layout this port runs: ReLU,
   *  nearest 2x upsampling, three stages of three blocks and a final block. */
  static async #fromDiffusers(pretrained_model_name_or_path: string, subfolder: string,
    { weight_name, revision }: { weight_name?: string; revision?: string }): Promise<AutoencoderTiny> {
    if (weight_name !== undefined) throw new Error("weight_name applies to the 16x tiny autoencoders, not a Diffusers subfolder");
    if (!/^[A-Za-z0-9._-]+$/.test(subfolder)) throw new Error(`Invalid subfolder ${subfolder}`);
    const file = `${subfolder}/diffusion_pytorch_model.safetensors`;
    const root = await resolveSnapshot(pretrained_model_name_or_path, { revision, files: [`${subfolder}/config.json`, file] });
    const c = await readJson<DiffusersTinyConfig>(root, `${subfolder}/config.json`);
    if (c._class_name !== "AutoencoderTiny" || c.act_fn !== "relu" || c.upsample_fn !== "nearest" || c.upsampling_scaling_factor !== 2
      || c.num_decoder_blocks.join() !== "3,3,3,1" || c.decoder_block_out_channels.length !== 4) {
      throw new Error(`${subfolder}/config.json is not an AutoencoderTiny this release runs`);
    }
    return new AutoencoderTiny({ z_dim: c.latent_channels, out_channels: c.out_channels, scale_factor_spatial: 8,
      latents_mean: new Array(c.latent_channels).fill(0), latents_std: new Array(c.latent_channels).fill(1),
      scaling_factor: c.scaling_factor, shift_factor: c.shift_factor ?? 0 }, { root, file });
  }
}

/** Every weight as f32. ONNX's SpaceToDepth puts the block offset before the channel where
 *  PyTorch's PixelUnshuffle puts it after, so the first encoder convolution's input channels are
 *  reordered to match. */
async function loadWeights(context: KernelContext, tiny: AutoencoderTiny, reads?: ReadCounter): Promise<Record<string, KernelGpuTensor>> {
  const source = await getPipelineIo().openSafeTensorsResource(tiny.source.root, tiny.source.file, { reads });
  const weights: Record<string, KernelGpuTensor> = {};
  try {
    await source.streamAll(({ bytes, tensors }) => {
      for (const { name, offset, length } of tensors) {
        const { dtype, shape } = source.info(name);
        assertSourceDtype(dtype);
        let values = sourceBytesToFloat32(dtype, bytes.subarray(offset, offset + length));
        if (name === "encoder.layers.1.weight") {
          const [outC, inC, kh, kw] = shape as [number, number, number, number], image = inC / 4, taps = kh * kw;
          const reordered = new Float32Array(values.length);
          for (let o = 0; o < outC; ++o) for (let c = 0; c < image; ++c) for (let block = 0; block < 4; ++block) {
            const from = (o * inC + c * 4 + block) * taps;
            const to = (o * inC + block * image + c) * taps;
            reordered.set(values.subarray(from, from + taps), to);
          }
          values = reordered;
        }
        weights[name] = context.constant({ shape, data: values });
      }
    }, { signal: reads?.signal });
    return weights;
  } finally {
    await source.close();
  }
}

const loadOps = kernelGroup({ conv: "ai.onnx.Conv", relu: "ai.onnx.Relu", add: "ai.onnx.Add" });
const decoderOps = kernelGroup({
  div: "ai.onnx.Div", mul: "ai.onnx.Mul", tanh: "ai.onnx.Tanh",
  resize: "ai.onnx.Resize",
});

type Ops = Awaited<ReturnType<typeof loadOps>>;
type Part = "encode" | "decode" | "decodeRgb8" | "decodeRgba8";
type TinyGraph = Awaited<ReturnType<typeof compile>>;

async function compile(config: AutoencoderTinyConfig, ops: Ops, weights: Record<string, KernelGpuTensor>,
  context: KernelContext, part: Part, height: number, width: number) {
  const [layers, shuffle, pack] = await Promise.all([
    part === "encode" ? pinnedKernel("ai.onnx.SpaceToDepth") : decoderOps(),
    part !== "encode" && config.scale_factor_spatial === 16 ? pinnedKernel("ai.onnx.DepthToSpace") : undefined,
    part === "decodeRgb8" || part === "decodeRgba8" ? pinnedKernel("com.xenova.PackImagePixels") : undefined,
  ]);
  const channels = part === "encode" ? config.out_channels : config.z_dim;
  return compileGraph({ context, scratchPooling: "capacity", inputs: { x: { dtype: "float32", shape: [1, channels, height, width] } } }, (g, { x }) => {
    const conv = (name: string, x: KernelSymbolicTensor, stride = 1, group = 1) => {
      const w = weights[`${name}.weight`], b = weights[`${name}.bias`];
      if (!w) throw new Error(`Missing tiny autoencoder weight ${name}.weight`);
      const pad = (w.shape[2]! - 1) / 2;
      return g.op(ops.conv, { x, w, ...(b && { b }) }, { attrs: { pads: [pad, pad, pad, pad], strides: [stride, stride], group } }).y;
    };
    const relu = (x: KernelSymbolicTensor) => g.op(ops.relu, { x }).y;
    const add = (a: KernelSymbolicTensor, b: KernelSymbolicTensor) => g.op(ops.add, { a, b }).c;
    const block = (p: string, x: KernelSymbolicTensor) => {
      // Tinier's SuperBlock replaces the three regular convolutions with a
      // depthwise convolution and a pointwise expansion and projection.
      if (weights[`${p}.conv.3.weight`]) {
        const depthwise = conv(`${p}.conv.0`, x, 1, x.shape[1]);
        const expanded = relu(conv(`${p}.conv.1`, depthwise));
        return add(conv(`${p}.conv.3`, expanded), x);
      }
      let hidden = relu(conv(`${p}.conv.0`, x));
      hidden = relu(conv(`${p}.conv.2`, hidden));
      return relu(add(conv(`${p}.conv.4`, hidden), x));
    };

    if ("resize" in layers) {
      const three = { data: Float32Array.of(3), shape: [1] };
      const scaled = g.op(layers.div, { a: x, b: three }).c;
      const bounded = g.op(layers.tanh, { input: scaled }).output;
      x = g.op(layers.mul, { a: bounded, b: three }).c;
      x = relu(conv("decoder.layers.0", x));
      for (const [first, next] of [[2, 6], [7, 11], [12, 16]] as const) {
        for (let i = first; i < first + 3; ++i) x = block(`decoder.layers.${i}`, x);
        const [n, c, h, w] = x.shape;
        x = g.op(layers.resize, { x }, { attrs: { mode: "nearest", coordinate_transformation_mode: "asymmetric", nearest_mode: "floor" },
          outputs: { y: { shape: [n, c, 2 * h, 2 * w] } } }).y;
        x = conv(`decoder.layers.${next}`, x);
      }
      x = conv("decoder.layers.18", block("decoder.layers.17", x));
      const y = !shuffle ? x : g.op(shuffle, { input: x }, { attrs: { blocksize: 2, mode: "CRD" } }).output;
      if (!pack) return { y };
      const [, , H, W] = y.shape as [number, number, number, number];
      if (part === "decodeRgba8") {
        return { y: g.op(pack, { imageT: y.view({ shape: [4, H, W] }) }, { args: { unitRange: true } }).outT };
      }
      const doubled = g.op(layers.mul, { a: y, b: { data: Float32Array.of(2), shape: [1] } }).c;
      const normalized = g.op(ops.add, { a: doubled, b: { data: Float32Array.of(-1), shape: [1] } }).c;
      return { y: g.op(pack, { imageT: normalized.view({ shape: [3, H, W] }) }).outT };
    }

    x = g.op(layers, { input: x }, { attrs: { blocksize: 2 } }).output;
    x = block("encoder.layers.3", relu(conv("encoder.layers.1", x)));
    for (const down of [4, 8, 12]) {
      x = conv(`encoder.layers.${down}`, x, 2);
      for (let i = down + 1; i < down + 4; ++i) x = block(`encoder.layers.${i}`, x);
    }
    return { y: conv("encoder.layers.16", x) };
  });
}

/** The context owns weights and graphs. Its device belongs to the enclosing pipeline. */
export class AutoencoderTinyCoder {
  readonly #context: KernelContext;
  readonly #config: AutoencoderTinyConfig;
  readonly #weights: Record<string, KernelGpuTensor>;
  readonly #ops: Ops;
  readonly #graphs = new SessionPool<string, TinyGraph>(graph => graph.destroy(), 2);
  #handoff = Promise.resolve();

  private constructor(context: KernelContext, config: AutoencoderTinyConfig, weights: Record<string, KernelGpuTensor>, ops: Ops) {
    this.#context = context;
    this.#config = config;
    this.#weights = weights;
    this.#ops = ops;
  }

  /** Load the coder into `context`, which it then owns: a failed load destroys it. */
  static async load(context: KernelContext, tiny: AutoencoderTiny, reads?: ReadCounter): Promise<AutoencoderTinyCoder> {
    try {
      // Drain uploads before destroying the context if either load fails.
      const [ops, weights] = await Promise.allSettled([loadOps(), loadWeights(context, tiny, reads)]);
      if (weights.status === "rejected") throw weights.reason;
      if (ops.status === "rejected") throw ops.reason;
      return new AutoencoderTinyCoder(context, tiny.config, weights.value, ops.value);
    } catch (error) {
      await context.destroy();
      throw error;
    }
  }

  async dispose(): Promise<void> {
    await this.#handoff;
    try { this.#graphs.close(); } finally { await this.#context.destroy(); }
  }

  #withGraph<T>(part: Part, height: number, width: number, use: (graph: TinyGraph) => T) {
    // Hold eviction until use submits its work. Readbacks can finish independently.
    const handoff = this.#handoff.then(async () => {
      const graph = await this.#graphs.getOrBuild(`${part} ${height}x${width}`,
        () => compile(this.#config, this.#ops, this.#weights, this.#context, part, height, width));
      return { value: use(graph) };
    });
    this.#handoff = handoff.then(() => {}, () => {});
    return handoff.then(({ value }) => value);
  }

  async prepareDecode(height: number, width: number, part: "decode" | "decodeRgba8" = "decode"): Promise<void> {
    await this.#withGraph(part, height, width, () => {});
  }

  async #read(part: Exclude<Part, "encode">, latents: Float32Array | KernelGpuTensor, height: number, width: number) {
    const count = latents instanceof Float32Array ? latents.length : latents.size;
    if (count !== this.#config.z_dim * height * width) throw new Error("Tiny autoencoder latent shape mismatch");
    return this.#withGraph(part, height, width, graph => {
      const x = latents instanceof Float32Array ? latents : this.#context.fromGpuBuffer(latents.buffer, {
        dtype: "float32", byteOffset: latents.byteOffset, shape: [1, this.#config.z_dim, height, width],
      });
      graph.run({ x });
      return graph.outputs.y.read();
    });
  }

  /** Encode planar pixels in [-1, 1] to channel-first latents at 1/16 resolution.
   *  Submit GPU work before `consume` returns. The next encode can reuse the output buffer. */
  async withEncodedLatents<T>(pixels: Float32Array, height: number, width: number,
    consume: (mode: KernelGpuTensor) => T): Promise<T> {
    this.#checkEncodeShape(pixels.length, height, width);
    // The checkpoint consumes [0, 1] pixels. Diffusers callers supply [-1, 1].
    const normalized = new Float32Array(pixels.length);
    for (let i = 0; i < pixels.length; ++i) normalized[i] = pixels[i] * 0.5 + 0.5;
    return this.#encodeInput(normalized, height, width, consume);
  }

  /** Consume preprocessed GPU pixels in the checkpoint's [0, 1] range. */
  async withEncodedUnitPixels<T>(pixels: KernelGpuTensor, height: number, width: number,
    consume: (mode: KernelGpuTensor) => T): Promise<T> {
    this.#checkEncodeShape(pixels.size, height, width);
    const input = this.#context.fromGpuBuffer(pixels.buffer, {
      dtype: "float32", byteOffset: pixels.byteOffset, shape: [1, this.#config.out_channels, height, width],
    });
    return this.#encodeInput(input, height, width, consume);
  }

  #checkEncodeShape(size: number, height: number, width: number): void {
    if (this.#config.scale_factor_spatial !== 16) throw new Error("This release encodes with the 16x tiny autoencoders only");
    if (size !== this.#config.out_channels * height * width || height % 16 || width % 16) {
      throw new Error("Tiny autoencoder image shape mismatch");
    }
  }

  #encodeInput<T>(pixels: Float32Array | KernelGpuTensor, height: number, width: number,
    consume: (mode: KernelGpuTensor) => T): Promise<T> {
    return this.#withGraph("encode", height, width, graph => {
      graph.run({ x: pixels });
      return consume(graph.outputs.y);
    });
  }

  /** Decode channel-first latents to planar pixels in [-1, 1], `scale_factor_spatial` times their size. */
  async decode(latents: Float32Array | KernelGpuTensor, height: number, width: number): Promise<Float32Array> {
    const image = await this.#read("decode", latents, height, width);
    if (!(image instanceof Float32Array)) throw new Error("Tiny autoencoder expected float32 output");
    for (let i = 0; i < image.length; ++i) image[i] = Math.max(-1, Math.min(1, 2 * image[i] - 1));
    return image;
  }

  /** `decode` as interleaved 8-bit RGB, rounded as Diffusers' postprocess rounds: packed on the GPU, so
   *  the readback is a quarter of the float pixels'. */
  async decodeRgb8(latents: Float32Array | KernelGpuTensor, height: number, width: number): Promise<Uint8Array> {
    return this.#decodeBytes("decodeRgb8", latents, height, width, 3);
  }

  /** Qwen's interleaved RGBA image, preserving the alpha plane and its byte rounding. */
  async decodeRgba8(latents: Float32Array | KernelGpuTensor, height: number, width: number): Promise<Uint8Array> {
    return this.#decodeBytes("decodeRgba8", latents, height, width, 4);
  }

  async #decodeBytes(part: "decodeRgb8" | "decodeRgba8", latents: Float32Array | KernelGpuTensor,
    height: number, width: number, channels: number): Promise<Uint8Array> {
    const words = await this.#read(part, latents, height, width);
    if (!(words instanceof Uint32Array)) throw new Error("Tiny autoencoder expected packed uint32 output");
    const scale = this.#config.scale_factor_spatial;
    return new Uint8Array(words.buffer, words.byteOffset, channels * height * scale * width * scale);
  }
}
