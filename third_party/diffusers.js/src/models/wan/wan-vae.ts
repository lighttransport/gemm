/** Diffusers' `AutoencoderKLWan` decoder (Wan 2.1's causal video VAE) in FP32.
 *
 * As in Diffusers, the video decodes one latent frame at a time. Every 3x3x3 convolution is
 * causal: it reads the two frames before each of its own, which are kept on the device between
 * latent frames (zeros before the first). The first latent frame gives one video frame; from the
 * second on, each temporal upsampler doubles the frames, so a latent frame gives
 * `scale_factor_temporal` of them. Activations are `[1, channels, frames, height, width]`. */
import { compileGraph, type KernelGpuTensor, type KernelGraph, type KernelGraphBuilder, type KernelSymbolicTensor as Tensor } from "@huggingface/kernels";
import { vaeWeightInventory } from "../qwenimage21/qwen-image21-vae-config.ts";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { readVaeOutput, vaeLayers, type VaeKernels } from "../autoencoders/vae-layers.ts";

/** `vae/config.json`; the entries after `latents_std` are absent from configs saved before Diffusers had them. */
export interface WanVaeConfig {
  base_dim: number;
  z_dim: number;
  dim_mult: readonly number[];
  num_res_blocks: number;
  attn_scales: readonly number[];
  temperal_downsample: readonly boolean[];
  latents_mean: readonly number[];
  latents_std: readonly number[];
  decoder_base_dim?: number | null;
  is_residual?: boolean;
  out_channels?: number;
  patch_size?: number | null;
}

/** Channels of the mid block, then of each up block's output. */
function wanVaeDecoderChannels(c: WanVaeConfig): number[] {
  if (c.is_residual || c.patch_size || c.attn_scales.length || c.temperal_downsample.length !== c.dim_mult.length - 1) {
    throw new Error("AutoencoderKLWan: only Wan 2.1's VAE configuration is supported (not residual, unpatched, no attention scales)");
  }
  const dim = c.decoder_base_dim ?? c.base_dim;
  return [dim * c.dim_mult.at(-1)!, ...c.dim_mult.toReversed().map((m) => m * dim)];
}

/** The decoder's safetensors inventory. */
export function wanVaeDecoderWeightShapes(c: WanVaeConfig): Record<string, readonly number[]> {
  const dims = wanVaeDecoderChannels(c), temporal = c.temperal_downsample.toReversed(), blocks = c.dim_mult.length;
  const { shapes, conv, pointwise, norm, resnet, midBlock } = vaeWeightInventory(3);
  pointwise("post_quant_conv", c.z_dim, c.z_dim);
  conv("decoder.conv_in", c.z_dim, dims[0]!);
  midBlock("decoder.mid_block", dims[0]!);
  for (let block = 0; block < blocks; ++block) {
    // Each upsampler halves the channels it hands to the next block.
    const to = dims[block + 1]!, prefix = `decoder.up_blocks.${block}`;
    const from = block ? dims[block]! / 2 : dims[0]!;
    for (let i = 0; i <= c.num_res_blocks; ++i) resnet(`${prefix}.resnets.${i}`, i === 0 ? from : to, to);
    if (block === blocks - 1) continue;
    conv(`${prefix}.upsamplers.0.resample.1`, to, to / 2, [3, 3]);
    if (temporal[block]) conv(`${prefix}.upsamplers.0.time_conv`, to, 2 * to, [3, 1, 1]);
  }
  norm("decoder.norm_out", dims.at(-1)!);
  conv("decoder.conv_out", dims.at(-1)!, c.out_channels ?? 3);
  return shapes;
}

const temporalOps = kernelGroup({ concat: "ai.onnx.Concat", slice: "ai.onnx.Slice" });

export class WanVaeDecoder {
  readonly #kernels: VaeKernels;
  readonly #config: WanVaeConfig;
  readonly #height: number;
  readonly #width: number;
  /** Per causal convolution: the last two frames of its input so far. */
  readonly #history = new Map<string, KernelGpuTensor>();
  /** The graph `decodeNext` replays: the first latent frame's, used once, then the graph of the rest. */
  #graph: { readonly first: boolean; readonly graph: KernelGraph } | undefined;
  #first = true;

  /** One decoder decodes one video: `height` x `width` are a latent frame's size. */
  constructor(kernels: VaeKernels, config: WanVaeConfig, height: number, width: number) {
    this.#kernels = kernels;
    this.#config = config;
    this.#height = height;
    this.#width = width;
  }

  dispose(): void {
    this.#graph?.graph.destroy();
    this.#graph = undefined;
    for (const tensor of this.#history.values()) tensor.destroy();
    this.#history.clear();
  }

  /** The video frames of the next latent frame (`[z_dim, height, width]`, denormalized), in order:
   *  `[out_channels, frames, height * 8, width * 8]` with one frame for the first latent frame. */
  async decodeNext(latent: Float32Array): Promise<Float32Array> {
    const first = this.#first, c = this.#config;
    if (this.#graph?.first !== first) {
      // Release the first latent frame's graph before compiling the one that replaces it.
      this.#graph?.graph.destroy();
      this.#graph = undefined;
      const temporal = await temporalOps();
      const graph = await compileGraph({ context: this.#kernels.context, scratchPooling: "capacity", precomputeConstants: false, inputs: {
        latents: { dtype: "float32", shape: [1, c.z_dim, 1, this.#height, this.#width] },
      } }, (g, { latents }) => ({ video: this.#emit(g, latents, first, temporal) }));
      this.#graph = { first, graph };
    }
    const { graph } = this.#graph;
    graph.run({ latents: latent });
    this.#first = false;
    return readVaeOutput(graph.outputs.video);
  }

  /** The decoder over one latent frame; the temporal upsamplers start at the second. */
  #emit(g: KernelGraphBuilder, latents: Tensor, first: boolean, { concat, slice }: Awaited<ReturnType<typeof temporalOps>>): Tensor {
    const c = this.#config, { context, ops } = this.#kernels;
    const { weight, add, norm: norm4, attention } = vaeLayers(g, this.#kernels, wanVaeDecoderWeightShapes(c));
    const like = (x: Tensor, shape: readonly number[]): Tensor => x.view({ shape });
    /** `[1, C, T, H, W]` with frames and rows as one axis: what an op that treats every position alike takes. */
    const flat = (x: Tensor): Tensor => like(x, [1, x.shape[1]!, x.shape[2]! * x.shape[3]!, x.shape[4]!]);
    const norm = (name: string, x: Tensor, silu = false): Tensor => like(norm4(name, flat(x), silu), x.shape);
    const convolve = (name: string, x: Tensor, outC: number, kernel: readonly number[], pads: readonly number[]): Tensor =>
      g.op(ops.conv, { x, w: weight(`${name}.weight`).view({ shape: [outC, x.shape[1]!, ...kernel] }), b: weight(`${name}.bias`) },
        { attrs: { pads: [...pads, ...pads] } }).y;
    /** A convolution with no extent in time or space. */
    const pointwise = (name: string, x: Tensor, outC: number): Tensor =>
      like(convolve(name, flat(x), outC, [1, 1], [0, 0]), [1, outC, x.shape[2]!, x.shape[3]!, x.shape[4]!]);
    const indices: Record<number, { data: Int32Array; shape: number[] }> = {};
    const index = (n: number) => indices[n] ??= { data: Int32Array.of(n), shape: [1] };
    /** `WanCausalConv3d`: the convolution over this input's frames after the two before them, which it then replaces. */
    const causal = (name: string, x: Tensor, outC: number, kernel: readonly number[], pads: readonly number[]): Tensor => {
      const [, C, T, H, W] = x.shape as [number, number, number, number, number];
      let history = this.#history.get(name);
      if (!history) this.#history.set(name, history = context.zeros({ dtype: "float32", shape: [1, C, 2, H, W] }));
      const frames = g.op(concat, { inputs: [history, x] }, { attrs: { axis: 2 } }).concat_result;
      const out = convolve(name, frames, outC, kernel, pads);
      g.op(slice, { data: frames, starts: index(T), ends: index(T + 2), axes: index(2) }, { outputs: { output: history } });
      return out;
    };
    const resnet = (name: string, x: Tensor, outC: number): Tensor => {
      const shortcut = x.shape[1] === outC ? x : pointwise(`${name}.conv_shortcut`, x, outC);
      let hidden = causal(`${name}.conv1`, norm(`${name}.norm1`, x, true), outC, [3, 3, 3], [0, 1, 1]);
      hidden = causal(`${name}.conv2`, norm(`${name}.norm2`, hidden, true), outC, [3, 3, 3], [0, 1, 1]);
      return add(hidden, shortcut);
    };

    const dims = wanVaeDecoderChannels(c), temporal = c.temperal_downsample.toReversed(), blocks = c.dim_mult.length;
    let hidden = causal("decoder.conv_in", pointwise("post_quant_conv", latents, c.z_dim), dims[0]!, [3, 3, 3], [0, 1, 1]);
    hidden = resnet("decoder.mid_block.resnets.0", hidden, dims[0]!);
    // The attention is per frame, and the mid block always holds one.
    hidden = like(attention("decoder.mid_block.attentions.0", like(hidden, [1, dims[0]!, this.#height, this.#width]), slice), hidden.shape);
    hidden = resnet("decoder.mid_block.resnets.1", hidden, dims[0]!);
    for (let block = 0; block < blocks; ++block) {
      const to = dims[block + 1]!, p = `decoder.up_blocks.${block}`;
      for (let i = 0; i <= c.num_res_blocks; ++i) hidden = resnet(`${p}.resnets.${i}`, hidden, to);
      if (block === blocks - 1) continue;
      let [, , T, H, W] = hidden.shape as [number, number, number, number, number];
      if (temporal[block] && !first) {
        // `time_conv` gives each frame's two successors as two channel groups: interleave them in time.
        const pair = causal(`${p}.upsamplers.0.time_conv`, hidden, 2 * to, [3, 1, 1], [0, 0, 0]);
        hidden = like(g.op(ops.transpose, { data: like(pair, [2, to, T, H * W]) }, { attrs: { perm: [1, 2, 0, 3] } }).transposed, [1, to, T *= 2, H, W]);
      }
      // Nearest upsampling of every frame: frames and rows scale as one axis.
      const up = g.op(ops.resize, { x: flat(hidden) }, { attrs: { mode: "nearest", coordinate_transformation_mode: "asymmetric", nearest_mode: "floor" },
        outputs: { y: { shape: [1, to, T * H * 2, W * 2] } } }).y;
      hidden = convolve(`${p}.upsamplers.0.resample.1`, like(up, [1, to, T, H * 2, W * 2]), to / 2, [1, 3, 3], [0, 1, 1]);
    }
    return causal("decoder.conv_out", norm("decoder.norm_out", hidden, true), c.out_channels ?? 3, [3, 3, 3], [0, 1, 1]);
  }
}
