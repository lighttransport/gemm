/** Single-image FP32 VAE decoder, expressed through existing ONNX ops.
 *
 * When an activation of a whole-image decode would not fit one buffer, the decode
 * runs as two graphs. The head (input convolutions, the mid block with its global
 * attention, and the leading up-blocks whose activations fit) runs once into a
 * decoder-owned feature map. Past the mid block every op is local — the norms are
 * per pixel — so the remaining up-blocks run over horizontal windows of that map
 * whose halo covers their receptive field, and each window keeps only its core
 * rows. */
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { alignedPlane, readVaeOutput, vaeLayers, type VaeKernels } from "../autoencoders/vae-layers.ts";
import { qwenImage21VaeDecoderChannels, qwenImage21VaeDecoderWeightShapes, type QwenImage21VaeConfig } from "./qwen-image21-vae-config.ts";

/** A windowed decode: up-blocks before `split` run once in the head; the rest run per
 *  window of `windowRows` feature rows (rows at the head output's resolution). */
interface QwenImage21VaeBandPlan {
  readonly split: number;
  readonly windowRows: number;
  readonly bands: readonly { readonly start: number; readonly core0: number; readonly core1: number }[];
}

async function decoderOps(context: KernelContext, plan: QwenImage21VaeBandPlan | null, plane: number, rgba: boolean) {
  const [dupUp, identity, slice, pack] = await Promise.all([
    pinnedKernel("com.xenova.DupUp3DShortcut"),
    plan?.split === 0 ? pinnedKernel("ai.onnx.Identity") : undefined,
    plan || !alignedPlane(context, plane) ? pinnedKernel("ai.onnx.Slice") : undefined,
    rgba ? pinnedKernel("com.xenova.PackImagePixels") : undefined,
  ]);
  return { dupUp, identity, slice, pack };
}
type DecoderOps = Awaited<ReturnType<typeof decoderOps>>;

function decoderOutput(g: KernelGraphBuilder, image: KernelSymbolicTensor, pack: DecoderOps["pack"]): KernelSymbolicTensor {
  if (!pack) return image;
  const [, , H, W] = image.shape;
  return g.op(pack, { imageT: image.view({ shape: [4, H, W] }) }).outT;
}

async function readRgba(tensor: KernelGpuTensor): Promise<Uint8Array> {
  const words = await tensor.read();
  if (!(words instanceof Uint32Array)) throw new Error("Expected packed RGBA VAE output");
  return new Uint8Array(words.buffer, words.byteOffset, words.byteLength);
}

export class QwenImage21VaeDecoder {
  readonly #kernels: VaeKernels;
  readonly #config: QwenImage21VaeConfig;
  readonly #height: number;
  readonly #width: number;
  readonly #plan: QwenImage21VaeBandPlan | null;

  /** `maxActivationBytes` caps any single activation (default 2 GiB, and never more
   *  than the device's buffer limits); a whole-image decode that would exceed it runs
   *  windowed. The decoder's working set is a few times this cap. */
  constructor(kernels: VaeKernels, config: QwenImage21VaeConfig, height: number, width: number,
    options: { maxActivationBytes?: number } = {}) {
    if (!config.is_residual || height <= 0 || width <= 0) throw new Error("Unsupported Qwen-Image VAE decoder shape");
    this.#kernels = kernels;
    this.#config = config;
    this.#height = height;
    this.#width = width;
    const { maxBufferSize, maxStorageBufferBindingSize } = kernels.context.device.limits;
    const limit = Math.min(maxBufferSize, maxStorageBufferBindingSize);
    this.#plan = qwenImage21VaeBandPlan(config, height, width, Math.min(limit, options.maxActivationBytes ?? 2 ** 31));
  }

  get bandPlan(): QwenImage21VaeBandPlan | null { return this.#plan; }

  /** Latents are already denormalized with checkpoint latents_std and latents_mean. */
  async decode(latents: Float32Array | KernelGpuTensor): Promise<Float32Array> {
    const image = await this.#decode(latents);
    if (!(image instanceof Float32Array)) throw new Error("Expected float32 VAE output");
    // Diffusers clamps decoder output before handing it to image_processor.
    for (let i = 0; i < image.length; ++i) image[i] = Math.max(-1, Math.min(1, image[i]));
    return image;
  }

  /** Decode denormalized latents and read back interleaved RGBA bytes. */
  async decodeRgba8(latents: Float32Array | KernelGpuTensor): Promise<Uint8Array> {
    const image = await this.#decode(latents, true);
    if (!(image instanceof Uint8Array)) throw new Error("Expected packed RGBA VAE output");
    return image;
  }

  async #decode(latents: Float32Array | KernelGpuTensor, rgba = false) {
    const count = latents instanceof Float32Array ? latents.length : latents.size;
    if (count !== this.#height * this.#width * this.#config.z_dim) {
      throw new Error("Qwen-Image VAE latent shape mismatch");
    }
    const plane = qwenImage21VaeDecoderChannels(this.#config)[0] * this.#height * this.#width;
    const decoder = await decoderOps(this.#kernels.context, this.#plan, plane, rgba);
    const input = latents instanceof Float32Array ? latents : this.#kernels.context.fromGpuBuffer(latents.buffer, {
      dtype: "float32", byteOffset: latents.byteOffset, shape: [1, this.#config.z_dim, this.#height, this.#width],
    });
    return this.#plan ? this.#decodeWindows(input, this.#plan, decoder) : this.#decodeWhole(input, decoder);
  }

  async #decodeWhole(latents: Float32Array | KernelGpuTensor, decoder: DecoderOps) {
    const { pack } = decoder;
    const { context } = this.#kernels;
    const graph = await compileGraph({ context, scratchPooling: "capacity", inputs: {
      latents: { dtype: "float32", shape: [1, this.#config.z_dim, this.#height, this.#width] },
    } }, (g, { latents }) => ({ image: decoderOutput(g, this.#emit(g, decoder, latents, "whole"), pack) }));
    try {
      graph.run({ latents });
      return await (pack ? readRgba(graph.outputs.image) : readVaeOutput(graph.outputs.image));
    } finally {
      graph.destroy();
    }
  }

  async #decodeWindows(latents: Float32Array | KernelGpuTensor, plan: QwenImage21VaeBandPlan, decoder: DecoderOps) {
    const { pack } = decoder;
    const { context } = this.#kernels;
    const channels = qwenImage21VaeDecoderChannels(this.#config)[plan.split], scale = 2 ** plan.split;
    const width = this.#width * scale;
    const features = context.zeros({ dtype: "float32", shape: [1, channels, this.#height * scale, width] });
    try {
      const head = await compileGraph({ context, scratchPooling: "capacity", inputs: {
        latents: { dtype: "float32", shape: [1, this.#config.z_dim, this.#height, this.#width] },
      } }, (g, { latents }) => {
        this.#emit(g, decoder, latents, "head", features);
        return {};
      });
      try {
        await head.run({ latents });
      } finally {
        head.destroy(); // Release the head's intermediates before allocating the tail.
      }
      const row = { dtype: "int32", shape: [1] } as const;
      const tail = await compileGraph({ context, scratchPooling: "capacity", inputs: { start: row, end: row } }, (g, { start, end }) => {
        const window = g.op(decoder.slice!, { data: features, starts: start, ends: end, axes: { data: Int32Array.of(2), shape: [1] } },
          { outputs: { output: { shape: [1, channels, plan.windowRows, width] } } }).output;
        return { image: decoderOutput(g, this.#emit(g, decoder, window, "window"), pack) };
      });
      let packedImage: KernelGpuTensor | undefined;
      try {
        const blocks = this.#config.dim_mult.length;
        const scale = 2 ** (blocks - 1 - plan.split), outWidth = this.#width * 2 ** (blocks - 1);
        const outHeight = this.#height * 2 ** (blocks - 1), outRows = plan.windowRows * scale;
        const channels = this.#config.out_channels, pixels = outHeight * outWidth;
        const { maxBufferSize, maxStorageBufferBindingSize } = context.device.limits;
        if (pack && pixels * 4 <= Math.min(maxBufferSize, maxStorageBufferBindingSize)) {
          packedImage = context.zeros({ dtype: "uint32", shape: [pixels] });
        }
        // Very large images can still read one packed band at a time if a full GPU output will not fit.
        const image = packedImage ? undefined : pack ? new Uint8Array(4 * pixels) : new Float32Array(channels * pixels);
        for (const band of plan.bands) {
          tail.run({ start: Int32Array.of(band.start), end: Int32Array.of(band.start + plan.windowRows) });
          const skip = (band.core0 - band.start) * scale * outWidth, count = (band.core1 - band.core0) * scale * outWidth;
          const start = band.core0 * scale * outWidth;
          if (packedImage) {
            // Submit before the next run overwrites the window. Only the core rows are kept.
            const copy = context.device.createCommandEncoder(), window = tail.outputs.image;
            copy.copyBufferToBuffer(window.buffer, window.byteOffset + 4 * skip, packedImage.buffer, packedImage.byteOffset + 4 * start, 4 * count);
            context.device.queue.submit([copy.finish()]);
          } else if (image instanceof Uint8Array) {
            const window = await readRgba(tail.outputs.image);
            image.set(window.subarray(4 * skip, 4 * (skip + count)), 4 * start);
          } else if (image) {
            const window = await readVaeOutput(tail.outputs.image);
            for (let channel = 0; channel < channels; ++channel) {
              const plane = channel * outRows * outWidth;
              image.set(window.subarray(plane + skip, plane + skip + count), channel * pixels + start);
            }
          }
        }
        return packedImage ? await readRgba(packedImage) : image!;
      } finally {
        packedImage?.destroy();
        tail.destroy();
      }
    } finally {
      features.destroy();
    }
  }

  /** `whole` decodes the image; `head` writes the feature map the windows read;
   *  `window` decodes one window of it. */
  #emit(g: KernelGraphBuilder, decoder: DecoderOps, input: KernelSymbolicTensor, part: "whole" | "head" | "window", features?: KernelGpuTensor) {
    const c = this.#config, plan = this.#plan, { ops } = this.#kernels;
    const { conv, norm, resnet, attention } = vaeLayers(g, this.#kernels, qwenImage21VaeDecoderWeightShapes(c));
    const dims = qwenImage21VaeDecoderChannels(c);
    const upsTemporal = c.temperal_downsample.toReversed();
    const blocks = c.dim_mult.length;
    const firstBlock = part === "window" ? plan!.split : 0;
    const endBlock = part === "head" ? plan!.split : blocks;
    const upsample = (x: KernelSymbolicTensor) => {
      const [n, channels, height, width] = x.shape;
      return g.op(ops.resize, { x }, { attrs: { mode: "nearest", coordinate_transformation_mode: "asymmetric", nearest_mode: "floor" },
        outputs: { y: { shape: [n, channels, height * 2, width * 2] } } }).y;
    };
    let hidden = input;
    if (part !== "window") {
      hidden = conv("post_quant_conv", input, 1);
      hidden = conv("decoder.conv_in", hidden, 3);
      hidden = resnet("decoder.mid_block.resnets.0", hidden, dims[0]);
      hidden = attention("decoder.mid_block.attentions.0", hidden, decoder.slice);
      hidden = resnet("decoder.mid_block.resnets.1", hidden, dims[0]);
    }
    for (let block = firstBlock; block < endBlock; ++block) {
      const original = hidden, to = dims[block + 1];
      for (let i = 0; i <= c.num_res_blocks; ++i) {
        hidden = resnet(`decoder.up_blocks.${block}.resnets.${i}`, hidden, to);
      }
      if (block < blocks - 1) {
        const up = upsample(hidden);
        const last = part === "head" && block === endBlock - 1;
        hidden = conv(`decoder.up_blocks.${block}.upsampler.resample.1`, up, 3, { y: last ? features : undefined });
        // Add DupUp3D's selected image frame directly into the convolution result.
        hidden = g.op(decoder.dupUp, { xT: original, residualT: hidden }, { args: { temporalFactor: upsTemporal[block] ? 2 : 1 } }).residualT;
      }
    }
    if (part === "head") {
      if (endBlock === 0) g.op(decoder.identity!, { input: hidden }, { outputs: { output: features! } });
      return hidden;
    }
    return conv("decoder.conv_out", norm("decoder.norm_out", hidden, true), 3);
  }
}

/** Plan a windowed decode when some activation of a whole-image decode exceeds
 *  `maxActivationBytes`, or return null. */
function qwenImage21VaeBandPlan(c: QwenImage21VaeConfig, latentHeight: number, latentWidth: number,
  maxActivationBytes: number): QwenImage21VaeBandPlan | null {
  const dims = qwenImage21VaeDecoderChannels(c), blocks = c.dim_mult.length;
  // The largest f32 activation an up-block holds: its input, its resnet outputs,
  // and (before the last block) the upsampled map and its convolution.
  const blockBytes = (block: number): number => {
    const area = latentHeight * latentWidth * 4 ** block;
    return 4 * area * Math.max(dims[block], dims[block + 1], block < blocks - 1 ? 4 * dims[block + 1] : 0);
  };
  let split = 0;
  while (split < blocks && blockBytes(split) <= maxActivationBytes) ++split;
  if (split === blocks) return null;
  const rows = latentHeight * 2 ** split;
  let rowBytes = 0;
  for (let block = split; block < blocks; ++block) rowBytes = Math.max(rowBytes, blockBytes(block) / rows);
  const halo = qwenImage21VaeWindowHalo(c, split);
  const maxWindow = Math.floor(maxActivationBytes / rowBytes);
  if (maxWindow <= 2 * halo) throw new Error("Qwen-Image VAE windows cannot fit their halo within the activation limit");
  const count = Math.ceil(rows / (maxWindow - 2 * halo));
  const core = Math.ceil(rows / count);
  const windowRows = Math.min(rows, core + 2 * halo);
  const bands = [];
  for (let core0 = 0; core0 < rows; core0 += core) {
    bands.push({ start: Math.min(Math.max(core0 - halo, 0), rows - windowRows), core0, core1: Math.min(rows, core0 + core) });
  }
  return { split, windowRows, bands };
}

/** Feature rows of context each side of a window's core that the up-blocks from
 *  `split` on need: carry an output row range back through their 3x3
 *  convolutions and nearest upsamples. */
function qwenImage21VaeWindowHalo(c: QwenImage21VaeConfig, split: number): number {
  const blocks = c.dim_mult.length, convs = 2 * (c.num_res_blocks + 1);
  const core0 = 1024, core1 = 2048, scale = 2 ** (blocks - 1 - split);
  let lo = core0 * scale - 1, hi = core1 * scale + 1; // conv_out
  for (let block = blocks - 1; block >= split; --block) {
    if (block < blocks - 1) {
      lo -= 1; hi += 1; // upsampler convolution
      lo = Math.floor(lo / 2); hi = Math.floor((hi - 1) / 2) + 1; // nearest upsample
    }
    lo -= convs; hi += convs;
  }
  return Math.max(core0 - lo, hi - core1);
}
