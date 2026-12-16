// GPU AutoencoderKLFlux2 decoder, and FLUX.1's AutoencoderKL (no quant convs, no latent batch norm),
// with its encoder when asked for. Reads BF16 checkpoint weights. F16-capable adapters use f16
// weights/activations; otherwise it runs in float32.

import {
  bf16BytesToFloat32,
  sourceBytesToFloat32,
  bf16BytesToFloat16Bits,
  bf16BytesToFloat16BitsTransposed2d,
} from "../../utils/dtypes/float.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import {
  compileFluxVae, fluxVaeOps, type FluxVaeOps, type FluxVaeOutput,
  type Flux2VaeAttentionW, type Flux2VaeEncoderW, type Flux2VaeGraphWeights, type Flux2VaeResnetW,
} from "./autoencoder_kl_flux2_graph.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";
import { checkedWeightDtype, withVaeSafeTensors } from "../../loaders/component-weights.ts";
import type { AutoencoderKLFlux2, AutoencoderKLFlux2Config } from "./autoencoder_kl_flux2.ts";
import { loadComponent, type Weight, type WeightOptions } from "../../loaders/weight-plan.ts";
import { computeDtype, type ComputeOptions } from "../../utils/device.ts";
import { bf16ToF16Lookup, packedBf16 } from "../../loaders/bf16.ts";
import {
  makeFusedUpsampleConvWeights,
  makeTapIcConv3x3Weights,
  padF16ForWriteBuffer,
} from "./autoencoder_kl_flux2_weights.ts";
import { convLayout, upsamplePlan, type Upsampler, type Flux2ConvWeights, type Flux2GroupNormWeights } from "./autoencoder_kl_flux2_kernels.ts";

export interface FromBf16SafeTensorsOptions extends WeightOptions {
  /** What the device supports, which picks the weight layouts and the kernels that read them. */
  rt: ComputeOptions;
  /** Filled with the weights and then owned by the autoencoder: a failed load destroys it. */
  context: KernelContext;
  config: AutoencoderKLFlux2Config;
  /** Also load the encoder, for `encode`. */
  encoder?: boolean;
  /** Order within each 2x2 patch. Ideogram stores [y, x, channel] with float32 statistics. */
  patchLayout?: "channels_first" | "channels_last";
  /** Round F32 checkpoint values to BF16 before uploading. */
  roundF32?: boolean;
  /** Whether f16 attention may form query-key products in f16 (default true, which FLUX.2's activations
   *  fit). FLUX.1's mid-block activations overflow there, so its autoencoder passes false. */
  halfPrecisionQk?: boolean;
  /** "float32" computes in float32 where the device could use float16 (default: float16 where supported). */
  computeDtype?: "float32";
}

type TensorAssign = (tensor: KernelGpuTensor) => void;

export class AutoencoderKLFlux2Gpu {
  #session?: { key: string; input: KernelGpuTensor; graph: Awaited<ReturnType<typeof compileFluxVae>> };
  #disposed = false;
  #submitted: Promise<void> = Promise.resolve();
  readonly #rt: ComputeOptions;
  get device() { return this.#rt.device; }
  readonly context: KernelContext;
  readonly ops: FluxVaeOps;
  readonly config: AutoencoderKLFlux2Config;
  readonly w: Flux2VaeGraphWeights;
  readonly halfPrecisionQk: boolean;
  readonly computeDtype?: "float32";

  private constructor(rt: ComputeOptions, context: KernelContext, ops: FluxVaeOps, config: AutoencoderKLFlux2Config, w: Flux2VaeGraphWeights,
    halfPrecisionQk: boolean, computeDtype: "float32" | undefined) {
    this.#rt = rt;
    this.context = context;
    this.ops = ops;
    this.config = config;
    this.w = w;
    this.halfPrecisionQk = halfPrecisionQk;
    this.computeDtype = computeDtype;
  }

  destroy(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#session?.graph.destroy();
    void this.context.destroy();
  }

  /** Build the weight tree from the header alone, also used by the device support check. */
  static planWeights(
    rt: ComputeOptions,
    config: AutoencoderKLFlux2Config,
    safeTensors: FromBf16SafeTensorsOptions["safeTensors"],
    context?: KernelContext,
    { encoder, patchLayout }: Pick<FromBf16SafeTensorsOptions, "encoder" | "patchLayout"> = {},
  ) {
    const dtype = computeDtype(rt);
    const latentC = config.latent_channels;
    const weightSpecs: Weight[] = [];
    const lookup = bf16ToF16Lookup(loading);
    function loading() {
      if (!context) throw new Error("Cannot upload weights from a metadata-only FLUX VAE plan");
      return context;
    }
    function constant(data: Float32Array | Uint16Array) {
      const dtype = data instanceof Float32Array ? "float32" : "float16";
      return loading().constant({ dtype, data, shape: [data.length] });
    }
    function uploadPackedBf16(bytes: Uint8Array) {
      return { lut: lookup.get(), src: loading().constant(packedBf16(bytes)) };
    }
    function declarePackedBf16() {
      const table = lookup.declare();
      return (count: number) => [...table, { dtype: "uint32", shape: [Math.ceil(count / 2)] }];
    }
    // The encoder uses only the mean half of the final convolution.
    function planParam(name: string, assign: TensorAssign, prefix?: number) {
      weightSpecs.push({
        name, sourceDtype: "BF16",
        outputs: (count) => {
          const n = prefix ?? count;
          return [{ dtype, shape: [dtype === "float16" ? n + (n & 1) : n] }];
        },
        run(bytes) {
          const data = prefix === undefined ? bytes : bytes.subarray(0, prefix * 2);
          assign(constant(dtype === "float16" ? padF16ForWriteBuffer(bf16BytesToFloat16Bits(data)) : bf16BytesToFloat32(data)));
        },
      });
    }
    function planBias(base: string, target: Upsampler) {
      if (safeTensors.has(`${base}.bias`)) planParam(`${base}.bias`, t => { target.bias = t; });
    }
    function planConv(base: string, { inC = 0, outC = 0, k = 0 } = {}): Flux2ConvWeights {
      const name = `${base}.weight`;
      const layout = convLayout(rt, inC, outC, k);
      const target = { layout } as Flux2ConvWeights;
      if (!layout) {
        planParam(name, t => { target.weight = t; });
      } else if (layout === "winograd") {
        const packedSource = declarePackedBf16();
        const output = { dtype, shape: [inC * 16, outC] };
        weightSpecs.push({
          name, sourceDtype: "BF16",
          outputs: count => [...packedSource(count), output],
          async run(bytes) {
            const { src: weightT, lut } = uploadPackedBf16(bytes);
            try {
              const winograd = await pinnedKernel("com.xenova.PackWinogradConvWeights");
              target.weight = loading().zeros(output);
              await winograd({ weightT, lut }, { args: { inC, outC }, outputs: { packedT: target.weight } });
            } finally {
              weightT.destroy();
            }
          },
        });
      } else {
        weightSpecs.push({
          name, sourceDtype: "BF16", outputs: [{ dtype, shape: [inC * outC * k * k] }],
          run(bytes) {
            target.weight = constant(layout === "packed1x1" ? bf16BytesToFloat16BitsTransposed2d(bytes, outC, inC)
              : makeTapIcConv3x3Weights({ weightF16: bf16BytesToFloat16Bits(bytes), inC, outC }));
          },
        });
      }
      planBias(base, target);
      return target;
    }

    function planUpsamplerConv(base: string, channels: number): Upsampler {
      const plan = upsamplePlan(rt, channels);
      if (!plan) return planConv(base);
      const phases: KernelGpuTensor[] = [];
      const target = { phases, args: plan.args };
      const output = { dtype, shape: [channels * channels * 4] };
      const packedSource = plan.packed ? declarePackedBf16() : undefined;
      const dims = { inC: channels, outC: channels };
      weightSpecs.push({
        name: `${base}.weight`, sourceDtype: "BF16",
        outputs: count => [...(packedSource?.(count) ?? []), output, output, output, output],
        async run(bytes) {
          if (!plan.packed) {
            const weights = makeFusedUpsampleConvWeights({ weightF16: bf16BytesToFloat16Bits(bytes), ...dims });
            phases.push(...weights.map(constant));
            return;
          }
          const { src, lut } = uploadPackedBf16(bytes);
          try {
            const pack = await pinnedKernel("com.xenova.PackUpsampleConvWeights");
            for (let i = 0; i < 4; ++i) {
              const dst = loading().zeros(output);
              await pack({ lut, src }, { args: { ...dims, phaseY: i >> 1, phaseX: i & 1 }, outputs: { dst } });
              phases.push(dst);
            }
          } finally {
            src.destroy();
          }
        },
      });
      planBias(base, target);
      return target;
    }

    const planNorm = (base: string): Flux2GroupNormWeights => {
      const target = {} as Flux2GroupNormWeights;
      planParam(`${base}.weight`, (t) => { target.weight = t; });
      planParam(`${base}.bias`, (t) => { target.bias = t; });
      return target;
    };

    const planResnet = (base: string, inC: number, outC: number): Flux2VaeResnetW => ({
      norm1: planNorm(`${base}.norm1`),
      conv1: planConv(`${base}.conv1`, { inC, outC, k: 3 }),
      norm2: planNorm(`${base}.norm2`),
      conv2: planConv(`${base}.conv2`, { inC: outC, outC, k: 3 }),
      conv_shortcut: safeTensors.has(`${base}.conv_shortcut.weight`)
        ? planConv(`${base}.conv_shortcut`, { inC, outC, k: 1 })
        : null,
      inC, outC,
    });
    const planAttention = (base: string, C: number): Flux2VaeAttentionW => ({
      group_norm: planNorm(`${base}.group_norm`),
      to_q: planConv(`${base}.to_q`, { inC: C, outC: C, k: 1 }),
      to_k: planConv(`${base}.to_k`, { inC: C, outC: C, k: 1 }),
      to_v: planConv(`${base}.to_v`, { inC: C, outC: C, k: 1 }),
      to_out: planConv(`${base}.to_out.0`, { inC: C, outC: C, k: 1 }),
      channels: C,
    });

    const planMidBlock = (base: string, width: number) => ({
      resnets: [0, 1].map(i => planResnet(`${base}.resnets.${i}`, width, width)),
      attentions: [planAttention(`${base}.attentions.0`, width)],
    });

    const w = {} as Flux2VaeGraphWeights;
    const channelsLast = patchLayout === "channels_last";
    if (channelsLast || safeTensors.has("bn.running_mean")) {
      const names = ["bn.running_mean", "bn.running_var"];
      const statsDtype = channelsLast ? "F32" : "BF16";
      if (channelsLast) {
        for (const name of names) checkedWeightDtype(safeTensors, name, [latentC * 4], ["F32"]);
      }
      weightSpecs.push({
        names, sourceDtype: channelsLast ? undefined : "BF16",
        outputs: n => [{ dtype: "float32", shape: [n] }, { dtype: "float32", shape: [n] }],
        runGroup(tensors) {
          const mean = sourceBytesToFloat32(statsDtype, tensors["bn.running_mean"]);
          const variance = sourceBytesToFloat32(statsDtype, tensors["bn.running_var"]);
          const eps = config.batch_norm_eps ?? 1e-4;
          // Ideogram adds epsilon in float32 before taking the square root.
          const std = variance.map(x => Math.sqrt(channelsLast ? Math.fround(x + Math.fround(eps)) : x + eps));
          w.bn = { mean: constant(mean), std: constant(std), channelsLast };
        },
      });
    }

    w.post_quant_conv = safeTensors.has("post_quant_conv.weight") ? planConv("post_quant_conv", { inC: latentC, outC: latentC, k: 1 }) : null;
    const blockOut = config.block_out_channels.slice().reverse();
    const midC = blockOut[0];
    w.decoder = {
      conv_in: planConv("decoder.conv_in", { inC: latentC, outC: midC, k: 3 }),
      mid_block: planMidBlock("decoder.mid_block", midC),
      up_blocks: [],
      conv_norm_out: planNorm("decoder.conv_norm_out"),
      conv_out: planConv("decoder.conv_out"),
    };

    const layersPerBlock = config.layers_per_block + 1;
    let prevC = blockOut[0];
    for (let bi = 0; bi < blockOut.length; ++bi) {
      const curC = blockOut[bi];
      const resnets: Flux2VaeResnetW[] = [];
      for (let ri = 0; ri < layersPerBlock; ++ri) {
        const inC = ri === 0 ? prevC : curC;
        resnets.push(planResnet(`decoder.up_blocks.${bi}.resnets.${ri}`, inC, curC));
      }
      const upsampler = safeTensors.has(`decoder.up_blocks.${bi}.upsamplers.0.conv.weight`)
        ? planUpsamplerConv(`decoder.up_blocks.${bi}.upsamplers.0.conv`, curC)
        : null;
      w.decoder.up_blocks.push({ resnets, upsampler, outC: curC });
      prevC = curC;
    }

    if (encoder) {
      const widths = config.block_out_channels;
      const down_blocks: Flux2VaeEncoderW["down_blocks"] = [];
      for (let bi = 0, inC = widths[0]; bi < widths.length; ++bi) {
        const outC = widths[bi];
        const resnets = Array.from({ length: config.layers_per_block },
          (_, ri) => planResnet(`encoder.down_blocks.${bi}.resnets.${ri}`, ri === 0 ? inC : outC, outC));
        // The stride-2 convolution reads its plain weight.
        const downsampler = safeTensors.has(`encoder.down_blocks.${bi}.downsamplers.0.conv.weight`)
          ? planConv(`encoder.down_blocks.${bi}.downsamplers.0.conv`) : null;
        down_blocks.push({ resnets, downsampler, outC });
        inC = outC;
      }
      const C = widths[widths.length - 1];
      const mean = {} as Flux2ConvWeights;
      planParam("encoder.conv_out.weight", t => { mean.weight = t; }, latentC * C * 9);
      planParam("encoder.conv_out.bias", t => { mean.bias = t; }, latentC);
      w.encoder = {
        conv_in: planConv("encoder.conv_in"),
        down_blocks,
        mid_block: planMidBlock("encoder.mid_block", C),
        conv_norm_out: planNorm("encoder.conv_norm_out"),
        conv_out: mean,
      };
    }

    return { weightSpecs, w, release: lookup.release };
  }

  /** Load the VAE shared by pipelines that stream a single safetensors file. */
  static load(context: KernelContext, vae: Pick<AutoencoderKLFlux2, "config" | "source">, reads: ReadCounter,
    options: Pick<FromBf16SafeTensorsOptions, "patchLayout" | "roundF32" | "encoder" | "halfPrecisionQk" | "computeDtype"> = {}) {
    return withVaeSafeTensors(vae.source, reads, safeTensors => this.fromBf16SafeTensors({
      rt: { device: context.device }, context, config: vae.config, safeTensors, ...options,
    }));
  }

  static async fromBf16SafeTensors({ rt, context, config, encoder, patchLayout, halfPrecisionQk = true,
    computeDtype, ...options }: FromBf16SafeTensorsOptions): Promise<AutoencoderKLFlux2Gpu> {
    return loadComponent(context, options,
      () => this.planWeights({ device: rt.device, computeDtype }, config, options.safeTensors, context, { encoder, patchLayout }),
      fluxVaeOps, ({ w }, ops) => new AutoencoderKLFlux2Gpu(rt, context, ops, config, w, halfPrecisionQk, computeDtype));
  }

  /** Serialize graph setup and command submission. Readback and GPU execution can overlap
   * the next call once its predecessor has enqueued a snapshot of the reusable output. */
  #run<T>(source: KernelGpuTensor, h: number, w: number, output: FluxVaeOutput,
    consume: (tensor: KernelGpuTensor, done: Promise<void>) => T | Promise<T>): Promise<T> {
    const queued = this.#submitted.then(async () => {
      if (this.#disposed) throw new Error("AutoencoderKLFlux2Gpu has been destroyed");
      const shape = output === "image" ? [this.config.latent_channels, h, w] : source.shape;
      const key = [output, source.dtype, h, w, ...shape].join("/");
      if (this.#session?.key !== key) {
        this.#session?.graph.destroy();
        this.#session?.input.destroy();
        this.#session = undefined;
        const input = this.context.zeros({ dtype: source.dtype, shape });
        try {
          const graph = await compileFluxVae(this, input, h, w, output);
          this.#session = { key, input, graph };
        } catch (error) {
          input.destroy();
          throw error;
        }
      }
      const { graph, input } = this.#session;
      // Copy the current latents into the input captured by the cached VAE graph.
      if (source.size !== input.size) throw new Error("FLUX VAE input size does not match its latent shape");
      const encoder = this.context.device.createCommandEncoder();
      encoder.copyBufferToBuffer(source.buffer, source.byteOffset, input.buffer, 0, Math.ceil(input.byteLength / 4) * 4);
      this.context.device.queue.submit([encoder.finish()]);
      const done = graph.run();
      return { result: consume(graph.outputs.value, done) };
    });
    this.#submitted = queued.then(() => {}, () => {});
    return queued.then(({ result }) => result);
  }

  /** Run `output` and copy its float32 result into `destination`, caller-owned storage on this device. */
  #runInto(source: KernelGpuTensor, destination: KernelGpuTensor, h: number, w: number, output: "mean" | "image"): Promise<void> {
    return this.#run(source, h, w, output, (tensor) => {
      if (destination.byteLength !== tensor.byteLength) throw new Error(`FLUX VAE ${output}: the destination holds ${destination.byteLength} bytes, not ${tensor.byteLength}`);
      const encoder = this.context.device.createCommandEncoder();
      encoder.copyBufferToBuffer(tensor.buffer, tensor.byteOffset, destination.buffer, destination.byteOffset, tensor.byteLength);
      this.context.device.queue.submit([encoder.finish()]);
    });
  }

  /** Diffusers' `encode(image).latent_dist.mode()`: the float32 latent mean `[latent_channels, H / 8, W / 8]` of the
   *  CHW image `[3, H, W]` in [-1, 1], written to `destination`. Needs the encoder (`fromBf16SafeTensors({ encoder: true })`). */
  encode(image: KernelGpuTensor, destination: KernelGpuTensor): Promise<void> {
    return this.#runInto(image, destination, image.shape[1]!, image.shape[2]!, "mean");
  }

  /** The float32 CHW image latents `[latent_channels, h, w]` decode to, written to `destination`. */
  decode(latents: KernelGpuTensor, destination: KernelGpuTensor, h: number, w: number): Promise<void> {
    return this.#runInto(latents, destination, h, w, "image");
  }

  unpackLatents(source: KernelGpuTensor, h: number, w: number): Promise<Float32Array> {
    return this.#run(source, h, w, "latents", async (tensor, done) => {
      const [data] = await Promise.all([tensor.read(), done]);
      if (!(data instanceof Float32Array)) throw new Error("FLUX latent output must be float32");
      return data;
    });
  }

  decodeRgb(source: KernelGpuTensor, h: number, w: number, onSubmitted?: () => void) {
    return this.#run(source, h, w, "rgb", async (tensor, done) => {
      onSubmitted?.();
      const [data] = await Promise.all([tensor.read(), done]);
      const scale = this.w.decoder.up_blocks.reduce((n, block) => block.upsampler ? n * 2 : n, 1);
      const width = w * scale, height = h * scale;
      return { rgb: new Uint8Array(data.buffer, data.byteOffset, width * height * 3), width, height };
    });
  }
}
