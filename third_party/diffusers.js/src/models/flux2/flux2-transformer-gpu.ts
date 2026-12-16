// FLUX.2 joint and single transformer blocks with MLX-packed linears and BF16 checkpoint weights.

import { createContext, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { bf16BytesToFloat32 } from "../../utils/dtypes/float.ts";
import { DIRECT_MAPPED_UPLOAD_MIN_BYTES, type GpuResourceScope } from "../../utils/gpu-resources.ts";
import { uint32Words } from "../../utils/io/bytes.ts";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { bf16ToF16Lookup, packedBf16 } from "../../loaders/bf16.ts";
import { fp32AffineSpec, packedWordSpec } from "./bf16-gpu-upload.ts";
import { interleaveScalesBiases, valuesPerWord, writeInterleavedScalesBiases } from "./mlx-quant.ts";
import { loadComponent, type Weight, type WeightOptions } from "../../loaders/weight-plan.ts";
import { buildRopeTables } from "../embeddings.ts";
import { computeDtype, type ComputeOptions } from "../../utils/device.ts";
import { makeFlux2TransformerLoadPolicy, type Flux2QuantPolicyConfig, type Flux2Runtime } from "./flux2-runtime-policy.ts";
import { denseF16PackedTiles } from "./kernels/com.xenova/dense-f16-packed-tiles.ts";
import { bf16BiasIsNegHalfScale, hashIds, resolveTransformerQuantization, sinusoidalTimestepEmbedding } from "./flux2-transformer-utils.ts";
import {
  compileDenoiser, denoiserOps, type FluxDenoiserOps, type Flux2DenseLayer, type Flux2TransformerGraphWeights,
} from "./flux2-transformer-graph.ts";

// Upper bound on cached RoPE cos/sin tables; keeps GPU memory bounded across many resolutions.
const MAX_ROPE_CACHE_ENTRIES = 8;

// Raw model config as parsed from the checkpoint's config.json; only the fields this loader reads.
interface Flux2RawTransformerConfig {
  num_layers: number;
  num_single_layers: number;
  num_attention_heads: number;
  attention_head_dim: number;
  joint_attention_dim: number;
  in_channels: number;
  out_channels: number | null;
  timestep_guidance_channels: number;
  mlp_ratio: number;
  axes_dims_rope: readonly number[];
  rope_theta: number;
  eps: number;
  quantization_config?: {
    bits: number | string;
    group_size: number | string;
    solver?: unknown;
  };
}

// Runtime transformer config: the raw fields plus the values the loader computes
// once and folds in (inner_dim, mlp_inner, fused single-stream row counts, etc.).
interface Flux2TransformerConfig extends Flux2RawTransformerConfig, Flux2QuantPolicyConfig {
  inner_dim: number;
  out_channels: number;
  mlp_inner: number;
  ts_channels: number;
  fusedSingleOutRows: number;
  fusedSingleAttnOutInF: number;
}

export interface FromMlxSafeTensorsOptions extends WeightOptions {
  rt: Flux2Runtime;
  config: Flux2RawTransformerConfig;
}

interface TransformerConstructorOptions {
  rt: Flux2Runtime;
  config: Flux2TransformerConfig;
  w: Flux2TransformerWeights;
  context: KernelContext;
  ops: FluxDenoiserOps;
}

interface ForwardArgs {
  hiddenStatesT: KernelGpuTensor;
  contextT: KernelGpuTensor;
  timestep: number;
  imgIds: Float32Array;
  txtIds: Float32Array;
}

interface QuantTarget {
  binaryScaleOnly?: boolean;
  bitsT?: KernelGpuTensor | null;
  scalesT?: KernelGpuTensor | null;
  denseT?: KernelGpuTensor | null;
}

// The loaded weights (`this.w`): the graph's view of them, plus the context embedder the
// encoder-hidden-states projection runs outside the graph. The async loader fills these
// incrementally, so its build-time locals stay loosely typed and are cast on construction.
type Flux2TransformerWeights = Flux2TransformerGraphWeights & { context_embedder: Flux2DenseLayer };

export class Flux2Transformer2DModelGpu {
  rt: Flux2Runtime;
  config: Flux2TransformerConfig;
  w: Flux2TransformerWeights | null;
  readonly context: KernelContext;
  readonly #ops: FluxDenoiserOps;
  readonly #ropeCache = new Map<string, { cosT: KernelGpuTensor; sinT: KernelGpuTensor }>();
  #session?: { latents: KernelGpuTensor; context: KernelGpuTensor; cosT: KernelGpuTensor; sinT: KernelGpuTensor;
    graph: Awaited<ReturnType<typeof compileDenoiser>> };
  #submitted: Promise<void> = Promise.resolve();

  private constructor({ rt, config, w, context, ops }: TransformerConstructorOptions) {
    this.rt = rt;
    this.config = config;
    this.w = w;
    this.context = context;
    this.#ops = ops;
  }

  #releaseSession(): void {
    if (!this.#session) return;
    this.#session.graph.destroy();
    this.#session = undefined;
  }

  destroy(): void {
    if (!this.w) return;
    this.w = null;
    this.#releaseSession();
    this.#ropeCache.clear();
    void this.context.destroy();
  }

  /** Build the weight tree from the header alone, also used by the device support check. */
  static planWeights(
    rt: ComputeOptions,
    rawConfig: FromMlxSafeTensorsOptions["config"],
    safeTensors: FromMlxSafeTensorsOptions["safeTensors"],
    context?: KernelContext,
  ) {
    const inner = rawConfig.num_attention_heads * rawConfig.attention_head_dim;
    const { bits, groupSize, quantSolver } = resolveTransformerQuantization(rawConfig, safeTensors, inner);
    const valsPerWordN = valuesPerWord(bits);
    const mlpInner = Math.floor(inner * rawConfig.mlp_ratio);
    const fusedSingleOutRows = 3 * inner + mlpInner * 2;
    const fusedSingleAttnOutInF = inner + mlpInner;
    const {
      useF16ScaleBias,
      useBinaryLutMatmul,
      scaleBiasLayout,
      useDenseF16Fallback: denseF16,
    } = makeFlux2TransformerLoadPolicy(rt, { bits, groupSize, quantSolver });
    const useF16PackedEmbedders = computeDtype(rt) === "float16";
    // Matches the execution policy's assumeQuantBiasFromScale: when set, the matmul derives bias = -scale
    // and never reads the stored bias slot, so the loader can skip the bias work (bit-identical).
    const assumeTernaryBias = bits === 2 && quantSolver === "ternary";
    const sbDtype = useF16ScaleBias ? "float16" : "float32";

    const weightSpecs: Weight[] = [];
    const lookup = bf16ToF16Lookup(loading);
    function loading() {
      if (!context) throw new Error("Cannot execute a metadata-only Flux2 transformer plan");
      return context;
    }
    async function packMetadata(scales: Uint8Array, biases: Uint8Array, rows: number, groups: number,
      totalRows = rows, rowOffset = 0, destination?: KernelGpuTensor) {
      if (scales.byteLength !== rows * groups * 2 || (!assumeTernaryBias && biases.byteLength !== scales.byteLength)) {
        throw new Error(`Invalid BF16 scale/bias length for [${rows}, ${groups}]`);
      }
      const pack = await pinnedKernel("com.xenova.PackAffineScaleBias");
      const { packed } = await pack({ lut: lookup.get(), scalesT: packedBf16(scales),
        ...(!assumeTernaryBias && { biasesT: packedBf16(biases) }) }, {
        args: { rows, groups, totalRows, rowOffset, groupMajor: scaleBiasLayout === "group-out" },
        ...(destination && { outputs: { packed: destination } }), output: "gpu",
      });
      return packed;
    }
    async function widen(bytes: Uint8Array) {
      if (bytes.byteLength < DIRECT_MAPPED_UPLOAD_MIN_BYTES) {
        return loading().constant({ data: bf16BytesToFloat32(bytes), shape: [bytes.byteLength / 2] });
      }
      const widen = await pinnedKernel("com.xenova.FloatWiden");
      const { yT } = await widen({ bitsT: packedBf16(bytes) }, {
        context: loading(), args: { count: bytes.byteLength / 2 }, output: "gpu",
      });
      return yT;
    }
    const sbShapeFor = (outFeatures: number, numGroups: number): number[] =>
      scaleBiasLayout === "group-out" ? [numGroups, outFeatures, 2] : [outFeatures, numGroups, 2];
    const sbStagingWords = (rows: number, numGroups: number): number => Math.ceil((rows * numGroups) / 2);
    const quantNames = (base: string): string[] => [`${base}.weight`, `${base}.scales`, `${base}.biases`];
    const finishQuant = async (target: QuantTarget, bitsT: KernelGpuTensor, scalesT: KernelGpuTensor,
      outFeatures: number, inFeatures: number): Promise<void> => {
      if (denseF16) {
        const dequantize = await pinnedKernel("com.xenova.AffineDequantize");
        const { outT } = await dequantize({ bitsT, scalesT }, {
          args: { inFeatures, outFeatures, bits, groupSize, outputLayout: "k-out" }, output: "gpu",
        });
        target.denseT = outT;
        bitsT.destroy();
        scalesT.destroy();
      } else {
        target.bitsT = bitsT;
        target.scalesT = scalesT;
      }
    };

    // Quantized linear: 3 tensors -> { bitsT, scalesT } (or the dequantized denseT) on the GPU.
    const planQuant = (base: string, outFeatures: number, inFeatures: number): QuantTarget => {
      const target: QuantTarget = {};
      let codes: KernelGpuTensor | undefined;
      let metadata: KernelGpuTensor | undefined;
      const finish = () => codes && metadata ? finishQuant(target, codes, metadata, outFeatures, inFeatures) : undefined;
      weightSpecs.push(packedWordSpec(loading, [outFeatures, inFeatures / valsPerWordN], {
        name: `${base}.weight`, progressLabel: base,
        assign: (tensor) => { codes = tensor; return finish(); },
      }));
      if (!useF16ScaleBias) {
        weightSpecs.push(fp32AffineSpec(loading, base, outFeatures, inFeatures, groupSize,
          (tensor) => { metadata = tensor; return finish(); }));
        return target;
      }
      const numGroups = inFeatures / groupSize;
      const staging = { dtype: "uint32", shape: [sbStagingWords(outFeatures, numGroups)] };
      const scales = `${base}.scales`, biases = `${base}.biases`;
      weightSpecs.push({
        names: [scales, biases], progressLabel: base, sourceDtype: "BF16",
        outputs: [...lookup.declare(), { dtype: "float16", shape: sbShapeFor(outFeatures, numGroups) }, staging,
          ...(!assumeTernaryBias ? [staging] : []),
          ...(denseF16 ? [{ dtype: "float16", shape: [inFeatures, outFeatures] }] : [])],
        async runGroup(tensors) {
          const sBytes = tensors[scales], bBytes = tensors[biases];
          if (useBinaryLutMatmul && bf16BiasIsNegHalfScale(sBytes, bBytes)) {
            // The binary LUT reads the original BF16 scale and derives the bias.
            metadata = loading().constant(packedBf16(sBytes));
            target.binaryScaleOnly = true;
          } else {
            metadata = await packMetadata(sBytes, bBytes, outFeatures, numGroups);
          }
          await finish();
        },
      });
      return target;
    };

    // Q, K and V arrive independently. Write each projection directly into its final rows.
    const planQuantFused = (bases: string[], rows: number, inFeatures: number): QuantTarget => {
      const target: QuantTarget = {};
      const words = inFeatures / valsPerWordN;
      const groups = inFeatures / groupSize;
      const outFeatures = rows * bases.length;
      const codes = { dtype: "uint32" as const, shape: [outFeatures, words] };
      const metadata = { dtype: sbDtype, shape: sbShapeFor(outFeatures, groups) };
      const staging = { dtype: "uint32", shape: [sbStagingWords(rows, groups)] };
      const gpuPack = useF16ScaleBias && !useBinaryLutMatmul;
      const shared = [
        ...(gpuPack ? lookup.declare() : []), codes, metadata,
        ...(denseF16 ? [{ dtype: "float16", shape: [inFeatures, outFeatures] }] : []),
      ];
      const perPart = gpuPack ? (assumeTernaryBias ? [staging] : [staging, staging]) : [];
      let bitsT: KernelGpuTensor | undefined;
      let scalesT: KernelGpuTensor | undefined;
      let host: Float32Array | undefined;
      let binary: { scalesBytes: Uint8Array; biasesBytes: Uint8Array } | undefined;
      let remaining = bases.length;

      bases.forEach((base, index) => {
        weightSpecs.push({
          names: quantNames(base), progressLabel: base,
          outputs: index === 0 ? [...shared, ...perPart] : perPart,
          async runGroup(tensors) {
            const weight = tensors[`${base}.weight`];
            const scalesBytes = tensors[`${base}.scales`], biasesBytes = tensors[`${base}.biases`];
            if (weight.byteLength !== rows * words * 4 || scalesBytes.byteLength !== rows * groups * 2 ||
              biasesBytes.byteLength !== scalesBytes.byteLength) {
              throw new Error(`Invalid packed weight or scale/bias length for ${base}`);
            }
            const ctx = loading();
            bitsT ??= ctx.zeros(codes);
            ctx.device.queue.writeBuffer(bitsT.buffer, weight.byteLength * index, uint32Words(weight));
            const offset = index * rows * groups * 2;
            if (gpuPack) {
              scalesT ??= ctx.zeros({ dtype: "float16", shape: metadata.shape });
              await packMetadata(scalesBytes, biasesBytes, rows, groups, outFeatures, index * rows, scalesT);
            } else if (useBinaryLutMatmul) {
              // Only the scale is needed if every bias is -scale/2. Keep the original
              // BF16 pairs until we know which layout to upload for the whole projection.
              const size = outFeatures * groups * 2;
              binary ??= { scalesBytes: new Uint8Array(size), biasesBytes: new Uint8Array(size) };
              binary.scalesBytes.set(scalesBytes, offset);
              binary.biasesBytes.set(biasesBytes, offset);
            } else {
              host ??= new Float32Array(outFeatures * groups * 2);
              writeInterleavedScalesBiases({ scalesBytes, biasesBytes, outFeatures: rows, inFeatures, groupSize,
                out: host, dstElementOffset: offset });
            }
            if (--remaining) return;
            if (binary) {
              if (bf16BiasIsNegHalfScale(binary.scalesBytes, binary.biasesBytes)) {
                target.binaryScaleOnly = true;
                scalesT = ctx.constant(packedBf16(binary.scalesBytes));
              } else {
                const data = interleaveScalesBiases({ ...binary, outFeatures, inFeatures, groupSize, dtype: "f16" });
                scalesT = ctx.constant({ dtype: "float16", data, shape: metadata.shape });
              }
              binary = undefined;
            } else if (host) {
              scalesT = ctx.constant({ dtype: "float32", data: host, shape: metadata.shape });
              host = undefined;
            }
            await finishQuant(target, bitsT, scalesT!, outFeatures, inFeatures);
          },
        });
      });
      return target;
    };

    // Declare the LUT and BF16 staging only on upload paths that allocate them.
    const bf16Outputs = (dtype: string, table: ReturnType<typeof lookup.declare> = []) => (count: number) => [
      ...table,
      ...(dtype === "float16" || count * 2 >= DIRECT_MAPPED_UPLOAD_MIN_BYTES
        ? [{ dtype: "uint32", shape: [Math.ceil(count / 2)] }] : []),
      { dtype, shape: [count] },
    ];
    const planBf16 = (name: string, target: Record<string, unknown>, key: string): void => {
      weightSpecs.push({
        name,
        sourceDtype: "BF16",
        outputs: bf16Outputs("float32"),
        async run(bytes) {
          target[key] = await widen(bytes);
        },
      });
    };
    const planBias = (prefix: string, layer: Record<string, unknown>): void => {
      if (safeTensors.has(`${prefix}.bias`)) planBf16(`${prefix}.bias`, layer, "bias");
      else layer.bias = null;
    };
    // A bf16 dense layer: `<prefix>.weight` and, when the checkpoint has one, `<prefix>.bias`.
    let needsGemm = false;
    const planDense = (prefix: string): Record<string, unknown> => {
      const layer: Record<string, unknown> = {};
      const name = `${prefix}.weight`;
      if (safeTensors.has(`${prefix}.bias`)) {
        needsGemm = true;
        planBf16(name, layer, "weight");
      } else {
        // Without a bias the projection reads the checkpoint's BF16 pairs in place: half the
        // bytes of a widened copy, and the stream can write them straight into the constant.
        const words = (count: number): number[] => [Math.ceil(count / 2)];
        weightSpecs.push({
          name,
          sourceDtype: "BF16",
          outputs: count => [{ dtype: "uint32", shape: words(count) }],
          directDestination(_dtype, count) {
            if (count % 2 !== 0 || count * 2 < DIRECT_MAPPED_UPLOAD_MIN_BYTES) return null;
            const mapped = loading().beginMappedConstant({ dtype: "uint32", shape: words(count) });
            return mapped && { ...mapped, rollback: (value: unknown) => (value as KernelGpuTensor).destroy() };
          },
          upload: (bytes: Uint8Array) => loading().constant(packedBf16(bytes)),
          assign: (tensor: KernelGpuTensor) => { layer.weight = tensor; },
        });
      }
      planBias(prefix, layer);
      return layer;
    };
    // An embedder: packed k-out f16 for the f16 dense matmul when it applies (dims + header presence
    // only, so the declaration and run() branch identically), the f32 widened weight otherwise.
    const planEmbedder = (prefix: string, inFeatures: number, outFeatures: number): Record<string, unknown> => {
      const name = `${prefix}.weight`;
      const layer: Record<string, unknown> = {};
      const preferPacked = useF16PackedEmbedders && !safeTensors.has(`${prefix}.bias`) && inFeatures % 4 === 0 && outFeatures % 4 === 0;
      if (!preferPacked) needsGemm = true;
      weightSpecs.push({
        name,
        sourceDtype: "BF16",
        outputs: bf16Outputs(preferPacked ? "float16" : "float32", preferPacked ? lookup.declare() : []),
        async run(bytes) {
          if (preferPacked) {
            if (bytes.byteLength !== outFeatures * inFeatures * 2) throw new Error(`Invalid BF16 weight length for ${name}`);
            const transpose = await pinnedKernel("com.xenova.PackTransposedWeight");
            layer.weightPackedKOutF16 = (await transpose({ lut: lookup.get(), src: packedBf16(bytes) }, {
              args: { rows: outFeatures, cols: inFeatures }, output: "gpu",
            })).dst;
          } else {
            layer.weight = await widen(bytes);
          }
        },
      });
      planBias(prefix, layer);
      return layer;
    };

    // Embedders & top-level bf16 dense layers. Bonsai checkpoints omit these biases.
    const w: Record<string, unknown> = {
      x_embedder: planEmbedder("x_embedder", rawConfig.in_channels, inner),
      context_embedder: planEmbedder("context_embedder", rawConfig.joint_attention_dim, inner),
      time_text_embed: {
        linear_1: planDense("time_guidance_embed.timestep_embedder.linear_1"),
        linear_2: planDense("time_guidance_embed.timestep_embedder.linear_2"),
      },
      double_stream_modulation_img: planDense("double_stream_modulation_img.linear"),
      double_stream_modulation_txt: planDense("double_stream_modulation_txt.linear"),
      single_stream_modulation: planDense("single_stream_modulation.linear"),
      norm_out: planDense("norm_out.linear"),
      proj_out: planDense("proj_out"),
    };

    const joint = [];
    for (let i = 0; i < rawConfig.num_layers; ++i) {
      const base = `transformer_blocks.${i}`;
      const attn: Record<string, unknown> = {
        to_qkv: planQuantFused([`${base}.attn.to_q`, `${base}.attn.to_k`, `${base}.attn.to_v`], inner, inner),
        to_out_0: planQuant(`${base}.attn.to_out.0`, inner, inner),
        add_qkv: planQuantFused([`${base}.attn.add_q_proj`, `${base}.attn.add_k_proj`, `${base}.attn.add_v_proj`], inner, inner),
        to_add_out: planQuant(`${base}.attn.to_add_out`, inner, inner),
      };
      for (const norm of ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]) planBf16(`${base}.attn.${norm}.weight`, attn, norm);
      joint.push({
        attn,
        ff: { linear_in: planQuant(`${base}.ff.linear_in`, mlpInner * 2, inner), linear_out: planQuant(`${base}.ff.linear_out`, inner, mlpInner) },
        ff_context: {
          linear_in: planQuant(`${base}.ff_context.linear_in`, mlpInner * 2, inner),
          linear_out: planQuant(`${base}.ff_context.linear_out`, inner, mlpInner),
        },
      });
    }
    w.joint = joint;

    const single = [];
    for (let i = 0; i < rawConfig.num_single_layers; ++i) {
      const base = `single_transformer_blocks.${i}`;
      const attn: Record<string, unknown> = {
        to_qkv_mlp_proj: planQuant(`${base}.attn.to_qkv_mlp_proj`, fusedSingleOutRows, inner),
        to_out: planQuant(`${base}.attn.to_out`, inner, fusedSingleAttnOutInF),
      };
      planBf16(`${base}.attn.norm_q.weight`, attn, "norm_q");
      planBf16(`${base}.attn.norm_k.weight`, attn, "norm_k");
      single.push({ attn });
    }
    w.single = single;

    const config = {
      ...rawConfig,
      inner_dim: inner,
      mlp_inner: mlpInner,
      ts_channels: rawConfig.timestep_guidance_channels,
      out_channels: rawConfig.out_channels === null ? rawConfig.in_channels : rawConfig.out_channels,
      bits, groupSize, quantSolver,
      fusedSingleOutRows, fusedSingleAttnOutInF,
    };

    return { weightSpecs, w, config, needsGemm, release: lookup.release, waitForUploads: true };
  }

  static async fromMlxSafeTensors({ rt, config: rawConfig, ...options }: FromMlxSafeTensorsOptions): Promise<Flux2Transformer2DModelGpu> {
    const context = await createContext({ device: rt.context.device });
    return loadComponent(context, options, () => this.planWeights(rt, rawConfig, options.safeTensors, context),
      ({ needsGemm }) => denoiserOps(needsGemm),
      ({ w, config }, ops) => new Flux2Transformer2DModelGpu({ rt, context, ops, config, w: w as unknown as Flux2TransformerWeights }));
  }

  #ropeTensors(textSeq: number, imageSeq: number, txtIds: Float32Array, imgIds: Float32Array): { cosT: KernelGpuTensor; sinT: KernelGpuTensor } {
    const totalSeq = textSeq + imageSeq;
    const headDim = this.config.attention_head_dim;
    const axes = this.config.axes_dims_rope;
    const theta = this.config.rope_theta;
    const key = `${totalSeq}:${headDim}:${axes.join(",")}:${theta}:${hashIds(txtIds)}:${hashIds(imgIds)}`;
    let cached = this.#ropeCache.get(key);
    if (cached) return cached;

    const fullIds = new Float32Array(totalSeq * 4);
    fullIds.set(txtIds, 0);
    fullIds.set(imgIds, textSeq * 4);
    const { cos, sin } = buildRopeTables({ ids: fullIds, seqLen: totalSeq, axesDim: axes, theta });
    cached = {
      cosT: this.context.constant({ data: cos, shape: [totalSeq, headDim] }),
      sinT: this.context.constant({ data: sin, shape: [totalSeq, headDim] }),
    };
    // A small FIFO, so generating many distinct resolutions in one session cannot grow GPU memory
    // without limit; evicted tables are destroyed.
    if (this.#ropeCache.size >= MAX_ROPE_CACHE_ENTRIES) {
      const oldestKey = this.#ropeCache.keys().next().value;
      if (oldestKey !== undefined) {
        const oldest = this.#ropeCache.get(oldestKey)!;
        oldest.cosT.destroy();
        oldest.sinT.destroy();
        this.#ropeCache.delete(oldestKey);
      }
    }
    this.#ropeCache.set(key, cached);
    return cached;
  }

  /**
   * Predict noise with the same shape as the latents, [imageSeq, in_channels].
   * Each step embeds the timestep scaled by 1000. Changing the latent, context
   * or rotary buffers rebuilds the session. The session owns and reuses the
   * output tensor, so callers must leave it alive.
   */
  async forward({ hiddenStatesT, contextT, timestep, imgIds, txtIds }: ForwardArgs): Promise<KernelGpuTensor> {
    const queued = this.#submitted.then(async () => {
      if (!this.w) throw new Error("Flux2 transformer weights have been destroyed");
      const { cosT, sinT } = this.#ropeTensors(contextT.shape[0], hiddenStatesT.shape[0], txtIds, imgIds);
      let session = this.#session;
      if (!session || session.latents !== hiddenStatesT || session.context !== contextT || session.cosT !== cosT || session.sinT !== sinT) {
        this.#releaseSession();
        // The graph reads the pipeline's storage in place, so it sees every later write to it.
        const graph = await compileDenoiser(this.context, this, this.#ops, {
          latents: this.context.fromGpuBuffer(hiddenStatesT.buffer, hiddenStatesT),
          context: this.context.fromGpuBuffer(contextT.buffer, contextT), cosT, sinT,
        });
        session = this.#session = { graph, latents: hiddenStatesT, context: contextT, cosT, sinT };
      }
      session.graph.run({ timestep: sinusoidalTimestepEmbedding(timestep * 1000, this.config.ts_channels) });
      return session.graph.outputs.noise;
    });
    this.#submitted = queued.then(() => {}, () => {});
    return queued;
  }

  /** The prompt states projected to the denoiser's width: a caller-owned tensor on the pipeline's context. */
  async projectEncoderHiddenStates(source: KernelGpuTensor, { scope = null }: { scope?: GpuResourceScope | null } = {}): Promise<KernelGpuTensor> {
    const weights = this.w;
    if (!weights) throw new Error("Flux2 transformer weights have been destroyed");
    const layer = weights.context_embedder, M = source.shape[0];
    const inFeatures = this.config.joint_attention_dim, outFeatures = this.config.inner_dim;
    const shape = [M, outFeatures], dtype = computeDtype(this.rt);
    const output = this.rt.context.zeros({ dtype, shape });
    let cast: KernelGpuTensor | undefined;
    try {
      const input = this.context.fromGpuBuffer(source.buffer, source);
      const destination = this.context.fromGpuBuffer(output.buffer, output);
      if (dtype === "float16" && layer.weightPackedKOutF16 && !layer.bias) {
        if (input.dtype !== "float16") {
          cast = (await this.#ops.cast({ input }, { attrs: { to: 10 /* float16 */ }, output: "gpu" })).output;
        }
        const tiles = denseF16PackedTiles("matmul", M);
        await this.#ops.dense({ aT: cast ?? input, wT: layer.weightPackedKOutF16 }, {
          args: { kind: "matmul", M, inFeatures, outFeatures, ...tiles },
          outputs: { outT: destination }, output: "gpu",
        });
      } else {
        await this.#ops.gemm!({ a: input.view({ shape: [M, inFeatures] }),
          b: layer.weight.view({ shape: [outFeatures, inFeatures] }), ...(layer.bias && { c: layer.bias }) }, {
          attrs: { alpha: 1, beta: 1, transA: 0, transB: 1 }, outputs: { y: destination }, output: "gpu",
        });
      }
      scope?.track(output);
      return output;
    } catch (error) {
      output.destroy();
      throw error;
    } finally {
      cast?.destroy();
    }
  }
}
