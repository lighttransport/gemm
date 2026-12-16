// Qwen3 text encoder for Flux2KleinPipeline. Embeddings and linear projections
// use packed MLX weights. On devices with shader-f16, projections in each layer
// share aligned views of the interleaved scale/bias buffer when they fit.

import { createContext, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { bf16BytesToFloat32 } from "../../../utils/dtypes/float.ts";
import { pinnedKernel } from "../../../kernels/pinned-kernel.ts";
import { compileTextEncoder, qwen3TextOps, type Qwen3TextOps } from "./qwen3-text-encoder-graph.ts";
import { valuesPerWord } from "../mlx-quant.ts";
import { uint32Words } from "../../../utils/io/bytes.ts";
import { bf16ToF16Lookup } from "../../../loaders/bf16.ts";
import { fp32AffineSpec, packedWordSpec } from "../bf16-gpu-upload.ts";
import type { ComputeOptions } from "../../../utils/device.ts";
import type { Flux2Runtime } from "../flux2-runtime-policy.ts";
import { loadComponent, type Weight, type WeightOptions } from "../../../loaders/weight-plan.ts";
import type { GpuResourceScope } from "../../../utils/gpu-resources.ts";

interface Qwen3TextQuantizationConfig {
  bits: number;
  group_size: number;
}

export interface Qwen3TextEncoderConfig {
  vocab_size: number;
  hidden_size: number;
  intermediate_size: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim: number;
  num_hidden_layers: number;
  rope_theta: number;
  rms_norm_eps: number;
  quantization_config: Qwen3TextQuantizationConfig;
}

interface QuantizedLinearGpu {
  bitsT: KernelGpuTensor;
  scalesT: KernelGpuTensor;
}

interface AffinePart {
  base: string;
  rows: number;
  groups: number;
  offset: number;
  target: Partial<QuantizedLinearGpu>;
}

/** Assemble one BF16 plane in staging storage. A backend can decline a mapped allocation. */
function affinePlane(ctx: KernelContext, words: number) {
  const shape = [words];
  const mapped = ctx.beginMappedConstant({ dtype: "uint32", shape });
  const bytes = mapped?.bytes ?? new Uint8Array(words * 4);
  return {
    bytes,
    commit: () => mapped ? mapped.commit() : ctx.constant({ data: new Uint32Array(bytes.buffer), shape }),
  };
}

function affineBatchSpecs(parts: AffinePart[], count: number, context: () => KernelContext,
  lookup: ReturnType<typeof bf16ToF16Lookup>): Weight[] {
  const words = Math.ceil(count / 2);
  let planes: { scales: ReturnType<typeof affinePlane>; biases: ReturnType<typeof affinePlane> } | undefined;
  let remaining = parts.length;
  return parts.map(({ base, rows, groups, offset }, index) => ({
    names: [`${base}.scales`, `${base}.biases`], sourceDtype: "BF16", progressLabel: base,
    outputs: index === 0 ? [
      { name: `${base}.sb`, dtype: "float16", shape: [count, 2] },
      { name: `${base}.sb_scales_staging`, dtype: "uint32", shape: [words] },
      { name: `${base}.sb_biases_staging`, dtype: "uint32", shape: [words] },
      ...lookup.declare(),
    ] : [],
    async runGroup(values) {
      const scales = values[`${base}.scales`], biases = values[`${base}.biases`];
      if (scales.byteLength !== rows * groups * 2 || biases.byteLength !== scales.byteLength) {
        throw new Error(`Invalid scale/bias length for ${base}`);
      }
      // Consume each pair as it arrives so a later projection cannot pin its source chunk.
      if (parts.length > 1) {
        planes ??= { scales: affinePlane(context(), words), biases: affinePlane(context(), words) };
        planes.scales.bytes.set(scales, offset * 2);
        planes.biases.bytes.set(biases, offset * 2);
      }
      if (--remaining) return;
      const pack = await pinnedKernel("com.xenova.PackAffineScaleBias");
      const staging: KernelGpuTensor[] = [];
      try {
        const finishPlane = (plane: ReturnType<typeof affinePlane> | undefined, bytes: Uint8Array) => {
          if (!plane) return { data: uint32Words(bytes), shape: [words] };
          const tensor = plane.commit();
          staging.push(tensor);
          return tensor;
        };
        const { packed } = await pack({ lut: lookup.get(), scalesT: finishPlane(planes?.scales, scales),
          biasesT: finishPlane(planes?.biases, biases) }, { args: { rows: 1, groups: count }, output: "gpu" });
        for (const part of parts) {
          part.target.scalesT = packed.view({ shape: [part.rows, part.groups, 2], elementOffset: part.offset * 2 });
        }
      } finally {
        for (const tensor of staging) tensor.destroy();
        planes = undefined;
      }
    },
  }));
}

export interface Qwen3TextLayerWeights {
  inputLn: KernelGpuTensor;
  postAttnLn: KernelGpuTensor;
  qNorm: KernelGpuTensor;
  kNorm: KernelGpuTensor;
  qProj: QuantizedLinearGpu;
  kProj: QuantizedLinearGpu;
  vProj: QuantizedLinearGpu;
  oProj: QuantizedLinearGpu;
  gateProj: QuantizedLinearGpu;
  upProj: QuantizedLinearGpu;
  downProj: QuantizedLinearGpu;
}

// Diffusers counts the input embeddings as hidden state 0. Hidden states 9, 18 and 27
// are the outputs of decoder layers 8, 17 and 26.
const HIDDEN_LAYER_INDICES = [8, 17, 26] as const;

export class Qwen3TextEncoderGpu {
  readonly hiddenLayerIndices = HIDDEN_LAYER_INDICES;
  readonly config: Qwen3TextEncoderConfig;
  readonly embedBitsT: KernelGpuTensor;
  readonly embedScaleBiasT: KernelGpuTensor;
  readonly layers: Qwen3TextLayerWeights[];
  readonly #rt: Flux2Runtime;
  readonly #context: KernelContext;
  readonly #ops: Qwen3TextOps;
  #session?: { seq: number; graph: Awaited<ReturnType<typeof compileTextEncoder>> };
  #submitted: Promise<void> = Promise.resolve();
  #disposed = false;

  private constructor(rt: Flux2Runtime, context: KernelContext, ops: Qwen3TextOps, config: Qwen3TextEncoderConfig,
    embed: QuantizedLinearGpu, layers: Qwen3TextLayerWeights[]) {
    this.#rt = rt;
    this.#context = context;
    this.#ops = ops;
    this.config = config;
    this.embedBitsT = embed.bitsT;
    this.embedScaleBiasT = embed.scalesT;
    this.layers = layers;
  }

  /**
   * Describe allocations through the final hidden-state tap. The device-support check inspects
   * the declared outputs. The loader executes the same specs to populate the weight tensors.
   */
  static planWeights(rt: ComputeOptions, config: Qwen3TextEncoderConfig, context?: KernelContext) {
    const groupSize = config.quantization_config.group_size;
    const valsPerWordN = valuesPerWord(config.quantization_config.bits);
    const useF16ScaleBias = rt.device.features.has("shader-f16");
    const inner = config.hidden_size;
    const intermediate = config.intermediate_size;
    const qDim = config.num_attention_heads * config.head_dim;
    const kvDim = config.num_key_value_heads * config.head_dim;
    const numLoadedLayers = Math.max(...HIDDEN_LAYER_INDICES) + 1;
    if (numLoadedLayers > config.num_hidden_layers) {
      throw new Error(`hiddenLayerIndices must be within [0, ${config.num_hidden_layers - 1}]`);
    }

    const weightSpecs: Weight[] = [];
    const lookup = bf16ToF16Lookup(loading);
    function loading() {
      if (!context) throw new Error("Cannot upload from a metadata-only Qwen3 text encoder plan");
      return context;
    }

    let parts: AffinePart[] = [];
    let groupCount = 0;
    // Count in groups. Each output group occupies four bytes and each input word holds two groups.
    const alignment = Math.max(2, rt.device.limits.minStorageBufferOffsetAlignment / 4);
    const bufferLimit = Math.min(rt.device.limits.maxBufferSize, rt.device.limits.maxStorageBufferBindingSize);
    function flushAffine() {
      if (!parts.length) return;
      weightSpecs.push(...affineBatchSpecs(parts, groupCount, loading, lookup));
      parts = [];
      groupCount = 0;
    }

    const planQuant = (base: string, outFeatures: number, inFeatures: number): QuantizedLinearGpu => {
      const target = {} as QuantizedLinearGpu;
      weightSpecs.push(packedWordSpec(loading, [outFeatures, inFeatures / valsPerWordN], {
        name: `${base}.weight`, outputName: `${base}.bits`, checkLength: true,
        assign: (tensor) => { target.bitsT = tensor; },
      }));
      if (useF16ScaleBias) {
        const numGroups = inFeatures / groupSize;
        let offset = Math.ceil(groupCount / alignment) * alignment;
        const groups = outFeatures * numGroups;
        if ((offset + groups) * 4 > bufferLimit) {
          flushAffine();
          offset = 0;
        }
        parts.push({ base, rows: outFeatures, groups: numGroups, offset, target });
        groupCount = offset + groups;
      } else {
        weightSpecs.push(fp32AffineSpec(loading, base, outFeatures, inFeatures, groupSize,
          (tensor) => { target.scalesT = tensor; }, `${base}.sb`));
      }
      return target;
    };

    const planBf16 = (name: string, assign: (tensor: KernelGpuTensor) => void): void => {
      weightSpecs.push({
        name,
        sourceDtype: "BF16",
        outputs: count => [{ name, dtype: "float32", shape: [count] }],
        run(bytes) {
          const data = bf16BytesToFloat32(bytes);
          assign(loading().constant({ data, shape: [data.length] }));
        },
      });
    };

    const embedQ = planQuant("model.embed_tokens", config.vocab_size, config.hidden_size);
    flushAffine();
    const layers = Array.from({ length: numLoadedLayers }, (_, i) => {
      const base = `model.layers.${i}`;
      const layer = {} as Qwen3TextLayerWeights;
      planBf16(`${base}.input_layernorm.weight`, t => { layer.inputLn = t; });
      planBf16(`${base}.post_attention_layernorm.weight`, t => { layer.postAttnLn = t; });
      planBf16(`${base}.self_attn.q_norm.weight`, t => { layer.qNorm = t; });
      planBf16(`${base}.self_attn.k_norm.weight`, t => { layer.kNorm = t; });
      layer.qProj = planQuant(`${base}.self_attn.q_proj`, qDim, inner);
      layer.kProj = planQuant(`${base}.self_attn.k_proj`, kvDim, inner);
      layer.vProj = planQuant(`${base}.self_attn.v_proj`, kvDim, inner);
      layer.oProj = planQuant(`${base}.self_attn.o_proj`, inner, qDim);
      layer.gateProj = planQuant(`${base}.mlp.gate_proj`, intermediate, inner);
      layer.upProj = planQuant(`${base}.mlp.up_proj`, intermediate, inner);
      layer.downProj = planQuant(`${base}.mlp.down_proj`, inner, intermediate);
      flushAffine();
      return layer;
    });

    // Every spec is required, so a completed plan has filled every slot.
    return { weightSpecs, embedQ, layers, release: lookup.release, waitForUploads: true };
  }

  static async fromMlxSafeTensors({ rt, config, ...options }: WeightOptions & {
    rt: Flux2Runtime;
    config: Qwen3TextEncoderConfig;
  }): Promise<Qwen3TextEncoderGpu> {
    const context = await createContext({ device: rt.context.device });
    return loadComponent(context, options, () => this.planWeights(rt, config, context), qwen3TextOps,
      ({ embedQ, layers }, ops) => new Qwen3TextEncoderGpu(rt, context, ops, config, embedQ, layers));
  }

  /** Encodes token IDs into the stacked hidden states, `hiddenStackT` [seq, 3 * hidden], a
   *  caller-owned tensor on the pipeline's context. */
  async encode(
    inputIds: Uint32Array,
    { scope = null, validTokenCount = inputIds.length }: { scope?: GpuResourceScope | null; validTokenCount?: number } = {},
  ): Promise<{ hiddenStackT: KernelGpuTensor; seq: number; stackDim: number }> {
    if (!Number.isInteger(validTokenCount) || validTokenCount <= 0 || validTokenCount > inputIds.length) {
      throw new Error(`validTokenCount must be an integer in [1, ${inputIds.length}]`);
    }
    const seq = inputIds.length;
    const queued = this.#submitted.then(async () => {
      if (this.#disposed) throw new Error("Qwen3TextEncoderGpu has been destroyed");
      if (this.#session?.seq !== seq) {
        this.#session?.graph.destroy();
        this.#session = undefined;
        const graph = await compileTextEncoder(this.#context, this, this.#ops, seq);
        this.#session = { seq, graph };
      }
      const { graph } = this.#session;
      graph.run({ ids: inputIds, keyLimit: Uint32Array.of(validTokenCount) });
      // The denoiser takes a caller-owned GPU tensor. Snapshot before another prompt reuses the stack.
      const stack = graph.outputs.stack;
      const hiddenStackT = this.#rt.context.zeros({ dtype: stack.dtype, shape: stack.shape });
      try {
        const encoder = this.#context.device.createCommandEncoder();
        encoder.copyBufferToBuffer(stack.buffer, stack.byteOffset, hiddenStackT.buffer,
          hiddenStackT.byteOffset, Math.ceil(stack.byteLength / 4) * 4);
        this.#context.device.queue.submit([encoder.finish()]);
        scope?.track(hiddenStackT);
        return { hiddenStackT, seq, stackDim: stack.shape[1] };
      } catch (error) {
        hiddenStackT.destroy();
        throw error;
      }
    });
    this.#submitted = queued.then(() => {}, () => {});
    return queued;
  }

  destroy(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#session?.graph.destroy();
    this.#session = undefined;
    void this.#context.destroy();
  }
}
