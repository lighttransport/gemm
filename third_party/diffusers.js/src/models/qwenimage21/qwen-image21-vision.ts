/** The Qwen3-VL vision tower of Qwen-Image 2.1's text encoder, for condition images.
 *
 * The tower shares its block topology with Qwen3.5 and adds Qwen3-VL's deepstack
 * mergers, read from the snapshot's `text_encoder` safetensors. Linears keep their BF16
 * words and widen exactly inside the matmul; norms, biases and the folded patch
 * embedding are f32. The merged features replace the prompt's `<|image_pad|>`
 * embedding rows, and deepstack feature `i` is added to those rows after decoder
 * layer `i` (transformers' `Qwen3VLTextModel._deepstack_process`).
 */

import { bf16BytesToFloat32 } from "../../utils/dtypes/float.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { uint32Words } from "../../utils/io/bytes.ts";
import { validateQwen35VisionConfig, type Qwen35VisionConfig } from "../qwen35-vision/qwen35-vision-geometry.ts";
import { foldPatchEmbedding, type Qwen35VisionParameters } from "../qwen35-vision/qwen35-vision-parameters.ts";
import type { Qwen3VLVisionJson } from "../text_encoders/qwen3_vl.ts";
import { QwenImage21VisionEncoder, visionOps } from "./qwen-image21-vision-kernels.ts";
import type { ShardedSafeTensors } from "../../utils/safetensors/sharded-reader.ts";

export type { QwenImage21VisionEncoding } from "./qwen-image21-vision-kernels.ts";

interface VisionLinear {
  readonly weight: KernelGpuTensor;
  readonly bias: KernelGpuTensor;
  readonly inFeatures: number;
  readonly outFeatures: number;
}

export type VisionParameters = Qwen35VisionParameters<KernelGpuTensor, VisionLinear>;

/** Load the tower into `context`, which it then owns: a failed load destroys it. */
export async function loadQwenImage21VisionEncoder(context: KernelContext, source: ShardedSafeTensors, config: QwenImage21VisionConfig) {
  try {
    const [ops, parameters] = await Promise.allSettled([visionOps(), readVisionParameters(context, source, config)]);
    if (parameters.status === "rejected") throw parameters.reason;
    if (ops.status === "rejected") throw ops.reason;
    return new QwenImage21VisionEncoder(context, config, parameters.value, ops.value);
  } catch (error) {
    await context.destroy();
    throw error;
  }
}

export interface QwenImage21VisionConfig extends Qwen35VisionConfig {
  readonly deepstackLayers: readonly number[];
}

const PREFIX = "model.visual";

/** The tower's config; mean and std come from the processor (both 0.5 for Qwen-Image). */
export function qwenImage21VisionConfig(vision: Qwen3VLVisionJson, imageMean: readonly number[], imageStd: readonly number[]): QwenImage21VisionConfig {
  if (vision.hidden_act !== "gelu_pytorch_tanh") throw new Error(`Unsupported Qwen3-VL vision activation ${vision.hidden_act}`);
  if (imageMean.length !== 3 || imageStd.length !== 3) throw new Error("Qwen3-VL image mean and std must have three channels");
  const config: QwenImage21VisionConfig = {
    depth: vision.depth,
    hiddenSize: vision.hidden_size,
    numHeads: vision.num_heads,
    headDim: vision.hidden_size / vision.num_heads,
    intermediateSize: vision.intermediate_size,
    patchSize: vision.patch_size,
    temporalPatchSize: vision.temporal_patch_size,
    spatialMergeSize: vision.spatial_merge_size,
    outHiddenSize: vision.out_hidden_size,
    numPositionEmbeddings: vision.num_position_embeddings,
    positionGridSide: Math.round(Math.sqrt(vision.num_position_embeddings)),
    // Qwen3VLVisionBlock and Qwen3VLVisionPatchMerger hard-code their LayerNorm epsilon.
    layerNormEps: 1e-6,
    ropeTheta: 10000,
    inChannels: vision.in_channels,
    imageMean: [imageMean[0], imageMean[1], imageMean[2]],
    imageStd: [imageStd[0], imageStd[1], imageStd[2]],
    deepstackLayers: [...vision.deepstack_visual_indexes],
  };
  validateQwen35VisionConfig(config);
  return config;
}

/** Upload the tower from the text encoder's safetensors. Every `model.visual` tensor streams in one
 *  plan, as the other components' weights do (coalesced, concurrent reads), and is uploaded as it
 *  arrives: the source's 2-D BF16 words as they are (`attn.qkv` as its q, k and v rows), each vector
 *  widened to f32, the patch embedding folded, and the position table kept on the host to resample. */
export async function readVisionParameters(context: Pick<KernelContext, "constant">, source: ShardedSafeTensors,
  config: QwenImage21VisionConfig): Promise<VisionParameters> {
  const { hiddenSize: hidden, intermediateSize: inter, patchSize: p, inChannels: C, temporalPatchSize: T } = config;
  const merged = hidden * config.spatialMergeSize ** 2;
  const loaded = new Map<string, KernelGpuTensor[] | Float32Array>();
  const partsOf = (name: string): number => (name.includes(".attn.qkv.") ? 3 : 1);
  const upload = (name: string, bytes: Uint8Array): KernelGpuTensor[] | Float32Array => {
    const shape = source.info(name).shape, parts = partsOf(name);
    if (name === `${PREFIX}.pos_embed.weight`) return bf16BytesToFloat32(bytes);
    if (name === `${PREFIX}.patch_embed.proj.weight`) {
      const patch = bf16BytesToFloat32(bytes);
      // Conv3d [out, c, t, y, x]: one [out, c*y*x] slice per frame, summed for a still image.
      const slices = Array.from({ length: T }, (_, t) => {
        const slice = new Float32Array(hidden * C * p * p);
        for (let o = 0; o < hidden; ++o) for (let c = 0; c < C; ++c) {
          slice.set(patch.subarray(((o * C + c) * T + t) * p * p, ((o * C + c) * T + t + 1) * p * p), (o * C + c) * p * p);
        }
        return slice;
      });
      return [context.constant({ shape: [hidden, C * p * p], data: foldPatchEmbedding(slices[0], slices[1]) })];
    }
    const partBytes = bytes.byteLength / parts, rows = shape[0] / parts;
    return Array.from({ length: parts }, (_, part) => {
      const slice = bytes.subarray(part * partBytes, (part + 1) * partBytes);
      if (shape.length === 1) return context.constant({ shape: [rows], data: bf16BytesToFloat32(slice) });
      const words = uint32Words(slice);
      return context.constant({ shape: [words.length], data: words });
    });
  };
  /** A streamed tensor, checked against the `shape` the config gives it. */
  const take = (name: string, shape: readonly number[]): KernelGpuTensor[] | Float32Array => {
    const value = loaded.get(name);
    if (!value) throw new Error(`Missing Qwen-Image weight ${name}`);
    const actual = source.info(name).shape;
    if (actual.join() !== shape.join()) throw new Error(`Qwen-Image weight ${name}: expected [${shape}], got [${actual}]`);
    return value;
  };
  const vector = (name: string, length: number): KernelGpuTensor => (take(name, [length]) as KernelGpuTensor[])[0];
  /** `name.weight` `[rows * parts, cols]` and its bias, as `parts` equal row ranges. */
  const linears = (name: string, rows: number, cols: number, parts = 1): VisionLinear[] => {
    const weights = take(`${name}.weight`, [rows * parts, cols]) as KernelGpuTensor[];
    const biases = take(`${name}.bias`, [rows * parts]) as KernelGpuTensor[];
    return weights.map((weight, part) => ({
      inFeatures: cols, outFeatures: rows,
      weight, bias: biases[part],
    }));
  };
  const names = source.names().filter((name) => name.startsWith(`${PREFIX}.`));
  for (const name of names) {
    const info = source.info(name);
    if (info.dtype !== "BF16" || info.shape[0] % partsOf(name)) {
      throw new Error(`Qwen-Image weight ${name}: unexpected ${info.dtype} [${info.shape}]`);
    }
  }
  await source.streamAll(({ bytes, tensors }) => {
    for (const { name, offset, length } of tensors) loaded.set(name, upload(name, bytes.subarray(offset, offset + length)));
  }, { names });
  const blocks = Array.from({ length: config.depth }, (_, i) => {
    const b = `${PREFIX}.blocks.${i}`;
    const [q, k, v] = linears(`${b}.attn.qkv`, hidden, hidden, 3);
    return {
      norm1Weight: vector(`${b}.norm1.weight`, hidden), norm1Bias: vector(`${b}.norm1.bias`, hidden),
      qkv: [q, k, v] as const,
      proj: linears(`${b}.attn.proj`, hidden, hidden)[0],
      norm2Weight: vector(`${b}.norm2.weight`, hidden), norm2Bias: vector(`${b}.norm2.bias`, hidden),
      fc1: linears(`${b}.mlp.linear_fc1`, inter, hidden)[0],
      fc2: linears(`${b}.mlp.linear_fc2`, hidden, inter)[0],
    };
  });
  const deepstack = config.deepstackLayers.map((layer, index) => {
    const d = `${PREFIX}.deepstack_merger_list.${index}`;
    return {
      layer,
      normWeight: vector(`${d}.norm.weight`, merged), normBias: vector(`${d}.norm.bias`, merged),
      fc1: linears(`${d}.linear_fc1`, merged, merged)[0],
      fc2: linears(`${d}.linear_fc2`, config.outHiddenSize, merged)[0],
    };
  });
  return {
    patchWeight: (take(`${PREFIX}.patch_embed.proj.weight`, [hidden, C, T, p, p]) as KernelGpuTensor[])[0],
    patchBias: vector(`${PREFIX}.patch_embed.proj.bias`, hidden),
    positionTable: take(`${PREFIX}.pos_embed.weight`, [config.numPositionEmbeddings, hidden]) as Float32Array,
    blocks,
    postNormWeight: vector(`${PREFIX}.merger.norm.weight`, hidden),
    postNormBias: vector(`${PREFIX}.merger.norm.bias`, hidden),
    mergerFc1: linears(`${PREFIX}.merger.linear_fc1`, merged, merged)[0],
    mergerFc2: linears(`${PREFIX}.merger.linear_fc2`, config.outHiddenSize, merged)[0],
    deepstack,
  };
}
