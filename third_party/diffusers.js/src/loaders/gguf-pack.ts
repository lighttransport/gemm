import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { GGML_TYPE, dequantizeGGUFTensor, dequantizeOrWidenGGUF } from "../utils/gguf/reader.ts";
import { quantizeToQ8_0Blocks } from "../utils/gguf/block-dequant.ts";
import { IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID } from "../utils/gguf/iq-grids.ts";
import type { GGUFRangeReader } from "../utils/gguf/range-reader.ts";
import { makeUploadYielder } from "../utils/io/http-byte-source.ts";
import { uint32Words } from "../utils/io/bytes.ts";
import { float32ArrayToFloat16Bits } from "../utils/dtypes/float16.ts";
import { pinnedKernel } from "../kernels/pinned-kernel.ts";
import type { PinnedKernelContracts } from "../kernels/revisions.ts";
import { planBlockQuantSourceChunks, TRANSCODE_BATCH_MAX_SOURCE_BYTES } from "../utils/gguf/block-chunks.ts";
import { rollbackAndRethrow } from "../utils/cleanup-errors.ts";
import type { GgufWeightMap, GgufWeights, GgufQuantWeight } from "./gguf-weights.ts";
import { mappedWeight } from "./upload-weights.ts";

/** How a GGUF block-quant type packs for the projection kernels. `pack` is the GgufBlockPack
 *  `format` case that repacks it on the device (null: dequantize on the CPU and requantize to Q8_0).
 *  The pack holds `wordsPerBlock` uint32 codes and `scalesPerBlock` scales per 32 weights; `scales`
 *  is their storage, with "half" float16 where the device has shader-f16 and float32 elsewhere.
 *  A LUT pack names the GEMV's code table (`lut`) and binds the type's lattice grid, if it has one. */
type PackFormat = PinnedKernelContracts["com.xenova.GgufBlockPack"]["args"]["format"];

interface PackLayout {
  readonly format: GgufQuantWeight["format"];
  readonly pack: PackFormat | null;
  readonly wordsPerBlock: number;
  readonly scalesPerBlock: number;
  readonly scales: "uint32" | "float32" | "half";
  readonly lut?: GgufQuantWeight["lut"];
  readonly grid?: Uint8Array | Int8Array;
}

const q8 = (pack: PackFormat | null): PackLayout => ({ format: "q8_0", pack, wordsPerBlock: 8, scalesPerBlock: 1, scales: "half" });
const lut32 = (pack: PackFormat, lut: PackLayout["lut"], grid?: Uint8Array | Int8Array, scales: PackLayout["scales"] = "float32"): PackLayout =>
  ({ format: "lut32", pack, wordsPerBlock: 4, scalesPerBlock: 1, scales, lut, ...(grid ? { grid } : {}) });
const lut16 = (pack: PackFormat, lut: PackLayout["lut"], grid?: Uint8Array | Int8Array, scales: PackLayout["scales"] = "float32"): PackLayout =>
  ({ format: "lut16", pack, wordsPerBlock: 4, scalesPerBlock: 2, scales, lut, ...(grid ? { grid } : {}) });

/**
 * Every packed source type. The K-quants keep their 256-element superblocks (Q2_K is affine, so two
 * scales per superblock; Q4_K's compact pack keeps its packed metadata words as is). The sub-4-bit
 * lattices, IQ4 and the FP4 types pack their codes as nibbles read through a 16-entry table, exactly.
 * Every other block-quant requantizes to Q8_0; Q4_1 has no device repack and goes through the CPU.
 * Any other type (the float, integer and ternary types) loads dense.
 */
const PACK_LAYOUTS = new Map<number, PackLayout>([
  [GGML_TYPE.Q4_0, { format: "q4_0", pack: "q4_0_to_q4", wordsPerBlock: 4, scalesPerBlock: 1, scales: "half" }],
  [GGML_TYPE.Q4_1, q8(null)],
  [GGML_TYPE.Q5_0, q8("q5_0_to_q8")],
  [GGML_TYPE.Q5_1, q8("q5_1_to_q8")],
  [GGML_TYPE.Q8_0, q8("q8_0_to_q8")],
  [GGML_TYPE.Q8_1, q8("q8_1_to_q8")],
  [GGML_TYPE.Q8_K, q8("q8_k_to_q8")],
  [GGML_TYPE.Q2_K, { format: "q2_k", pack: "q2_k_to_q2k", wordsPerBlock: 20 / 8, scalesPerBlock: 2 / 8, scales: "float32" }],
  [GGML_TYPE.Q3_K, { format: "q3_k", pack: "q3_k_to_q3k", wordsPerBlock: 28 / 8, scalesPerBlock: 1 / 8, scales: "float32" }],
  [GGML_TYPE.Q4_K, { format: "q4_k_native_compact", pack: "q4_k_to_q4knc", wordsPerBlock: 32 / 8, scalesPerBlock: 5 / 8, scales: "uint32" }],
  [GGML_TYPE.Q5_K, { format: "q5_k", pack: "q5_k_to_q5k", wordsPerBlock: 44 / 8, scalesPerBlock: 2 / 8, scales: "float32" }],
  [GGML_TYPE.Q6_K, { format: "q6_k", pack: "q6_k_to_q6k", wordsPerBlock: 52 / 8, scalesPerBlock: 1 / 8, scales: "float32" }],
  [GGML_TYPE.IQ2_XXS, lut32("iq2_xxs_to_lut", 2, IQ2XXS_GRID)],
  [GGML_TYPE.IQ2_XS, lut16("iq2_xs_to_lut", 2, IQ2XS_GRID)],
  [GGML_TYPE.IQ2_S, lut16("iq2_s_to_lut", 2, IQ2S_GRID)],
  [GGML_TYPE.IQ3_XXS, lut32("iq3_xxs_to_lut", 5, IQ3XXS_GRID)],
  [GGML_TYPE.IQ3_S, lut32("iq3_s_to_lut", 3, IQ3S_GRID)],
  [GGML_TYPE.IQ1_S, lut32("iq1_s_to_lut", 7, IQ1S_GRID)],
  [GGML_TYPE.IQ1_M, lut16("iq1_m_to_lut", 7, IQ1S_GRID)],
  // IQ4_NL's and NVFP4's scales are f16 values, so a half store is exact.
  [GGML_TYPE.IQ4_NL, lut32("iq4_nl_to_lut", 1, undefined, "half")],
  [GGML_TYPE.IQ4_XS, lut32("iq4_xs_to_lut", 1)],
  [GGML_TYPE.MXFP4, lut32("mxfp4_to_lut", 6)],
  [GGML_TYPE.NVFP4, lut16("nvfp4_to_lut", 6, undefined, "half")],
]);

/** The float types, which load dense; two dense halves of one fused tensor split on the host. */
export const FLOAT_TYPES = new Set<number>([GGML_TYPE.F32, GGML_TYPE.F16, GGML_TYPE.BF16]);

function uploadWords(context: KernelContext, bytes: Uint8Array) {
  const words = uint32Words(bytes);
  return context.constant({ shape: [words.length], data: words });
}

/** Bound outstanding queue submissions when small ranges do not reach the staging byte limit. */
export const MAX_IN_FLIGHT_GGUF_RANGES = 64;

/** One serial weight load may submit several packs before waiting for GPU completion.
 * Charge word-aligned storage before each read, including a directly mapped destination. */
export class GgufPackBatch {
  readonly #queue: Pick<GPUQueue, "onSubmittedWorkDone">;
  #bytes = 0;
  #dispatches = 0;

  constructor(queue: Pick<GPUQueue, "onSubmittedWorkDone">) {
    this.#queue = queue;
  }

  async reserve(sourceBytes: number): Promise<void> {
    const bytes = Math.ceil(sourceBytes / 4) * 4;
    if (this.#bytes + bytes > TRANSCODE_BATCH_MAX_SOURCE_BYTES || this.#dispatches >= MAX_IN_FLIGHT_GGUF_RANGES) {
      await this.finish();
    }
    this.#bytes += bytes;
    ++this.#dispatches;
  }

  async finish(): Promise<void> {
    if (!this.#dispatches) return;
    this.#bytes = 0;
    this.#dispatches = 0;
    await this.#queue.onSubmittedWorkDone();
  }
}

export async function packKernelGgufWeight(context: KernelContext, batch: GgufPackBatch, source: GGUFRangeReader, name: string) {
  const { type, byteLength, elementCount } = source.info(name);
  const layout = PACK_LAYOUTS.get(type);
  if (!layout) throw new Error(`GGUF type ${type} has no packed layout`);
  const { format, pack: packFormat, lut, wordsPerBlock, scalesPerBlock } = layout;
  const scaleDtype = layout.scales === "half" ? context.device.features.has("shader-f16") ? "float16" : "float32" : layout.scales;
  const yieldUpload = makeUploadYielder();
  let bits: KernelGpuTensor | undefined, scales: KernelGpuTensor | undefined, grid: KernelGpuTensor | undefined;
  try {
    if (packFormat) {
      const pack = await pinnedKernel("com.xenova.GgufBlockPack");
      const chunks = planBlockQuantSourceChunks(type, elementCount, byteLength);
      bits = context.zeros({ dtype: "uint32", shape: [elementCount / 32 * wordsPerBlock] });
      scales = context.zeros({ dtype: scaleDtype, shape: [elementCount / 32 * scalesPerBlock] });
      const outputs = { out_bits: bits, out_scales: scales };
      if (layout.grid) grid = uploadWords(context, new Uint8Array(layout.grid.buffer, layout.grid.byteOffset, layout.grid.byteLength));
      for (const { relBegin, relEnd, outputBlockBegin, outputBlockCount } of chunks) {
        await batch.reserve(relEnd - relBegin);
        await source.streamTensorRange(name, relBegin, relEnd, async (bytes, direct) => {
          const src = direct ? await direct.commit() as KernelGpuTensor : uploadWords(context, bytes);
          try {
            await pack({ src, grid }, { args: { format: packFormat, numBlocks: outputBlockCount, blockOffset: outputBlockBegin }, outputs, context, output: "gpu" });
          } finally {
            // Once submitted, WebGPU retains the backing storage until the dispatch completes.
            src.destroy();
          }
        }, { directDestination: source.supportsDirectDestinations ? () => mappedWeight(context, relEnd - relBegin) : undefined });
        await yieldUpload(relEnd - relBegin);
      }
    } else {
      // Requantize on the CPU when the GPU has no kernel for this format.
      const values = dequantizeGGUFTensor(type, await source.tensorBytes(name));
      if (!values) throw new Error(`GGUF ${name}: type ${type} is not dequantizable`);
      const blocks = quantizeToQ8_0Blocks(values);
      bits = context.constant({ shape: [blocks.bits.length], data: blocks.bits });
      scales = context.constant({ shape: [blocks.scales.length], dtype: scaleDtype,
        data: scaleDtype === "float16" ? float32ArrayToFloat16Bits(blocks.scales) : blocks.scales });
      await yieldUpload(byteLength);
    }
    return { bits, scales, format, ...(lut === undefined ? {} : { lut }) };
  } catch (error) {
    bits?.destroy();
    scales?.destroy();
    throw error;
  } finally {
    grid?.destroy();
  }
}

export async function readWeightMap<T extends { destroy(): void }>(source: GGUFRangeReader, mapped: GgufWeightMap, shaderF16: boolean,
  upload: (dtype: "uint32" | "float32" | "float16", shape: readonly number[], data: Uint32Array | Float32Array | Uint16Array) => T,
  packWeight: (name: string, shape: readonly number[], type: number) => Promise<Omit<GgufQuantWeight<T>, "blockOffset">>,
  finishPacks?: () => Promise<void>,
): Promise<GgufWeights<T>> {
  const weights: GgufWeights<T> = { dense: {}, quant: {} };
  const owned: T[] = [];
  // Tensor by tensor below: in a browser the first download streams them all into the cache at once.
  source.planSequentialReads([...mapped.keys()]);
  try {
    for (const [name, { shape, targets }] of mapped) {
      const info = source.info(name);
      // Ternary blocks (TQ1_0, TQ2_0) have no pack: they widen to dense f32 like the float types.
      const dense = !PACK_LAYOUTS.has(info.type);
      if (dense && targets.length !== 1) throw new Error(`GGUF ${name}: a dense fused tensor is not supported`);
      if (dense) {
        const raw = await source.tensorBytes(name);
        let tensor: T;
        if (info.type === GGML_TYPE.BF16) {
          const bits = new Uint32Array(Math.ceil(info.elementCount / 2));
          new Uint8Array(bits.buffer).set(raw);
          tensor = upload("uint32", [bits.length], bits);
        } else if (info.type === GGML_TYPE.F16 && shaderF16) {
          // Preserve the stored half words for the graph to cast to float32.
          tensor = upload("float16", [info.elementCount], new Uint16Array(raw.slice().buffer));
        } else {
          tensor = upload("float32", [info.elementCount], dequantizeOrWidenGGUF(info.type, raw));
        }
        owned.push(tensor);
        for (const target of targets) weights.dense[target.name] = tensor;
        continue;
      }
      const pack = await packWeight(name, shape, info.type);
      owned.push(pack.bits, pack.scales);
      for (const target of targets) {
        weights.quant[target.name] = { ...pack, blockOffset: target.rowOffset * shape[1] / 32 };
      }
    }
    await finishPacks?.();
    return weights;
  } catch (error) {
    // Drain previously submitted ranges, preserving the original read or dispatch failure.
    await finishPacks?.().catch(() => {});
    rollbackAndRethrow(error, owned, (tensor) => tensor.destroy());
  }
}
