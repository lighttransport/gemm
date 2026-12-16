import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { canWidenToF32, dequantizeOrWidenGGUF, type GGUFTensorIndex } from "../utils/gguf/reader.ts";
import { GGUFRangeReader } from "../utils/gguf/range-reader.ts";
import { closeSources, drainAll } from "../utils/io/drain.ts";
import { rollbackAndRethrow } from "../utils/cleanup-errors.ts";
import { sameShape } from "../utils/tensor.ts";
import type { ReadCounter } from "../utils/io/counted-reads.ts";
import type { PinnedKernelContracts } from "../kernels/revisions.ts";
import { GgufPackBatch, packKernelGgufWeight, readWeightMap } from "./gguf-pack.ts";

export interface GgufQuantWeight<T = KernelGpuTensor> {
  bits: T;
  scales: T;
  format: "q4_k_native_compact" | "q5_k" | "q6_k" | "q3_k" | "q2_k" | "q8_0" | "q4_0" | "lut32" | "lut16";
  blockOffset: number;
  /** A LUT pack's code table, as the projection kernel numbers it. */
  lut?: PinnedKernelContracts["com.xenova.GgufLinear"]["args"]["lut"];
}

export interface GgufWeights<T = KernelGpuTensor> {
  dense: Record<string, T>;
  quant: Record<string, GgufQuantWeight<T>>;
}

/** GGUF tensor name to its `[out, in]` shape and the weight names it fills (a fused tensor fills
 *  several, each from its first row). */
export type GgufWeightMap = Map<string, { shape: readonly number[]; targets: { name: string; rowOffset: number }[] }>;

export function checkGgufEntry(
  source: GGUFTensorIndex,
  name: string,
  shape: readonly number[],
  label: string,
  checkWidenable = false,
) {
  if (!source.has(name)) throw new Error(`${label} GGUF is missing ${name}`);
  const info = source.info(name);
  if (!sameShape(shape, info.shape)) {
    throw new Error(`${label} GGUF ${name}: expected [${shape}], got [${info.shape}]`);
  }
  if (checkWidenable && !canWidenToF32(info.type)) {
    throw new Error(`${label} GGUF ${name}: unsupported GGML type ${info.typeName}`);
  }
  return info;
}

/** Validate every tensor in `shapes` against `source` and build a 1-to-1 upload map.
 *  Names in `skip` are validated in the file (e.g. an embedding table read row by row) and omitted from the upload map. */
export function identityGgufMap(
  source: GGUFTensorIndex,
  shapes: Readonly<Record<string, readonly number[]>>,
  label: string,
  { skip, checkWidenable = false }: { skip?: ReadonlySet<string>; checkWidenable?: boolean } = {},
): GgufWeightMap {
  const mapped: GgufWeightMap = new Map();
  for (const [name, shape] of Object.entries(shapes)) {
    checkGgufEntry(source, name, shape, label, checkWidenable);
    if (!skip?.has(name)) mapped.set(name, { shape, targets: [{ name, rowOffset: 0 }] });
  }
  return mapped;
}

/** Rows of the `[vocab, dim]` embedding table `name` of any text-encoder GGUF, per prompt. */
export async function readGgufEmbeddingRows(path: string, name: string, vocab: number, dim: number,
  prompts: readonly Uint32Array[], reads?: ReadCounter): Promise<Float32Array[]> {
  const source = await GGUFRangeReader.open(path, { reads });
  try {
    const info = source.info(name);
    if (info.shape[0] !== vocab || info.shape[1] !== dim) throw new Error(`GGUF ${name}: expected [${vocab},${dim}], got [${info.shape}]`);
    const rowBytes = info.byteLength / vocab;
    const rows = new Map<number, Promise<Float32Array>>();
    return await drainAll(prompts.map(async (inputIds) => {
      const out = new Float32Array(inputIds.length * dim);
      for (let i = 0; i < inputIds.length; ++i) {
        const row = Math.min(inputIds[i], vocab - 1);
        if (!rows.has(row)) rows.set(row, source.tensorByteRange(name, row * rowBytes, (row + 1) * rowBytes).then((bytes) => dequantizeOrWidenGGUF(info.type, bytes)));
        out.set(await rows.get(row)!, i * dim);
      }
      return out;
    }));
  } finally {
    await source.close();
  }
}

/** The caller takes the uploaded weights only once the file has closed successfully. */
export async function loadKernelGgufFile(context: KernelContext, path: string, mapWeights: (source: GGUFRangeReader) => GgufWeightMap,
  { reads, halfAsFloat32 }: { reads?: ReadCounter; halfAsFloat32?: boolean } = {}) {
  const source = await GGUFRangeReader.open(path, { reads });
  let weights: GgufWeights;
  try {
    weights = await loadKernelGgufWeightMap(context, source, mapWeights(source), { halfAsFloat32 });
  } catch (error) {
    await closeSources([source]).catch(() => {});
    throw error;
  }
  try {
    await source.close();
    return weights;
  } catch (error) {
    rollbackAndRethrow(error, [...ggufWeightTensors(weights)], tensor => tensor.destroy());
  }
}

/**
 * Upload the mapped GGUF tensors: F32 dense, BF16 as packed words, F16 as half words (widened
 * where the device has no shader-f16, or with `halfAsFloat32`), and every
 * quantized type into a pack its matrix products read: the K-quants natively, the IQ family (and
 * IQ4_NL) as 16-entry lookup tables, Q8_0 and Q4_0 as themselves, and any other block format
 * requantized to Q8_0. Shared by every diffusion GGUF loader.
 */
export function loadKernelGgufWeightMap(context: KernelContext, source: GGUFRangeReader, mapped: GgufWeightMap,
  { halfAsFloat32 = false }: { halfAsFloat32?: boolean } = {}) {
  const batch = new GgufPackBatch(context.device.queue);
  return readWeightMap(source, mapped, !halfAsFloat32 && context.device.features.has("shader-f16"),
    (dtype, shape, data) => context.constant({ dtype, shape, data }),
    (name) => packKernelGgufWeight(context, batch, source, name), () => batch.finish());
}

/** Fused gate and up projections share both the packed bits and their scales. */
function ggufWeightTensors<T>(weights: GgufWeights<T>) {
  const tensors = new Set(Object.values(weights.dense));
  for (const { bits, scales } of Object.values(weights.quant)) tensors.add(bits).add(scales);
  return tensors;
}

export function destroyGgufWeights<T extends { destroy(): void }>(weights: GgufWeights<T>): void {
  for (const tensor of ggufWeightTensors(weights)) tensor.destroy();
}
