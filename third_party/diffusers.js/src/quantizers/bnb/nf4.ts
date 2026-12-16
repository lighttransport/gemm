// bitsandbytes NF4 checkpoints, as transformers and Diffusers save a model quantized with
// `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")`, uploaded the way
// com.microsoft.MatMulBnb4 reads them. Each quantized linear `X.weight` holds the flattened `[N, K]`
// weight's 4-bit codes, two to a byte with the even index in the high nibble; `X.weight.absmax` the
// float32 absmax of each block of `blocksize` weights; `X.weight.quant_map` the 16-value codebook;
// and `X.weight.quant_state.bitsandbytes__nf4` the JSON naming the type, block size and shape. The
// codes go to the device as they are stored, so a weight costs half a byte plus 4 / blocksize.
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { sourceBytesToFloat32 } from "../../utils/dtypes/float.ts";
import type { DirectByteDestination } from "../../utils/io/direct-byte-destination.ts";
import { DIRECT_MAPPED_UPLOAD_MIN_BYTES } from "../../utils/gpu-resources.ts";
import type { ShardedSafeTensors } from "../../utils/safetensors/sharded-reader.ts";
import type { PinnedKernel } from "../../kernels/pinned-kernel.ts";
import { packedBf16 } from "../../loaders/bf16.ts";
import { mappedWeight } from "../../loaders/upload-weights.ts";
import { checkedWeightDtype } from "../../loaders/component-weights.ts";

export type MatMulBnb4 = PinnedKernel<"com.microsoft.MatMulBnb4">;

/** A bitsandbytes matrix with its unpacked [out, in] shape and one absmax per block. */
export interface Nf4QuantWeight {
  readonly format: "nf4";
  readonly shape: readonly [number, number];
  readonly bits: KernelGpuTensor;
  readonly scales: KernelGpuTensor;
  readonly blockSize: number;
}

/** Dense tensors and NF4 projections on the device, by name. */
export interface Nf4Weights {
  readonly dense: Record<string, KernelGpuTensor>;
  readonly quant: Record<string, Nf4QuantWeight>;
}

/** bitsandbytes' NF4 codebook (`create_normal_map`), which MatMulBnb4's `quant_type = 1` decodes. */
const NF4_CODEBOOK = [
  -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
  -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
  0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
];

export interface Nf4LoadPlan {
  /** Quantized linear weights by checkpoint name, with their `[N, K]` shape. */
  readonly quant: Readonly<Record<string, readonly [number, number]>>;
  /** Dense tensors by checkpoint name: float32 on the device, or with `words` a BF16 tensor kept as
   *  its bytes, two values to a uint32 word. */
  readonly dense: Readonly<Record<string, { readonly shape: readonly number[]; readonly words?: boolean }>>;
  /** The name a weight takes on the device; its checkpoint name by default. */
  readonly rename?: (name: string) => string;
}

/** Validate the entire plan before streaming packed NF4 weights and their float32 scales. */
export async function loadNf4Weights(context: KernelContext, source: ShardedSafeTensors, plan: Nf4LoadPlan, bnb4: MatMulBnb4): Promise<Nf4Weights> {
  const rename = plan.rename ?? ((name: string) => name);
  const stateName = (name: string) => `${name}.quant_state.bitsandbytes__nf4`;
  const quantNames = Object.keys(plan.quant);
  for (const name of quantNames) {
    for (const suffix of [".quant_map", ".quant_state.bitsandbytes__nf4"]) {
      if (!source.has(`${name}${suffix}`)) throw new Error(`${name} is not a bitsandbytes NF4 weight: ${name}${suffix} is missing`);
    }
    if (source.has(`${name}.nested_absmax`)) throw new Error(`${name}: double-quantized (nested) absmax is not supported yet`);
  }
  const meta = await source.batchBytes(quantNames.flatMap((name) => [`${name}.quant_map`, stateName(name)]));
  const blockSizes = new Map<string, number>();
  for (const [name, [N, K]] of Object.entries(plan.quant)) {
    const state = JSON.parse(new TextDecoder().decode(meta.get(stateName(name)))) as { quant_type?: string; blocksize?: number; shape?: number[] };
    const block = state.blocksize ?? 0;
    if (state.quant_type !== "nf4") throw new Error(`${name}: quant_type ${state.quant_type} is not supported; this loader reads NF4`);
    if (state.shape?.length !== 2 || state.shape[0] !== N || state.shape[1] !== K) throw new Error(`${name}: expected shape [${N}, ${K}], got [${state.shape}]`);
    if (!Number.isInteger(block) || block < 16 || (block & (block - 1)) !== 0 || K % block !== 0) {
      throw new Error(`${name}: block size ${block} must be a power of two of at least 16 dividing ${K}`);
    }
    checkedWeightDtype(source, `${name}.quant_map`, 16, ["F32"]);
    const values = sourceBytesToFloat32("F32", meta.get(`${name}.quant_map`)!);
    if (NF4_CODEBOOK.some((value, i) => Math.fround(value) !== values[i])) throw new Error(`${name}: the codebook is not NF4's`);
    checkedWeightDtype(source, name, N * K / 2, ["U8"]);
    checkedWeightDtype(source, `${name}.absmax`, N * K / block, ["F32"]);
    blockSizes.set(name, block);
  }
  const denseDtypes = new Map<string, "BF16" | "F16" | "F32">();
  for (const [name, { shape, words }] of Object.entries(plan.dense)) {
    denseDtypes.set(name, checkedWeightDtype(source, name, shape, words ? ["BF16"] : ["BF16", "F16", "F32"]));
  }

  const names = [...quantNames.flatMap((name) => [name, `${name}.absmax`]), ...Object.keys(plan.dense)];
  const directDestinations = new Map<string, () => DirectByteDestination | null>();
  for (const name of quantNames) {
    const bytes = source.byteLength(`${name}.absmax`);
    if (bytes >= DIRECT_MAPPED_UPLOAD_MIN_BYTES) directDestinations.set(`${name}.absmax`, () => mappedWeight(context, bytes, "float32"));
  }
  for (const [name, { words }] of Object.entries(plan.dense)) {
    const bytes = source.byteLength(name);
    if (words && bytes >= DIRECT_MAPPED_UPLOAD_MIN_BYTES) directDestinations.set(name, () => mappedWeight(context, bytes));
  }
  const uploaded = new Map<string, KernelGpuTensor>();
  const upload = (name: string, bytes: Uint8Array): KernelGpuTensor => {
    if (blockSizes.has(name)) return context.constant({ dtype: "uint8", data: bytes, shape: [bytes.byteLength] }, { kernel: bnb4, input: "bT" });
    if (name.endsWith(".absmax")) return context.constant({ data: sourceBytesToFloat32("F32", bytes), shape: [bytes.byteLength / 4] });
    const { shape, words } = plan.dense[name]!;
    if (words) return context.constant(packedBf16(bytes));
    return context.constant({ data: sourceBytesToFloat32(denseDtypes.get(name)!, bytes), shape });
  };
  try {
    await source.streamAll(async ({ bytes, tensors, directDestination }) => {
      if (directDestination) {
        uploaded.set(tensors[0]!.name, await directDestination.commit() as KernelGpuTensor);
        return;
      }
      for (const { name, offset, length } of tensors) uploaded.set(name, upload(name, bytes.subarray(offset, offset + length)));
    }, { names, directDestinations });
  } catch (error) {
    for (const tensor of uploaded.values()) tensor.destroy();
    throw error;
  }
  const weights: Nf4Weights = { dense: {}, quant: {} };
  for (const name of Object.keys(plan.dense)) weights.dense[rename(name)] = uploaded.get(name)!;
  for (const [name, blockSize] of blockSizes) {
    weights.quant[rename(name)] = {
      format: "nf4", shape: plan.quant[name]!, blockSize, bits: uploaded.get(name)!, scales: uploaded.get(`${name}.absmax`)!,
    };
  }
  return weights;
}
