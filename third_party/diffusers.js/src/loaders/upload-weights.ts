import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { convertBytes, type SourceDtype, type TargetDtype } from "../utils/dtypes/float.ts";
import type { DirectByteDestination } from "../utils/io/direct-byte-destination.ts";
import { DIRECT_MAPPED_UPLOAD_MIN_BYTES } from "../utils/gpu-resources.ts";
import type { ShardedSafeTensors } from "../utils/safetensors/sharded-reader.ts";
import { checkedWeightDtype } from "./component-weights.ts";
import { uint32Words } from "../utils/io/bytes.ts";

/** Begin a direct mapped GPU constant of `size` bytes (zero-padded to whole 4-byte words). */
export function mappedWeight(context: KernelContext, size: number, dtype: "float32" | "uint32" = "uint32"): DirectByteDestination | null {
  const upload = context.beginMappedConstant({ dtype, shape: [Math.ceil(size / 4)] });
  // A final unpaired BF16 value occupies the low half of a zero-initialized word.
  return upload && { ...upload, bytes: upload.bytes.subarray(0, size), rollback: value => (value as KernelGpuTensor).destroy() };
}

/** Upload safetensors weights, each as its file bytes in packed words (two half values to a uint32)
 *  unless `convert` names the dtype it uploads as instead. `dtypes` are the file dtypes accepted.
 *  `convert` sees every tensor before any uploads. */
export async function uploadWeights(context: KernelContext, source: ShardedSafeTensors,
  shapes: Readonly<Record<string, readonly number[]>>, { dtypes = ["BF16"], convert = () => undefined }: {
    dtypes?: readonly SourceDtype[]; convert?: (name: string, dtype: SourceDtype) => TargetDtype | undefined;
  } = {}): Promise<Record<string, KernelGpuTensor>> {
  const names = Object.keys(shapes), weights: Record<string, KernelGpuTensor> = {};
  const directDestinations = new Map<string, () => DirectByteDestination | null>();
  const converted = new Map<string, [SourceDtype, TargetDtype]>();
  const limit = Math.min(context.device.limits.maxBufferSize, context.device.limits.maxStorageBufferBindingSize);
  for (const name of names) {
    const dtype = checkedWeightDtype(source, name, shapes[name], dtypes), target = convert(name, dtype);
    const size = target ? shapes[name].reduce((a, b) => a * b, 1) * (target === "float32" ? 4 : 2) : source.byteLength(name);
    if (Math.ceil(size / 4) * 4 > limit) throw new Error(`Weight ${name} exceeds this device's single-buffer limit`);
    if (target) converted.set(name, [dtype, target]);
    else if (size >= DIRECT_MAPPED_UPLOAD_MIN_BYTES) directDestinations.set(name, () => mappedWeight(context, size));
  }
  try {
    await source.streamAll(async ({ bytes, tensors, directDestination }) => {
      if (directDestination) {
        weights[tensors[0].name] = await directDestination.commit() as KernelGpuTensor;
        return;
      }
      for (const { name, offset, length } of tensors) {
        const conversion = converted.get(name);
        if (conversion) {
          const [dtype, target] = conversion;
          weights[name] = context.constant({ shape: shapes[name], dtype: target, data: convertBytes(dtype, target, bytes.subarray(offset, offset + length)) });
          continue;
        }
        const words = uint32Words(bytes.subarray(offset, offset + length));
        weights[name] = context.constant({ data: words, shape: [words.length] });
      }
    }, { names, directDestinations });
    return weights;
  } catch (error) {
    for (const t of Object.values(weights)) t.destroy();
    throw error;
  }
}
