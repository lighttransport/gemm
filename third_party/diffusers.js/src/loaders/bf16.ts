import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { bf16ToFloat16Lut } from "../utils/dtypes/float.ts";
import { uint32Words } from "../utils/io/bytes.ts";

/** Flat packed BF16 input for kernels that consume pairs of checkpoint values per word. */
export function packedBf16(bytes: Uint8Array) {
  const data = uint32Words(bytes);
  return { data, shape: [data.length] };
}

/** One lazy table per weight plan, with two FP16 entries per u32 word. */
export function bf16ToF16Lookup(context: () => KernelContext) {
  const shape = [65536 / 2];
  let table: KernelGpuTensor | undefined;
  let declared = false;
  return {
    declare() {
      if (declared) return [];
      declared = true;
      return [{ name: "BF16-to-F16 lookup", dtype: "uint32", shape }];
    },
    get: () => table ??= context().constant({ data: new Uint32Array(bf16ToFloat16Lut().buffer), shape }),
    release: () => table?.destroy(),
  };
}
