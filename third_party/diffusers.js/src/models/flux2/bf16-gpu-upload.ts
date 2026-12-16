import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import type { Weight } from "../../loaders/weight-plan.ts";
import { DIRECT_MAPPED_UPLOAD_MIN_BYTES } from "../../utils/gpu-resources.ts";
import { uint32Words } from "../../utils/io/bytes.ts";
import { interleaveScalesBiases } from "./mlx-quant.ts";

export function fp32AffineSpec(context: () => KernelContext, base: string, outFeatures: number,
  inFeatures: number, groupSize: number, assign: (tensor: KernelGpuTensor) => void | Promise<void>, outputName?: string): Weight {
  const scales = `${base}.scales`, biases = `${base}.biases`;
  const shape = [outFeatures, inFeatures / groupSize, 2];
  return {
    names: [scales, biases], sourceDtype: "BF16", progressLabel: base,
    outputs: [{ name: outputName, dtype: "float32", shape }],
    runGroup(values) {
      const data = interleaveScalesBiases({
        scalesBytes: values[scales], biasesBytes: values[biases], outFeatures, inFeatures, groupSize,
      });
      return assign(context().constant({ dtype: "float32", data, shape }));
    },
  };
}

/** Upload already-packed code words, mapping the final constant for eligible range reads. */
export function packedWordSpec(context: () => KernelContext, shape: readonly [number, number],
  { outputName, checkLength, ...spec }: { name: string; progressLabel?: string; outputName?: string; checkLength?: boolean;
    assign: (tensor: KernelGpuTensor) => void | Promise<void> }): Weight {
  const words = shape[0] * shape[1], bytes = words * 4;
  return {
    ...spec,
    outputs: [{ ...(outputName === undefined ? {} : { name: outputName }), dtype: "uint32", shape }],
    directDestination(dtype, count) {
      if (dtype !== "U32" || count !== words || bytes < DIRECT_MAPPED_UPLOAD_MIN_BYTES) return null;
      const mapped = context().beginMappedConstant({ dtype: "uint32", shape });
      return mapped && { ...mapped, rollback: value => (value as KernelGpuTensor).destroy() };
    },
    upload(data: Uint8Array) {
      if (checkLength && data.byteLength !== bytes) throw new Error(`${spec.name}: expected ${words} packed words`);
      return context().constant({ data: uint32Words(data), shape });
    },
  };
}
