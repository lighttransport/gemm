import type { KernelGpuTensor } from "@huggingface/kernels";
import { computeDtype, isAppleAdapter, type ComputeOptions } from "../../utils/device.ts";

export interface Flux2ConvWeights {
  weight: KernelGpuTensor;
  bias?: KernelGpuTensor | null;
  layout?: "winograd" | "packed1x1" | "tap-ic";
}

export interface Flux2GroupNormWeights {
  weight: KernelGpuTensor;
  bias: KernelGpuTensor;
}

/** Materialize small, aligned attention matrices in half precision only when the model permits it. */
export function midBlockAttention(dtype: "float16" | "float32", halfPrecisionQk: boolean, channels: number, pixels: number) {
  if (!halfPrecisionQk) return "float32";
  return dtype === "float16" && channels === 512 && pixels <= 4096 && pixels % 64 === 0 ? "float16" : "flash";
}

/** The loader stores exactly the layout consumed by the graph. */
export function convLayout(rt: ComputeOptions, inC: number, outC: number, k: number): Flux2ConvWeights["layout"] {
  if (computeDtype(rt) !== "float16") return;
  if (isAppleAdapter(rt) && inC >= 128 && outC % 4 === 0) {
    if (k === 3 && inC % 8 === 0 && outC >= 128) return "winograd";
    if (k === 1 && outC >= 64) return "packed1x1";
  }
  if (k === 3 && inC % 32 === 0 && outC % 64 === 0 && rt.device.features.has("chromium-experimental-subgroup-matrix")) {
    return "tap-ic";
  }
}

export function conv2dPlan(rt: ComputeOptions, { layout }: Flux2ConvWeights,
  inC: number, outC: number, H: number, W: number, k: number, pad: number) {
  const dims = { inC, outC, H, W };
  if (layout === "winograd") return { fuseAdd: true, args: { ...dims, mTile: 32, nTile: 8, kTile: 8 } };
  if (layout === "packed1x1") return { fuseAdd: true, args: { ...dims, mTile: 112, nTile: 16, rowPerThread: 14, kTile: 32 } };
  if (rt.device.features.has("chromium-experimental-subgroup-matrix") && computeDtype(rt) === "float16" &&
    inC % 32 === 0 && outC % 64 === 0 && ((k === 3 && pad === 1) || (k === 1 && pad === 0))) {
    const tileM = layout === "tap-ic" ? 64 : 32;
    const tileN = tileM === 64 || outC % 128 !== 0 ? 64 : 128;
    return { fuseAdd: true, args: { ...dims, k, pad, tileM, tileN, weightLayout: layout ?? "ic-tap" as const } };
  }
  const outTile = outC % 16 === 0 ? 16 : outC % 8 === 0 ? 8 : outC % 4 === 0 ? 4 : 1;
  return { fuseAdd: false, args: { ...dims, kH: k, kW: k, pad, outTile, icTile: 16 } };
}

/** All four phases have the same layout. Returning null selects nearest resize plus a plain convolution. */
export function upsamplePlan(rt: ComputeOptions, channels: number) {
  if (computeDtype(rt) !== "float16") return null;
  const apple = isAppleAdapter(rt);
  if (channels % 64 === 0 && rt.device.features.has("chromium-experimental-subgroup-matrix") && !(apple && channels >= 128)) {
    return { packed: false, args: { tileN: channels % 128 === 0 ? 128 : 64, fusedWeights: true } };
  }
  if (channels % 16 !== 0 && !(apple && channels >= 128 && channels % 4 === 0)) return null;
  if (channels < 128) return { packed: false, args: { outTile: 16, icTile: 16 } };
  return { packed: true, args: { mTile: apple ? 96 : 32, nTile: 16, rowPerThread: apple ? 12 : 4, kTile: apple ? 32 : 64 } };
}

export type Upsampler = Flux2ConvWeights | {
  phases: KernelGpuTensor[];
  args: NonNullable<ReturnType<typeof upsamplePlan>>["args"];
  bias?: KernelGpuTensor | null;
};
