import type { KernelContext } from "@huggingface/kernels";
import { computeDtype, type ComputeOptions } from "../../utils/device.ts";

/** What a FLUX.2 component loads and runs with. It keeps its weights on a context of its own. */
export interface Flux2Runtime extends ComputeOptions {
  /** The pipeline's context, where the tensors that pass between components live. */
  readonly context: KernelContext;
}

export interface Flux2QuantPolicyConfig {
  bits: number;
  groupSize: number;
  quantSolver?: string;
}

// The binary-LUT matmul (1-bit, group 128) reads f16; the subgroup-matrix route never takes it.
function usesBinaryLutMatmul(rt: ComputeOptions, { bits, groupSize }: Flux2QuantPolicyConfig): boolean {
  return bits === 1 && groupSize === 128 && rt.device.features.has("shader-f16");
}

export function makeFlux2TransformerLoadPolicy(rt: ComputeOptions, cfg: Flux2QuantPolicyConfig) {
  const hasF16 = rt.device.features.has("shader-f16");
  const hasSubgroupMatrix = rt.device.features.has("chromium-experimental-subgroup-matrix");
  const useBinaryLutMatmul = usesBinaryLutMatmul(rt, cfg);
  const isTernary = cfg.bits === 2 && cfg.quantSolver === "ternary";
  return {
    useF16ScaleBias: hasF16,
    useBinaryLutMatmul,
    scaleBiasLayout: hasSubgroupMatrix && !useBinaryLutMatmul && hasF16 ? "group-out" as const : "out-group" as const,
    // Ternary weights must stay packed. The dense conversion assumes an affine bias.
    useDenseF16Fallback: hasF16 && !useBinaryLutMatmul && !isTernary && !hasSubgroupMatrix,
  };
}

export function makeFlux2TransformerExecutionPolicy(rt: ComputeOptions, cfg: Flux2QuantPolicyConfig) {
  const useBinaryLutMatmul = usesBinaryLutMatmul(rt, cfg);
  const isTernary = cfg.bits === 2 && cfg.quantSolver === "ternary";
  const useSubgroupMatrix =
    !useBinaryLutMatmul &&
    rt.device.features.has("chromium-experimental-subgroup-matrix") &&
    (cfg.bits === 1 || cfg.bits === 2) &&
    cfg.groupSize === 128;
  return {
    actDtype: computeDtype(rt),
    useBinaryLutMatmul,
    useSubgroupMatrix,
    useSubgroupMatrixF16: useSubgroupMatrix && rt.device.features.has("shader-f16"),
    assumeQuantBiasFromScale: isTernary,
    // The portable tiled kernel reads ternary weights directly.
    useTernaryTiledMatmul: !useSubgroupMatrix && !useBinaryLutMatmul && isTernary,
  };
}
