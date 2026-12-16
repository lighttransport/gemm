import type { KernelGpuTensor, KernelGraphBuilder, KernelOutputSpec, KernelSymbolicTensor } from "@huggingface/kernels";
import { pinnedKernel } from "../kernels/pinned-kernel.ts";
import type { GgufQuantWeight } from "../loaders/gguf-weights.ts";
import type { MatMulBnb4, Nf4QuantWeight } from "../quantizers/bnb/nf4.ts";

export type QuantizedProjections = Readonly<Record<string, GgufQuantWeight | Nf4QuantWeight>>;

/** GGUF can mix packed matrices, dense projections and several vector dtypes in one file. */
export async function projectionOps(dense: Readonly<Record<string, KernelGpuTensor>>, quant: QuantizedProjections,
  { packedBf16 = false } = {}) {
  const types = new Set(Object.values(dense).map(t => t.dtype));
  const bf16 = types.has("uint32"), half = types.has("float16");
  // Short sequences and LoRA updates can still use Gemm with packed weights.
  const needsGemm = !packedBf16 || half || types.has("float32");
  const [gemm, matmul, cast, widen] = await Promise.all([
    needsGemm ? pinnedKernel("ai.onnx.Gemm") : undefined,
    bf16 || Object.keys(quant).length ? pinnedKernel("com.xenova.GgufLinear") : undefined,
    half ? pinnedKernel("ai.onnx.Cast") : undefined,
    bf16 ? pinnedKernel("com.xenova.FloatWiden") : undefined,
  ]);
  return { gemm, matmul, cast, widen };
}

type ProjectionOps = Partial<Awaited<ReturnType<typeof projectionOps>>> & { bnb4?: MatMulBnb4 };

type Tensor = KernelGpuTensor | KernelSymbolicTensor;
type ProjectionInput = Tensor | { data: Float32Array; shape: readonly number[] };

/** Project through an NF4 matrix or one of three equal row groups in a fused QKV matrix.
 *  Both views borrow the original buffers. Each row spans a whole number of blocks. */
export function nf4Projection(g: KernelGraphBuilder, bnb4: MatMulBnb4, x: ProjectionInput, weight: Nf4QuantWeight,
  part?: 0 | 1 | 2, out?: Tensor | KernelOutputSpec): KernelSymbolicTensor {
  const { shape: [rows, K], blockSize } = weight;
  const N = part === undefined ? rows : rows / 3;
  let { bits, scales } = weight;
  if (part !== undefined) {
    if (!Number.isInteger(N)) throw new Error(`Cannot split ${rows} NF4 rows into three equal projections`);
    const codes = N * K / 2, blocks = N * K / blockSize;
    bits = bits.view({ elementOffset: part * codes, shape: [codes] });
    scales = scales.view({ elementOffset: part * blocks, shape: [blocks] });
  }
  return g.op(bnb4, { aT: x, bT: bits, absmaxT: scales }, {
    attrs: { K, N, block_size: blockSize, quant_type: 1 }, outputs: { yT: out ?? { dtype: "float32" } },
  }).yT;
}

/** Bind packed projections and widen dense weights within one graph. NF4 weights need `bnb4`. */
export function ggufProjections(g: KernelGraphBuilder, ops: ProjectionOps,
  weights: Readonly<Record<string, KernelGpuTensor>>, quant: QuantizedProjections,
  { model = "Projection", cacheWeights = false }: { model?: string; cacheWeights?: boolean } = {}) {
  const widened = cacheWeights ? new Map<string, Tensor>() : undefined;
  function weight(name: string, shape: readonly number[]): Tensor {
    const cached = widened?.get(name);
    if (cached) return cached;
    const tensor = weights[name];
    if (!tensor || !shape) throw new Error(`Missing ${model} weight ${name}`);
    let value: Tensor = tensor;
    if (tensor.dtype === "float16") value = g.op(ops.cast!, { input: tensor }, { attrs: { to: 1 } }).output;
    else if (tensor.dtype === "uint32") {
      const count = shape.reduce((a, b) => a * b, 1);
      value = g.op(ops.widen!, { bitsT: tensor }, { args: { count } }).yT;
    } else if (tensor.dtype !== "float32") {
      throw new Error(`${model} weight ${name} has unsupported GPU dtype ${tensor.dtype}`);
    }
    value = value.view({ shape });
    widened?.set(name, value);
    return value;
  }
  function project(name: string, x: ProjectionInput, shape: readonly number[],
    { out, bf16 = false, explicitOutputShape = false }: {
      out?: Tensor; bf16?: boolean; explicitOutputShape?: boolean;
    } = {}): KernelSymbolicTensor {
    const q = quant[name], dense = weights[name];
    if (!q && !(bf16 && dense?.dtype === "uint32")) {
      return g.op(ops.gemm!, { a: x, b: weight(name, shape) }, { attrs: { transB: 1 }, outputs: out ? { y: out } : undefined }).y;
    }
    const [outFeatures, inFeatures] = shape, M = x.shape[0]!;
    const args = { M, inFeatures, outFeatures };
    const outputs = { yT: out ?? { dtype: "float32" as const, ...(explicitOutputShape ? { shape: [M, outFeatures] } : {}) } };
    if (q?.format === "nf4") {
      if (!ops.bnb4) throw new Error(`${model} weight ${name} is NF4, which needs com.microsoft.MatMulBnb4`);
      return nf4Projection(g, ops.bnb4, x, q, undefined, outputs.yT);
    }
    if (q) {
      // `exact`: float32 accumulation in a fixed reduction order.
      return g.op(ops.matmul!, { aT: x, bitsT: q.bits, scalesT: q.scales }, {
        args: { ...args, format: q.format, blockOffset: q.blockOffset, lut: q.lut, exact: 1 }, outputs,
      }).yT;
    }
    return g.op(ops.matmul!, { aT: x, bitsT: dense }, { args: { ...args, format: "bf16" }, outputs }).yT;
  }
  return { weight, project };
}
