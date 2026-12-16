import type { KernelGpuTensor, KernelGraphBuilder, KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup, pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { ggufProjections, projectionOps } from "../projections.ts";
import type { GgufQuantWeight } from "../../loaders/gguf-weights.ts";
import type { LoraGpuLayers } from "../../loaders/lora-weights.ts";

const layers = kernelGroup({
  euler: "com.xenova.FlowMatchEulerStep",
  attention: "com.xenova.Attention", causal: "ai.onnx.Attention", transpose: "ai.onnx.Transpose",
  silu: "ai.onnx.Swish", siluMul: "com.xenova.SiLUMul",
  tanh: "ai.onnx.Tanh", gelu: "ai.onnx.Gelu", layerNorm: "ai.onnx.LayerNormalization",
  rms: "co.huggingface.RMSNorm", rope: "co.huggingface.RopeApply", copy: "com.xenova.StridedCopy",
  rowScale: "com.xenova.RowGroupScale", gatedAdd: "com.xenova.RowGroupGatedAdd",
});

export async function transformerOps(weights: Readonly<Record<string, KernelGpuTensor>>, quant: Readonly<Record<string, GgufQuantWeight>>,
  condition: boolean) {
  const [ops, projections, concat] = await Promise.all([
    layers(), projectionOps(weights, quant), condition ? pinnedKernel("ai.onnx.Concat") : undefined,
  ]);
  return { ...ops, ...projections, concat };
}
export type TransformerOps = Awaited<ReturnType<typeof transformerOps>>;

type Tensor = KernelGpuTensor | KernelSymbolicTensor;

export function transformerProjections(g: KernelGraphBuilder, ops: TransformerOps,
  weights: Readonly<Record<string, KernelGpuTensor>>, shapes: Readonly<Record<string, readonly number[]>>,
  quant: Readonly<Record<string, GgufQuantWeight<KernelGpuTensor>>>, lora: LoraGpuLayers) {
  const projection = ggufProjections(g, ops, weights, quant, { model: "Qwen-Image" });
  function project(name: string, x: Tensor, y?: Tensor, blockProjection = false) {
    const key = `${name}.weight`, shape = shapes[key], inFeatures = shape[1];
    if (x.shape[1] !== inFeatures) throw new Error(`${name} expected ${inFeatures} features, got ${x.shape[1]}`);
    const layers = lora[name];
    // Both BF16 routes select the same unsplit FP32 reduction for these block projections.
    let result = projection.project(key, x, shape, {
      out: layers?.length ? undefined : y, bf16: blockProjection && x.shape[0] >= 256,
    });
    layers?.forEach((layer, i) => {
      const down = g.op(ops.gemm!, { a: x, b: layer.down }, { attrs: { transB: 1 } }).y;
      result = g.op(ops.gemm!, { a: down, b: layer.up, c: result }, {
        attrs: { transB: 1, alpha: layer.scale, beta: 1 }, outputs: y && i === layers.length - 1 ? { y } : undefined,
      }).y;
    });
    return result;
  }
  return { weight: (name: string) => projection.weight(name, shapes[name]), project };
}

export function fullAttention(g: KernelGraphBuilder, ops: TransformerOps, q: Tensor, k: Tensor, v: Tensor, out: Tensor,
  start: number, rows: number, keys: number, heads: number, hd: number): void {
  const D = heads * hd;
  g.op(ops.attention, {
    qT: q.view({ elementOffset: start * D, shape: [rows, D] }), kT: k.view({ shape: [keys, D] }), vT: v.view({ shape: [keys, D] }),
  }, { args: { seq: rows, keySeq: keys, qHeads: heads, kvHeads: heads, headDim: hd, scale: 1 / Math.sqrt(hd), causal: false },
    outputs: { outT: out.view({ elementOffset: start * D, shape: [rows, D] }) } });
}

/** Attend to earlier segments and the causal part of this text segment using a heads-first additive mask. */
export function offsetCausalAttention(g: KernelGraphBuilder, ops: TransformerOps,
  q: Tensor, k: Tensor, v: Tensor, out: Tensor, mask: Tensor, start: number, rows: number, heads: number, hd: number): void {
  const D = heads * hd, keys = start + rows, attrs = { perm: [0, 2, 1, 3] };
  const headsFirst = (x: Tensor, from: number, length: number) =>
    g.op(ops.transpose, { data: x.view({ elementOffset: from * D, shape: [1, length, heads, hd] }) }, { attrs }).transposed;
  const attended = g.op(ops.causal, { q: headsFirst(q, start, rows), k: headsFirst(k, 0, keys), v: headsFirst(v, 0, keys), attn_mask: mask },
    { attrs: { q_num_heads: heads, kv_num_heads: heads, scale: 1 / Math.sqrt(hd), is_causal: 0 } }).y;
  g.op(ops.transpose, { data: attended }, { attrs, outputs: { transposed: out.view({ elementOffset: start * D, shape: [1, rows, heads, hd] }) } });
}
