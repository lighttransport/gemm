/** The Qwen3-VL decoder block, with causal attention over the full logical sequence. */
import type { KernelGpuTensor, KernelGraphBuilder, KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup, pinnedKernel } from "../../kernels/pinned-kernel.ts";
import type { MatMulBnb4 } from "../../quantizers/bnb/nf4.ts";
import { ggufProjections, projectionOps, type QuantizedProjections } from "../projections.ts";
import type { Qwen3Config } from "./qwen3.ts";

const textLayers = kernelGroup({
  add: "ai.onnx.Add", mul: "ai.onnx.Mul", rms: "co.huggingface.RMSNorm", rope: "co.huggingface.RopeApply",
  attention: "com.xenova.Attention", silu: "ai.onnx.Swish",
});

export const nf4Ops = kernelGroup({ text: textLayers, bnb4: "com.microsoft.MatMulBnb4" });

/** Only a prefix or a caller-owned GPU destination needs row copies. */
export async function textOps(dense: Readonly<Record<string, KernelGpuTensor>>, quant: QuantizedProjections,
  { bnb4, copy, prefix }: { bnb4?: MatMulBnb4; copy?: boolean; prefix?: boolean } = {}) {
  const [layers, projections, copyRows, concat] = await Promise.all([
    textLayers(),
    bnb4 ? undefined : projectionOps(dense, quant, { packedBf16: true }),
    copy || prefix ? pinnedKernel("com.xenova.StridedCopy") : undefined,
    prefix ? pinnedKernel("ai.onnx.Concat") : undefined,
  ]);
  return { ...layers, ...projections, copy: copyRows, concat, bnb4 };
}
type TextOps = Awaited<ReturnType<typeof textOps>>;

type Tensor = KernelGpuTensor | KernelSymbolicTensor;
type RotaryTable = KernelGpuTensor | { data: Float32Array; shape: number[] };
interface PrefixLayer {
  rows: number;
  record: boolean;
  storageAlignment: number;
  keys: KernelGpuTensor;
  values: KernelGpuTensor;
}

/** Widen a dense weight once per group, sharing it across the prompts that use it. */
export function textBlock(g: KernelGraphBuilder, ops: TextOps, c: Qwen3Config, weights: {
  readonly dense: Readonly<Record<string, KernelGpuTensor>>;
  readonly quant: QuantizedProjections;
}) {
  const { weight, project: projectLinear } = ggufProjections(g, ops, weights.dense, weights.quant, { model: "Qwen3-VL", cacheWeights: true });
  return (layer: number, hidden: Tensor, cosT: RotaryTable, sinT: RotaryTable, options: {
    keyLimit?: number; prefix?: PrefixLayer; features?: KernelGpuTensor; out?: KernelGpuTensor;
  }) => {
    const { keyLimit, prefix, features, out } = options;
    const seq = hidden.shape[0], h = c.hidden_size, hd = c.head_dim;
    const qHeads = c.num_attention_heads, kvHeads = c.num_key_value_heads, qWidth = qHeads * hd, kv = kvHeads * hd;
    const start = prefix && !prefix.record ? prefix.rows : 0;
    const fullSeq = start + seq;
    // Use the original row coordinates for shape-dependent reductions. The leading
    // query rows are independent of the suffix and their outputs are discarded.
    const copyRows = (x: Tensor, srcRow: number, dstRow: number, dstRows: number) => {
      const width = x.shape[1];
      return g.op(ops.copy!, { srcT: x }, {
        args: { rows: seq, srcStride: width, srcStart: srcRow * width, dstStride: width, dstStart: dstRow * width, copyCols: width },
        outputs: { dstT: { dtype: "float32", shape: [dstRows, width] } },
      }).dstT;
    };
    const fullRows = (x: Tensor) => start ? copyRows(x, 0, start, fullSeq) : x;
    const suffixRows = (x: KernelSymbolicTensor) => {
      if (!prefix || prefix.record) return x;
      const width = x.shape[1], elementOffset = start * width;
      return elementOffset * Float32Array.BYTES_PER_ELEMENT % prefix.storageAlignment === 0
        ? x.view({ elementOffset, shape: [seq, width] }) : copyRows(x, start, 0, seq);
    };
    const norm = (name: string, x: Tensor, headsPerRow: number, dim: number) => suffixRows(g.op(ops.rms,
      { xT: fullRows(x), wT: weight(name, [dim]) },
      { args: { rows: fullSeq * headsPerRow, dim, eps: c.rms_norm_eps }, outputs: { yT: { dtype: "float32" } } }).yT);
    const linear = (name: string, x: Tensor, input: number, output: number) => {
      const quant = weights.quant[name];
      // Exact GGUF matmuls have a fixed accumulation order, so they need only the suffix.
      if (quant && quant.format !== "nf4") return projectLinear(name, x, [output, input], { bf16: true });
      return suffixRows(projectLinear(name, fullRows(x), [output, input], { bf16: true }));
    };
    const p = `model.language_model.layers.${layer}`;
    const input = norm(`${p}.input_layernorm.weight`, hidden, 1, h);
    const project = (part: string, heads: number) => {
      const x = linear(`${p}.self_attn.${part}_proj.weight`, input, h, heads * hd);
      const xT = norm(`${p}.self_attn.${part}_norm.weight`, x, heads, hd);
      return g.op(ops.rope, { xT, cosT, sinT }, { args: { seq, heads, headDim: hd } }).xT;
    };
    const qT = project("q", qHeads), kT = project("k", kvHeads);
    const vT = linear(`${p}.self_attn.v_proj.weight`, input, h, kv);
    const scale = 1 / Math.sqrt(hd);
    let keys: Tensor = kT, values: Tensor = vT;
    if (prefix) {
      if (prefix.record) {
        const args = { rows: prefix.rows, srcStride: kv, srcStart: 0, dstStride: kv, dstStart: 0, copyCols: kv };
        g.op(ops.copy!, { srcT: kT }, { args, outputs: { dstT: prefix.keys } });
        g.op(ops.copy!, { srcT: vT }, { args, outputs: { dstT: prefix.values } });
      } else {
        const join = (past: Tensor, suffix: Tensor) => g.op(ops.concat!, { inputs: [past, suffix] }, { attrs: { axis: 0 } }).concat_result;
        keys = join(prefix.keys, kT);
        values = join(prefix.values, vT);
      }
    }
    const attn = suffixRows(g.op(ops.attention, { qT: fullRows(qT), kT: keys, vT: values }, {
      args: { seq: fullSeq, qHeads, kvHeads, headDim: hd, scale, causal: true, ...(keyLimit !== undefined && keyLimit < fullSeq ? { keyLimit } : {}) },
    }).outT);
    const projected = linear(`${p}.self_attn.o_proj.weight`, attn, qWidth, h);
    const afterAttn = g.op(ops.add, { a: hidden, b: projected }).c;
    const x = norm(`${p}.post_attention_layernorm.weight`, afterAttn, 1, h);
    const inter = c.intermediate_size;
    const gate = linear(`${p}.mlp.gate_proj.weight`, x, h, inter);
    const activated = g.op(ops.silu, { x: gate }, { attrs: { alpha: 1 } }).y;
    const up = linear(`${p}.mlp.up_proj.weight`, x, h, inter);
    const product = g.op(ops.mul, { a: activated, b: up }).c;
    const down = linear(`${p}.mlp.down_proj.weight`, product, inter, h);
    const destination = out ? { outputs: { c: out } } : {};
    const result = g.op(ops.add, { a: afterAttn, b: down }, features ? {} : destination).c;
    return features ? g.op(ops.add, { a: result, b: features }, destination).c : result;
  };
}
