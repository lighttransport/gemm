// The graph pieces ACE-Step's text encoder (Qwen3), condition encoder and denoiser share: Qwen3's
// attention (grouped heads, RMS-normalized queries and keys per head, half-split rotary positions)
// and SwiGLU MLP, with BF16 projections that widen exactly and accumulate in f32.
import type { KernelGpuTensor, KernelGraphBuilder, KernelSymbolicTensor } from "@huggingface/kernels";
import { sourceBytesToFloat32 } from "../../utils/dtypes/float.ts";
import type { ShardedSafeTensors } from "../../utils/safetensors/sharded-reader.ts";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import type { Qwen3AttentionNames } from "../text_encoders/qwen3.ts";
import { checkedWeightDtype, requireWeight } from "../../loaders/component-weights.ts";

export const aceStepOps = kernelGroup({
  matmul: "com.xenova.GgufLinear", gemm: "ai.onnx.Gemm", add: "ai.onnx.Add", mul: "ai.onnx.Mul", swish: "ai.onnx.Swish",
  rms: "co.huggingface.RMSNorm", rope: "co.huggingface.RopeApply", attention: "com.xenova.Attention",
  maskedAttention: "ai.onnx.Attention", concat: "ai.onnx.Concat", transpose: "ai.onnx.Transpose",
});
export type AceStepOps = Awaited<ReturnType<typeof aceStepOps>>;
export type Tensor = KernelGpuTensor | KernelSymbolicTensor;
export type HostTensor = { data: Float32Array; shape: number[] };
type Rotary = { cos: HostTensor; sin: HostTensor };

/** The attention settings of a Qwen3-style block. */
export interface AceStepAttentionConfig {
  readonly num_attention_heads: number;
  readonly num_key_value_heads: number;
  readonly head_dim: number;
  readonly rms_norm_eps: number;
  readonly rope_theta: number;
}

/** A BF16 tensor of the given shape, widened to f32 on the host. */
export async function readBf16AsFloat32(source: ShardedSafeTensors, name: string, shape: readonly number[]): Promise<Float32Array> {
  checkedWeightDtype(source, name, shape, ["BF16"]);
  return sourceBytesToFloat32("BF16", await source.tensorByteRange(name, 0, source.byteLength(name)));
}

/** The rotary tables `[seq, headDim / 2]` for positions `0..seq-1`, rounded as torch computes them in
 *  float32: `1 / theta ** (2j / headDim)`, times the position, then its cosine and sine. */
export function rotaryTables(seq: number, headDim: number, theta: number): Rotary {
  const half = headDim / 2, cos = new Float32Array(seq * half), sin = new Float32Array(seq * half);
  const inverse = Float32Array.from({ length: half }, (_, j) => 1 / Math.fround(Math.pow(theta, Math.fround((2 * j) / headDim))));
  for (let p = 0; p < seq; ++p) {
    for (let j = 0; j < half; ++j) {
      const angle = Math.fround(p * inverse[j]!);
      cos[p * half + j] = Math.cos(angle);
      sin[p * half + j] = Math.sin(angle);
    }
  }
  return { cos: { data: cos, shape: [seq, half] }, sin: { data: sin, shape: [seq, half] } };
}

/** The additive mask of a bidirectional sliding window: a query sees the keys at most `window`
 *  positions away, the rest get float32's lowest value, as Diffusers' `_create_4d_mask` builds it. */
export function slidingWindowMask(seq: number, window: number): HostTensor {
  const mask = new Float32Array(seq * seq);
  for (let i = 0; i < seq; ++i) {
    for (let j = 0; j < seq; ++j) if (Math.abs(i - j) > window) mask[i * seq + j] = -3.4028234663852886e38;
  }
  return { data: mask, shape: [seq, seq] };
}

/** Diffusers' `AceStepAttention` names. */
export const DIFFUSERS_ATTENTION: Qwen3AttentionNames = { q: "to_q", k: "to_k", v: "to_v", o: "to_out.0", qNorm: "norm_q", kNorm: "norm_k" };

/** Graph helpers over one component's weights: BF16 matrices are packed words, everything else f32. */
export function aceStepLayers(g: KernelGraphBuilder, k: AceStepOps, weights: Readonly<Record<string, KernelGpuTensor>>,
  c: AceStepAttentionConfig) {
  const weight = requireWeight(weights, "ACE-Step");
  /** `x W^T (+ b)` for a `[out, in]` matrix: BF16 widens exactly in the matmul; f32 runs through Gemm. */
  const linear = (name: string, x: Tensor | HostTensor, out: number, { bias = false } = {}): KernelSymbolicTensor => {
    const w = weight(`${name}.weight`), rows = x.shape[0]!, inFeatures = x.shape[1]!;
    if (w.dtype === "float32") {
      return g.op(k.gemm, { a: x, b: w.view({ shape: [out, inFeatures] }), ...(bias && { c: weight(`${name}.bias`) }) }, { attrs: { transB: 1 } }).y;
    }
    return g.op(k.matmul, { aT: x, bitsT: w, ...(bias && { bT: weight(`${name}.bias`) }) }, {
      args: { M: rows, inFeatures, outFeatures: out, format: "bf16" },
      outputs: { yT: { dtype: "float32", shape: [rows, out] } },
    }).yT;
  };
  const norm = (name: string, xT: Tensor, rows: number, dim: number): KernelSymbolicTensor =>
    g.op(k.rms, { xT, wT: weight(name) }, { args: { rows, dim, eps: c.rms_norm_eps }, outputs: { yT: { dtype: "float32", shape: [rows, dim] } } }).yT;
  const silu = (x: Tensor): KernelSymbolicTensor => g.op(k.swish, { x }, { attrs: { alpha: 1 } }).y;
  const add = (a: Tensor | HostTensor, b: Tensor | HostTensor): KernelSymbolicTensor => g.op(k.add, { a, b }).c;
  const mul = (a: Tensor | HostTensor, b: Tensor | HostTensor): KernelSymbolicTensor => g.op(k.mul, { a, b }).c;
  const hd = c.head_dim, qHeads = c.num_attention_heads, kvHeads = c.num_key_value_heads, scale = 1 / Math.sqrt(hd);

  /** A query or key projection, its per-head RMS norm, and the rotary positions when given. */
  const heads = (p: string, n: Qwen3AttentionNames, part: "q" | "k", x: Tensor, count: number, rope?: Rotary) => {
    const rows = x.shape[0]!;
    const normed = norm(`${p}.${n[part === "q" ? "qNorm" : "kNorm"]}.weight`, linear(`${p}.${n[part]}`, x, count * hd).view({ shape: [rows * count, hd] }), rows * count, hd);
    const xT = normed.view({ shape: [rows, count * hd] });
    return rope ? g.op(k.rope, { xT, cosT: rope.cos, sinT: rope.sin }, { args: { seq: rows, heads: count, headDim: hd } }).xT : xT;
  };

  return {
    weight, linear, norm, silu, add, mul,
    /** Self-attention over `x` `[seq, hidden]` with rotary positions: causal, under a sliding-window
     *  mask, or full; then the output projection. */
    selfAttention(p: string, n: Qwen3AttentionNames, x: Tensor, hidden: number, rope: Rotary,
      { causal = false, mask }: { causal?: boolean; mask?: HostTensor } = {}): KernelSymbolicTensor {
      const seq = x.shape[0]!;
      const qT = heads(p, n, "q", x, qHeads, rope), kT = heads(p, n, "k", x, kvHeads, rope), vT = linear(`${p}.${n.v}`, x, kvHeads * hd);
      // The masked attention takes heads first, `[1, heads, seq, headDim]`.
      const swap = (t: Tensor, count: number, rows: number) =>
        g.op(k.transpose, { data: t.view({ shape: [1, rows, count, hd] }) }, { attrs: { perm: [0, 2, 1, 3] } }).transposed;
      const attn = mask
        ? swap(g.op(k.maskedAttention, { q: swap(qT, qHeads, seq), k: swap(kT, kvHeads, seq), v: swap(vT, kvHeads, seq), attn_mask: mask }, {
          attrs: { q_num_heads: qHeads, kv_num_heads: kvHeads, scale, is_causal: 0 },
        }).y, seq, qHeads).view({ shape: [seq, qHeads * hd] })
        : g.op(k.attention, { qT, kT, vT }, {
          args: { seq, qHeads, kvHeads, headDim: hd, scale, causal }, outputs: { outT: { dtype: "float32", shape: [seq, qHeads * hd] } },
        }).outT;
      return linear(`${p}.${n.o}`, attn, hidden);
    },
    /** Cross-attention from `x` to `context` (no rotary positions, no mask), then the output projection. */
    crossAttention(p: string, n: Qwen3AttentionNames, x: Tensor, context: Tensor, hidden: number): KernelSymbolicTensor {
      const seq = x.shape[0]!, keySeq = context.shape[0]!;
      const attn = g.op(k.attention, {
        qT: heads(p, n, "q", x, qHeads), kT: heads(p, n, "k", context, kvHeads), vT: linear(`${p}.${n.v}`, context, kvHeads * hd),
      }, {
        args: { seq, keySeq, qHeads, kvHeads, headDim: hd, scale, causal: false }, outputs: { outT: { dtype: "float32", shape: [seq, qHeads * hd] } },
      }).outT;
      return linear(`${p}.${n.o}`, attn, hidden);
    },
    /** `down(silu(gate(x)) * up(x))`. */
    mlp(p: string, x: Tensor, hidden: number, inter: number): KernelSymbolicTensor {
      return linear(`${p}.down_proj`, mul(silu(linear(`${p}.gate_proj`, x, inter)), linear(`${p}.up_proj`, x, inter)), hidden);
    },
  };
}
export type AceStepLayers = ReturnType<typeof aceStepLayers>;

/** A pre-norm Qwen3 decoder layer: `h += attn(norm(h))`, then `h += mlp(norm(h))`. */
export function qwen3Layer(layers: AceStepLayers, p: string, n: Qwen3AttentionNames, hidden: Tensor, dim: number, inter: number,
  rope: Rotary, attention: { causal?: boolean; mask?: HostTensor }): KernelSymbolicTensor {
  const seq = hidden.shape[0]!;
  const attn = layers.selfAttention(`${p}.self_attn`, n, layers.norm(`${p}.input_layernorm.weight`, hidden, seq, dim), dim, rope, attention);
  const after = layers.add(hidden, attn);
  return layers.add(after, layers.mlp(`${p}.mlp`, layers.norm(`${p}.post_attention_layernorm.weight`, after, seq, dim), dim, inter));
}
