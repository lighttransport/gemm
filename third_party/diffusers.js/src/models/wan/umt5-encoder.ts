/** transformers' `UMT5EncoderModel` in FP32, from a GGUF in llama.cpp's `t5encoder` layout.
 *
 * Wan encodes a prompt padded to `max_sequence_length` with the padding masked, then zeroes the
 * padded rows. Masked keys contribute nothing and UMT5's positions are relative, so the prompt's
 * own tokens encode to the same rows without the padding: only they run here. Every block has its
 * own relative position bias, a `[buckets, heads]` table gathered by bucket for each query-key pair. */
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { identityGgufMap, loadKernelGgufFile, readGgufEmbeddingRows, type GgufWeights } from "../../loaders/gguf-weights.ts";
import { ggufProjections, projectionOps } from "../projections.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";

const umt5Ops = kernelGroup({
  add: "ai.onnx.Add", mul: "ai.onnx.Mul", gelu: "ai.onnx.Gelu", gather: "ai.onnx.Gather",
  transpose: "ai.onnx.Transpose", attention: "ai.onnx.Attention", rms: "co.huggingface.RMSNorm",
});

/** The entries of transformers' `UMT5Config` the encoder reads. */
export interface UMT5Config {
  vocab_size: number;
  d_model: number;
  d_kv: number;
  d_ff: number;
  num_layers: number;
  num_heads: number;
  relative_attention_num_buckets: number;
  relative_attention_max_distance: number;
  layer_norm_epsilon: number;
  feed_forward_proj: string;
  dense_act_fn: string;
}

const UMT5_EMBEDDING = "token_embd.weight";

/** The GGUF's tensors (llama.cpp's names) and their `[out, in]` shapes. */
export function umt5WeightShapes(c: UMT5Config): Record<string, readonly number[]> {
  if (c.feed_forward_proj !== "gated-gelu" || c.dense_act_fn !== "gelu_new") {
    throw new Error("UMT5 encoder requires feed_forward_proj gated-gelu with dense_act_fn gelu_new");
  }
  const inner = c.num_heads * c.d_kv;
  const out: Record<string, readonly number[]> = { [UMT5_EMBEDDING]: [c.vocab_size, c.d_model], "enc.output_norm.weight": [c.d_model] };
  for (let i = 0; i < c.num_layers; ++i) {
    const p = `enc.blk.${i}`;
    out[`${p}.attn_norm.weight`] = [c.d_model];
    for (const projection of ["q", "k", "v"]) out[`${p}.attn_${projection}.weight`] = [inner, c.d_model];
    out[`${p}.attn_o.weight`] = [c.d_model, inner];
    out[`${p}.attn_rel_b.weight`] = [c.relative_attention_num_buckets, c.num_heads];
    out[`${p}.ffn_norm.weight`] = [c.d_model];
    out[`${p}.ffn_gate.weight`] = [c.d_ff, c.d_model];
    out[`${p}.ffn_up.weight`] = [c.d_ff, c.d_model];
    out[`${p}.ffn_down.weight`] = [c.d_model, c.d_ff];
  }
  return out;
}

/** Every layer's weights as GPU packs (dense F32 for the norms and bias tables). The embedding
 *  table stays in the file: a prompt reads its rows (readUmt5Embeddings). */
export function loadUmt5Gguf(context: KernelContext, path: string, c: UMT5Config, reads?: ReadCounter): Promise<GgufWeights<KernelGpuTensor>> {
  return loadKernelGgufFile(context, path, source => {
    if (source.metadata["general.architecture"] !== "t5encoder") throw new Error("UMT5 text encoder GGUF must have t5encoder architecture");
    return identityGgufMap(source, umt5WeightShapes(c), "UMT5", { skip: new Set([UMT5_EMBEDDING]), checkWidenable: true });
  }, { reads });
}

/** The prompts' embedding rows, dequantized as read. The reader takes a prompt's rows one after
 *  another and its prompts at once, so each distinct token goes as a prompt of its own: a new
 *  prompt's rows are read together rather than a round trip apiece. */
export async function readUmt5Embeddings(path: string, c: UMT5Config, prompts: readonly Uint32Array[], reads?: ReadCounter): Promise<Float32Array[]> {
  const tokens = [...new Set(prompts.flatMap((ids) => [...ids]))];
  const rows = await readGgufEmbeddingRows(path, UMT5_EMBEDDING, c.vocab_size, c.d_model, tokens.map((id) => Uint32Array.of(id)), reads);
  const row = new Map(tokens.map((id, i) => [id, rows[i]!]));
  return prompts.map((ids) => {
    const out = new Float32Array(ids.length * c.d_model);
    ids.forEach((id, i) => out.set(row.get(id)!, i * c.d_model));
    return out;
  });
}

/** transformers' `_relative_position_bucket` for an encoder, of `key - query` for each pair,
 *  `[seq, seq]`. The logarithm is float32 as in torch: exact powers of two sit on bucket edges. */
export function umt5RelativeBuckets(seq: number, numBuckets: number, maxDistance: number): Int32Array {
  const half = numBuckets / 2, exact = half / 2, f = Math.fround;
  const scale = Math.log(maxDistance / exact);
  const bucket = (distance: number): number => distance < exact ? distance
    : Math.min(half - 1, exact + Math.trunc(f(f(f(Math.log(f(distance / exact))) / scale) * (half - exact))));
  const out = new Int32Array(seq * seq);
  for (let q = 0; q < seq; ++q) for (let k = 0; k < seq; ++k) out[q * seq + k] = (k > q ? half : 0) + bucket(Math.abs(k - q));
  return out;
}

/** `last_hidden_state` of one unpadded prompt, `[seq, d_model]`, from its embedding rows. */
export async function encodeUmt5(context: KernelContext, c: UMT5Config, { dense, quant }: GgufWeights<KernelGpuTensor>,
  embeddings: Float32Array): Promise<Float32Array> {
  const D = c.d_model, heads = c.num_heads, inner = heads * c.d_kv, seq = embeddings.length / D;
  if (!Number.isInteger(seq) || seq <= 0) throw new Error("UMT5 prompt embedding shape mismatch");
  const [ops, projections] = await Promise.all([umt5Ops(), projectionOps(dense, quant)]);
  const buckets = { data: umt5RelativeBuckets(seq, c.relative_attention_num_buckets, c.relative_attention_max_distance), shape: [seq, seq] };
  // Weight-only passes (widening, bias gathers) replay in sequence, so the layers share their temporaries.
  const graph = await compileGraph({ context, precomputeConstants: false, inputs: { embeds: { dtype: "float32", shape: [seq, D] } } }, (g, { embeds }) => {
    const shapes = umt5WeightShapes(c);
    const projection = ggufProjections(g, projections, dense, quant, { model: "UMT5" });
    const weight = (name: string) => projection.weight(name, shapes[name]);
    const project = (name: string, x: KernelSymbolicTensor) => {
      const key = `${name}.weight`, shape = shapes[key];
      if (x.shape[1] !== shape[1]) throw new Error(`${name} expected ${shape[1]} features, got ${x.shape[1]}`);
      return projection.project(key, x, shape, { bf16: x.shape[0] >= 256 });
    };
    const norm = (name: string, xT: KernelSymbolicTensor) =>
      g.op(ops.rms, { xT, wT: weight(`${name}.weight`) }, { args: { rows: seq, dim: D, eps: c.layer_norm_epsilon } }).yT;
    const headsFirst = (x: KernelSymbolicTensor) =>
      g.op(ops.transpose, { data: x.view({ shape: [1, seq, heads, c.d_kv] }) }, { attrs: { perm: [0, 2, 1, 3] } }).transposed;
    let hidden = embeds;
    for (let i = 0; i < c.num_layers; ++i) {
      const p = `enc.blk.${i}`;
      const attnIn = norm(`${p}.attn_norm`, hidden);
      // The block's bias for each pair, [seq, seq, heads], heads first as the attention mask.
      const pairBias = g.op(ops.gather, { data: weight(`${p}.attn_rel_b.weight`), indices: buckets }, { attrs: { axis: 0 } }).output;
      const bias = g.op(ops.transpose, { data: pairBias }, { attrs: { perm: [2, 0, 1] } }).transposed.view({ shape: [1, heads, seq, seq] });
      // T5 attention does not scale its scores.
      const attended = g.op(ops.attention, {
        q: headsFirst(project(`${p}.attn_q`, attnIn)), k: headsFirst(project(`${p}.attn_k`, attnIn)),
        v: headsFirst(project(`${p}.attn_v`, attnIn)), attn_mask: bias,
      }, { attrs: { q_num_heads: heads, kv_num_heads: heads, scale: 1, is_causal: 0 } }).y;
      const joined = g.op(ops.transpose, { data: attended }, { attrs: { perm: [0, 2, 1, 3] } }).transposed;
      hidden = g.op(ops.add, { a: hidden, b: project(`${p}.attn_o`, joined.view({ shape: [seq, inner] })) }).c;
      const ffnIn = norm(`${p}.ffn_norm`, hidden);
      const gate = g.op(ops.gelu, { x: project(`${p}.ffn_gate`, ffnIn) }, { attrs: { approximate: "tanh" } }).y;
      const product = g.op(ops.mul, { a: gate, b: project(`${p}.ffn_up`, ffnIn) }).c;
      hidden = g.op(ops.add, { a: hidden, b: project(`${p}.ffn_down`, product) }).c;
    }
    return { last_hidden_state: norm("enc.output_norm", hidden) };
  });
  try {
    await graph.run({ embeds: embeddings });
    return await graph.outputs.last_hidden_state.read() as Float32Array;
  } finally {
    graph.destroy();
  }
}
