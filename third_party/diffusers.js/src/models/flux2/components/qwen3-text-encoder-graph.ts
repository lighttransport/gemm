import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup } from "../../../kernels/pinned-kernel.ts";
import { attentionScale } from "../../attention.ts";
import type { Qwen3TextEncoderConfig, Qwen3TextLayerWeights } from "./qwen3-text-encoder-gpu.ts";

export const qwen3TextOps = kernelGroup({
  linear: "com.xenova.AffineMatMul", embed: "com.xenova.AffineEmbedding",
  attention: "com.xenova.Attention", axpy: "com.xenova.Axpy",
  rms: "co.huggingface.RMSNorm", rope: "co.huggingface.RopeApply",
  siluMul: "com.xenova.SiLUMul", copy: "com.xenova.StridedCopy",
});
export type Qwen3TextOps = Awaited<ReturnType<typeof qwen3TextOps>>;

export interface Qwen3TextEncoderGraphModel {
  readonly config: Qwen3TextEncoderConfig;
  readonly embedBitsT: KernelGpuTensor;
  readonly embedScaleBiasT: KernelGpuTensor;
  readonly layers: readonly Qwen3TextLayerWeights[];
  readonly hiddenLayerIndices: readonly number[];
}

function ropeTables(seq: number, headDim: number, theta: number) {
  const half = headDim / 2;
  const cos = new Float32Array(seq * half), sin = new Float32Array(seq * half);
  for (let pos = 0; pos < seq; ++pos) {
    for (let i = 0; i < half; ++i) {
      const angle = pos * (1 / Math.pow(theta, 2 * i / headDim));
      cos[pos * half + i] = Math.cos(angle);
      sin[pos * half + i] = Math.sin(angle);
    }
  }
  return { cosT: { data: cos, shape: [seq, half] }, sinT: { data: sin, shape: [seq, half] } };
}

export function compileTextEncoder(context: KernelContext, model: Qwen3TextEncoderGraphModel, ops: Qwen3TextOps, seq: number) {
  return compileGraph({ context, inputs: { ids: { dtype: "uint32", shape: [seq] }, keyLimit: { dtype: "uint32", shape: [1] } } },
    (g, { ids, keyLimit }) => ({ stack: emitTextEncoder(g, model, ops, ids, keyLimit) }));
}

/** All layers share one dynamic key limit and reuse the same per-role scratch on every replay. */
export function emitTextEncoder(g: KernelGraphBuilder, model: Qwen3TextEncoderGraphModel, ops: Qwen3TextOps,
  ids: KernelSymbolicTensor, keyLimit: KernelSymbolicTensor) {
  const { config: cfg, embedBitsT, embedScaleBiasT } = model;
  const seq = ids.shape[0], hidden = cfg.hidden_size, intermediate = cfg.intermediate_size;
  const heads = cfg.num_attention_heads, kvHeads = cfg.num_key_value_heads, headDim = cfg.head_dim;
  const qDim = heads * headDim, kvDim = kvHeads * headDim;
  const { bits, group_size: groupSize } = cfg.quantization_config;
  const fp16 = embedScaleBiasT.dtype === "float16", dtype = fp16 ? "float16" : "float32";
  const tables = ropeTables(seq, headDim, cfg.rope_theta);
  const scratch = (width: number) => g.scratch({ dtype, shape: [seq, width] });
  const hiddenT = scratch(hidden), normed = scratch(hidden), q = scratch(qDim), k = scratch(kvDim), v = scratch(kvDim);
  const qNorm = scratch(qDim), kNorm = scratch(kvDim), attended = scratch(qDim), projected = scratch(hidden);
  const gate = scratch(intermediate), up = scratch(intermediate), ff = scratch(hidden);
  const stackDim = model.hiddenLayerIndices.length * hidden, stack = scratch(stackDim);
  const scale = attentionScale(headDim);

  const linear = (aT: KernelSymbolicTensor, weights: Qwen3TextLayerWeights["qProj"], outT: KernelSymbolicTensor) => {
    // FP32 accumulation is required even when the inputs and outputs use half storage.
    g.op(ops.linear, { aT, ...weights }, { args: {
      M: seq, inFeatures: aT.shape[1], outFeatures: outT.shape[1], bits, groupSize, useF16: fp16,
      allowSubgroupMatrix: seq >= 16 && fp16 && bits === 4 && groupSize === 64,
      accumulatorDtype: "float32", strategy: "generic", scaleBiasDtype: dtype, scaleBiasLayout: "out-group",
    }, outputs: { outT } });
  };
  const rms = (xT: KernelSymbolicTensor, wT: KernelGpuTensor, yT: KernelSymbolicTensor, rows: number, dim: number) =>
    g.op(ops.rms, { xT, wT }, { args: { rows, dim, eps: cfg.rms_norm_eps }, outputs: { yT } });
  const rope = (xT: KernelSymbolicTensor, heads: number) =>
    g.op(ops.rope, { xT, ...tables }, { args: { seq, heads, headDim }, outputs: { xT } });
  const residual = (yT: KernelSymbolicTensor) =>
    g.op(ops.axpy, { xT: hiddenT, yT }, { args: { count: seq * hidden, alpha: 1 }, outputs: { xT: hiddenT } });

  g.op(ops.embed, { idsT: ids, bitsT: embedBitsT, scalesT: embedScaleBiasT },
    { args: { seq, hidden, vocab: cfg.vocab_size, bits, groupSize }, outputs: { yT: hiddenT } });
  for (const [index, layer] of model.layers.entries()) {
    rms(hiddenT, layer.inputLn, normed, seq, hidden);
    linear(normed, layer.qProj, q);
    linear(normed, layer.kProj, k);
    linear(normed, layer.vProj, v);
    rms(q, layer.qNorm, qNorm, seq * heads, headDim);
    rms(k, layer.kNorm, kNorm, seq * kvHeads, headDim);
    rope(qNorm, heads);
    rope(kNorm, kvHeads);
    g.op(ops.attention, { qT: qNorm, kT: kNorm, vT: v, keyLimitT: keyLimit }, {
      args: { seq, qHeads: heads, kvHeads, headDim, scale, causal: true }, outputs: { outT: attended },
    });
    linear(attended, layer.oProj, projected);
    residual(projected);
    rms(hiddenT, layer.postAttnLn, normed, seq, hidden);
    linear(normed, layer.gateProj, gate);
    linear(normed, layer.upProj, up);
    g.op(ops.siluMul, { gateT: gate, upT: up }, { outputs: { gateT: gate } });
    linear(gate, layer.downProj, ff);
    residual(ff);
    const slot = model.hiddenLayerIndices.indexOf(index);
    if (slot >= 0) {
      g.op(ops.copy, { srcT: hiddenT }, { args: { rows: seq, srcStride: hidden, dstStride: stackDim,
        dstStart: slot * hidden, copyCols: hidden }, outputs: { dstT: stack } });
    }
  }
  return stack;
}
