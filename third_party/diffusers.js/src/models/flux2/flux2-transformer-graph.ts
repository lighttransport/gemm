import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup, pinnedKernel } from "../../kernels/pinned-kernel.ts";
import type { PinnedKernelContracts } from "../../kernels/revisions.ts";
import { attentionScale } from "../attention.ts";
import { denseF16PackedTiles } from "./kernels/com.xenova/dense-f16-packed-tiles.ts";
import type { ComputeOptions } from "../../utils/device.ts";
import { makeFlux2TransformerExecutionPolicy } from "./flux2-runtime-policy.ts";

type AffineArgs = PinnedKernelContracts["com.xenova.AffineMatMul"]["args"];

const layers = kernelGroup({
  linear: "com.xenova.AffineMatMul", axpy: "com.xenova.Axpy",
  attention: "com.xenova.Attention", dense: "com.xenova.DenseMatMul",
  norm: "com.xenova.LayerNormModulate", rope: "com.xenova.RMSNormRopeColumns",
  gate: "co.huggingface.GatedMlpActivation", copy: "com.xenova.StridedCopy",
  swish: "ai.onnx.Swish", cast: "ai.onnx.Cast", identity: "ai.onnx.Identity",
  concat: "ai.onnx.Concat", matmul: "com.xenova.GgufLinear",
});

export async function denoiserOps(needsGemm: boolean) {
  const [ops, gemm] = await Promise.all([layers(), needsGemm ? pinnedKernel("ai.onnx.Gemm") : undefined]);
  return { ...ops, gemm };
}
export type FluxDenoiserOps = Awaited<ReturnType<typeof denoiserOps>>;

export interface Flux2TransformerGraphModel {
  readonly rt: ComputeOptions;
  readonly config: {
    inner_dim: number;
    num_attention_heads: number;
    attention_head_dim: number;
    mlp_inner: number;
    eps: number;
    in_channels: number;
    out_channels: number;
    ts_channels: number;
    num_layers: number;
    num_single_layers: number;
    fusedSingleOutRows: number;
    bits: number;
    groupSize: number;
    quantSolver?: string;
  };
  readonly w: Flux2TransformerGraphWeights | null;
}

export interface Flux2DenseLayer {
  weight: KernelGpuTensor;
  bias?: KernelGpuTensor | null;
  weightPackedKOutF16?: KernelGpuTensor | null;
}

interface Flux2QuantizedLinear {
  bitsT: KernelGpuTensor;
  scalesT: KernelGpuTensor;
  denseT?: KernelGpuTensor | null;
  binaryScaleOnly?: boolean;
}

interface Flux2JointBlockW {
  attn: {
    to_qkv: Flux2QuantizedLinear; add_qkv: Flux2QuantizedLinear;
    norm_q: KernelGpuTensor; norm_k: KernelGpuTensor; norm_added_q: KernelGpuTensor; norm_added_k: KernelGpuTensor;
    to_out_0: Flux2QuantizedLinear; to_add_out: Flux2QuantizedLinear;
  };
  ff: { linear_in: Flux2QuantizedLinear; linear_out: Flux2QuantizedLinear };
  ff_context: { linear_in: Flux2QuantizedLinear; linear_out: Flux2QuantizedLinear };
}

interface Flux2SingleBlockW {
  attn: { to_qkv_mlp_proj: Flux2QuantizedLinear; norm_q: KernelGpuTensor; norm_k: KernelGpuTensor; to_out: Flux2QuantizedLinear };
}

export interface Flux2TransformerGraphWeights {
  time_text_embed: { linear_1: Flux2DenseLayer; linear_2: Flux2DenseLayer };
  double_stream_modulation_img: Flux2DenseLayer;
  double_stream_modulation_txt: Flux2DenseLayer;
  single_stream_modulation: Flux2DenseLayer;
  x_embedder: Flux2DenseLayer;
  joint: Flux2JointBlockW[];
  single: Flux2SingleBlockW[];
  norm_out: Flux2DenseLayer;
  proj_out: Flux2DenseLayer;
}

export interface FluxDenoiserBuffers {
  latents: KernelGpuTensor;
  context: KernelGpuTensor;
  cosT: KernelGpuTensor;
  sinT: KernelGpuTensor;
}

export function compileDenoiser(context: KernelContext, model: Flux2TransformerGraphModel, ops: FluxDenoiserOps, buffers: FluxDenoiserBuffers) {
  return compileGraph({ context, inputs: { timestep: { dtype: "float32", shape: [1, model.config.ts_channels] } } },
    (g, { timestep }) => ({ noise: emitFlux2TransformerStep(g, model, ops, buffers, timestep) }));
}

export function emitFlux2TransformerStep(g: KernelGraphBuilder, model: Flux2TransformerGraphModel, ops: FluxDenoiserOps,
  { latents, context, cosT, sinT }: FluxDenoiserBuffers, tsEmb: KernelSymbolicTensor) {
  const { rt, config: cfg } = model;
  const w = model.w;
  if (!w) throw new Error("Flux2 transformer weights have been destroyed");
  const imageSeq = latents.shape[0], textSeq = context.shape[0];
  const totalSeq = textSeq + imageSeq;
  const inner = cfg.inner_dim;
  const heads = cfg.num_attention_heads;
  const headDim = cfg.attention_head_dim;
  const mlpInner = cfg.mlp_inner;
  const eps = cfg.eps;
  const policy = makeFlux2TransformerExecutionPolicy(rt, cfg);
  const { actDtype, useSubgroupMatrix } = policy;
  const singleMatmulSeq = useSubgroupMatrix ? Math.ceil(totalSeq / 32) * 32 : totalSeq;

  const scratch = (rows: number, width = inner, dtype: "float16" | "float32" = actDtype) =>
    g.scratch({ dtype, shape: [rows, width] });

  const gemm = (layer: Flux2DenseLayer, a: KernelSymbolicTensor, out: KernelSymbolicTensor) => {
    const inF = a.shape[1], outF = out.shape[1];
    // A weight kept as the checkpoint's BF16 pairs is read in place, into the same f32 sums.
    if (layer.weight.dtype === "uint32") {
      return g.op(ops.matmul, { aT: a, bitsT: layer.weight }, {
        args: { M: out.shape[0]!, inFeatures: inF, outFeatures: outF, format: "bf16" }, outputs: { yT: out },
      }).yT;
    }
    const wT = layer.weight.view({ shape: [outF, inF] });
    const bT = layer.bias ? layer.bias.view({ shape: [outF] }) : null;
    return g.op(ops.gemm!, { a, b: wT, ...(bT ? { c: bT } : {}) }, { outputs: { y: out },
      attrs: { alpha: 1, beta: 1, transA: 0, transB: 1 },
    }).y;
  };

  const linear = (name: string, lin: Flux2QuantizedLinear, a: KernelSymbolicTensor, out: KernelSymbolicTensor,
    aRowOffset = 0) => {
    // A projection can read a subset of the input rows or a full padded tile.
    const [M, outFeatures] = out.shape;
    const inFeatures = a.shape[1];
    const affine = (options: Partial<AffineArgs>) => g.op(ops.linear, { aT: a, bitsT: lin.bitsT, scalesT: lin.scalesT }, {
      args: { M, inFeatures, outFeatures, bits: cfg.bits, groupSize: cfg.groupSize,
        scaleBiasDtype: lin.binaryScaleOnly ? "bfloat16" : actDtype,
        scaleBiasLayout: policy.useSubgroupMatrixF16 ? "group-out" : "out-group", ...options },
      outputs: { outT: out },
    }).outT;
    if (policy.useBinaryLutMatmul) {
      if (actDtype !== "float16") throw new Error(`${name}: binary-LUT policy requires float16 activations`);
      return affine({
        useBinaryLut4: true,
        assumeBiasNegHalfScale: Boolean(lin.binaryScaleOnly),
        scaleOnly: Boolean(lin.binaryScaleOnly),
      });
    }
    if (policy.useSubgroupMatrix) {
      return affine({
        useF16: policy.useSubgroupMatrixF16, allowSubgroupMatrix: true,
        // f16 result matrices where the device has no 16x16x16 f16->f32 kernel: the steps stay within
        // the reference's float16 error, and f32 results would slow every step.
        accumulatorDtype: "float16",
        assumeTernaryBias: policy.assumeQuantBiasFromScale, aRowOffset,
      });
    }
    if (actDtype === "float16" && !policy.useTernaryTiledMatmul) {
      if (!lin.denseT) throw new Error(`${name}: dense f16 route requires a denseT weight tensor`);
      const kind = M >= 128 && inFeatures === inner && outFeatures >= inner * 3 ? "dual" : "matmul";
      const tiles = denseF16PackedTiles(kind, M);
      return g.op(ops.dense, {
        aT: a, wT: lin.denseT,
      }, { outputs: { outT: out }, args: { kind, M, inFeatures, outFeatures, ...tiles } }).outT;
    }
    // The portable path reads the packed MLX weights directly.
    const quantLayoutOk = (cfg.bits === 1 && cfg.groupSize === 128) || (cfg.bits === 2 && cfg.groupSize === 128) || (cfg.bits === 4 && cfg.groupSize === 64);
    return affine({
      allowSubgroupMatrix: M >= 16 && actDtype === "float16" && quantLayoutOk,
      useF16: actDtype === "float16",
      assumeTernaryBias: cfg.bits === 2,
      strategy: "generic", accumulatorDtype: "float32",
    });
  };

  // Full attention; the op picks its kernel.
  const attention = (q: KernelSymbolicTensor, k: KernelSymbolicTensor, v: KernelSymbolicTensor, out: KernelSymbolicTensor, seq: number): KernelSymbolicTensor =>
    g.op(ops.attention, { qT: q, kT: k, vT: v }, { outputs: { outT: out },
      args: { seq, qHeads: heads, kvHeads: heads, headDim, scale: attentionScale(headDim), causal: false },
    }).outT;

  const lnModulate = (x: KernelSymbolicTensor, y: KernelSymbolicTensor, mod: KernelSymbolicTensor, rows: number, shiftOffset: number, scaleOffset: number): KernelSymbolicTensor =>
    g.op(ops.norm, { xT: x, shiftBufT: mod, scaleBufT: mod }, { outputs: { yT: y },
      args: { rows, dim: inner, eps, shiftOffset, scaleOffset },
    }).yT;
  const gateAdd = (x: KernelSymbolicTensor, add: KernelSymbolicTensor, mod: KernelSymbolicTensor, count: number, gateOffset: number): void => {
    g.op(ops.axpy, { xT: x, yT: add, gateT: mod }, { outputs: { xT: x }, args: { count, alpha: 1, rowLength: inner, gateLayout: "column", gateOffset } });
  };
  const rmsRope = (src: KernelSymbolicTensor, wT: KernelGpuTensor, y: KernelSymbolicTensor, seq: number, srcStride: number, srcStart: number, dstRowOffset: number): KernelSymbolicTensor =>
    g.op(ops.rope, { srcT: src, wT, cosT, sinT }, { outputs: { yT: y },
      args: { seq, heads, headDim, srcStride, srcStart, dstRowOffset, eps },
    }).yT;
  const slice = (src: KernelSymbolicTensor, dst: KernelSymbolicTensor, rows: number, srcStride: number, srcStart: number, dstStride: number, copyCols: number): KernelSymbolicTensor =>
    g.op(ops.copy, { srcT: src }, { outputs: { dstT: dst },
      args: { rows, srcStride, srcStart, dstStride, dstStart: 0, copyCols },
    }).dstT;

  // The timestep embedding feeds all three modulations and the final normalization.
  const swish = (x: KernelSymbolicTensor) =>
    g.op(ops.swish, { x }, { outputs: { y: scratch(1, inner, "float32") }, attrs: { alpha: 1 } }).y;
  const h1 = swish(gemm(w.time_text_embed.linear_1, tsEmb, scratch(1, inner, "float32")));
  const temb = swish(gemm(w.time_text_embed.linear_2, h1, scratch(1, inner, "float32")));

  // Each stream needs a shift, scale and gate for attention and, in joint blocks, the MLP.
  const dblImgMod = gemm(w.double_stream_modulation_img, temb, scratch(1, inner * 6, "float32"));
  const dblTxtMod = gemm(w.double_stream_modulation_txt, temb, scratch(1, inner * 6, "float32"));
  const sglMod = gemm(w.single_stream_modulation, temb, scratch(1, inner * 3, "float32"));

  // Project the image tokens and copy the context before the joint blocks update it.
  let hs = scratch(imageSeq);
  if (actDtype === "float16" && !w.x_embedder.bias && w.x_embedder.weightPackedKOutF16) {
    const latentsF16 = g.op(ops.cast, { input: latents }, { outputs: { output: scratch(imageSeq, cfg.in_channels, "float16") },
      attrs: { to: 10 /* float16 */ },
    }).output;
    const tiles = denseF16PackedTiles("matmul", imageSeq);
    hs = g.op(ops.dense, {
      aT: latentsF16, wT: w.x_embedder.weightPackedKOutF16,
    }, { outputs: { outT: hs }, args: { kind: "matmul", M: imageSeq, inFeatures: cfg.in_channels, outFeatures: inner, ...tiles } }).outT;
  } else {
    hs = gemm(w.x_embedder, latents, hs);
  }
  const ehs = g.op(ops.identity, { input: context }, { outputs: { output: scratch(textSeq) } }).output;

  // Reuse the same buffers across all joint blocks.
  const normImg = scratch(imageSeq);
  const normTxt = scratch(textSeq);
  const qkvImg = scratch(imageSeq, inner * 3);
  const qkvTxt = scratch(textSeq, inner * 3);
  const vImg = scratch(imageSeq);
  const vTxt = scratch(textSeq);
  const qFull = scratch(totalSeq);
  const kFull = scratch(totalSeq);
  const vFull = scratch(totalSeq);
  const attnFull = scratch(totalSeq);
  const oImg = scratch(imageSeq);
  const oTxt = scratch(textSeq);
  const ffPostImg = scratch(imageSeq, mlpInner);
  const ffPostTxt = scratch(textSeq, mlpInner);
  const ffOutImg = scratch(imageSeq);
  const ffOutTxt = scratch(textSeq);
  let ffPreImg: KernelSymbolicTensor | null = null;
  let ffPreTxt: KernelSymbolicTensor | null = null;
  // Only the fallback path needs separate attention buffers.
  let attnTxtScratch: KernelSymbolicTensor | null = null;
  let attnImgScratch: KernelSymbolicTensor | null = null;

  const ffIn = (name: string, lin: Flux2QuantizedLinear, x: KernelSymbolicTensor, post: KernelSymbolicTensor,
    pre: () => KernelSymbolicTensor) => {
    const rows = post.shape[0];
    // The fused dense-f16 SwiGLU kernel replaces linear_in + SwiGlu when its layout matches.
    if (lin.denseT && actDtype === "float16") {
      const tiles = denseF16PackedTiles("swiglu", rows);
      return g.op(ops.dense, {
        aT: x, wT: lin.denseT,
      }, { outputs: { outT: post }, args: { kind: "swiglu", M: rows, inFeatures: inner, innerFeatures: mlpInner, ...tiles } }).outT;
    }
    const preT = linear(name, lin, x, pre());
    return g.op(ops.gate, { xT: preT }, { outputs: { yT: post }, args: { rows, mlpInner } }).yT;
  };

  // Modulation offsets (double-stream): [msaShift, msaScale, msaGate, mlpShift, mlpScale, mlpGate] * inner.
  const MSA_SHIFT = 0, MSA_SCALE = inner, MSA_GATE = 2 * inner, MLP_SHIFT = 3 * inner, MLP_SCALE = 4 * inner, MLP_GATE = 5 * inner;

  for (let i = 0; i < cfg.num_layers; ++i) {
    const blk = w.joint[i];
    const p = `joint.${i}`;
    const nImg = lnModulate(hs, normImg, dblImgMod, imageSeq, MSA_SHIFT, MSA_SCALE);
    const nTxt = lnModulate(ehs, normTxt, dblTxtMod, textSeq, MSA_SHIFT, MSA_SCALE);

    const qkvI = linear(`${p}.to_qkv`, blk.attn.to_qkv, nImg, qkvImg);
    const qkvT = linear(`${p}.add_qkv`, blk.attn.add_qkv, nTxt, qkvTxt);

    const qText = rmsRope(qkvT, blk.attn.norm_added_q, qFull, textSeq, inner * 3, 0, 0);
    const q = rmsRope(qkvI, blk.attn.norm_q, qText, imageSeq, inner * 3, 0, textSeq);
    const kText = rmsRope(qkvT, blk.attn.norm_added_k, kFull, textSeq, inner * 3, inner, 0);
    const k = rmsRope(qkvI, blk.attn.norm_k, kText, imageSeq, inner * 3, inner, textSeq);
    const vI = slice(qkvI, vImg, imageSeq, inner * 3, 2 * inner, inner, inner);
    const vT = slice(qkvT, vTxt, textSeq, inner * 3, 2 * inner, inner, inner);
    const v = g.op(ops.concat, { inputs: [vT, vI] }, { outputs: { concat_result: vFull }, attrs: { axis: 0 } }).concat_result;

    const attn = attention(q, k, v, attnFull, totalSeq);

    let oI: KernelSymbolicTensor;
    let oT: KernelSymbolicTensor;
    if (useSubgroupMatrix) {
      // The sgmat kernel reads the image rows straight out of [txt || img] via aRowOffset.
      oI = linear(`${p}.to_out_0`, blk.attn.to_out_0, attn, oImg, textSeq);
      oT = linear(`${p}.to_add_out`, blk.attn.to_add_out, attn, oTxt);
    } else {
      // Row-block splits: srcStart is a per-row element offset, so textSeq*inner shifts the whole read window.
      attnTxtScratch ??= scratch(textSeq);
      attnImgScratch ??= scratch(imageSeq);
      const attnTxt = slice(attn, attnTxtScratch, textSeq, inner, 0, inner, inner);
      const attnImg = slice(attn, attnImgScratch, imageSeq, inner, textSeq * inner, inner, inner);
      oI = linear(`${p}.to_out_0`, blk.attn.to_out_0, attnImg, oImg);
      oT = linear(`${p}.to_add_out`, blk.attn.to_add_out, attnTxt, oTxt);
    }
    gateAdd(hs, oI, dblImgMod, imageSeq * inner, MSA_GATE);
    gateAdd(ehs, oT, dblTxtMod, textSeq * inner, MSA_GATE);

    const fImg = lnModulate(hs, normImg, dblImgMod, imageSeq, MLP_SHIFT, MLP_SCALE);
    const fTxt = lnModulate(ehs, normTxt, dblTxtMod, textSeq, MLP_SHIFT, MLP_SCALE);

    const postImg = ffIn(`${p}.ff.in`, blk.ff.linear_in, fImg, ffPostImg, () => (ffPreImg ??= scratch(imageSeq, mlpInner * 2)));
    const postTxt = ffIn(`${p}.ff_ctx.in`, blk.ff_context.linear_in, fTxt, ffPostTxt, () => (ffPreTxt ??= scratch(textSeq, mlpInner * 2)));
    const outI = linear(`${p}.ff.out`, blk.ff.linear_out, postImg, ffOutImg);
    const outT2 = linear(`${p}.ff_ctx.out`, blk.ff_context.linear_out, postTxt, ffOutTxt);
    gateAdd(hs, outI, dblImgMod, imageSeq * inner, MLP_GATE);
    gateAdd(ehs, outT2, dblTxtMod, textSeq * inner, MLP_GATE);
  }

  // Single-stream blocks attend over text followed by image tokens.
  const combined = g.op(ops.concat, {
    inputs: [ehs, hs] }, { outputs: { concat_result: scratch(totalSeq) }, attrs: { axis: 0 } }).concat_result;
  const sNorm = scratch(singleMatmulSeq);
  // The matmuls read whole padded tiles; the row ops write the first totalSeq rows of each padded tensor.
  const sNormRows = singleMatmulSeq === totalSeq ? sNorm : sNorm.view({ shape: [totalSeq, inner] });
  const sFused = scratch(singleMatmulSeq, cfg.fusedSingleOutRows);
  const sV = scratch(totalSeq);
  const sQ = scratch(totalSeq);
  const sK = scratch(totalSeq);
  const sAttn = scratch(totalSeq);
  const catCols = inner + mlpInner;
  const sCat = scratch(singleMatmulSeq, catCols);
  // The gate writes its MLP columns of the concat rows directly; a padded sCat is viewed at totalSeq rows.
  const sCatRows = singleMatmulSeq === totalSeq ? sCat : sCat.view({ shape: [totalSeq, catCols] });
  const sOut = scratch(singleMatmulSeq);

  for (let i = 0; i < cfg.num_single_layers; ++i) {
    const blk = w.single[i];
    const p = `single.${i}`;
    lnModulate(combined, sNormRows, sglMod, totalSeq, MSA_SHIFT, MSA_SCALE);
    const fused = linear(`${p}.qkv_mlp`, blk.attn.to_qkv_mlp_proj, sNorm, sFused);
    const v = slice(fused, sV, totalSeq, cfg.fusedSingleOutRows, 2 * inner, inner, inner);
    const q = rmsRope(fused, blk.attn.norm_q, sQ, totalSeq, cfg.fusedSingleOutRows, 0, 0);
    const k = rmsRope(fused, blk.attn.norm_k, sK, totalSeq, cfg.fusedSingleOutRows, inner, 0);
    const attn = attention(q, k, v, sAttn, totalSeq);
    // [attn | mlp] without a concat pass: the gate writes columns [inner, catCols), the attention output
    // is copied into columns [0, inner).
    g.op(ops.gate, { xT: fused }, { outputs: { yT: sCatRows },
      args: { rows: totalSeq, srcStride: cfg.fusedSingleOutRows, srcStart: 3 * inner, mlpInner, dstStride: catCols, dstStart: inner },
    });
    const cat = slice(attn, sCat, totalSeq, inner, 0, catCols, inner);
    const out = linear(`${p}.to_out`, blk.attn.to_out, cat, sOut);
    gateAdd(combined, out, sglMod, totalSeq * inner, MSA_GATE);
  }

  // Normalize and project only the image rows.
  const imageOnly = slice(combined, scratch(imageSeq), imageSeq, inner, textSeq * inner, inner, inner);
  const adaProj = gemm(w.norm_out, temb, scratch(1, 2 * inner, "float32"));
  // AdaLN-continuous packs [scale | shift]: scaleOffset 0, shiftOffset dim.
  const finalNormed = lnModulate(imageOnly, scratch(imageSeq, inner, "float32"), adaProj, imageSeq, inner, 0);
  return gemm(w.proj_out, finalNormed, scratch(imageSeq, cfg.out_channels, "float32"));
}
