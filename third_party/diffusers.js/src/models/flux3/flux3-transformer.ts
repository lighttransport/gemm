// FLUX.3 Klein's denoiser, Diffusers' Flux3Transformer2DModel, from a GGUF in Black Forest Labs'
// tensor layout (the names Diffusers' convert_flux3_transformer_checkpoint_to_diffusers renames).
//
// Three token modes share one joint sequence: the text context, the noisy image and (for editing)
// reference images. Each mode first runs its own per-mode blocks: LayerNorm, modulation, then
// parallel attention and SwiGLU feed-forward over that mode alone, added back through a gate.
// The joint single blocks then run the same over [text; image], with per-mode modulation. The
// image is modulated by the flow timestep and the text by timestep 0, each plus the embedding of
// the timestep the step jumps to (a flow map: the step-distilled checkpoint). Every modulation is
// one vector per mode, so a step's per-token work is the blocks alone. Activations are f32.
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { buildRopeTables } from "../embeddings.ts";
import { attentionScale } from "../attention.ts";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { identityGgufMap, loadKernelGgufFile, type GgufWeights } from "../../loaders/gguf-weights.ts";
import { ggufProjections, projectionOps } from "../projections.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";

/** `transformer/config.json`. */
export interface Flux3TransformerConfig {
  in_channels: number;
  cond_in_channels: number;
  num_layers: number;
  num_single_layers: number;
  attention_head_dim: number;
  num_attention_heads: number;
  joint_attention_dim: number;
  timestep_channels: number;
  mlp_ratio: number;
  axes_dims_rope: readonly number[];
  rope_theta: number;
  eps: number;
  flow_map: boolean;
}

/**
 * Diffusers' `get_timestep_embedding(t, dim, flip_sin_to_cos=True, downscale_freq_shift=0)` in
 * PyTorch's float32 arithmetic: the angles `t * freq` reach about 1000 radians, where float32
 * rounding moves them by up to ~6e-5, and every modulation vector is computed from these values.
 */
export function flux3TimestepEmbedding(timestep: number, dim: number, maxPeriod = 10000): Float32Array {
  const half = dim / 2, out = new Float32Array(dim), logPeriod = Math.fround(-Math.log(maxPeriod)), t = Math.fround(timestep);
  for (let k = 0; k < half; ++k) {
    const freq = Math.fround(Math.exp(Math.fround(Math.fround(logPeriod * k) / half)));
    const angle = Math.fround(t * freq);
    out[k] = Math.fround(Math.cos(angle));
    out[half + k] = Math.fround(Math.sin(angle));
  }
  return out;
}

/** The model was trained with image row/column positions scaled by this (Flux3PrepareLatentsStep). */
const FLUX3_IMAGE_ROPE_SCALE = 0.5;

const BLOCK_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "attn_out", "mlp_in", "mlp_out"] as const;

/** Text-to-image weights `[out, in]` (or `[n]`), by GGUF name; reference-image modes are left out. */
export function flux3TransformerWeightShapes(c: Flux3TransformerConfig): Record<string, readonly number[]> {
  const inner = c.num_attention_heads * c.attention_head_dim, mlp = Math.trunc(inner * c.mlp_ratio), hd = c.attention_head_dim;
  const shapes: Record<string, readonly number[]> = {
    "time_in.in_layer.weight": [inner, c.timestep_channels],
    "time_in.out_layer.weight": [inner, inner],
    "early_stream_modulations.image.lin.weight": [3 * inner, inner],
    "early_stream_modulations.txt.lin.weight": [3 * inner, inner],
    "single_stream_modulations.image.lin.weight": [3 * inner, inner],
    "single_stream_modulations.txt.lin.weight": [3 * inner, inner],
    "emb_in.image.weight": [inner, c.in_channels],
    "txt_in.weight": [inner, c.joint_attention_dim],
    "final_layer.image.adaLN_modulation.1.weight": [2 * inner, inner],
    "final_layer.image.linear.weight": [c.in_channels, inner],
  };
  if (c.flow_map) {
    shapes["ref_time_in.in_layer.weight"] = [inner, c.timestep_channels];
    shapes["ref_time_in.out_layer.weight"] = [inner, inner];
  }
  const block = (prefix: string) => {
    for (const name of BLOCK_PROJECTIONS) {
      shapes[`${prefix}.${name}.weight`] = name === "mlp_in" ? [2 * mlp, inner] : name === "mlp_out" ? [inner, mlp] : [inner, inner];
    }
    shapes[`${prefix}.norm.query_norm.scale`] = [hd];
    shapes[`${prefix}.norm.key_norm.scale`] = [hd];
  };
  for (let i = 0; i < c.num_layers; ++i) { block(`txt_mode_blocks.${i}`); block(`content_mode_blocks.image.${i}`); }
  for (let i = 0; i < c.num_single_layers; ++i) block(`single_blocks.${i}`);
  return shapes;
}

/** Upload the denoiser from a GGUF: quantized projections stay packed, BF16 and F32 tensors dense. */
export function loadFlux3TransformerGguf(context: KernelContext, path: string, config: Flux3TransformerConfig,
  reads?: ReadCounter): Promise<GgufWeights<KernelGpuTensor>> {
  return loadKernelGgufFile(context, path, source => identityGgufMap(source, flux3TransformerWeightShapes(config), "FLUX.3"), { reads });
}

const flux3Ops = kernelGroup({
  add: "ai.onnx.Add", concat: "ai.onnx.Concat", norm: "com.xenova.LayerNormModulate",
  attention: "com.xenova.Attention", axpy: "com.xenova.Axpy",
  swish: "ai.onnx.Swish", rope: "com.xenova.RMSNormRopeColumns",
  gate: "co.huggingface.GatedMlpActivation", euler: "com.xenova.FlowMatchEulerStep",
});
type Tensor = KernelGpuTensor | KernelSymbolicTensor | { data: Float32Array; shape: readonly number[] };

/** Compile one generation's denoiser for its prompt and image geometry. */
export async function createFlux3Transformer(context: KernelContext, c: Flux3TransformerConfig, weights: GgufWeights<KernelGpuTensor>,
  promptEmbeds: KernelGpuTensor, latentH: number, latentW: number, sample: KernelGpuTensor) {
  if (!c.flow_map) throw new Error("This FLUX.3 denoiser runs the step-distilled (flow_map) checkpoint");
  const [textSeq, width] = promptEmbeds.shape;
  if (promptEmbeds.dtype !== "float32" || promptEmbeds.shape.length !== 2 || width !== c.joint_attention_dim) {
    throw new Error("FLUX.3 prompt embedding shape or dtype mismatch");
  }
  const [ops, projections] = await Promise.all([flux3Ops(), projectionOps(weights.dense, weights.quant)]);
  const heads = c.num_attention_heads, headDim = c.attention_head_dim, inner = heads * headDim;
  const mlpInner = Math.trunc(inner * c.mlp_ratio), eps = c.eps;
  const imageSeq = latentH * latentW, totalSeq = textSeq + imageSeq;
  const shapes = flux3TransformerWeightShapes(c);
  const textIds = new Float32Array(textSeq * 4), imageIds = new Float32Array(imageSeq * 4);
  for (let row = 0; row < textSeq; ++row) textIds[row * 4 + 3] = row;
  for (let row = 0; row < imageSeq; ++row) {
    imageIds[row * 4 + 1] = Math.floor(row / latentW) * FLUX3_IMAGE_ROPE_SCALE;
    imageIds[row * 4 + 2] = (row % latentW) * FLUX3_IMAGE_ROPE_SCALE;
  }
  const jointIds = new Float32Array(totalSeq * 4);
  jointIds.set(textIds); jointIds.set(imageIds, textSeq * 4);
  const table = (ids: Float32Array, rows: number) => {
    const { cos, sin } = buildRopeTables({ ids, seqLen: rows, axesDim: c.axes_dims_rope, theta: c.rope_theta });
    const shape = [rows, headDim];
    return [{ data: cos, shape }, { data: sin, shape }] as const;
  };
  const txtRope = table(textIds, textSeq), imgRope = table(imageIds, imageSeq), jointRope = table(jointIds, totalSeq);
  const timeShape = { dtype: "float32", shape: [1, c.timestep_channels] } as const;
  const zeroTime = { data: flux3TimestepEmbedding(0, c.timestep_channels), shape: timeShape.shape };
  // Keep widened projections in reusable step scratch. Hoisting them would retain a full FP32 copy of each weight.
  const graph = await compileGraph({ context, precomputeConstants: false, inputs: {
    sigmas: { dtype: "float32", shape: [2] }, time: timeShape, target: timeShape,
  } }, (g, inputs) => {
    const { project } = ggufProjections(g, projections, weights.dense, weights.quant, { model: "FLUX.3", cacheWeights: true });
    const linear = (name: string, x: Tensor) => {
      const shape = shapes[name]!, inFeatures = shape[1];
      if (x.shape[1] !== inFeatures) throw new Error(`${name} expected ${inFeatures} features, got ${x.shape[1]}`);
      return project(name, x, shape, { bf16: x.shape[0]! >= 64, explicitOutputShape: true });
    };
    const silu = (x: Tensor) => g.op(ops.swish, { x }, { attrs: { alpha: 1 } }).y;
    const add = (a: Tensor, b: Tensor) => g.op(ops.add, { a, b }).c;
    const norm = (x: Tensor, mod: Tensor) => g.op(ops.norm, { xT: x, shiftBufT: mod, scaleBufT: mod }, {
      args: { rows: x.shape[0]!, dim: inner, eps, shiftOffset: 0, scaleOffset: inner },
    }).yT;
    const gatedAdd = (x: Tensor, y: Tensor, mod: Tensor) => g.op(ops.axpy, { xT: x, yT: y, gateT: mod }, {
      args: { count: x.shape[0]! * inner, alpha: 1, rowLength: inner, gateLayout: "column", gateOffset: 2 * inner },
    }).xT;
    const block = (p: string, x: Tensor, [cosT, sinT]: ReturnType<typeof table>) => {
      const rows = x.shape[0]!;
      const rmsRope = (srcT: Tensor, wT: KernelGpuTensor) => g.op(ops.rope, { srcT, wT, cosT, sinT }, {
        args: { seq: rows, heads, headDim, srcStride: inner, srcStart: 0, dstRowOffset: 0, eps },
        outputs: { yT: { dtype: "float32", shape: [rows, inner] } },
      }).yT;
      const qT = rmsRope(linear(`${p}.q_proj.weight`, x), weights.dense[`${p}.norm.query_norm.scale`]!);
      const kT = rmsRope(linear(`${p}.k_proj.weight`, x), weights.dense[`${p}.norm.key_norm.scale`]!);
      const vT = linear(`${p}.v_proj.weight`, x);
      const attn = g.op(ops.attention, { qT, kT, vT }, {
        args: { seq: rows, qHeads: heads, kvHeads: heads, headDim, scale: attentionScale(headDim), causal: false },
        outputs: { outT: { dtype: "float32", shape: [rows, inner] } },
      }).outT;
      const o = linear(`${p}.attn_out.weight`, attn);
      const gated = g.op(ops.gate, { xT: linear(`${p}.mlp_in.weight`, x) }, {
        args: { rows, mlpInner }, outputs: { yT: { dtype: "float32", shape: [rows, mlpInner] } },
      }).yT;
      return add(o, linear(`${p}.mlp_out.weight`, gated));
    };
    const embed = (prefix: string, x: Tensor) => linear(`${prefix}.out_layer.weight`, silu(linear(`${prefix}.in_layer.weight`, x)));
    const target = embed("ref_time_in", inputs.target);
    const image = silu(add(embed("time_in", inputs.time), target));
    const zero = silu(add(embed("time_in", zeroTime), target));
    const txtEarly = linear("early_stream_modulations.txt.lin.weight", zero);
    const txtSingle = linear("single_stream_modulations.txt.lin.weight", zero);
    const imgEarly = linear("early_stream_modulations.image.lin.weight", image);
    const imgSingle = linear("single_stream_modulations.image.lin.weight", image);
    const finalMod = linear("final_layer.image.adaLN_modulation.1.weight", image);
    let text = linear("txt_in.weight", promptEmbeds);
    let hidden = linear("emb_in.image.weight", sample);
    for (let i = 0; i < c.num_layers; ++i) {
      text = gatedAdd(text, block(`txt_mode_blocks.${i}`, norm(text, txtEarly), txtRope), txtEarly);
    }
    for (let i = 0; i < c.num_layers; ++i) {
      hidden = gatedAdd(hidden, block(`content_mode_blocks.image.${i}`, norm(hidden, imgEarly), imgRope), imgEarly);
    }
    for (let i = 0; i < c.num_single_layers; ++i) {
      const joint = g.op(ops.concat, { inputs: [norm(text, txtSingle), norm(hidden, imgSingle)] }, { attrs: { axis: 0 } }).concat_result;
      const sum = block(`single_blocks.${i}`, joint, jointRope);
      text = gatedAdd(text, sum.view({ shape: [textSeq, inner] }), txtSingle);
      hidden = gatedAdd(hidden, sum.view({ elementOffset: textSeq * inner, shape: [imageSeq, inner] }), imgSingle);
    }
    const velocity = linear("final_layer.image.linear.weight", norm(hidden, finalMod));
    return g.op(ops.euler, { sampleT: sample, velocityT: velocity, sigmasT: inputs.sigmas });
  });
  const timeEmbedding = (scheduled: number) =>
    flux3TimestepEmbedding(Math.fround(Math.fround(scheduled / 1000) * 1000), c.timestep_channels);
  return {
    step(timestep: number, target: number, sigmas: Float32Array): Promise<void> {
      return graph.run({ sigmas, time: timeEmbedding(timestep), target: timeEmbedding(target) });
    },
    dispose() { graph.destroy(); },
  };
}
