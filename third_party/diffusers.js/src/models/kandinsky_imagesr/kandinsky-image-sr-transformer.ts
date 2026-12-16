// Kandinsky ImageSR 2.0's denoiser, Diffusers' `KandinskyImageSRTransformer3DModel`: Kandinsky 5's
// visual blocks with the zero-text conditioning evaluated ahead of time. For each supported timestep
// row, a block stores its six modulation vectors (`visual_modulation_table`) and what its
// cross-attention to the zero text adds (`xattn_bias_table`), so a block is LayerNorm and modulation,
// self-attention under 3-D rotary positions (per-head RMS-normalized queries and keys), a gated
// residual, the baked cross-attention row, then a GELU feed-forward and its gated residual. Only the
// output head still projects its timestep embedding.
//
// One compiled graph serves every call: each run copies the timestep's rows of the uploaded tables
// into its inputs. It reads a tile's latent mean and writes the latents the decoder reads, so the
// scaling, the 2x2 patches and the one-step correction run on the GPU with the blocks. Activations are
// f32; the projections' Q8_0 or BF16 weights widen exactly and accumulate in f32, adding their bias
// (and the GELU) in the same pass.
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor, type KernelTensorSpec } from "@huggingface/kernels";
import type { GGUFRangeReader } from "../../utils/gguf/range-reader.ts";
import { buildRopeTables } from "../embeddings.ts";
import { attentionScale } from "../attention.ts";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { identityGgufMap, loadKernelGgufFile, type GgufWeights } from "../../loaders/gguf-weights.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { readComponentWeights, requireWeight, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";

/** `transformer/config.json`. */
export interface KandinskyImageSRTransformerConfig {
  in_visual_dim: number;
  out_visual_dim: number;
  time_dim: number;
  patch_size: readonly number[];
  model_dim: number;
  ff_dim: number;
  num_visual_blocks: number;
  axes_dims: readonly number[];
  baked_timesteps: readonly number[];
  baked_latent_size: number;
}

/** Where the weights are: a GGUF file, or a Diffusers snapshot's `transformer` safetensors. */
export type KandinskyImageSRWeightSource = { readonly gguf: string } | ComponentWeightFiles;

/** The GGUF's architecture, and the metadata key holding the config it was written from. */
const GGUF_ARCHITECTURE = "kandinsky-imagesr";
const GGUF_CONFIG = `${GGUF_ARCHITECTURE}.transformer_config`;
/** nn.LayerNorm's default epsilon; the query and key RMSNorms use float32's machine epsilon. */
const LAYER_NORM_EPS = 1e-5;
const RMS_NORM_EPS = 2 ** -23;
const ROPE_THETA = 10000;

function checkConfig(c: KandinskyImageSRTransformerConfig): void {
  if (c.patch_size.length !== 3 || c.patch_size[0] !== 1 || c.axes_dims.length !== 3) {
    throw new Error("KandinskyImageSRTransformer3DModel: only single-frame patches with three rotary axes are supported");
  }
  if (c.model_dim % c.axes_dims.reduce((a, b) => a + b, 0)) throw new Error("model_dim must be a multiple of the head width sum(axes_dims)");
}

/** Every tensor `[out, in]` (or `[n]`, `[rows, n]`) by name, the same in the GGUF and the safetensors. */
export function kandinskyImageSRTransformerWeightShapes(c: KandinskyImageSRTransformerConfig): Record<string, readonly number[]> {
  checkConfig(c);
  const D = c.model_dim, rows = c.baked_timesteps.length, patch = c.patch_size[1]! * c.patch_size[2]!;
  const headDim = c.axes_dims.reduce((a, b) => a + b, 0);
  const shapes: Record<string, readonly number[]> = {
    "visual_embeddings.in_layer.weight": [D, patch * c.in_visual_dim],
    "visual_embeddings.in_layer.bias": [D],
    "time_embed_table": [rows, c.time_dim],
    "out_layer.modulation.out_layer.weight": [2 * D, c.time_dim],
    "out_layer.modulation.out_layer.bias": [2 * D],
    "out_layer.out_layer.weight": [patch * c.out_visual_dim, D],
    "out_layer.out_layer.bias": [patch * c.out_visual_dim],
  };
  for (let i = 0; i < c.num_visual_blocks; ++i) {
    const p = `visual_transformer_blocks.${i}`;
    for (const name of ["to_query", "to_key", "to_value", "out_layer"]) {
      shapes[`${p}.self_attention.${name}.weight`] = [D, D];
      shapes[`${p}.self_attention.${name}.bias`] = [D];
    }
    shapes[`${p}.self_attention.query_norm.weight`] = [headDim];
    shapes[`${p}.self_attention.key_norm.weight`] = [headDim];
    shapes[`${p}.feed_forward.in_layer.weight`] = [c.ff_dim, D];
    shapes[`${p}.feed_forward.out_layer.weight`] = [D, c.ff_dim];
    shapes[`${p}.visual_modulation_table`] = [rows, 6 * D];
    shapes[`${p}.xattn_bias_table`] = [rows, D];
  }
  return shapes;
}

/** The table row the model reads for a flow time in (0, 1): the nearest baked timestep, as Diffusers' forward picks it. */
export function kandinskyImageSRTimestepRow(c: KandinskyImageSRTransformerConfig, timestep: number): number {
  const distances = c.baked_timesteps.map((value) => Math.abs(Math.fround(timestep) - Math.fround(value)));
  return distances.indexOf(Math.min(...distances));
}

/** The GGUF's embedded config must agree with every setting of the snapshot's `transformer/config.json`. */
function checkEmbeddedConfig(source: GGUFRangeReader, c: KandinskyImageSRTransformerConfig): void {
  if (source.metadata["general.architecture"] !== GGUF_ARCHITECTURE) throw new Error("Not a Kandinsky ImageSR GGUF");
  const raw = source.metadata[GGUF_CONFIG], stored = typeof raw === "string" ? JSON.parse(raw) as Record<string, unknown> : null;
  const differs = !stored || Object.entries(c).some(([key, value]) => !key.startsWith("_") && key in stored && JSON.stringify(stored[key]) !== JSON.stringify(value));
  if (differs) throw new Error("The GGUF's transformer config does not match transformer/config.json");
}

/** Upload the denoiser: Q8_0 projections stay packed and BF16 ones stay half words, every other tensor widens to f32. */
export async function loadKandinskyImageSRTransformer(context: KernelContext, source: KandinskyImageSRWeightSource,
  config: KandinskyImageSRTransformerConfig, reads?: ReadCounter): Promise<GgufWeights<KernelGpuTensor>> {
  const shapes = kandinskyImageSRTransformerWeightShapes(config);
  if (!("gguf" in source)) {
    // A projection is a two-dimensional `.weight`; the tables and the F32 head modulation widen.
    const dense = await readComponentWeights({ ...source, reads }, "transformer", (weights) => uploadWeights(context, weights, shapes, {
      dtypes: ["BF16", "F32"], convert: (name, dtype) => dtype === "BF16" && name.endsWith(".weight") && shapes[name]!.length === 2 ? undefined : "float32",
    }));
    return { dense, quant: {} };
  }
  return loadKernelGgufFile(context, source.gguf, gguf => {
    checkEmbeddedConfig(gguf, config);
    return identityGgufMap(gguf, shapes, "Kandinsky ImageSR");
  }, { reads, halfAsFloat32: true });
}

const ops = kernelGroup({
  gemm: "ai.onnx.Gemm", matmul: "com.xenova.GgufLinear", add: "ai.onnx.Add", mul: "ai.onnx.Mul", div: "ai.onnx.Div",
  transpose: "ai.onnx.Transpose", norm: "com.xenova.LayerNormModulate", attention: "com.xenova.Attention", axpy: "com.xenova.Axpy",
  swish: "ai.onnx.Swish", rope: "com.xenova.RMSNormRopeColumns",
});
type Tensor = KernelGpuTensor | KernelSymbolicTensor;

/** One call's step: a baked timestep row, the flow time the correction uses, and the autoencoder's
 *  latent scaling factor. */
export interface KandinskyImageSRStep {
  row: number;
  timestep: number;
  scale: number;
}

/**
 * Compile the denoiser: `correct` reads a tile's latent mean `[in_visual_dim, L, L]` (`L` being
 * `baked_latent_size`) and writes the latents the decoder reads, `(z - timestep * prediction) / scale`
 * for `z = scale * mean`. The denoiser's token `y * (L / 2) + x` holds its 2x2 patch of `z` in
 * (dy, dx, channel) order, and its prediction comes back in (channel, dy, dx) order.
 */
export async function createKandinskyImageSRTransformer(context: KernelContext, c: KandinskyImageSRTransformerConfig,
  weights: GgufWeights<KernelGpuTensor>) {
  const k = await ops();
  const shapes = kandinskyImageSRTransformerWeightShapes(c);
  const [, ph, pw] = c.patch_size as [number, number, number];
  const latentH = c.baked_latent_size, latentW = c.baked_latent_size;
  if (latentH % ph || latentW % pw || latentH <= 0) throw new Error(`baked_latent_size must be a positive multiple of the ${ph}x${pw} patch`);
  if (c.in_visual_dim !== c.out_visual_dim) throw new Error("The one-step correction needs out_visual_dim equal to in_visual_dim");
  const D = c.model_dim, headDim = c.axes_dims.reduce((a, b) => a + b, 0), heads = D / headDim, blocks = c.num_visual_blocks;
  const channels = c.in_visual_dim, gridH = latentH / ph, gridW = latentW / pw, tokens = gridH * gridW, patchValues = ph * pw * channels;
  const latentShape = [channels, latentH, latentW], count = channels * latentH * latentW;
  // Rotary positions: time 0, then the patch's row and column, each axis its own band of the head.
  const ids = new Float32Array(tokens * 3);
  for (let t = 0; t < tokens; ++t) { ids[t * 3 + 1] = Math.floor(t / gridW); ids[t * 3 + 2] = t % gridW; }
  const { cos, sin } = buildRopeTables({ ids, seqLen: tokens, axesDim: c.axes_dims, theta: ROPE_THETA });
  const rope = [{ data: cos, shape: [tokens, headDim] }, { data: sin, shape: [tokens, headDim] }] as const;
  const dense = requireWeight(weights.dense, "Kandinsky ImageSR");
  /** Each table's row for a call, by graph input: the blocks' modulation and cross-attention rows, the output head's time embedding. */
  const tables: Record<string, { table: KernelGpuTensor; shape: number[] }> = {
    time: { table: dense("time_embed_table"), shape: [1, c.time_dim] },
  };
  for (let i = 0; i < blocks; ++i) {
    tables[`modulation${i}`] = { table: dense(`visual_transformer_blocks.${i}.visual_modulation_table`), shape: [6 * D] };
    tables[`bias${i}`] = { table: dense(`visual_transformer_blocks.${i}.xattn_bias_table`), shape: [D] };
  }
  const inputs: Record<string, KernelTensorSpec> = {
    mean: { dtype: "float32", shape: latentShape }, scale: { dtype: "float32", shape: [1] }, timestep: { dtype: "float32", shape: [1] },
  };
  for (const [name, { shape }] of Object.entries(tables)) inputs[name] = { dtype: "float32", shape };

  const graph = await compileGraph({ context, precomputeConstants: false, inputs }, (g, inputs) => {
    /** `x W^T + b`, with an optional exact GELU: Q8_0 and BF16 matrices in one pass, f32 ones by Gemm. */
    const linear = (name: string, x: Tensor, { bias = true, gelu = false } = {}): KernelSymbolicTensor => {
      const [out, inFeatures] = shapes[`${name}.weight`] as [number, number], rows = x.shape[0]!;
      if (x.shape[1] !== inFeatures) throw new Error(`${name} expected ${inFeatures} features, got ${x.shape[1]}`);
      const q = weights.quant[`${name}.weight`], w = q ? undefined : dense(`${name}.weight`);
      if (w && w.dtype !== "uint32") {
        if (gelu) throw new Error(`${name}: a dense GELU projection is not supported`);
        return g.op(k.gemm, { a: x, b: w.view({ shape: [out, inFeatures] }), ...(bias && { c: dense(`${name}.bias`) }) }, { attrs: { transB: 1 } }).y;
      }
      const args = q ? { format: q.format, blockOffset: q.blockOffset, exact: 1 } : { format: "bf16" as const };
      return g.op(k.matmul, { aT: x, bitsT: q?.bits ?? w!, ...(q && { scalesT: q.scales }), ...(bias && { bT: dense(`${name}.bias`) }) }, {
        args: { M: rows, inFeatures, outFeatures: out, ...args, ...(gelu && { activation: "erf" as const }) },
        outputs: { yT: { dtype: "float32", shape: [rows, out] } },
      }).yT;
    };
    /** `LayerNorm(x) * (1 + scale) + shift`, the shift and scale `D` values apart at `offset` of `table`. */
    const modulate = (x: Tensor, table: Tensor, offset: number) => g.op(k.norm, { xT: x, shiftBufT: table, scaleBufT: table }, {
      args: { rows: tokens, dim: D, eps: LAYER_NORM_EPS, shiftOffset: offset, scaleOffset: offset + D },
      outputs: { yT: { dtype: "float32", shape: [tokens, D] } },
    }).yT;
    /** `x += gate * y`, the gate at `offset` of `table`. */
    const gatedAdd = (x: Tensor, y: Tensor, table: Tensor, offset: number) => g.op(k.axpy, { xT: x, yT: y, gateT: table }, {
      args: { count: tokens * D, alpha: 1, rowLength: D, gateLayout: "column", gateOffset: offset },
    }).xT;
    const normRope = (x: Tensor, weight: KernelGpuTensor) => g.op(k.rope, { srcT: x, wT: weight, cosT: rope[0], sinT: rope[1] }, {
      args: { seq: tokens, heads, headDim, srcStride: D, srcStart: 0, dstRowOffset: 0, eps: RMS_NORM_EPS },
      outputs: { yT: { dtype: "float32", shape: [tokens, D] } },
    }).yT;

    // z = scale * mean, then its 2x2 patches as tokens.
    const z = g.op(k.mul, { a: inputs.mean!, b: inputs.scale! }).c;
    const packed = g.op(k.transpose, { data: z.view({ shape: [channels, gridH, ph, gridW, pw] }) }, { attrs: { perm: [1, 3, 2, 4, 0] } }).transposed;
    let hidden: Tensor = linear("visual_embeddings.in_layer", packed.view({ shape: [tokens, patchValues] }));
    for (let i = 0; i < blocks; ++i) {
      const p = `visual_transformer_blocks.${i}`, a = `${p}.self_attention`;
      // The row's attention shift, scale and gate, then the feed-forward's.
      const table = inputs[`modulation${i}`]!;
      const attended = modulate(hidden, table, 0);
      const attn = g.op(k.attention, {
        qT: normRope(linear(`${a}.to_query`, attended), dense(`${a}.query_norm.weight`)),
        kT: normRope(linear(`${a}.to_key`, attended), dense(`${a}.key_norm.weight`)),
        vT: linear(`${a}.to_value`, attended),
      }, {
        args: { seq: tokens, qHeads: heads, kvHeads: heads, headDim, scale: attentionScale(headDim), causal: false },
        outputs: { outT: { dtype: "float32", shape: [tokens, D] } },
      }).outT;
      hidden = gatedAdd(hidden, linear(`${a}.out_layer`, attn), table, 2 * D);
      hidden = g.op(k.add, { a: hidden, b: inputs[`bias${i}`]! }).c;
      const ff = `${p}.feed_forward`;
      const mlp = linear(`${ff}.out_layer`, linear(`${ff}.in_layer`, modulate(hidden, table, 3 * D), { bias: false, gelu: true }), { bias: false });
      hidden = gatedAdd(hidden, mlp, table, 5 * D);
    }
    const head = linear("out_layer.modulation.out_layer", g.op(k.swish, { x: inputs.time! }, { attrs: { alpha: 1 } }).y);
    const prediction = linear("out_layer.out_layer", modulate(hidden, head, 0)).view({ shape: [gridH, gridW, channels, ph, pw] });
    const delta = g.op(k.transpose, { data: prediction }, { attrs: { perm: [2, 0, 3, 1, 4] } }).transposed.view({ shape: latentShape });
    // z -= timestep * delta: a gate row as long as the latents broadcasts the timestep.
    g.op(k.axpy, { xT: z, yT: delta, gateT: inputs.timestep! }, { args: { count, alpha: -1, rowLength: count }, outputs: { xT: z } });
    return { latents: g.op(k.div, { a: z, b: inputs.scale! }).c };
  });
  return {
    /** Correct one tile at `step`: its latent mean in `mean`, the decoder's latents to `destination`
     *  (caller-owned float32 storage on this device; it may be `mean` itself). Resolves when the GPU has finished. */
    correct(mean: KernelGpuTensor, destination: KernelGpuTensor, { row, timestep, scale }: KandinskyImageSRStep): Promise<void> {
      if (!Number.isInteger(row) || row < 0 || row >= c.baked_timesteps.length) throw new Error(`timestep row ${row} is out of range`);
      if (destination.byteLength !== count * 4) throw new Error(`The latents need ${count * 4} bytes, the destination holds ${destination.byteLength}`);
      const feeds: Record<string, KernelGpuTensor | Float32Array> = {
        mean: context.fromGpuBuffer(mean.buffer, { dtype: "float32", shape: latentShape, byteOffset: mean.byteOffset }),
        scale: Float32Array.of(scale), timestep: Float32Array.of(timestep),
      };
      for (const [name, { table, shape }] of Object.entries(tables)) {
        feeds[name] = table.view({ elementOffset: row * shape.reduce((a, b) => a * b), shape });
      }
      const done = graph.run(feeds);
      const { latents } = graph.outputs;
      const encoder = context.device.createCommandEncoder();
      encoder.copyBufferToBuffer(latents.buffer, latents.byteOffset, destination.buffer, destination.byteOffset, latents.byteLength);
      context.device.queue.submit([encoder.finish()]);
      return done;
    },
    dispose(): void { graph.destroy(); },
  };
}
