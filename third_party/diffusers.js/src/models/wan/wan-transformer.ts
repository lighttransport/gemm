/** Diffusers' `WanTransformer3DModel` (text-to-video).
 *
 * Video latents `[C, F, H, W]` become one token per `patch_size` cell. Each block runs
 * self-attention under 3-D rotary positions, cross-attention to the projected prompt (all
 * `max_sequence_length` rows: Wan does not mask the zeroed padding), and a GELU feed-forward,
 * each modulated by the timestep through the block's `scale_shift_table`. The timestep's
 * embeddings and the prompt's projection are computed ahead of the steps (`prepare`); a step
 * then takes its modulation rows and the prompt it conditions on as inputs, so one compiled
 * graph serves the conditional and unconditional passes.
 *
 * Arithmetic is float32 unless the steps' linear layers were loaded as float16 (`wanStepLinear`):
 * those layers and the attention between them then run on half tensors. The sums into the token
 * stream, the norms that read it and the modulation are float32, as in Diffusers
 * (`hidden_states.float()`, `FP32LayerNorm`), which rounds the stream to half between them; here
 * it stays float32.
 *
 * With Diffusers' first-block cache (`threshold`), a pass runs block 0 and compares what it added
 * to the tokens with what it added in that prompt's last full pass; when the two are close the
 * other blocks are skipped, and what they added in that full pass is added again.
 *
 * Active LoRA layers stay unfused: an adapted linear adds each layer's low-rank update to its
 * output before any activation, as PEFT's forward does. */
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraph, type KernelGraphBuilder, type KernelSymbolicTensor,
  type KernelTensorSpec } from "@huggingface/kernels";
import type { ShardedSafeTensors } from "../../utils/safetensors/sharded-reader.ts";
import { kernelGroup, pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { requireWeight } from "../../loaders/component-weights.ts";

const layers = kernelGroup({
  add: "ai.onnx.Add", gelu: "ai.onnx.Gelu",
  gemm: "ai.onnx.Gemm", transpose: "ai.onnx.Transpose", layerNorm: "ai.onnx.LayerNormalization",
  rms: "co.huggingface.RMSNorm", rope: "co.huggingface.RopeApply", attention: "com.xenova.Attention",
  gatedAdd: "com.xenova.RowGroupGatedAdd", silu: "ai.onnx.Swish",
  modulate: "com.xenova.LayerNormModulate",
});
const cacheOps = kernelGroup({
  copy: "com.xenova.StridedCopy", sub: "ai.onnx.Sub", reduceL1: "ai.onnx.ReduceL1",
});
async function wanOps(dtype: "float16" | "float32", packed: boolean) {
  const [ops, cast, matmul] = await Promise.all([
    layers(),
    dtype === "float16" ? pinnedKernel("ai.onnx.Cast") : undefined,
    packed ? pinnedKernel("com.xenova.GgufLinear") : undefined,
  ]);
  return { ...ops, cast, matmul };
}
type WanOps = Awaited<ReturnType<typeof wanOps>>;

/** `transformer/config.json`. */
export interface WanTransformerConfig {
  patch_size: readonly [number, number, number];
  num_attention_heads: number;
  attention_head_dim: number;
  in_channels: number;
  out_channels: number;
  text_dim: number;
  freq_dim: number;
  ffn_dim: number;
  num_layers: number;
  cross_attn_norm: boolean;
  qk_norm: string | null;
  eps: number;
  image_dim: number | null;
  added_kv_proj_dim: number | null;
}

/** A weight or bias of a linear layer the steps run: what `dtype: "float16"` loads as float16. */
export const wanStepLinear = (name: string): boolean => !name.startsWith("condition_embedder.") && !name.includes("norm") && /\.(weight|bias)$/.test(name);

/** The denoiser's weights on the device: f32 or f16 tensors, and half-precision matrices as packed words of `half`. */
export interface WanTransformerWeights {
  readonly weights: Record<string, KernelGpuTensor>;
  readonly half: "f16" | "bf16" | undefined;
}

/** The denoiser's weights, saved in half precision with some tensors F32 as Diffusers' `fp16` variants
 *  are (the modules a model keeps in fp32). Half-precision matrices stay packed words, which the matrix
 *  products read as `half`; half-precision vectors and every F32 tensor upload as f32. With `dtype`
 *  float16 the steps' linear layers (`wanStepLinear`) upload as float16 instead, whatever they were saved as. */
export async function loadWanTransformerWeights(context: KernelContext, source: ShardedSafeTensors, config: WanTransformerConfig,
  dtype: "float32" | "float16"): Promise<WanTransformerWeights> {
  const shapes = wanTransformerWeightShapes(config);
  let half = undefined as "F16" | "BF16" | undefined;
  const weights = await uploadWeights(context, source, shapes, { dtypes: ["F16", "BF16", "F32"], convert: (name, saved) => {
    if (dtype === "float16" && wanStepLinear(name)) return "float16";
    if (saved === "F32" || shapes[name]!.length < 2) return "float32";
    if (half && half !== saved) throw new Error("A component's half-precision weights must all be F16 or all BF16");
    half = saved;
    return undefined;
  } });
  return { weights, half: half && (half === "F16" ? "f16" : "bf16") };
}

/** One active LoRA layer of a linear, on the device in the precision that linear computes in:
 *  `y += scale * up(down(x)) + biasScale * bias`. */
export interface WanTransformerLoraLayer {
  /** `[rank, inFeatures]`. */
  readonly down: KernelGpuTensor;
  /** `[outFeatures, rank]`. */
  readonly up: KernelGpuTensor;
  /** `[outFeatures]`. */
  readonly bias?: KernelGpuTensor;
  readonly scale: number;
  readonly biasScale: number;
}

/** Active LoRA layers keyed by the linear they adapt (`blocks.0.attn1.to_q`). */
export type WanTransformerLora = Readonly<Record<string, readonly WanTransformerLoraLayer[]>>;

export function wanTransformerWeightShapes(c: WanTransformerConfig): Record<string, readonly number[]> {
  if (c.image_dim !== null || c.added_kv_proj_dim !== null || c.qk_norm !== "rms_norm_across_heads") {
    throw new Error("WanTransformer3DModel: only the text-to-video configuration (no image conditioning, rms_norm_across_heads) is supported");
  }
  const d = c.num_attention_heads * c.attention_head_dim, patch = c.patch_size[0] * c.patch_size[1] * c.patch_size[2];
  const out: Record<string, readonly number[]> = { "patch_embedding.weight": [d, c.in_channels, ...c.patch_size], "scale_shift_table": [1, 2, d] };
  const linear = (name: string, to: number, from: number): void => { out[`${name}.weight`] = [to, from]; out[`${name}.bias`] = [to]; };
  out["patch_embedding.bias"] = [d];
  linear("condition_embedder.time_embedder.linear_1", d, c.freq_dim);
  linear("condition_embedder.time_embedder.linear_2", d, d);
  linear("condition_embedder.time_proj", 6 * d, d);
  linear("condition_embedder.text_embedder.linear_1", d, c.text_dim);
  linear("condition_embedder.text_embedder.linear_2", d, d);
  linear("proj_out", c.out_channels * patch, d);
  for (let i = 0; i < c.num_layers; ++i) {
    const p = `blocks.${i}`;
    out[`${p}.scale_shift_table`] = [1, 6, d];
    for (const attn of ["attn1", "attn2"]) {
      for (const projection of ["to_q", "to_k", "to_v", "to_out.0"]) linear(`${p}.${attn}.${projection}`, d, d);
      out[`${p}.${attn}.norm_q.weight`] = [d];
      out[`${p}.${attn}.norm_k.weight`] = [d];
    }
    if (c.cross_attn_norm) { out[`${p}.norm2.weight`] = [d]; out[`${p}.norm2.bias`] = [d]; }
    linear(`${p}.ffn.net.0.proj`, c.ffn_dim, d);
    linear(`${p}.ffn.net.2`, d, c.ffn_dim);
  }
  return out;
}

/** Diffusers' `get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=0)`, in float32 as torch computes it. */
export function wanTimeEmbedding(timestep: number, dim: number): Float32Array {
  const half = dim / 2, f = Math.fround, scale = f(-Math.log(10000)), out = new Float32Array(dim);
  for (let j = 0; j < half; ++j) {
    const angle = f(timestep * f(Math.exp(f(f(scale * j) / half))));
    out[j] = Math.cos(angle);
    out[half + j] = Math.sin(angle);
  }
  return out;
}

/** `WanRotaryPosEmbed` as one cos and one sin per rotated pair, `[frames * height * width, headDim / 2]`:
 *  a head's lanes are split between the frame, row and column of the token, angles in float64. */
export function wanRopeTables(frames: number, height: number, width: number, headDim: number): { cos: Float32Array; sin: Float32Array } {
  const spatial = 2 * Math.floor(headDim / 6), dims = [headDim - 2 * spatial, spatial, spatial], pairs = headDim / 2;
  const cos = new Float32Array(frames * height * width * pairs), sin = new Float32Array(cos.length);
  let at = 0;
  for (let f = 0; f < frames; ++f) for (let h = 0; h < height; ++h) for (let w = 0; w < width; ++w) {
    [f, h, w].forEach((position, axis) => {
      for (let j = 0; j < dims[axis]! / 2; ++j, ++at) {
        const angle = position * (1 / Math.pow(10000, 2 * j / dims[axis]!));
        cos[at] = Math.cos(angle);
        sin[at] = Math.sin(angle);
      }
    });
  }
  return { cos, sin };
}

type StepPart = "step" | "head" | "tail" | "skip";

export class WanTransformer {
  readonly #context: KernelContext;
  readonly #config: WanTransformerConfig;
  readonly #weights: Record<string, KernelGpuTensor>;
  readonly #half: "f16" | "bf16" | undefined;
  readonly #lora: WanTransformerLora;
  readonly #frames: number;
  readonly #height: number;
  readonly #width: number;
  readonly #rope: { cos: KernelGpuTensor; sin: KernelGpuTensor };
  /** A step's graph, or its parts under the first-block cache, compiled on first use. */
  readonly #graphs: Partial<Record<StepPart, KernelGraph>> = {};
  /** Per prompt: its projection `[rows, dim]`. */
  #contexts: Float32Array[] = [];
  #contextRows = 0;
  /** Per timestep: every block's six modulation rows, then the output's shift and scale. */
  readonly #modulation = new Map<number, Float32Array>();
  /** The first-block cache, `[tokens, dim]` each: block 0's output and what it added (`residual`) in
   *  the running pass; and what block 0 (`previous`) and the other blocks (`tail`) added in the
   *  prompt's last full pass, which `prompts` keeps per prompt with `previous`'s absolute sum. */
  readonly #cache: { readonly threshold: number; readonly head: KernelGpuTensor; readonly residual: KernelGpuTensor; readonly previous: KernelGpuTensor;
    readonly tail: KernelGpuTensor; readonly prompts: ({ readonly previous: KernelGpuTensor; readonly tail: KernelGpuTensor; size: number } | undefined)[] } | undefined;

  /** `frames`, `height`, `width`: the latent video's size. `threshold`: Diffusers' `FirstBlockCacheConfig.threshold`, for its
   *  first-block cache. `lora`: the active LoRA layers, each checked against the linear it adapts. */
  constructor(context: KernelContext, config: WanTransformerConfig, { weights, half }: WanTransformerWeights, frames: number, height: number, width: number,
    { threshold, lora = {} }: { threshold?: number; lora?: WanTransformerLora } = {}) {
    const [pt, ph, pw] = config.patch_size;
    if (frames % pt || height % ph || width % pw || config.attention_head_dim % 2) throw new Error("Wan latent size must be a multiple of the patch size");
    this.#context = context;
    this.#config = config;
    this.#weights = weights;
    this.#half = half;
    this.#lora = lora;
    this.#frames = frames / pt;
    this.#height = height / ph;
    this.#width = width / pw;
    const shape = [this.#tokens, config.attention_head_dim / 2];
    const { cos, sin } = wanRopeTables(this.#frames, this.#height, this.#width, config.attention_head_dim);
    this.#rope = { cos: context.constant({ shape, data: cos }), sin: context.constant({ shape, data: sin }) };
    this.#cache = threshold === undefined ? undefined : { threshold, head: this.#stream(), residual: this.#stream(), previous: this.#stream(),
      tail: this.#stream(), prompts: [] };
  }

  get #tokens(): number { return this.#frames * this.#height * this.#width; }
  get #dim(): number { return this.#config.num_attention_heads * this.#config.attention_head_dim; }
  get #stepDtype(): "float32" | "float16" { return this.#weights["proj_out.weight"]?.dtype === "float16" ? "float16" : "float32"; }
  #stream(): KernelGpuTensor { return this.#context.zeros({ dtype: "float32", shape: [this.#tokens, this.#dim] }); }

  dispose(): void {
    for (const graph of Object.values(this.#graphs)) graph?.destroy();
    const cache = this.#cache;
    for (const tensor of [this.#rope.cos, this.#rope.sin, ...cache ? [cache.head, cache.residual, cache.previous, cache.tail,
      ...cache.prompts.flatMap((kept) => kept ? [kept.previous, kept.tail] : [])] : []]) tensor.destroy();
  }

  /** Compile on this transformer's context. Weight-only passes replay with each run, so the lifetime planner reuses their buffers. */
  #compile(inputs: Record<string, KernelTensorSpec>,
    build: (g: KernelGraphBuilder, inputs: Record<string, KernelSymbolicTensor>) => Record<string, KernelSymbolicTensor>): Promise<KernelGraph> {
    return compileGraph({ context: this.#context, precomputeConstants: false, inputs }, build);
  }

  /** Project each prompt's embeddings (`[rows, text_dim]`, the same rows for every prompt) and
   *  compute the modulation of every scheduled timestep. */
  async prepare(promptEmbeds: readonly Float32Array[], timesteps: ArrayLike<number>): Promise<void> {
    const c = this.#config, D = this.#dim;
    const rows = promptEmbeds[0]!.length / c.text_dim;
    if (!Number.isInteger(rows) || rows <= 0 || promptEmbeds.some((embeds) => embeds.length !== rows * c.text_dim)) {
      throw new Error("Wan prompt embeddings must all be [rows, text_dim]");
    }
    const ops = await wanOps(this.#stepDtype, !!this.#half), graphs: KernelGraph[] = [];
    try {
      const text = await this.#compile({ prompt_embeds: { dtype: "float32", shape: [rows, c.text_dim] } }, (g, { prompt_embeds }) => {
        const { gemm } = this.#layers(g, ops);
        return { context: gemm("condition_embedder.text_embedder.linear_2", gemm("condition_embedder.text_embedder.linear_1", prompt_embeds, "tanh")) };
      });
      graphs.push(text);
      this.#contexts = [];
      for (const embeds of promptEmbeds) {
        const [, context] = await Promise.all([text.run({ prompt_embeds: embeds }), text.outputs.context.read()]);
        this.#contexts.push(context as Float32Array);
      }
      this.#contextRows = rows;
      const pending = [...new Set(Array.from(timesteps))].filter((step) => !this.#modulation.has(step));
      if (pending.length === 0) return;

      const projectionWidth = 6 * D;
      const { maxBufferSize, maxStorageBufferBindingSize } = this.#context.device.limits;
      const rowBytes = Float32Array.BYTES_PER_ELEMENT * Math.max(c.freq_dim, projectionWidth);
      const maxRows = Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / rowBytes);
      // Preserve the per-row rounding used by the float16 denoiser.
      const timeRows = this.#stepDtype === "float16" ? 1 : Math.max(1, Math.min(pending.length, maxRows));
      const time = await this.#compile({ time_embed: { dtype: "float32", shape: [timeRows, c.freq_dim] } }, (g, { time_embed }) => {
        const { gemm } = this.#layers(g, ops);
        const silu = (x: KernelSymbolicTensor) => g.op(ops.silu, { x }, { attrs: { alpha: 1 } }).y;
        const temb = gemm("condition_embedder.time_embedder.linear_2", silu(gemm("condition_embedder.time_embedder.linear_1", time_embed)));
        return { temb, timestep_proj: gemm("condition_embedder.time_proj", silu(temb)) };
      });
      graphs.push(time);
      const table = async (name: string): Promise<Float32Array> => await this.#weights[name]!.read() as Float32Array;
      const tables = await Promise.all(Array.from({ length: c.num_layers }, (_, i) => table(`blocks.${i}.scale_shift_table`)));
      const outTable = await table("scale_shift_table");
      const embeddings = new Float32Array(timeRows * c.freq_dim);
      const outputOffset = c.num_layers * projectionWidth;
      for (let start = 0; start < pending.length; start += timeRows) {
        const count = Math.min(timeRows, pending.length - start);
        for (let row = 0; row < count; ++row) embeddings.set(wanTimeEmbedding(pending[start + row]!, c.freq_dim), row * c.freq_dim);
        const [, temb, projected] = await Promise.all([time.run({ time_embed: embeddings }),
          time.outputs.temb.read(), time.outputs.timestep_proj.read()]) as [void, Float32Array, Float32Array];
        for (let row = 0; row < count; ++row) {
          // `scale_shift_table + temb`, in float32 as torch adds them.
          const modulation = new Float32Array(outputOffset + 2 * D);
          const projectedRow = projected.subarray(row * projectionWidth, (row + 1) * projectionWidth);
          const timeRow = temb.subarray(row * D, (row + 1) * D);
          tables.forEach((table, layer) => {
            const offset = layer * projectionWidth;
            for (let j = 0; j < projectionWidth; ++j) modulation[offset + j] = table[j]! + projectedRow[j]!;
          });
          for (let j = 0; j < 2 * D; ++j) modulation[outputOffset + j] = outTable[j]! + timeRow[j % D]!;
          this.#modulation.set(pending[start + row]!, modulation);
        }
      }
    } finally {
      for (const graph of graphs) graph.destroy();
    }
  }

  /** The flow prediction for `latents` (`[C, F, H, W]`) at `timestep`, conditioned on prompt `prompt` of `prepare`. */
  async forward(latents: Float32Array, timestep: number, prompt: number): Promise<Float32Array> {
    const c = this.#config, [pt, ph, pw] = c.patch_size;
    const context = this.#contexts[prompt], modulation = this.#modulation.get(timestep);
    if (!context || !modulation) throw new Error("WanTransformer.prepare has not seen this prompt or timestep");
    if (latents.length !== c.in_channels * this.#tokens * pt * ph * pw) throw new Error("Wan latent shape mismatch");
    const cache = this.#cache;
    const run = async (part: StepPart, feeds: Record<string, Float32Array>): Promise<KernelGraph> => {
      const graph = this.#graphs[part] ??= await this.#compileStep(part);
      void graph.run(feeds);
      return graph;
    };
    let graph;
    if (!cache) graph = await run("step", { latents, context, modulation });
    else {
      const copy = (src: KernelGpuTensor, dst: KernelGpuTensor): void => {
        const encoder = this.#context.device.createCommandEncoder();
        encoder.copyBufferToBuffer(src.buffer, src.byteOffset, dst.buffer, dst.byteOffset, src.byteLength);
        this.#context.device.queue.submit([encoder.finish()]);
      };
      const last = cache.prompts[prompt];
      if (last) copy(last.previous, cache.previous);
      const head = await run("head", { latents, context, modulation });
      const sum = async (name: string): Promise<number> => (await head.outputs[name].read() as Float32Array).reduce((total, row) => total + row, 0);
      // Diffusers: absmean(residual - previous) / absmean(previous) > threshold runs the other blocks.
      if (!last || await sum("change") / last.size > cache.threshold) {
        const kept = cache.prompts[prompt] ??= { previous: this.#stream(), tail: this.#stream(), size: 0 };
        copy(cache.residual, kept.previous);
        kept.size = await sum("size");
        graph = await run("tail", { context, modulation });
        copy(cache.tail, kept.tail);
      } else {
        copy(last.tail, cache.tail);
        graph = await run("skip", { modulation });
      }
    }
    return await graph.outputs.noise_pred.read() as Float32Array;
  }

  /** What a graph needs of the weights: each by name, and the linear layer (weight, bias, an optional
   *  tanh GELU and the active LoRA layers' updates). */
  #layers(g: KernelGraphBuilder, ops: WanOps) {
    const shapes = wanTransformerWeightShapes(this.#config);
    const scratch = (dtype: KernelTensorSpec["dtype"], shape: readonly number[]): KernelSymbolicTensor => g.scratch({ dtype, shape });
    const weight = requireWeight(this.#weights, "Wan transformer");
    const cast = (x: KernelSymbolicTensor, dtype: "float32" | "float16"): KernelSymbolicTensor =>
      x.dtype === dtype ? x : g.op(ops.cast!, { input: x }, { attrs: { to: dtype === "float16" ? 10 : 1 } }).output;
    const gemm = (name: string, x: KernelSymbolicTensor, activation?: "tanh"): KernelSymbolicTensor => {
      const [out, ...rest] = shapes[`${name}.weight`]!, input = rest.reduce((a, b) => a * b, 1), rows = x.shape[0]!;
      if (x.shape[1] !== input) throw new Error(`${name} expected ${input} features, got ${x.shape[1]}`);
      const matrix = weight(`${name}.weight`);
      // The active LoRA layers' updates, summed.
      const update = (this.#lora[name] ?? []).map((layer) => {
        const lora = layer.down.dtype as "float32" | "float16";
        const down = g.op(ops.gemm, { a: cast(x, lora), b: layer.down }, { attrs: { transB: 1 }, outputs: { y: scratch(lora, [rows, layer.down.shape[0]!]) } }).y;
        return g.op(ops.gemm, { a: down, b: layer.up, c: layer.bias }, { attrs: { transB: 1, alpha: layer.scale, ...(layer.bias ? { beta: layer.biasScale } : {}) },
          outputs: { y: scratch(lora, [rows, out!]) } }).y;
      }).reduce<KernelSymbolicTensor | undefined>((sum, term) => sum ? g.op(ops.add, { a: sum, b: term }).c : term, undefined);
      if (matrix.dtype === "uint32") {
        // The packed half words decode inside the matrix product, which adds the bias, then the update, and applies the activation.
        return g.op(ops.matmul!, { aT: x, bitsT: matrix, bT: weight(`${name}.bias`), rT: update }, {
          args: { M: rows, inFeatures: input, outFeatures: out!, format: this.#half!, ...(activation ? { activation } : {}) },
          outputs: { yT: scratch("float32", [rows, out!]) } }).yT;
      }
      // A dense layer computes in its weights' precision.
      const dtype = matrix.dtype as "float32" | "float16";
      const dense = g.op(ops.gemm, { a: cast(x, dtype), b: matrix.view({ shape: [out!, input] }), c: weight(`${name}.bias`) },
        { attrs: { transB: 1 }, outputs: { y: scratch(dtype, [rows, out!]) } }).y;
      const adapted = update ? g.op(ops.add, { a: dense, b: cast(update, dtype) }).c : dense;
      return activation ? g.op(ops.gelu, { x: adapted }, { attrs: { approximate: "tanh" } }).y : adapted;
    };
    return { scratch, weight, cast, gemm };
  }

  /** A step's graph, or one of its parts under the first-block cache: `head` embeds the patches and
   *  runs block 0, `tail` runs the other blocks, `skip` adds what they added last time instead. */
  async #compileStep(part: StepPart): Promise<KernelGraph> {
    const c = this.#config, D = this.#dim, heads = c.num_attention_heads, hd = c.attention_head_dim, L = this.#tokens, R = this.#contextRows;
    const [pt, ph, pw] = c.patch_size, cache = this.#cache, { cos, sin } = this.#rope;
    // The precision the steps' linear layers, and so the attention between them, compute in.
    const dtype = this.#stepDtype;
    const [ops, reuse] = await Promise.all([wanOps(dtype, !!this.#half), cache ? cacheOps() : undefined]);
    const inputs: Record<string, KernelTensorSpec> = { modulation: { dtype: "float32", shape: [6 * c.num_layers + 2, D] } };
    if (part !== "skip") inputs.context = { dtype: "float32", shape: [R, D] };
    const F = this.#frames, H = this.#height, W = this.#width;
    if (part === "step" || part === "head") inputs.latents = { dtype: "float32", shape: [c.in_channels, F, pt, H, ph, W, pw] };
    return this.#compile(inputs, (g, { context, modulation, latents }) => {
      const { scratch, weight, gemm, cast } = this.#layers(g, ops);
      /** `norm(x) * (1 + scale) + shift` as `dtype`, the shift and scale being rows `row` and `row + 1` of the modulation. */
      const modulated = (x: KernelSymbolicTensor, row: number): KernelSymbolicTensor => g.op(ops.modulate, { xT: x, shiftBufT: modulation, scaleBufT: modulation },
        { args: { rows: L, dim: D, eps: c.eps, shiftOffset: row * D, scaleOffset: (row + 1) * D }, outputs: { yT: scratch(dtype, x.shape) } }).yT;
      const gated = (residual: KernelSymbolicTensor, update: KernelSymbolicTensor, row: number): KernelSymbolicTensor => {
        const gate = modulation.view({ elementOffset: row * D, shape: [D] });
        return g.op(ops.gatedAdd, { residualT: residual, updateT: cast(update, "float32"), leadingGateT: gate, trailingGateT: gate },
          { args: { leadingRows: 0 } }).residualT;
      };
      const normed = (name: string, x: KernelSymbolicTensor): KernelSymbolicTensor => g.op(ops.rms, { xT: x, wT: weight(`${name}.weight`) },
        { args: { rows: x.shape[0]!, dim: D, eps: c.eps }, outputs: { yT: scratch(x.dtype, x.shape) } }).yT;
      const rotated = (x: KernelSymbolicTensor): KernelSymbolicTensor =>
        g.op(ops.rope, { xT: x, cosT: cos, sinT: sin }, { args: { seq: L, heads, headDim: hd, layout: "interleaved" } }).xT;
      const attention = (name: string, q: KernelSymbolicTensor, k: KernelSymbolicTensor, v: KernelSymbolicTensor): KernelSymbolicTensor => {
        const out = scratch(q.dtype, [L, D]);
        g.op(ops.attention, { qT: q, kT: k, vT: v }, {
          args: { seq: L, keySeq: k.shape[0]!, qHeads: heads, kvHeads: heads, headDim: hd, scale: 1 / Math.sqrt(hd), causal: false }, outputs: { outT: out },
        });
        return gemm(`${name}.to_out.0`, out);
      };

      /** Blocks `[from, to)` on `hidden`, which the first of them updates in place. */
      const blocks = (hidden: KernelSymbolicTensor, from: number, to: number): KernelSymbolicTensor => {
        for (let i = from; i < to; ++i) {
          const p = `blocks.${i}`, row = 6 * i;
          const selfIn = modulated(hidden, row);
          hidden = gated(hidden, attention(`${p}.attn1`, rotated(normed(`${p}.attn1.norm_q`, gemm(`${p}.attn1.to_q`, selfIn))),
            rotated(normed(`${p}.attn1.norm_k`, gemm(`${p}.attn1.to_k`, selfIn))), gemm(`${p}.attn1.to_v`, selfIn)), row + 2);
          const crossIn = c.cross_attn_norm ? g.op(ops.layerNorm, { x: hidden, scale: weight(`${p}.norm2.weight`), b: weight(`${p}.norm2.bias`) },
            { attrs: { epsilon: c.eps } }).y : hidden;
          hidden = g.op(ops.add, { a: hidden, b: cast(attention(`${p}.attn2`, normed(`${p}.attn2.norm_q`, gemm(`${p}.attn2.to_q`, crossIn)),
            normed(`${p}.attn2.norm_k`, gemm(`${p}.attn2.to_k`, context)), gemm(`${p}.attn2.to_v`, context)), "float32") }).c;
          hidden = gated(hidden, gemm(`${p}.ffn.net.2`, gemm(`${p}.ffn.net.0.proj`, modulated(hidden, row + 3), "tanh")), row + 5);
        }
        return hidden;
      };
      const embed = (): KernelSymbolicTensor => {
        // The patch embedding consumes (frame, row, col) tokens with (channel, pt, ph, pw) values.
        const patches = g.op(ops.transpose, { data: latents }, { attrs: { perm: [1, 3, 5, 0, 2, 4, 6] } }).transposed;
        return cast(gemm("patch_embedding", patches.view({ shape: [L, c.in_channels * pt * ph * pw] })), "float32");
      };
      const project = (hidden: KernelSymbolicTensor) => {
        const tokens = cast(gemm("proj_out", modulated(hidden, 6 * c.num_layers)), "float32");
        const data = tokens.view({ shape: [F, H, W, pt, ph, pw, c.out_channels] });
        // The projection writes (pt, ph, pw, channel) values; the scheduler reads [C, F, H, W].
        return { noise_pred: g.op(ops.transpose, { data }, { attrs: { perm: [6, 0, 3, 1, 4, 2, 5] } }).transposed };
      };
      if (part === "step" || !cache || !reuse) return project(blocks(embed(), 0, c.num_layers));
      const copy = (from: KernelSymbolicTensor | KernelGpuTensor, to: KernelSymbolicTensor | KernelGpuTensor): KernelSymbolicTensor =>
        g.op(reuse.copy, { srcT: from }, { args: { rows: L, srcStride: D, dstStride: D, copyCols: D }, outputs: { dstT: to } }).dstT;
      const rowSums = (x: KernelSymbolicTensor): KernelSymbolicTensor => g.op(reuse.reduceL1, { data: x }, { attrs: { axes: [1], keepdims: 0 } }).reduced;
      if (part === "head") {
        // Block 0 runs on a copy of its input, which the residual is taken against.
        const input = embed(), output = copy(blocks(copy(input, scratch("float32", [L, D])), 0, 1), cache.head);
        const residual = g.op(reuse.sub, { a: output, b: input }, { outputs: { c: cache.residual } }).c;
        return { size: rowSums(residual), change: rowSums(g.op(reuse.sub, { a: residual, b: cache.previous }).c) };
      }
      if (part === "tail") {
        const output = blocks(copy(cache.head, scratch("float32", [L, D])), 1, c.num_layers);
        g.op(reuse.sub, { a: output, b: cache.head }, { outputs: { c: cache.tail } });
        return project(output);
      }
      return project(g.op(ops.add, { a: cache.head, b: cache.tail }).c);
    });
  }
}
