/** Correct FP32 denoiser for text-to-image and image-conditioned generation.
 *
 * The joint sequence is the condition prefix — text rows, with each condition
 * image's latent block in place of its `<|image_pad|>` slots — followed by the
 * target image. Attention follows Qwen's block-causal mask segment by segment:
 * the leading text is causal, every later text run is causal over everything
 * before it, an image block attends to everything before it and to itself, and
 * the target attends to all rows. The prefix rows are modulated at t=0 and never
 * attend to the target, so they are step-independent: the first step runs the
 * joint sequence and keeps each block's prefix keys and values, and later steps
 * run the target rows alone against them.
 */

import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraph, type KernelGraphBuilder, type KernelSymbolicTensor as GraphTensor } from "@huggingface/kernels";
import { fullAttention, offsetCausalAttention, transformerOps, transformerProjections, type TransformerOps } from "./qwen-image21-transformer-kernels.ts";
import type { PrefixCache } from "../../hooks/prefix_cache.ts";
import { qwenImage21RopeTables, qwenImage21TimeEmbedding, qwenImage21TransformerWeightShapes } from "./qwen-image21-transformer-config.ts";
import type { QwenImage21RopeBlock } from "./qwen-image21-transformer-config.ts";
import type { GgufQuantWeight } from "../../loaders/gguf-weights.ts";
import type { LoraGpuLayers } from "../../loaders/lora-weights.ts";
import type { QwenImage21TransformerConfig } from "./qwen-image21-transformer-config.ts";

/** A condition image in the prompt: its latents replace its `<|image_pad|>` rows. */
interface QwenImage21ImagePlacement {
  /** Row of `promptEmbeds` holding the image's first `<|image_pad|>`; `height * width / 4` follow. */
  readonly start: number;
  readonly height: number;
  readonly width: number;
}

/** A CFG pair shares its sample and conditional prediction. Only the second graph advances the sample. */
type SamplingBuffers = { readonly sample: KernelGpuTensor } & (
  | { readonly mode: "unguided" }
  | { readonly mode: "conditional"; readonly prediction: KernelGpuTensor }
  | { readonly mode: "guided"; readonly prediction: KernelGpuTensor; readonly scale: Uint32Array }
);

interface QwenImage21TransformerOptions {
  readonly sampling?: SamplingBuffers;
  readonly quant?: Readonly<Record<string, GgufQuantWeight<KernelGpuTensor>>>;
  readonly lora?: LoraGpuLayers;
  /** The pipeline shares one packed GPU tensor across images, CFG branches and repeated edits. */
  readonly images?: readonly (QwenImage21ImagePlacement & { readonly latents: Float32Array })[]
    | { readonly placements: readonly QwenImage21ImagePlacement[]; readonly packed: KernelGpuTensor };
  /** Where the image prefix's keys and values are kept, to share with other transformers. */
  readonly imagePrefix?: PrefixCache;
}

/** One run of the condition prefix: `rows` rows from prefix row `start`, read from
 *  row `source` of the projected text or of the projected condition latents. */
type PrefixSegment = {
  readonly start: number;
  readonly rows: number;
  readonly source: number;
} & ({ readonly kind: "text"; readonly promptStart: number }
  | { readonly kind: "image"; readonly height: number; readonly width: number });

/** Each vision-language image slot stands for a 2x2 group of latent tokens. */
const LATENT_TOKENS_PER_SLOT = 4;

/** The additive mask of a causal run that starts at key `start`: row `i` sees keys
 *  `[0, start + i]`, `[rows, start + rows]`. A large finite negative rather than -inf
 *  keeps every exponent finite; it still underflows to exactly 0. */
export function qwenImage21OffsetCausalMask(start: number, rows: number): Float32Array {
  const keys = start + rows, mask = new Float32Array(rows * keys);
  for (let i = 0; i < rows; ++i) mask.fill(-1e30, i * keys + start + i + 1, (i + 1) * keys);
  return mask;
}

export class QwenImage21Transformer {
  readonly #context: KernelContext;
  readonly #config: QwenImage21TransformerConfig;
  readonly #weights: Record<string, KernelGpuTensor>;
  readonly #quant: Readonly<Record<string, GgufQuantWeight<KernelGpuTensor>>>;
  readonly #lora: LoraGpuLayers;
  readonly #promptEmbeds: KernelGpuTensor;
  readonly #uploadedPrompt?: KernelGpuTensor;
  /** The RoPE tables of every row, `[rows, headDim / 2]`, and on the device from each step's first row. */
  readonly #rope: { cos: Float32Array; sin: Float32Array };
  readonly #ropeTables = new Map<number, { cos: KernelGpuTensor; sin: KernelGpuTensor }>();
  readonly #ones: KernelGpuTensor;
  /** The shared image prefix, rows `[0, #imageRows)`, when there is one. */
  readonly #imagePrefix: PrefixCache | undefined;
  readonly #imageRows: number;
  /** Per block: normalized, rotated prefix keys and raw prefix values after the image prefix,
   *  `[prefixLength - imageRows, dim]`. */
  readonly #prefixKeys: readonly KernelGpuTensor[];
  readonly #prefixValues: readonly KernelGpuTensor[];
  #prefixCached = false;
  readonly #prefixLength: number;
  readonly #segments: readonly PrefixSegment[];
  /** Text rows of the prompt (its `<|image_pad|>` rows removed). */
  readonly #textRows: number;
  /** Condition latents, `[conditionTokens, in_channels]`, when there are condition images. */
  readonly #conditionLatents: KernelGpuTensor | undefined;
  readonly #uploadedConditionLatents?: KernelGpuTensor;
  /** Per text segment after the first: its additive causal mask `[rows, start + rows]`. */
  readonly #masks = new Map<number, KernelGpuTensor>();
  readonly #latentHeight: number;
  readonly #latentWidth: number;
  readonly #sampling: SamplingBuffers | undefined;
  #stepGraph?: KernelGraph;
  /** Per timestep: the shared four-way modulation `[2, 4 * dim]` and the output
   *  scale `[2, dim]`, for the sampled row and the t=0 condition row. */
  readonly #conditioning = new Map<number, { modulation: KernelGpuTensor; outScale: KernelGpuTensor }>();
  #conditioningGraph?: KernelGraph;

  constructor(
    context: KernelContext,
    config: QwenImage21TransformerConfig,
    weights: Record<string, KernelGpuTensor>,
    promptEmbeds: Float32Array | KernelGpuTensor,
    latentHeight: number,
    latentWidth: number,
    options: QwenImage21TransformerOptions = {},
  ) {
    this.#sampling = options.sampling;
    const promptRows = promptEmbeds instanceof Float32Array ? promptEmbeds.length / config.context_in_dim : promptEmbeds.shape[0];
    if (!(promptEmbeds instanceof Float32Array) && (promptEmbeds.dtype !== "float32" || promptEmbeds.shape.length !== 2
      || promptEmbeds.shape[1] !== config.context_in_dim)) throw new Error("Invalid Qwen-Image prompt embedding shape or dtype");
    if (!Number.isInteger(promptRows) || promptRows <= 0 || latentHeight <= 0 || latentWidth <= 0) {
      throw new Error("Invalid Qwen-Image prompt or latent geometry");
    }
    // Lay the prefix out: text runs, with each image's latent block in place of its slots.
    const segments: PrefixSegment[] = [];
    const images = options.images ?? [];
    const packed = "packed" in images ? images.packed : undefined;
    const placements = "packed" in images ? images.placements : images;
    const latentParts = "packed" in images ? [] : images.map(image => image.latents);
    let promptRow = 0, prefixRow = 0, textRow = 0, conditionRow = 0, imageEnd = 0;
    const addText = (end: number): void => {
      if (end <= promptRow) return;
      segments.push({ kind: "text", start: prefixRow, rows: end - promptRow, source: textRow, promptStart: promptRow });
      prefixRow += end - promptRow; textRow += end - promptRow; promptRow = end;
    };
    for (const [i, image] of placements.entries()) {
      const tokens = image.height * image.width;
      if (!Number.isInteger(image.start) || image.start < promptRow || tokens <= 0 || tokens % LATENT_TOKENS_PER_SLOT
        || image.start + tokens / LATENT_TOKENS_PER_SLOT > promptRows || (!packed && latentParts[i].length !== tokens * config.in_channels)) {
        throw new Error("Qwen-Image condition images must be ordered, inside the prompt, and match their latent grid");
      }
      addText(image.start);
      segments.push({ kind: "image", start: prefixRow, rows: tokens, source: conditionRow, height: image.height, width: image.width });
      prefixRow += tokens; conditionRow += tokens; promptRow = image.start + tokens / LATENT_TOKENS_PER_SLOT;
      imageEnd = prefixRow;
    }
    if (packed && (packed.dtype !== "float32" || packed.shape.length !== 2
      || packed.shape[0] !== conditionRow || packed.shape[1] !== config.in_channels)) {
      throw new Error("Invalid packed Qwen-Image condition latent shape or dtype");
    }
    addText(promptRows);
    if (textRow === 0) throw new Error("Qwen-Image prompt has no text rows");
    if (config.patch_size !== 1 || !config.causal_condition || config.in_channels !== config.out_channels) {
      throw new Error("Qwen-Image transformer requires patch_size=1, causal_condition=true and equal latent channels");
    }
    // Target rows are bound as views that start after the prefix rows.
    if ((config.num_attention_heads * config.attention_head_dim * 4) % context.device.limits.minStorageBufferOffsetAlignment) {
      throw new Error("Qwen-Image hidden rows must be aligned to the device's storage buffer offset alignment");
    }
    this.#context = context;
    this.#config = config;
    this.#weights = weights;
    this.#quant = options.quant ?? {};
    // readLora has checked each layer against the projection it adapts.
    this.#lora = options.lora ?? {};
    const prefixLength = prefixRow;
    this.#prefixLength = prefixLength;
    this.#segments = segments;
    this.#textRows = textRow;
    this.#latentHeight = latentHeight;
    this.#latentWidth = latentWidth;
    const joinRows = (parts: readonly Float32Array[], length: number): Float32Array => {
      if (parts.length === 1) return parts[0];
      const out = new Float32Array(length);
      let offset = 0;
      for (const part of parts) { out.set(part, offset); offset += part.length; }
      return out;
    };
    if (promptEmbeds instanceof Float32Array) {
      this.#uploadedPrompt = context.constant({ shape: [promptRows, config.context_in_dim], data: promptEmbeds });
      this.#promptEmbeds = this.#uploadedPrompt;
    } else {
      this.#promptEmbeds = promptEmbeds;
    }
    if (packed) {
      this.#conditionLatents = context.fromGpuBuffer(packed.buffer, { dtype: "float32", shape: packed.shape, byteOffset: packed.byteOffset });
    } else if (conditionRow) {
      this.#uploadedConditionLatents = context.constant({ shape: [conditionRow, config.in_channels], data: joinRows(latentParts, conditionRow * config.in_channels) });
      this.#conditionLatents = this.#uploadedConditionLatents;
    }
    for (const segment of segments) {
      if (segment.kind !== "text" || segment.start === 0) continue;
      this.#masks.set(segment.start, context.constant({ shape: [segment.rows, segment.start + segment.rows],
        data: qwenImage21OffsetCausalMask(segment.start, segment.rows) }));
    }
    const blocks: QwenImage21RopeBlock[] = segments.map((segment) =>
      segment.kind === "text" ? { text: segment.rows } : { image: [segment.height, segment.width] });
    this.#rope = qwenImage21RopeTables([...blocks, { image: [latentHeight, latentWidth] }], config.axes_dims_rope);
    const dim = config.num_attention_heads * config.attention_head_dim;
    this.#ones = context.constant({ shape: [dim], data: new Float32Array(dim).fill(1) });
    // Text always follows the images in Qwen-Image's prompt, so rows after the image prefix remain.
    this.#imagePrefix = imageEnd && imageEnd < prefixLength ? options.imagePrefix : undefined;
    this.#imageRows = this.#imagePrefix ? imageEnd : 0;
    const allocate = (rows: number) => context.zeros({ dtype: "float32", shape: [rows, dim] });
    this.#imagePrefix?.reserve(imageEnd, config.num_layers, () => allocate(imageEnd));
    const cached = () => Array.from({ length: config.num_layers }, () => allocate(prefixLength - this.#imageRows));
    this.#prefixKeys = cached();
    this.#prefixValues = cached();
  }

  dispose(): void {
    this.#stepGraph?.destroy();
    this.#stepGraph = undefined;
    this.#conditioningGraph?.destroy();
    this.#conditioningGraph = undefined;
    for (const { modulation, outScale } of this.#conditioning.values()) { modulation.destroy(); outScale.destroy(); }
    this.#conditioning.clear();
    this.#uploadedPrompt?.destroy();
    this.#uploadedConditionLatents?.destroy();
    for (const mask of this.#masks.values()) mask.destroy();
    for (const { cos, sin } of this.#ropeTables.values()) { cos.destroy(); sin.destroy(); }
    this.#ones.destroy();
    for (const tensor of [...this.#prefixKeys, ...this.#prefixValues]) tensor.destroy();
  }

  /** Compute the timestep conditioning for every scheduled timestep up front and
   *  release its session. Afterwards the conditioning weights are unused and the
   *  caller may free them. */
  async prepareTimesteps(timesteps: ArrayLike<number>): Promise<void> {
    for (let i = 0; i < timesteps.length; ++i) await this.#condition(timesteps[i]);
    this.#conditioningGraph?.destroy();
    this.#conditioningGraph = undefined;
  }

  /** Conditioning depends on the timestep alone, so it runs as its own graph. */
  async #condition(timestep: number) {
    const cached = this.#conditioning.get(timestep);
    if (cached) return cached;
    const graph = this.#conditioningGraph ??= await this.#emitConditioning();
    const timeEmbeds = new Float32Array(512);
    timeEmbeds.set(qwenImage21TimeEmbedding(timestep));
    // The condition row is evaluated at t=0, independently of sampled timestep.
    timeEmbeds.set(qwenImage21TimeEmbedding(0), 256);
    await graph.run({ time_embed: timeEmbeds });
    // The next run overwrites these graph outputs. Keep each scheduled pair on the device.
    const encoder = this.#context.device.createCommandEncoder();
    const allocated: KernelGpuTensor[] = [];
    const snapshot = (src: KernelGpuTensor) => {
      const dst = this.#context.zeros({ dtype: src.dtype, shape: src.shape });
      allocated.push(dst);
      encoder.copyBufferToBuffer(src.buffer, src.byteOffset, dst.buffer, dst.byteOffset, src.byteLength);
      return dst;
    };
    try {
      const entry = { modulation: snapshot(graph.outputs.modulation), outScale: snapshot(graph.outputs.out_scale) };
      this.#context.device.queue.submit([encoder.finish()]);
      this.#conditioning.set(timestep, entry);
      return entry;
    } catch (error) {
      for (const tensor of allocated) tensor.destroy();
      throw error;
    }
  }

  async #emitConditioning() {
    const ops = await transformerOps(this.#weights, this.#quant, !!this.#conditionLatents);
    return compileGraph({ context: this.#context, precomputeConstants: false,
      inputs: { time_embed: { dtype: "float32", shape: [2, 256] } } }, (g, { time_embed }) => {
      const { project } = this.#projections(g, ops);
      const activate = (x: GraphTensor) => g.op(ops.silu, { x }, { attrs: { alpha: 1 } }).y;
      const hidden = activate(project("time_text_embed.timestep_embedder.linear_1", time_embed));
      const temb = activate(project("time_text_embed.timestep_embedder.linear_2", hidden));
      return { modulation: project("modulation.1", temb), out_scale: project("norm_out.linear", temb) };
    });
  }

  /** `whileRunning` runs once the step is on the GPU, before its result is read: compile the
   *  next stages need, which would otherwise leave the GPU idle after this step. */
  async forward(latents: Float32Array, timestep: number, whileRunning?: () => Promise<unknown>): Promise<Float32Array> {
    const c = this.#config;
    const L = this.#latentHeight * this.#latentWidth;
    if (latents.length !== L * c.in_channels) throw new Error("Qwen-Image latent shape mismatch");
    return (await this.#run(timestep, { latents }, whileRunning, true))!;
  }

  /** Queue a prediction or Euler update against the generation's resident sample. */
  async step(timestep: number, sigmas: Float32Array, whileRunning?: () => Promise<unknown>, prepareNext = false): Promise<void> {
    if (!this.#sampling) throw new Error("Qwen-Image sampling buffers are missing");
    await this.#run(timestep, this.#sampling.mode === "conditional" ? {} : { sigmas }, whileRunning, false, prepareNext);
  }

  async #run(timestep: number, feeds: Record<string, Float32Array>, whileRunning: (() => Promise<unknown>) | undefined, readNoise: boolean, prepareNext = false) {
    const S = this.#prefixLength, first = this.#prefixCached ? S : this.#imagePrefix?.recorded ? this.#imageRows : 0;
    const joint = first < S;
    const graph = this.#stepGraph ??= await this.#compileStep(first);
    const { modulation, outScale } = await this.#condition(timestep);
    const running = graph.run({ ...feeds, modulation, out_scale: outScale });
    const next = joint && prepareNext ? this.#compileStep(S) : undefined;
    try {
      const [, noise, imageGraph] = await Promise.all([
        running, readNoise ? graph.outputs.result.read() : undefined, next, whileRunning?.(),
      ]);
      if (joint) {
        graph.destroy();
        // During true CFG the other branch still needs its joint graph. Keep at most
        // two step graphs live, including the graph prepared during that joint step.
        if (this.#sampling?.mode === "conditional" || (globalThis as { __qwenImageNoPrefixCache?: boolean }).__qwenImageNoPrefixCache) {
          // LOCAL DEBUG (patch #3 candidate): with __qwenImageNoPrefixCache,
          // drop the prepared image graph too -- otherwise #stepGraph would
          // still point at it while the next step recompiles the joint graph.
          imageGraph?.destroy();
          this.#stepGraph = undefined;
        } else {
          this.#stepGraph = imageGraph;
        }
        // Prefix caching switches later steps to the image-only graph;
        // disabling it reruns the joint graph every step.
        this.#prefixCached = (globalThis as { __qwenImageNoPrefixCache?: boolean }).__qwenImageNoPrefixCache ? false : true;
        if (this.#imagePrefix) this.#imagePrefix.recorded = true;
      }
      return noise as Float32Array | undefined;
    } catch (error) {
      await next?.then(prepared => prepared.destroy(), () => {});
      throw error;
    }
  }

  #projections(g: KernelGraphBuilder, ops: TransformerOps) {
    return transformerProjections(g, ops, this.#weights, qwenImage21TransformerWeightShapes(this.#config),
      this.#quant, this.#lora);
  }

  /** Attention of every prefix segment from row `first` over the rows before and within it, into its
   *  rows of `out` `[N, dim]`: the leading text causally, an image block over all of
   *  its keys, a later text run causally after everything before it. */
  #prefixAttention(g: KernelGraphBuilder, ops: TransformerOps,
    qn: GraphTensor, kn: GraphTensor, v: GraphTensor, out: GraphTensor, first: number): void {
    const c = this.#config, heads = c.num_attention_heads, hd = c.attention_head_dim, D = heads * hd;
    const rows = (x: GraphTensor, start: number, count: number): GraphTensor => x.view({ elementOffset: start * D, shape: [1, count, D] });
    for (const { kind, start, rows: count } of this.#segments) {
      if (start < first) continue;
      const keys = start + count;
      if (kind === "image") {
        fullAttention(g, ops, qn, kn, v, out, start, count, keys, heads, hd);
        continue;
      }
      if (start === 0) {
        g.op(ops.causal, {
          q: rows(qn, start, count), k: rows(kn, 0, keys), v: rows(v, 0, keys),
        }, { attrs: { q_num_heads: heads, kv_num_heads: heads, scale: 1 / Math.sqrt(hd), is_causal: 1 }, outputs: { y: rows(out, start, count) } });
        continue;
      }
      offsetCausalAttention(g, ops, qn, kn, v, out,
        this.#masks.get(start)!, start, count, heads, hd);
    }
  }

  /** Runs rows `[first, N)`. The joint step (`first` 0, or the end of a recorded image prefix)
   *  runs prefix and target rows and records the prefix keys and values; from the prefix's end
   *  only the target rows run, attending to the recorded prefix. */
  async #compileStep(first: number) {
    const c = this.#config, S = this.#prefixLength, L = this.#latentHeight * this.#latentWidth;
    const N = S + L, D = c.num_attention_heads * c.attention_head_dim, M = N - first, joint = first < S;
    const heads = c.num_attention_heads, hd = c.attention_head_dim, pairs = hd / 2, fixed = this.#imageRows;
    // Rows modulated at t=0: the prefix rows this step runs.
    const leadingRows = S - first;
    const ops = await transformerOps(this.#weights, this.#quant, !!this.#conditionLatents);
    let tables = this.#ropeTables.get(first);
    if (!tables) {
      const upload = (table: Float32Array) => this.#context.constant({ shape: [M, pairs], data: table.subarray(first * pairs) });
      this.#ropeTables.set(first, tables = { cos: upload(this.#rope.cos), sin: upload(this.#rope.sin) });
    }
    const { cos, sin } = tables;
    const sampling = this.#sampling;
    const updatesSample = sampling && sampling.mode !== "conditional";
    const options = { context: this.#context, precomputeConstants: false, inputs: {
      ...(sampling ? {} : { latents: { dtype: "float32" as const, shape: [L, c.in_channels] } }),
      ...(updatesSample ? { sigmas: { dtype: "float32" as const, shape: [2] } } : {}), modulation: { dtype: "float32", shape: [2, 4 * D] },
      out_scale: { dtype: "float32", shape: [2, D] },
    } } as const;
    // Keep weight expansion transient so successive layers can reuse the same scratch.
    return compileGraph(options, (g, { latents: input, modulation, out_scale: outScale, sigmas }) => {
      const latents = sampling?.sample ?? input!;
      const { weight: wt, project: gemm } = this.#projections(g, ops);
      const scratch = (shape: readonly number[]) => g.scratch({ dtype: "float32", shape });
      const ln = (x: GraphTensor): GraphTensor => g.op(ops.layerNorm, {
        x, scale: this.#ones,
      }, { attrs: { epsilon: c.eps } }).y;
      const modulate = (x: GraphTensor, params: GraphTensor, rowWidth: number, offset: number): GraphTensor => {
        const scales = params.view({ shape: [params.shape.reduce((size, dim) => size * dim, 1)] });
        return g.op(ops.rowScale, { xT: x, scaleT: scales }, {
          args: { leadingRows, leadingScaleOffset: rowWidth + offset, trailingScaleOffset: offset },
        }).xT;
      };
      /** Target-row and condition-row gates at one modulation offset. */
      const gates = (params: GraphTensor, offset: number): { target: GraphTensor; condition: GraphTensor } => {
        const target = g.op(ops.tanh, { input: params.view({ elementOffset: offset, shape: [D] }) }).output;
        const condition = joint ? g.op(ops.tanh, { input: params.view({ elementOffset: 4 * D + offset, shape: [D] }) }).output : target;
        return { target, condition };
      };
      const gatedAdd = (residual: GraphTensor, update: GraphTensor, gate: { target: GraphTensor; condition: GraphTensor }): GraphTensor =>
        g.op(ops.gatedAdd, {
          residualT: residual, updateT: update, leadingGateT: gate.condition, trailingGateT: gate.target,
        }, { args: { leadingRows } }).residualT;
      const rmsNorm = (x: GraphTensor, weight: string, count: number, y?: GraphTensor): GraphTensor =>
        g.op(ops.rms, { xT: x, wT: wt(weight) }, {
          args: { rows: count * heads, dim: hd, eps: c.eps }, outputs: { yT: y ?? { dtype: "float32" } },
        }).yT;
      const rope = (x: GraphTensor, seq: number): void => {
        g.op(ops.rope, { xT: x, cosT: cos, sinT: sin }, {
          args: { seq, heads, headDim: hd, layout: "interleaved" },
        });
      };
      const copyRows = (src: GraphTensor | KernelGpuTensor, dst: GraphTensor | KernelGpuTensor, rows: number, srcRow = 0, dstRow = 0, width = D): void => {
        g.op(ops.copy, { srcT: src }, {
          args: { rows, srcStride: width, srcStart: srcRow * width, dstStride: width, dstStart: dstRow * width, copyCols: width }, outputs: { dstT: dst },
        });
      };

      let hidden: GraphTensor;
      if (!joint) {
        hidden = gemm("img_in", latents);
      } else {
        // Image slots are replaced by VAE latents. Project only the remaining text rows.
        let prompt: GraphTensor | KernelGpuTensor = this.#promptEmbeds;
        if (this.#textRows !== prompt.shape[0]) {
          prompt = scratch([this.#textRows, c.context_in_dim]);
          for (const segment of this.#segments) {
            if (segment.kind === "text") copyRows(this.#promptEmbeds, prompt, segment.rows, segment.promptStart, segment.source, c.context_in_dim);
          }
        }
        const textNorm = g.op(ops.rms, {
          xT: prompt, wT: wt("txt_in.text_norm.weight"),
        }, { args: { rows: this.#textRows, dim: c.context_in_dim, eps: c.eps, weightOffset: 1 }, outputs: { yT: { dtype: "float32" } } }).yT;
        const textInner = gemm("txt_in.in_layer", textNorm);
        const textAct = g.op(ops.gelu, { x: textInner }, { attrs: { approximate: "tanh" } }).y;
        const text = gemm("txt_in.out_layer", textAct);
        // Condition and target latents share img_in; the prefix runs from `first` are then laid out
        // in order. After a recorded image prefix only text runs remain.
        const condition = first ? undefined : this.#conditionLatents;
        const projected = gemm("img_in", condition
          ? g.op(ops.concat!, { inputs: [condition, latents] }, { attrs: { axis: 0 } }).concat_result
          : latents);
        hidden = scratch([M, D]);
        for (const segment of this.#segments) {
          if (segment.start < first) continue;
          copyRows(segment.kind === "text" ? text : projected, hidden, segment.rows, segment.source, segment.start - first);
        }
        copyRows(projected, hidden, L, condition?.shape[0] ?? 0, S - first);
      }

      // Every block reads the same modulation, so its gates are evaluated once.
      const attnGate = gates(modulation, D);
      const mlpGate = gates(modulation, 3 * D);

      for (let i = 0; i < c.num_layers; ++i) {
        const p = `transformer_blocks.${i}`;
        const attnInput = modulate(ln(hidden), modulation, 4 * D, 0);
        const q = gemm(`${p}.attn.to_q`, attnInput, undefined, true);
        const k = gemm(`${p}.attn.to_k`, attnInput, undefined, true);
        let attnFlat: GraphTensor;
        // The recorded keys, then values: the shared image prefix's rows, when there is one, and the rest.
        const recorded = ([["keys", this.#prefixKeys], ["values", this.#prefixValues]] as const).map(([kind, rest]) => ({
          image: fixed ? this.#imagePrefix![kind][i] : undefined,
          rest: rest[i],
        }));
        if (joint) {
          // Rows from `first` land after the recorded image prefix, in buffers of every row.
          const [queries, keys, values] = first ? Array.from({ length: 3 }, () => scratch([N, D])) : [];
          const computed = (x?: GraphTensor) => x && x.view({ elementOffset: first * D, shape: [M, D] });
          const v = gemm(`${p}.attn.to_v`, attnInput, computed(values), true);
          const qn = rmsNorm(q, `${p}.attn.norm_q.weight`, M, computed(queries));
          const kn = rmsNorm(k, `${p}.attn.norm_k.weight`, M, computed(keys));
          rope(qn, M);
          rope(kn, M);
          const [allQ, allK, allV] = first ? [queries!, keys!, values!] : [qn, kn, v];
          [allK, allV].forEach((all, j) => {
            const { image, rest } = recorded[j];
            if (image && first) copyRows(image, all, fixed);
            else if (image) copyRows(all, image, fixed);
            copyRows(all, rest, S - fixed, fixed);
          });
          // Prefix segments, then the target over every row, each into its rows of one buffer.
          attnFlat = scratch([N, D]);
          this.#prefixAttention(g, ops, allQ, allK, allV, attnFlat, first);
          fullAttention(g, ops, allQ, allK, allV, attnFlat, S, L, N, heads, hd);
          if (first) attnFlat = computed(attnFlat)!;
        } else {
          // Image keys and values land after the recorded text rows, so attention
          // reads the same [text | image] layout as the joint step.
          const keys = scratch([N, D]);
          const values = scratch([N, D]);
          gemm(`${p}.attn.to_v`, attnInput, values.view({ elementOffset: S * D, shape: [L, D] }), true);
          const qn = rmsNorm(q, `${p}.attn.norm_q.weight`, L);
          const kn = rmsNorm(k, `${p}.attn.norm_k.weight`, L, keys.view({ elementOffset: S * D, shape: [L, D] }));
          rope(qn, L);
          rope(kn, L);
          [keys, values].forEach((all, j) => {
            const { image, rest } = recorded[j];
            if (image) copyRows(image, all, fixed);
            copyRows(rest, all, S - fixed, 0, fixed);
          });
          attnFlat = scratch([L, D]);
          fullAttention(g, ops, qn, keys, values, attnFlat, 0, L, N, heads, hd);
        }
        const attnOut = gemm(`${p}.attn.to_out.0`, attnFlat, undefined, true);
        hidden = gatedAdd(hidden, attnOut, attnGate);

        const mlpInput = modulate(ln(hidden), modulation, 4 * D, 2 * D);
        const gate = gemm(`${p}.img_mlp.gate_layer`, mlpInput, undefined, true);
        const up = gemm(`${p}.img_mlp.proj`, mlpInput, undefined, true);
        const product = g.op(ops.siluMul, { gateT: gate, upT: up }).gateT;
        const mlpOut = gemm(`${p}.img_mlp.out`, product, undefined, true);
        hidden = gatedAdd(hidden, mlpOut, mlpGate);
      }
      const outNorm = modulate(ln(hidden), outScale, D, 0);
      const channels = c.out_channels;
      const destination = sampling?.mode === "conditional" ? sampling.prediction : undefined;
      const allNoise = gemm("proj_out", outNorm, leadingRows ? undefined : destination);
      if (!sampling) return { result: allNoise.view({ elementOffset: leadingRows * channels, shape: [L, channels] }) };
      // A prefix can end between storage-buffer alignment boundaries. Copy its target
      // rows by element index; the cached image-only graph projects straight to its destination.
      const noise = leadingRows ? g.op(ops.copy, { srcT: allNoise }, {
        args: { rows: L, srcStride: channels, srcStart: leadingRows * channels, dstStride: channels, dstStart: 0, copyCols: channels },
        outputs: { dstT: destination ?? { dtype: "float32", shape: [L, channels] } },
      }).dstT : allNoise;
      if (!updatesSample) return { result: noise };
      const guided = sampling.mode === "guided" ? { conditionalT: sampling.prediction, scaleT: { data: sampling.scale, shape: [2] } } : {};
      const updated = g.op(ops.euler, { sampleT: sampling.sample, velocityT: noise, sigmasT: sigmas!, ...guided }).sampleT;
      return { result: updated };
    });
  }
}
