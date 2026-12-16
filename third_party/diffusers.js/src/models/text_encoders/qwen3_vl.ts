/** Qwen3-VL text conditioning. Each caller selects its own prompt format and decoder outputs.
 *  Image prompts supply merged vision features, per-layer residuals and three-axis positions.
 *  Text-only prompts use ordinary Qwen3 rotary embeddings. */
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { Tokenizer } from "@huggingface/tokenizers";
import type { PrefixCache } from "../../hooks/prefix_cache.ts";
import {
  ComponentBase, readComponentConfig, readJson, readOptionalJson, resolveSingleFile, resolveSnapshot, tokenFetch, type FromPretrainedOptions,
} from "../../loaders/hub.ts";
import { readComponentFiles, readComponentWeightMap, readComponentWeights, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import type { ResidentLayerGroups } from "../../loaders/resident-weights.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { loadNf4Weights, type MatMulBnb4 } from "../../quantizers/bnb/nf4.ts";
import type { QuantizedProjections } from "../projections.ts";
import { qwen3LayerShapes, type Qwen3Config } from "./qwen3.ts";
import { nf4Ops, textBlock, textOps } from "./qwen3_vl_graph.ts";

export interface Qwen3VLTextConfig extends Qwen3Config {
  readonly rope_scaling?: { mrope_section?: readonly number[]; mrope_interleaved?: boolean };
}

/** `text_encoder/config.json`'s `vision_config`. */
export interface Qwen3VLVisionJson {
  depth: number;
  hidden_size: number;
  num_heads: number;
  intermediate_size: number;
  patch_size: number;
  temporal_patch_size: number;
  spatial_merge_size: number;
  out_hidden_size: number;
  num_position_embeddings: number;
  in_channels: number;
  hidden_act: string;
  deepstack_visual_indexes: readonly number[];
}

interface Qwen3VLConfigJson {
  readonly text_config?: Qwen3VLTextConfig & {
    readonly model_type?: string;
    readonly rope_parameters?: { readonly rope_theta: number } & NonNullable<Qwen3VLTextConfig["rope_scaling"]>;
  };
  readonly vision_config?: Qwen3VLVisionJson;
  readonly image_token_id?: number;
  readonly quantization_config?: { readonly quant_method?: string; readonly bnb_4bit_quant_type?: string; readonly bnb_4bit_use_double_quant?: boolean };
}

type Qwen3VLConfig = Qwen3VLConfigJson & { readonly text_config: Qwen3VLTextConfig };

/** Normalize transformers 5's rope_parameters to the earlier rope_theta and rope_scaling fields. */
function qwen3VLConfig(config: Qwen3VLConfigJson): Qwen3VLConfig {
  const text = config.text_config;
  if (text?.model_type !== "qwen3_vl_text") throw new Error("text_encoder is not a Qwen3-VL model");
  if (!text.rope_parameters) return { ...config, text_config: text };
  const { rope_theta, ...rope_scaling } = text.rope_parameters;
  return { ...config, text_config: { ...text, rope_theta, rope_scaling } };
}

/** Transformers' `Qwen3VLModel` with a bitsandbytes NF4 language model. */
export class Qwen3VLModel extends ComponentBase<Qwen3VLConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "text_encoder", revision, token }: FromPretrainedOptions & { token?: string } = {}): Promise<Qwen3VLModel> {
    const { config, source } = await readComponentFiles<Qwen3VLConfigJson>(
      "Ideogram46Pipeline", "Qwen3VLModel", pretrained_model_name_or_path, subfolder, "text_encoder", revision, token);
    const model = qwen3VLConfig(config);
    const quant = model.quantization_config;
    if (quant?.quant_method !== "bitsandbytes" || quant.bnb_4bit_quant_type !== "nf4" || quant.bnb_4bit_use_double_quant) {
      throw new Error("This release runs the Qwen3-VL text encoder from bitsandbytes NF4 weights without double quantization");
    }
    return new Qwen3VLModel(model, source);
  }
}

/** transformers' `Qwen3VLForConditionalGeneration`: the text encoder and its vision tower. */
export class Qwen3VLForConditionalGeneration extends ComponentBase<
  Qwen3VLConfig,
  ComponentWeightFiles & { readonly gguf_file?: string }
> {
  /** From a Diffusers snapshot; `gguf_file`, as in transformers, takes the language model's
   *  weights from a GGUF instead (condition images still need the snapshot's vision tower), and
   *  `token` reads a gated repo. */
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "text_encoder", revision, gguf_file, token }: FromPretrainedOptions & { gguf_file?: string; token?: string } = {}): Promise<Qwen3VLForConditionalGeneration> {
    const fetch = tokenFetch(token);
    const { config, root } = await readComponentConfig<Qwen3VLConfigJson>("Qwen3VLForConditionalGeneration", pretrained_model_name_or_path, subfolder, "text_encoder",
      { revision, files: gguf_file === undefined ? ["text_encoder/config.json", "text_encoder/"] : ["text_encoder/config.json"], fetch });
    return new Qwen3VLForConditionalGeneration(qwen3VLConfig(config), {
      root, weight_map: await readComponentWeightMap(root, "text_encoder", fetch), fetch,
      ...(gguf_file === undefined ? {} : { gguf_file: await resolveSingleFile(gguf_file) }),
    });
  }
}

/** transformers' `Qwen3VLProcessor`: the tokenizer, and the image processor's normalization. */
export class Qwen3VLProcessor {
  readonly tokenizer: Tokenizer;
  readonly image_processor: { readonly image_mean: readonly number[]; readonly image_std: readonly number[];
    readonly patch_size: number; readonly merge_size: number } | undefined;

  private constructor(tokenizer: Tokenizer, imageProcessor: Qwen3VLProcessor["image_processor"]) {
    this.tokenizer = tokenizer;
    this.image_processor = imageProcessor;
  }

  /** `subfolder` is `"processor"` in Qwen-Image snapshots and `"text_encoder"` in FLUX.3's; `token` reads a gated repo. */
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "processor", revision, token }: FromPretrainedOptions & { token?: string } = {}): Promise<Qwen3VLProcessor> {
    const root = await resolveSnapshot(pretrained_model_name_or_path, {
      revision, files: [`${subfolder}/tokenizer.json`, `${subfolder}/tokenizer_config.json`],
    });
    const fetch = tokenFetch(token);
    const [tokenizerJson, tokenizerConfig, processor] = await Promise.all([
      readJson<object>(root, `${subfolder}/tokenizer.json`, undefined, fetch), readJson<object>(root, `${subfolder}/tokenizer_config.json`, undefined, fetch),
      readOptionalJson<{ image_processor?: Qwen3VLProcessor["image_processor"] }>(root, `${subfolder}/processor_config.json`, fetch),
    ]);
    return new Qwen3VLProcessor(new Tokenizer(tokenizerJson, tokenizerConfig), processor?.image_processor);
  }
}

/** One prompt for a streamed encode, with its embedding rows `[seq, hiddenSize]`. */
export interface Qwen3VLTextPrompt {
  readonly inputIds: Uint32Array;
  readonly dropIndex: number;
  readonly embeddings: Float32Array;
  /** MRoPE positions, axis-major `[3, seq]` (frame, row, column); text-only prompts omit them. */
  readonly positions?: Int32Array;
  /** Added to the hidden rows after layers 0, 1, ...: `[seq, hiddenSize]` each, the vision
   *  tower's deepstack features on the image rows and zero elsewhere. */
  readonly deepstack?: readonly Float32Array[];
  /** Merged vision features and per-layer residuals placed at the indicated token rows. */
  readonly images?: readonly {
    start: number;
    encoding: { readonly tokens: number; readonly features: GPUBuffer; readonly deepstack: readonly GPUBuffer[] };
  }[];
  /** Keys each row may attend to, when fewer than the sequence: right padding past it is never
   *  attended, while its own rows still attend to every real token (Hugging Face's padding mask). */
  readonly keyLimit?: number;
  /** Reuse the leading image rows when the recording used the same full sequence shape. */
  readonly prefix?: { readonly cache: PrefixCache; readonly rows: number };
}

/** Initialize only the rows this prompt will execute. A cached prefix already includes
 * its image features. On a fresh edit the copies and text uploads precede the first layer. */
function writePromptInputs(context: KernelContext, prompt: Qwen3VLTextPrompt, start: number, hidden: KernelGpuTensor,
  own: (t: KernelGpuTensor) => KernelGpuTensor): KernelGpuTensor[] {
  const [rows, width] = hidden.shape;
  const { embeddings, images } = prompt;
  if (start || !images?.length) {
    hidden.write(embeddings.subarray(start * width));
    return start ? [] : (prompt.deepstack ?? []).map(data => own(context.constant({ data, shape: [rows, width] })));
  }

  const device = context.device, encoder = device.createCommandEncoder();
  const deepstack = images[0].encoding.deepstack.map(() => own(context.zeros({ dtype: "float32", shape: [rows, width] })));
  const rowBytes = width * Float32Array.BYTES_PER_ELEMENT;
  let row = 0;
  const writeText = (end: number) => {
    if (end > row) device.queue.writeBuffer(hidden.buffer, hidden.byteOffset + row * rowBytes,
      embeddings.buffer as ArrayBuffer, embeddings.byteOffset + row * rowBytes, (end - row) * rowBytes);
  };
  for (const { start: imageRow, encoding } of images) {
    writeText(imageRow);
    const offset = imageRow * rowBytes, bytes = encoding.tokens * rowBytes;
    encoder.copyBufferToBuffer(encoding.features, 0, hidden.buffer, hidden.byteOffset + offset, bytes);
    encoding.deepstack.forEach((src, i) => {
      const dst = deepstack[i];
      encoder.copyBufferToBuffer(src, 0, dst.buffer, dst.byteOffset + offset, bytes);
    });
    row = imageRow + encoding.tokens;
  }
  writeText(rows);
  device.queue.submit([encoder.finish()]);
  return deepstack;
}

/** transformers' `Qwen3VLModel.get_rope_index` for one unpadded prompt: text tokens
 *  advance one position on every axis; an image run of `gridH x gridW` merged tokens
 *  sits at the current position on the frame axis and spans rows and columns from
 *  it, and the text after it resumes `max(gridH, gridW)` later. */
export function qwen3VLMropePositions(seq: number,
  images: readonly { start: number; gridH: number; gridW: number }[]): Int32Array {
  const positions = new Int32Array(3 * seq);
  let token = 0, position = 0;
  const text = (end: number): void => {
    for (; token < end; ++token, ++position) for (let axis = 0; axis < 3; ++axis) positions[axis * seq + token] = position;
  };
  for (const { start, gridH, gridW } of images) {
    if (start < token || start + gridH * gridW > seq) throw new Error("Qwen3-VL image runs must be ordered and inside the prompt");
    text(start);
    for (let r = 0; r < gridH; ++r) for (let col = 0; col < gridW; ++col, ++token) {
      positions[token] = position;
      positions[seq + token] = position + r;
      positions[2 * seq + token] = position + col;
    }
    position += Math.max(gridH, gridW);
  }
  text(seq);
  return positions;
}

/** Caller-owned destinations for the final rows, or selected layers stacked per row. */
interface HiddenStateDestinations {
  readonly layers?: readonly number[];
  readonly outputs: readonly KernelGpuTensor[];
}
type HiddenStateSelection = readonly number[] | HiddenStateDestinations | undefined;
type StreamedTextResult<S> = S extends HiddenStateDestinations ? void : Float32Array[];
type LayerWeights = Record<string, KernelGpuTensor>;
type LoadTextLayers = (first: number, end: number) => Promise<LayerWeights>;

/** `encodeStreamed` over the snapshot's text encoder, its layers uploaded as packed BF16 words a
 *  group at a time; `resident` keeps each group on the device for the next call. */
export function encodeQwen3VLTextStreamed<S extends HiddenStateSelection>(context: KernelContext, files: ComponentWeightFiles, c: Qwen3VLTextConfig,
  prompts: readonly Qwen3VLTextPrompt[], layersPerGroup: number, selection: S,
  resident?: ResidentLayerGroups<KernelGpuTensor>): Promise<StreamedTextResult<S>> {
  const load = (first: number, end: number) => readComponentWeights(files, "text_encoder", (source) =>
    uploadWeights(context, source, qwen3VLDecoderShapes(c, first, end)));
  const { loadLayers, releaseLayers } = resident?.stream(load) ?? { loadLayers: load };
  return new Qwen3VLTextEncoder(context, c, {}).encodeStreamed(prompts, loadLayers, layersPerGroup, selection, releaseLayers);
}

/** Weights for decoder layers [first, end). Embedding rows are read separately. */
export function qwen3VLDecoderShapes(c: Qwen3VLTextConfig, first = 0, end = c.num_hidden_layers): Record<string, readonly number[]> {
  const out: Record<string, readonly number[]> = {};
  for (let i = first; i < end; ++i) Object.assign(out, qwen3LayerShapes(`model.language_model.layers.${i}`, c));
  return out;
}

/** Load the decoder through the last requested layer. Qwen3VLModel omits the outer
 *  `model.` prefix used by Qwen3VLForConditionalGeneration and the shared graph. */
export async function loadQwen3VLNf4(context: KernelContext, files: ComponentWeightFiles, config: Qwen3VLTextConfig, layerCount: number) {
  const quant: Record<string, readonly [number, number]> = {}, dense: Record<string, { shape: readonly number[] }> = {};
  for (let i = 0; i < layerCount; ++i) {
    for (const [name, shape] of Object.entries(qwen3LayerShapes(`language_model.layers.${i}`, config))) {
      if (shape.length === 2) quant[name] = shape;
      else dense[name] = { shape };
    }
  }
  const { bnb4 } = await nf4Ops();
  const plan = { quant, dense, rename: (name: string) => `model.${name}` };
  const weights = await readComponentWeights(files, "text_encoder", source => loadNf4Weights(context, source, plan, bnb4));
  return new Qwen3VLTextEncoder(context, config, weights.dense, weights.quant, bnb4);
}

/** Rotary tables for `seq` rows. With `positions` (`[3, seq]`) each frequency reads
 *  its interleaved MRoPE axis: rows for `j % 3 == 1`, columns for `j % 3 == 2`, within
 *  three times that axis's section, the frame axis otherwise. */
function makeRopeTables(seq: number, headDim: number, theta: number,
  positions?: Int32Array, section: readonly number[] = []): { cos: Float32Array; sin: Float32Array } {
  const half = headDim / 2;
  const cos = new Float32Array(seq * half), sin = new Float32Array(seq * half);
  for (let p = 0; p < seq; ++p) {
    for (let j = 0; j < half; ++j) {
      const axis = !positions ? 0 : j % 3 === 1 && j < 3 * section[1] ? 1 : j % 3 === 2 && j < 3 * section[2] ? 2 : 0;
      const angle = (positions ? positions[axis * seq + p] : p) / Math.pow(theta, (2 * j) / headDim);
      cos[p * half + j] = Math.cos(angle);
      sin[p * half + j] = Math.sin(angle);
    }
  }
  return { cos, sin };
}

export class Qwen3VLTextEncoder {
  readonly #context: KernelContext;
  readonly #config: Qwen3VLTextConfig;
  readonly #weights: Record<string, KernelGpuTensor>;
  readonly #quant: QuantizedProjections;
  readonly #bnb4?: MatMulBnb4;

  constructor(context: KernelContext, config: Qwen3VLTextConfig, weights: Record<string, KernelGpuTensor>,
    quant: QuantizedProjections = {}, bnb4?: MatMulBnb4) {
    this.#context = context;
    this.#config = config;
    this.#weights = weights;
    this.#quant = quant;
    this.#bnb4 = bnb4;
  }

  /** Quantized projections read their resident packs in place, so all layers can share one graph.
   * Dense matrices keep the streamed group bound on the temporary FP32 weights. */
  encodeResident(prompts: readonly Qwen3VLTextPrompt[], layersPerGroup: number): Promise<Float32Array[]>;
  encodeResident(prompts: readonly Qwen3VLTextPrompt[], layersPerGroup: number, destinations: HiddenStateDestinations): Promise<void>;
  encodeResident(prompts: readonly Qwen3VLTextPrompt[], layersPerGroup: number, destinations?: HiddenStateDestinations): Promise<Float32Array[] | void> {
    const shapes = qwen3VLDecoderShapes(this.#config);
    const hasDenseMatrix = Object.keys(this.#weights).some(name => shapes[name]?.length === 2);
    return this.encodeStreamed(prompts, async () => this.#weights,
      hasDenseMatrix ? layersPerGroup : Math.max(1, this.#config.num_hidden_layers), destinations, () => {});
  }

  /** Encode prompts while the layer weights stream in, `layersPerGroup` layers at a
   *  time: `loadLayers(first, end)` uploads layers [first, end), and each group's
   *  tensors are destroyed once it has run. The next group loads while the current
   *  one computes, so at most two groups are resident.
   *  By default it returns the final `[seq - dropIndex, hiddenSize]` rows.
   *  A selection stacks the requested layers per token and stops after the last selected layer.
   *  Supplying GPU destinations writes those rows directly into the caller's buffers. */
  encodeStreamed(prompts: readonly Qwen3VLTextPrompt[], loadLayers: LoadTextLayers, layersPerGroup: number): Promise<Float32Array[]>;
  encodeStreamed<S extends HiddenStateSelection>(prompts: readonly Qwen3VLTextPrompt[],
    loadLayers: LoadTextLayers, layersPerGroup: number, selection: S,
    releaseLayers?: (weights: LayerWeights) => void): Promise<StreamedTextResult<S>>;
  async encodeStreamed(prompts: readonly Qwen3VLTextPrompt[], loadLayers: LoadTextLayers, layersPerGroup: number,
    selection?: HiddenStateSelection,
    releaseLayers: (weights: LayerWeights) => void = weights => { for (const t of Object.values(weights)) t.destroy(); }): Promise<Float32Array[] | void> {
    const context = this.#context, c = this.#config, h = c.hidden_size, hd = c.head_dim;
    const destinations = selection && "outputs" in selection ? selection.outputs : undefined;
    const hiddenStates = selection && "outputs" in selection ? selection.layers : selection;
    if (!Number.isInteger(layersPerGroup) || layersPerGroup <= 0) throw new Error("layersPerGroup must be a positive integer");
    if (hiddenStates && (hiddenStates.length === 0 || hiddenStates.some((k, i) =>
      !Number.isInteger(k) || k < 1 || k > c.num_hidden_layers || (i > 0 && k <= hiddenStates[i - 1]!)))) {
      throw new Error("hiddenStates must be increasing layer counts in [1, num_hidden_layers]");
    }
    const layers = hiddenStates ? hiddenStates.at(-1)! : c.num_hidden_layers;
    const stackWidth = (hiddenStates?.length ?? 1) * h;
    if (destinations && (destinations.length !== prompts.length || destinations.some((t, i) =>
      t.dtype !== "float32" || t.shape.length !== 2 || t.shape[0] !== prompts[i].inputIds.length - prompts[i].dropIndex || t.shape[1] !== stackWidth))) {
      throw new Error("Invalid Qwen3-VL hidden-state destination shape or dtype");
    }
    const section = c.rope_scaling?.mrope_section ?? [];
    for (const { inputIds, dropIndex, embeddings, positions, deepstack = [], images = [], keyLimit, prefix } of prompts) {
      if (!Number.isInteger(dropIndex) || dropIndex < 0 || inputIds.length <= dropIndex || embeddings.length !== inputIds.length * h) {
        throw new Error("Invalid Qwen3-VL text shape, prompt prefix or embeddings");
      }
      if (keyLimit !== undefined && (!Number.isInteger(keyLimit) || keyLimit < 1 || keyLimit > inputIds.length)) {
        throw new Error("keyLimit must be an integer in [1, seq]");
      }
      if (positions && (positions.length !== 3 * inputIds.length || c.rope_scaling?.mrope_interleaved !== true
        || section.length !== 3 || section.reduce((a, b) => a + b, 0) !== hd / 2)) {
        throw new Error("Qwen3-VL MRoPE needs interleaved sections covering half the head and [3, seq] positions");
      }
      if (deepstack.length > layers || deepstack.some((features) => features.length !== inputIds.length * h)) {
        throw new Error("Invalid Qwen3-VL deepstack features");
      }
      let imageEnd = 0;
      for (const { start, encoding } of images) {
        const bytes = encoding.tokens * h * Float32Array.BYTES_PER_ELEMENT;
        if (!Number.isInteger(start) || start < imageEnd || !Number.isInteger(encoding.tokens) || encoding.tokens <= 0
          || start + encoding.tokens > (prefix?.rows ?? inputIds.length) || deepstack.length
          || encoding.deepstack.length !== images[0].encoding.deepstack.length || encoding.deepstack.length > layers
          || encoding.features.size !== bytes || encoding.deepstack.some(buffer => buffer.size !== bytes)) {
          throw new Error("Invalid Qwen3-VL vision features or image token rows");
        }
        imageEnd = start + encoding.tokens;
      }
      if (prefix && (hiddenStates || keyLimit !== undefined || !Number.isInteger(prefix.rows) || prefix.rows <= dropIndex
        || prefix.rows >= inputIds.length)) {
        throw new Error("A recorded prefix needs the last layer's rows, no keyLimit and rows in (dropIndex, seq)");
      }
    }
    // A different sequence length can select different reductions on the prefix itself.
    // The first prompt refreshes an incompatible recording. A second prompt can share
    // a compatible one or run in full without overwriting the first prompt's cache.
    let recording: PrefixCache | undefined;
    const plans = prompts.map(({ prefix, inputIds }, index) => {
      if (prefix?.cache.recorded && prefix.cache.rows === prefix.rows && prefix.cache.sequenceLength === inputIds.length) {
        return { start: prefix.rows, cache: prefix.cache, record: false };
      }
      if (!prefix || recording || (index > 0 && prefix.cache.recorded)) return { start: 0, cache: undefined, record: false };
      recording = prefix.cache;
      recording.reserve(prefix.rows, layers, () => context.zeros({ dtype: "float32", shape: [prefix.rows, c.num_key_value_heads * hd] }));
      recording.recorded = false;
      recording.sequenceLength = inputIds.length;
      recording.hidden ??= context.zeros({ dtype: "float32", shape: [prefix.rows, h] });
      return { start: 0, cache: recording, record: true };
    });
    const features = { bnb4: this.#bnb4, copy: !!destinations || !!recording, prefix: plans.some(plan => plan.start > 0) };
    // Each prompt's hidden rows alternate between two buffers, one group to the next.
    const rows = prompts.map(({ inputIds }, i) => inputIds.length - plans[i].start);
    const owned: KernelGpuTensor[] = [];
    const own = (t: KernelGpuTensor) => { owned.push(t); return t; };
    let pending: Promise<Record<string, KernelGpuTensor>> | undefined;
    try {
      // Host callers may request more layers than fit in one storage binding.
      const hostLayers = !destinations && hiddenStates ? prompts.map((): Float32Array[] => []) : undefined;
      const states = rows.map(count => [0, 1].map(() => own(context.zeros({ dtype: "float32", shape: [count, h] }))));
      const ropes = prompts.map(({ inputIds, positions }, i) => {
        const { cos, sin } = makeRopeTables(inputIds.length, hd, c.rope_theta, positions, section);
        const from = plans[i].start * hd / 2, shape = [rows[i], hd / 2];
        return { cos: own(context.constant({ data: cos.subarray(from), shape })), sin: own(context.constant({ data: sin.subarray(from), shape })) };
      });
      const deepstack = prompts.map((prompt, i) => writePromptInputs(context, prompt, plans[i].start, states[i][0], own));
      // Group boundaries fall on every captured layer count, so each capture is a group's output.
      const groupEnd = (first: number) => Math.min(layers, first + layersPerGroup, hiddenStates?.find((k) => k > first) ?? Infinity);
      pending = loadLayers(0, groupEnd(0));
      let side = 0;
      for (let first = 0, end = groupEnd(0); first < layers; first = end, end = groupEnd(end), side ^= 1) {
        const weights = await pending!;
        pending = undefined;
        try {
          if (end < layers) {
            pending = loadLayers(end, groupEnd(end));
            // Observe a failed prefetch while the current graph is still on the device.
            void pending.catch(() => {});
          }
          const slot = hiddenStates?.indexOf(end) ?? (end === layers ? 0 : -1);
          const ops = await textOps(weights, this.#quant, features);
          const graph = await compileGraph({ context, scratchPooling: "capacity" }, g => {
            const block = textBlock(g, ops, c, { dense: weights, quant: this.#quant });
            const outputs: Record<string, KernelSymbolicTensor> = {};
            const copyRows = (srcT: KernelGpuTensor | KernelSymbolicTensor, dstT: KernelGpuTensor, count: number,
              srcRow: number, dstStride = h, dstStart = 0) => g.op(ops.copy!, { srcT }, {
              args: { rows: count, srcStride: h, srcStart: srcRow * h, dstStride, dstStart, copyCols: h }, outputs: { dstT },
            });
            for (const [i, { keyLimit }] of prompts.entries()) {
              const { cache, record, start } = plans[i];
              let hidden: KernelGpuTensor | KernelSymbolicTensor = states[i][side];
              for (let layer = first; layer < end; ++layer) {
                hidden = block(layer, hidden, ropes[i].cos, ropes[i].sin, {
                  keyLimit, prefix: cache && { rows: cache.rows, record, storageAlignment: context.device.limits.minStorageBufferOffsetAlignment,
                    keys: cache.keys[layer], values: cache.values[layer] },
                  features: deepstack[i][layer], out: layer === end - 1 ? states[i][side ^ 1] : undefined,
                });
              }
              if (record && end === layers) copyRows(hidden, cache!.hidden!, cache!.rows, 0);
              if (destinations && slot >= 0) {
                const { dropIndex } = prompts[i], dst = destinations[i];
                const cachedRows = Math.max(0, start - dropIndex), skip = Math.max(0, dropIndex - start);
                if (cachedRows) copyRows(cache!.hidden!, dst, cachedRows, dropIndex);
                copyRows(hidden, dst, rows[i] - skip, skip, stackWidth, cachedRows * stackWidth + slot * h);
              }
              outputs[i] = hidden;
            }
            return outputs;
          });
          try {
            await graph.run();
          } finally {
            graph.destroy();
          }
          if (hostLayers && slot >= 0) {
            for (const i of prompts.keys()) hostLayers[i].push(await states[i][side ^ 1].read() as Float32Array);
          }
        } finally {
          releaseLayers(weights);
        }
      }
      if (recording) recording.recorded = true;
      if (destinations) return;
      if (hostLayers) {
        return prompts.map(({ inputIds, dropIndex }, i) => {
          const rows = inputIds.length - dropIndex, stacked = new Float32Array(rows * stackWidth);
          for (const [slot, layer] of hostLayers[i].entries()) {
            for (let row = 0; row < rows; ++row) {
              const start = (dropIndex + row) * h;
              stacked.set(layer.subarray(start, start + h), row * stackWidth + slot * h);
            }
          }
          return stacked;
        });
      }
      return await Promise.all(prompts.map(async ({ dropIndex }, i) => {
        const last = await states[i][side].read() as Float32Array;
        const { start, cache } = plans[i];
        if (!start) return last.subarray(dropIndex * h);
        const out = new Float32Array(last.length + (start - dropIndex) * h);
        const prefix = await cache!.hidden!.read() as Float32Array;
        out.set(prefix.subarray(dropIndex * h));
        out.set(last, (start - dropIndex) * h);
        return out;
      }));
    } finally {
      for (const tensor of owned) tensor.destroy();
      if (pending) await pending.then(releaseLayers, () => {});
    }
  }
}
