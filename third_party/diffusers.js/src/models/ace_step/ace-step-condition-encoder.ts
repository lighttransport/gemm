// Diffusers' `AceStepConditionEncoder`: what the denoiser cross-attends to. The prompt's text-encoder
// states are projected; the lyrics' embedding rows go through a bidirectional Qwen3 encoder; reference
// audio latents (for text-to-music, the checkpoint's encoded silence) go through a second one whose
// first token is the timbre embedding. With one unpadded prompt, packing the three is concatenation:
// lyrics, timbre, prompt.
import { compileGraph, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { qwen3LayerShapes } from "../text_encoders/qwen3.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { readComponentWeights, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import { aceStepLayers, aceStepOps, DIFFUSERS_ATTENTION, qwen3Layer, readBf16AsFloat32, rotaryTables, slidingWindowMask, type Tensor } from "./ace-step-layers.ts";

/** `condition_encoder/config.json`. */
export interface AceStepConditionEncoderConfig {
  readonly hidden_size: number;
  readonly intermediate_size: number;
  readonly text_hidden_dim: number;
  readonly timbre_hidden_dim: number;
  readonly num_lyric_encoder_hidden_layers: number;
  readonly num_timbre_encoder_hidden_layers: number;
  readonly num_attention_heads: number;
  readonly num_key_value_heads: number;
  readonly head_dim: number;
  readonly rope_theta: number;
  readonly rms_norm_eps: number;
  readonly sliding_window: number;
  readonly attention_bias: boolean;
  readonly layer_types: readonly string[] | null;
}

const SILENCE = "silence_latent";

/** Diffusers' default layer types: sliding-window attention on even layers, full on odd ones. */
export function aceStepLayerTypes(count: number, given?: readonly string[] | null): readonly string[] {
  const types = given ?? Array.from({ length: count }, (_, i) => i % 2 === 0 ? "sliding_attention" : "full_attention");
  if (types.length !== count || types.some((type) => type !== "sliding_attention" && type !== "full_attention")) {
    throw new Error(`layer_types must name ${count} sliding_attention or full_attention layers`);
  }
  return types;
}

/** The weights of the encoder stacks the encoder runs; `null_condition_emb` (guidance only) and the
 *  timbre encoder's unused `special_token` are not read. */
export function aceStepConditionEncoderWeightShapes(c: AceStepConditionEncoderConfig): Record<string, readonly number[]> {
  if (c.attention_bias) throw new Error("AceStepConditionEncoder: attention biases are not supported");
  const h = c.hidden_size;
  const shapes: Record<string, readonly number[]> = { "text_projector.weight": [h, c.text_hidden_dim] };
  const encoder = (name: string, input: number, layers: number) => {
    Object.assign(shapes, { [`${name}.embed_tokens.weight`]: [h, input], [`${name}.embed_tokens.bias`]: [h], [`${name}.norm.weight`]: [h] });
    for (let i = 0; i < layers; ++i) Object.assign(shapes, qwen3LayerShapes(`${name}.layers.${i}`, c, DIFFUSERS_ATTENTION));
  };
  encoder("lyric_encoder", c.text_hidden_dim, c.num_lyric_encoder_hidden_layers);
  encoder("timbre_encoder", c.timbre_hidden_dim, c.num_timbre_encoder_hidden_layers);
  return shapes;
}

/** Upload the encoder: the matrices as BF16 words, norms and biases widened to f32. */
export function loadAceStepConditionEncoder(context: KernelContext, files: ComponentWeightFiles,
  c: AceStepConditionEncoderConfig): Promise<Record<string, KernelGpuTensor>> {
  const shapes = aceStepConditionEncoderWeightShapes(c);
  return readComponentWeights(files, "condition_encoder", (source) =>
    uploadWeights(context, source, shapes, { convert: (name) => name.endsWith(".weight") && shapes[name]!.length === 2 ? undefined : "float32" }));
}

/** The checkpoint's encoded silence `[frames, timbre_hidden_dim]`, widened from BF16: the reference
 *  audio when there is none, and the source latents of text-to-music. */
export function readAceStepSilenceLatent(files: ComponentWeightFiles, c: AceStepConditionEncoderConfig): Promise<Float32Array> {
  return readComponentWeights(files, "condition_encoder", (source) =>
    readBf16AsFloat32(source, SILENCE, [1, source.info(SILENCE).shape[1]!, c.timbre_hidden_dim]));
}

/**
 * `encoder_hidden_states` `[lyrics + 1 + prompt, hidden_size]` of one prompt: `text` its text-encoder
 * states `[prompt, text_hidden_dim]`, `lyrics` its lyrics' embedding rows `[lyrics, text_hidden_dim]`,
 * `reference` the reference audio latents `[frames, timbre_hidden_dim]`.
 */
export async function encodeAceStepConditions(context: KernelContext, c: AceStepConditionEncoderConfig,
  weights: Readonly<Record<string, KernelGpuTensor>>, text: Float32Array, lyrics: Float32Array, reference: Float32Array): Promise<Float32Array> {
  const h = c.hidden_size, textDim = c.text_hidden_dim, timbreDim = c.timbre_hidden_dim;
  const textSeq = text.length / textDim, lyricSeq = lyrics.length / textDim, frames = reference.length / timbreDim;
  for (const seq of [textSeq, lyricSeq, frames]) if (!Number.isInteger(seq) || seq <= 0) throw new Error("AceStepConditionEncoder input shape mismatch");
  const k = await aceStepOps();
  const graph = await compileGraph({
    context, precomputeConstants: false, inputs: {
      text: { dtype: "float32", shape: [textSeq, textDim] }, lyrics: { dtype: "float32", shape: [lyricSeq, textDim] },
      reference: { dtype: "float32", shape: [frames, timbreDim] },
    },
  }, (g, inputs) => {
    const layers = aceStepLayers(g, k, weights, c);
    const encoder = (name: string, x: Tensor, count: number, types: readonly string[]) => {
      const seq = x.shape[0]!, rope = rotaryTables(seq, c.head_dim, c.rope_theta), mask = slidingWindowMask(seq, c.sliding_window);
      let hidden = layers.linear(`${name}.embed_tokens`, x, h, { bias: true });
      for (let i = 0; i < count; ++i) {
        hidden = qwen3Layer(layers, `${name}.layers.${i}`, DIFFUSERS_ATTENTION, hidden, h, c.intermediate_size, rope,
          types[i] === "sliding_attention" ? { mask } : {});
      }
      return layers.norm(`${name}.norm.weight`, hidden, seq, h);
    };
    const lyricStates = encoder("lyric_encoder", inputs.lyrics!, c.num_lyric_encoder_hidden_layers,
      aceStepLayerTypes(c.num_lyric_encoder_hidden_layers, c.layer_types));
    const timbre = encoder("timbre_encoder", inputs.reference!, c.num_timbre_encoder_hidden_layers,
      aceStepLayerTypes(c.num_timbre_encoder_hidden_layers)).view({ shape: [1, h] });
    const prompt = layers.linear("text_projector", inputs.text!, h);
    return { encoder_hidden_states: g.op(k.concat, { inputs: [lyricStates, timbre, prompt] }, { attrs: { axis: 0 } }).concat_result };
  });
  try {
    await graph.run({ text, lyrics, reference });
    return await graph.outputs.encoder_hidden_states.read() as Float32Array;
  } finally {
    graph.destroy();
  }
}
