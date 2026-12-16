// FLUX.3 Klein prompt embeddings, as Diffusers' Flux3TextEncoderStep computes them: the prompt
// goes through Qwen3-VL's chat template, is right-padded to a multiple of 80 tokens (the padding
// is masked inside Qwen3-VL but the transformer attends to it, so the window size is part of the
// recipe), and the hidden states after layers 4, 8, ..., 32 are stacked per token.
//
// Padding takes position id 1, as in the transformers version FLUX.3 was trained with.
import { readQwen3TextEmbeddings } from "../text_encoders/qwen3.ts";
import { encodeQwen3VLTextStreamed, type Qwen3VLTextConfig } from "../text_encoders/qwen3_vl.ts";
import type { ComponentWeightFiles } from "../../loaders/component-weights.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import type { ResidentLayerGroups } from "../../loaders/resident-weights.ts";

/** `text_encoder_out_layers`: the `hidden_states` indices stacked into the prompt embedding. */
const FLUX3_TEXT_OUT_LAYERS: readonly number[] = [4, 8, 12, 16, 20, 24, 28, 32];
/** The text window is the prompt's length rounded up to this many tokens. */
export const FLUX3_TEXT_PAD_MULTIPLE = 80;
export const FLUX3_MAX_SEQUENCE_LENGTH = 8192;
/** Layers streamed per group: one keeps the resident set small. */
const FLUX3_TEXT_LAYERS_PER_GROUP = 1;

interface Flux3Tokenizer {
  encode(text: string): { ids: number[] } | Promise<{ ids: number[] }>;
}

interface Flux3TokenizedPrompt {
  /** The padded window. */
  readonly inputIds: Uint32Array;
  /** Real (unpadded) tokens; the rest are padding. */
  readonly realLength: number;
}

/** Qwen3-VL's chat template for one user message with the generation prompt. */
export function flux3PromptText(prompt: string): string {
  return `<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`;
}

export async function tokenizeFlux3Prompt(tokenizer: Flux3Tokenizer, prompt: string,
  maxSequenceLength = FLUX3_MAX_SEQUENCE_LENGTH): Promise<Flux3TokenizedPrompt> {
  const ids = (await tokenizer.encode(flux3PromptText(prompt))).ids.slice(0, maxSequenceLength);
  const [padId] = (await tokenizer.encode("<|endoftext|>")).ids;
  if (padId === undefined) throw new Error("The tokenizer has no <|endoftext|> padding token");
  const padded = Math.min(Math.ceil(ids.length / FLUX3_TEXT_PAD_MULTIPLE) * FLUX3_TEXT_PAD_MULTIPLE, maxSequenceLength);
  const inputIds = new Uint32Array(padded).fill(padId);
  inputIds.set(ids);
  return { inputIds, realLength: ids.length };
}

/** Position ids: `0..realLength-1`, then 1 for every padding token, the same on all three MRoPE axes. */
export function flux3TextPositions(tokens: Flux3TokenizedPrompt): Int32Array {
  const seq = tokens.inputIds.length, positions = new Int32Array(3 * seq);
  for (let axis = 0; axis < 3; ++axis) {
    for (let i = 0; i < seq; ++i) positions[axis * seq + i] = i < tokens.realLength ? i : 1;
  }
  return positions;
}

/**
 * Write the selected hidden states into the caller's GPU tensor in
 * `[seq, FLUX3_TEXT_OUT_LAYERS.length * hidden]` order as the text encoder runs.
 */
export async function encodeFlux3Prompt(context: KernelContext, weights: ComponentWeightFiles, config: Qwen3VLTextConfig,
  tokens: Flux3TokenizedPrompt, output: KernelGpuTensor,
  /** Keeps the layer groups for the next call; without it each group is destroyed once it has run. */
  resident?: ResidentLayerGroups<KernelGpuTensor>): Promise<void> {
  // Read only the embedding rows used by this prompt.
  const [embeddings] = await readQwen3TextEmbeddings(weights, config, [tokens.inputIds]);
  await encodeQwen3VLTextStreamed(context, weights, config, [{
    inputIds: tokens.inputIds, dropIndex: 0, embeddings, positions: flux3TextPositions(tokens), keyLimit: tokens.realLength,
  }], FLUX3_TEXT_LAYERS_PER_GROUP, { layers: FLUX3_TEXT_OUT_LAYERS, outputs: [output] }, resident);
}
