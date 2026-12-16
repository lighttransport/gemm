/** Qwen-Image 2.1 prompt preparation.
 *
 * Diffusers passes the raw template to Qwen3VLProcessor, rather than calling
 * apply_chat_template for the whole prompt. The transformer was trained on
 * the hidden states after the leading system message has been removed. With
 * condition images the user turn opens with `<imageN><|vision_start|><|image_pad|><|vision_end|>`
 * per image, and the processor repeats each `<|image_pad|>` once per merged
 * vision token.
 */

const SYSTEM_MESSAGE = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

interface QwenImage21Tokenizer {
  encode(text: string): { ids: number[] } | Promise<{ ids: number[] }>;
}

export interface QwenImage21TokenizedPrompt {
  /** Tokens the language model reads, including the system message. */
  inputIds: Uint32Array;
  /** Number of leading system-message hidden states to discard. */
  dropIndex: number;
  /** Per condition image, the index of its first `<|image_pad|>` token and the count. */
  imageRuns: { start: number; tokens: number }[];
}

/** `imageTokens` holds each condition image's merged vision-token count. */
export function qwenImage21PromptTemplate(prompt: string, imageTokens: readonly number[] = []): string {
  const text = prompt.length === 0 ? " " : prompt;
  const vision = imageTokens.map((tokens, i) =>
    `${i ? " " : ""}<image${i + 1}><|vision_start|>${"<|image_pad|>".repeat(tokens)}<|vision_end|>`).join("");
  return `${SYSTEM_MESSAGE}<|im_start|>user\n${vision}${text}<|im_end|>\n`
    + "<|im_start|>assistant\n";
}

export async function tokenizeQwenImage21Prompt(
  tokenizer: QwenImage21Tokenizer,
  prompt: string,
  images: { imageTokens: readonly number[]; imageTokenId: number } = { imageTokens: [], imageTokenId: -1 },
): Promise<QwenImage21TokenizedPrompt> {
  const [systemIds, allIds] = await Promise.all([
    tokenizer.encode(SYSTEM_MESSAGE),
    tokenizer.encode(qwenImage21PromptTemplate(prompt, images.imageTokens)),
  ]);
  const dropIndex = systemIds.ids.length;
  if (allIds.ids.length <= dropIndex) throw new Error("Qwen-Image prompt produced no context tokens");
  if (!systemIds.ids.every((id, i) => id === allIds.ids[i])) {
    throw new Error("Qwen-Image tokenizer changed the system-message prefix");
  }
  const imageRuns: { start: number; tokens: number }[] = [];
  allIds.ids.forEach((id, i) => {
    if (id !== images.imageTokenId) return;
    const run = imageRuns.at(-1);
    if (run && run.start + run.tokens === i) ++run.tokens;
    else imageRuns.push({ start: i, tokens: 1 });
  });
  if (imageRuns.length !== images.imageTokens.length || imageRuns.some((run, i) => run.tokens !== images.imageTokens[i])) {
    throw new Error("Qwen-Image prompt tokens do not hold one <|image_pad|> run per condition image");
  }
  return { inputIds: Uint32Array.from(allIds.ids), dropIndex, imageRuns };
}
