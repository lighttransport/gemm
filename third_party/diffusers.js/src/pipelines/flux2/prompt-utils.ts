export const FLUX2_TEXT_SEQUENCE_LENGTH = 512;

export interface Flux2TokenizerLike {
  config: {
    pad_token: string;
  };
  encode(text: string): { ids: number[] } | Promise<{ ids: number[] }>;
  token_to_id(token: string): number;
}

export interface Flux2ChatTemplateLike {
  render(context: Record<string, unknown>): string;
}

export interface Flux2TokenizerConfig {
  bos_token?: string;
  eos_token?: string;
}

interface PrepareFlux2PromptInputIdsOptions {
  chatTemplate: Flux2ChatTemplateLike;
  tokenizerConfig: Flux2TokenizerConfig;
  maxSequenceLength?: number;
}

interface Flux2PromptInputIds {
  inputIds: Uint32Array;
  tokenCount: number;
  sourceTokenCount: number;
  maxSequenceLength: number;
}

export async function prepareFlux2PromptInputIds(
  tokenizer: Flux2TokenizerLike,
  prompt: string,
  {
  chatTemplate,
  tokenizerConfig,
  maxSequenceLength = FLUX2_TEXT_SEQUENCE_LENGTH,
}: PrepareFlux2PromptInputIdsOptions,
): Promise<Flux2PromptInputIds> {
  const { ids } = await tokenizer.encode(chatTemplate.render({
    messages: [{ role: "user", content: prompt }],
    tools: null,
    bos_token: tokenizerConfig.bos_token,
    eos_token: tokenizerConfig.eos_token,
    add_generation_prompt: true,
    enable_thinking: false,
  }));
  const rawIds = ids.slice(0, maxSequenceLength);
  const inputIds = new Uint32Array(maxSequenceLength);
  inputIds.fill(tokenizer.token_to_id(tokenizer.config.pad_token));
  for (let i = 0; i < rawIds.length; ++i) inputIds[i] = rawIds[i];
  return {
    inputIds,
    tokenCount: rawIds.length,
    sourceTokenCount: ids.length,
    maxSequenceLength,
  };
}

export function formatFlux2TokenSummary({
  tokenCount,
  sourceTokenCount,
  maxSequenceLength,
}: Omit<Flux2PromptInputIds, "inputIds">): string {
  return `${tokenCount}/${maxSequenceLength}${sourceTokenCount > maxSequenceLength ? ` (truncated from ${sourceTokenCount})` : ""}`;
}
