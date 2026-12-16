interface AttentionTilePolicyInput {
  useSubgroups: boolean;
  inputDtype: string;
  outputDtype: string;
  headDim: number;
}

/** Select the attention query tile from the precision, head width and device features. */
export function flashAttentionQueryTile({
  useSubgroups,
  inputDtype,
  outputDtype,
  headDim,
}: AttentionTilePolicyInput): number {
  const aligned = headDim > 0 && headDim % 4 === 0;
  const f16 = inputDtype === "float16" && outputDtype === "float16";
  const f32 = inputDtype === "float32" && outputDtype === "float32";
  if (aligned && f16 && useSubgroups && headDim >= 64 && headDim <= 256) return 32;
  if (aligned && f16 && headDim > 256 && headDim <= 512) return 4;
  if (aligned && f16 && headDim <= 256) return 2;
  if (aligned && f32 && headDim >= 64 && headDim <= 128) return 2;
  return 1;
}

// Pair the key tile with the selected query tile so every caller builds the same
// manifest request.
export function flashAttentionKTile(qTile: number): number {
  return qTile === 32 ? 64 : 32;
}

export function attentionScale(headDim: number): number {
  // Match the shader literal; full JavaScript precision changes generated output.
  return Number((1 / Math.sqrt(headDim)).toFixed(8));
}
