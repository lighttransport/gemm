import type { Qwen35VisionConfig } from "./qwen35-vision-geometry.ts";
import type { Qwen35VisionParameters } from "./qwen35-vision-parameters.ts";

/** Output name of the `index`-th deepstack merger (Qwen3-VL towers). */
export const qwen35VisionDeepstackOutput = (index: number): string => `deepstack_${index}`;

interface VisionLayers<Tensor, Weight, Linear> {
  view(x: Tensor, shape: readonly number[]): Tensor;
  layerNorm(x: Tensor, scale: Weight, bias: Weight, name: string): Tensor;
  linear(x: Tensor, weights: Linear, epilogue?: { readonly gelu?: "erf" | "tanh"; readonly residual?: Tensor }): Tensor;
  /** Apply the grid's rotary embedding to Q and K, then full noncausal attention. */
  projectQkv?(x: Tensor, packed: Linear, shape: readonly number[]): readonly [Tensor, Tensor, Tensor] | null;
  attention(q: Tensor, k: Tensor, v: Tensor): Tensor;
  tap?(x: Tensor, name: string): void;
  deepstackOutput(index: number, x: Tensor): void;
}

/** The Qwen3.5 and Qwen3-VL transformer blocks and patch mergers. The final merger
 * normalizes each patch before shuffling. Deepstack mergers normalize after shuffling. */
export function emitQwen35VisionBlocks<Tensor, Weight, Linear>(
  config: Qwen35VisionConfig, weights: Qwen35VisionParameters<Weight, Linear>, patches: number,
  embedded: Tensor, { view, layerNorm, linear, attention, projectQkv, tap, deepstackOutput }: VisionLayers<Tensor, Weight, Linear>,
): Tensor {
  const { hiddenSize, numHeads, headDim, spatialMergeSize } = config;
  const mergeArea = spatialMergeSize ** 2;
  const mergedShape = [patches / mergeArea, mergeArea * hiddenSize];
  const headShape = [patches, numHeads, headDim];
  const deepstack = weights.deepstack ?? [];
  for (const [index, merger] of deepstack.entries()) {
    if (!Number.isInteger(merger.layer) || merger.layer < 0 || merger.layer >= config.depth
      || (index > 0 && merger.layer <= deepstack[index - 1].layer)) {
      throw new Error(`Qwen3-VL deepstack layers must be increasing block indices (got ${merger.layer})`);
    }
  }
  let hidden = embedded;
  tap?.(hidden, "embeddings");
  for (const [i, block] of weights.blocks.entries()) {
    const normed = layerNorm(hidden, block.norm1Weight, block.norm1Bias, `v.blk.${i}.ln1`);
    const [q, k, v] = (block.packedQkv && projectQkv?.(normed, block.packedQkv, headShape)) ?? block.qkv.map(projection => view(linear(normed, projection), headShape));
    hidden = linear(view(attention(q, k, v), [patches, hiddenSize]), block.proj, { residual: hidden });
    const normed2 = layerNorm(hidden, block.norm2Weight, block.norm2Bias, `v.blk.${i}.ln2`);
    hidden = linear(linear(normed2, block.fc1, { gelu: "tanh" }), block.fc2, { residual: hidden });
    tap?.(hidden, `block_${i}`);
    const index = deepstack.findIndex(merger => merger.layer === i);
    if (index >= 0) {
      const merger = deepstack[index];
      const shuffled = layerNorm(view(hidden, mergedShape), merger.normWeight, merger.normBias, `v.deepstack.${index}.norm`);
      deepstackOutput(index, linear(linear(shuffled, merger.fc1, { gelu: "erf" }), merger.fc2));
    }
  }
  const normed = layerNorm(hidden, weights.postNormWeight, weights.postNormBias, "v.post_ln");
  tap?.(normed, "merger_norm");
  return linear(linear(view(normed, mergedShape), weights.mergerFc1, { gelu: "erf" }), weights.mergerFc2);
}
