// The tensors a Qwen3.5 / Qwen3-VL vision tower runs on, over the weight and linear types of whichever
// loader holds them, and the patch-embedding fold every loader applies.

export interface Qwen35VisionBlockWeights<Weight, Linear> {
  readonly norm1Weight: Weight;
  readonly norm1Bias: Weight;
  /** `attn.qkv` as its q, k and v row ranges. */
  readonly qkv: readonly [Linear, Linear, Linear];
  /** Backing for the three row ranges when a grid can use the plane-major kernel. */
  readonly packedQkv?: Linear;
  readonly proj: Linear;
  readonly norm2Weight: Weight;
  readonly norm2Bias: Weight;
  readonly fc1: Linear;
  readonly fc2: Linear;
}

/** A Qwen3-VL deepstack merger: block `layer`'s output, viewed as merged rows, through
 *  LayerNorm (post-shuffle), fc1, erf-GELU and fc2. */
interface Qwen35VisionDeepstackWeights<Weight, Linear> {
  readonly layer: number;
  readonly normWeight: Weight;
  readonly normBias: Weight;
  readonly fc1: Linear;
  readonly fc2: Linear;
}

export interface Qwen35VisionParameters<Weight, Linear> {
  /** Folded patch embedding, f32 `[hidden, inChannels * patch * patch]` in (c, y, x) order. */
  readonly patchWeight: Weight;
  readonly patchBias: Weight;
  /** Host copy of `pos_embed.weight`, `[positions, hidden]` row-major. Empty in a metadata-only load. */
  readonly positionTable: Float32Array;
  readonly blocks: readonly Qwen35VisionBlockWeights<Weight, Linear>[];
  readonly postNormWeight: Weight;
  readonly postNormBias: Weight;
  readonly mergerFc1: Linear;
  readonly mergerFc2: Linear;
  /** Qwen3-VL towers only: the deepstack mergers, in layer order. Qwen3.5 has none. */
  readonly deepstack?: readonly Qwen35VisionDeepstackWeights<Weight, Linear>[];
}

/** `W0 + W1` in f32, element by element: the Conv3d of a frame repeated across both slices. */
export function foldPatchEmbedding(slice0: Float32Array, slice1: Float32Array): Float32Array {
  if (slice0.length !== slice1.length) throw new Error("patch-embedding slices differ in size");
  const out = new Float32Array(slice0.length);
  for (let i = 0; i < out.length; ++i) out[i] = slice0[i] + slice1[i];
  return out;
}
