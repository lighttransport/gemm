/** Config-derived tensor inventory and host-only position/timestep constants. */

export interface QwenImage21TransformerConfig {
  attention_head_dim: number;
  axes_dims_rope: readonly [number, number, number];
  context_in_dim: number;
  in_channels: number;
  num_attention_heads: number;
  num_layers: number;
  out_channels: number;
  patch_size: number;
  mlp_ratio: number;
  eps: number;
  causal_condition: boolean;
}

/** Weights that see only the timestep: after the schedule's conditioning is
 *  computed they are no longer read. */
export const QWEN_IMAGE21_CONDITIONING_WEIGHTS: readonly string[] = [
  "time_text_embed.timestep_embedder.linear_1.weight",
  "time_text_embed.timestep_embedder.linear_2.weight",
  "modulation.1.weight",
  "norm_out.linear.weight",
];

export function qwenImage21TransformerWeightShapes(c: QwenImage21TransformerConfig): Record<string, readonly number[]> {
  const d = c.num_attention_heads * c.attention_head_dim;
  const mlp = d * c.mlp_ratio;
  const out: Record<string, readonly number[]> = {
    "img_in.weight": [d, c.in_channels * c.patch_size * c.patch_size],
    "txt_in.text_norm.weight": [c.context_in_dim],
    "txt_in.in_layer.weight": [d, c.context_in_dim],
    "txt_in.out_layer.weight": [d, d],
    "time_text_embed.timestep_embedder.linear_1.weight": [d, 256],
    "time_text_embed.timestep_embedder.linear_2.weight": [d, d],
    "modulation.1.weight": [4 * d, d],
    "norm_out.linear.weight": [d, d],
    "proj_out.weight": [c.out_channels * c.patch_size * c.patch_size, d],
  };
  for (let i = 0; i < c.num_layers; ++i) {
    const p = `transformer_blocks.${i}`;
    out[`${p}.attn.norm_q.weight`] = [c.attention_head_dim];
    out[`${p}.attn.norm_k.weight`] = [c.attention_head_dim];
    out[`${p}.attn.to_q.weight`] = [d, d];
    out[`${p}.attn.to_k.weight`] = [d, d];
    out[`${p}.attn.to_v.weight`] = [d, d];
    out[`${p}.attn.to_out.0.weight`] = [d, d];
    out[`${p}.img_mlp.gate_layer.weight`] = [mlp, d];
    out[`${p}.img_mlp.proj.weight`] = [mlp, d];
    out[`${p}.img_mlp.out.weight`] = [d, mlp];
  }
  return out;
}

/** Matches QwenImage21TemporalTimesteps: 256 channels, cos half followed by sin half. */
export function qwenImage21TimeEmbedding(timestep: number): Float32Array {
  const half = 128;
  const out = new Float32Array(256);
  for (let j = 0; j < half; ++j) {
    const angle = timestep * Math.exp(-Math.log(10000) * j / half);
    out[j] = Math.cos(angle);
    out[half + j] = Math.sin(angle);
  }
  return out;
}

/** One run of the joint sequence: text rows, or an image block of `[height, width]` latent tokens. */
export type QwenImage21RopeBlock = { readonly text: number } | { readonly image: readonly [number, number] };

/** Diffusers' `QwenImage21Rope` over the joint sequence, flattened to interleaved real
 *  pairs for RopeApply. Text rows advance one position on all three axes; an image
 *  block sits at the current position on the frame axis, lays its rows and columns
 *  out centred on zero, and moves the position on by `max(height, width)`. */
export function qwenImage21RopeTables(
  blocks: readonly QwenImage21RopeBlock[],
  axesDims: readonly [number, number, number],
): { cos: Float32Array; sin: Float32Array } {
  if (axesDims.reduce((a, b) => a + b, 0) % 2 || axesDims.some((d) => d <= 0 || d % 2)) {
    throw new Error("Qwen-Image RoPE axis widths must be positive and even");
  }
  const rows = blocks.reduce((sum, block) => sum + ("text" in block ? block.text : block.image[0] * block.image[1]), 0);
  const pairs = axesDims.reduce((a, b) => a + b, 0) / 2;
  const cos = new Float32Array(rows * pairs);
  const sin = new Float32Array(cos.length);
  let token = 0, position = 0;
  const emit = (axes: readonly [number, number, number]): void => {
    let pair = 0;
    for (let axis = 0; axis < 3; ++axis) {
      const dim = axesDims[axis];
      for (let j = 0; j < dim / 2; ++j, ++pair) {
        const angle = axes[axis] / Math.pow(10000, 2 * j / dim);
        cos[token * pairs + pair] = Math.cos(angle);
        sin[token * pairs + pair] = Math.sin(angle);
      }
    }
    ++token;
  };
  for (const block of blocks) {
    if ("text" in block) {
      for (let i = 0; i < block.text; ++i, ++position) emit([position, position, position]);
      continue;
    }
    const [height, width] = block.image;
    for (let local = 0; local < height * width; ++local) {
      emit([position, Math.floor(local / width) - (height - Math.floor(height / 2)),
        local % width - (width - Math.floor(width / 2))]);
    }
    position += Math.max(height, width);
  }
  return { cos, sin };
}
