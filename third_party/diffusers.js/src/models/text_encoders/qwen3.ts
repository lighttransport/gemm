// Qwen3 decoder shapes and on-demand BF16 token embeddings, shared by Qwen3 and Qwen3-VL.
import { bf16BytesToFloat32Into } from "../../utils/dtypes/float.ts";
import { drainAll } from "../../utils/io/drain.ts";
import { checkedWeightDtype, readComponentWeights, type ComponentWeightFiles } from "../../loaders/component-weights.ts";

export interface Qwen3Config {
  readonly vocab_size: number;
  readonly hidden_size: number;
  readonly intermediate_size: number;
  readonly num_attention_heads: number;
  readonly num_key_value_heads: number;
  readonly head_dim: number;
  readonly num_hidden_layers: number;
  readonly rope_theta: number;
  readonly rms_norm_eps: number;
}

/** Names of a Qwen3-style layer's attention weights below `self_attn`. */
export interface Qwen3AttentionNames {
  readonly q: string; readonly k: string; readonly v: string; readonly o: string;
  readonly qNorm: string; readonly kNorm: string;
}
/** transformers' Qwen3 names. */
export const QWEN3_ATTENTION: Qwen3AttentionNames = { q: "q_proj", k: "k_proj", v: "v_proj", o: "o_proj", qNorm: "q_norm", kNorm: "k_norm" };

/** One Qwen3-style decoder layer's weight shapes under `prefix` (`.../layers.<i>`). */
export function qwen3LayerShapes(prefix: string,
  c: Pick<Qwen3Config, "hidden_size" | "intermediate_size" | "num_attention_heads" | "num_key_value_heads" | "head_dim">,
  names = QWEN3_ATTENTION): Record<string, readonly [number] | readonly [number, number]> {
  // The attention width can differ from the hidden size.
  const h = c.hidden_size, hd = c.head_dim;
  const q = c.num_attention_heads * hd, kv = c.num_key_value_heads * hd, inter = c.intermediate_size;
  return {
    [`${prefix}.input_layernorm.weight`]: [h],
    [`${prefix}.post_attention_layernorm.weight`]: [h],
    [`${prefix}.self_attn.${names.qNorm}.weight`]: [hd],
    [`${prefix}.self_attn.${names.kNorm}.weight`]: [hd],
    [`${prefix}.self_attn.${names.q}.weight`]: [q, h],
    [`${prefix}.self_attn.${names.k}.weight`]: [kv, h],
    [`${prefix}.self_attn.${names.v}.weight`]: [kv, h],
    [`${prefix}.self_attn.${names.o}.weight`]: [h, q],
    [`${prefix}.mlp.gate_proj.weight`]: [inter, h],
    [`${prefix}.mlp.up_proj.weight`]: [inter, h],
    [`${prefix}.mlp.down_proj.weight`]: [h, inter],
  };
}

// Qwen3VLForConditionalGeneration wraps Qwen3VLModel under `model`.
export const QWEN3_VL_BASE_EMBEDDING = "language_model.embed_tokens.weight";
export const QWEN3_VL_TEXT_EMBEDDING = `model.${QWEN3_VL_BASE_EMBEDDING}`;

/** Read each distinct BF16 embedding row once and widen it to float32.
 *  Out-of-range token IDs select the last row. */
export async function gatherQwen3Bf16Embeddings(
  inputIds: Uint32Array, vocab: number, dim: number,
  readRow: (row: number) => Promise<Uint8Array>,
): Promise<Float32Array> {
  const out = new Float32Array(inputIds.length * dim);
  const ids = Array.from(inputIds, (id) => Math.min(id, vocab - 1));
  // Finish outstanding reads before the caller closes the checkpoint on failure.
  const rows = new Map(await drainAll([...new Set(ids)].map(async row => [row, await readRow(row)] as const)));
  for (let i = 0; i < ids.length; ++i) {
    const bytes = rows.get(ids[i]!)!;
    if (bytes.byteLength !== dim * 2) throw new Error("Qwen3 embedding row has an invalid byte length");
    bf16BytesToFloat32Into(bytes, out, i * dim);
  }
  return out;
}

/** Read only the BF16 embedding rows used by the prompts. */
export function readQwen3TextEmbeddings(
  files: ComponentWeightFiles,
  c: Pick<Qwen3Config, "vocab_size" | "hidden_size">,
  prompts: readonly Uint32Array[],
  embedding = QWEN3_VL_TEXT_EMBEDDING,
): Promise<Float32Array[]> {
  const { vocab_size: vocab, hidden_size: dim } = c;
  return readComponentWeights(files, "text_encoder", async (source) => {
    checkedWeightDtype(source, embedding, [vocab, dim], ["BF16"]);
    const rows: Float32Array[] = [];
    for (const inputIds of prompts) {
      rows.push(await gatherQwen3Bf16Embeddings(inputIds, vocab, dim,
        (row) => source.tensorByteRange(embedding, row * dim * 2, (row + 1) * dim * 2)));
    }
    return rows;
  });
}
