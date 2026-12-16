// ACE-Step's text encoder, transformers' `Qwen3Model` (Qwen3-Embedding-0.6B): causal Qwen3 layers and
// a final RMS norm, whose `last_hidden_state` conditions the denoiser. The lyrics only read its
// embedding rows from the checkpoint. The layer weights stay in BF16.
import { compileGraph, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { QWEN3_ATTENTION, qwen3LayerShapes, readQwen3TextEmbeddings, type Qwen3Config } from "../text_encoders/qwen3.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { readComponentWeights, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import { aceStepLayers, aceStepOps, qwen3Layer, rotaryTables } from "./ace-step-layers.ts";

/** `text_encoder/config.json`. */
export interface Qwen3TextConfig extends Qwen3Config {
  readonly model_type: string;
  readonly rope_scaling?: unknown;
  readonly use_sliding_window?: boolean;
}

const EMBEDDING = "embed_tokens.weight";

/** The checked config; transformers 5 saves `rope_parameters` where earlier versions saved `rope_theta` and `rope_scaling`. */
export function qwen3TextConfig(json: Qwen3TextConfig & { readonly rope_parameters?: { readonly rope_type?: string; readonly rope_theta: number } }): Qwen3TextConfig {
  const rope = json.rope_parameters;
  const c = rope ? { ...json, rope_theta: rope.rope_theta, rope_scaling: rope.rope_type === "default" ? null : rope } : json;
  if (c.model_type !== "qwen3" || c.rope_scaling != null || c.use_sliding_window || !(c.rope_theta > 0)) {
    throw new Error("Qwen3Model: only a Qwen3 config with default rotary positions and full attention is supported");
  }
  return c;
}

/** Every tensor the layers read, by name; the embedding table is read row by row instead. */
export function qwen3WeightShapes(c: Qwen3TextConfig): Record<string, readonly number[]> {
  const shapes: Record<string, readonly number[]> = { "norm.weight": [c.hidden_size] };
  for (let i = 0; i < c.num_hidden_layers; ++i) Object.assign(shapes, qwen3LayerShapes(`layers.${i}`, c));
  return shapes;
}

/** Upload the layers: the matrices as BF16 words, the norms widened to f32. */
export function loadQwen3(context: KernelContext, files: ComponentWeightFiles, c: Qwen3TextConfig): Promise<Record<string, KernelGpuTensor>> {
  const shapes = qwen3WeightShapes(c);
  return readComponentWeights(files, "text_encoder", (source) =>
    uploadWeights(context, source, shapes, { convert: (name) => shapes[name]!.length === 2 ? undefined : "float32" }));
}

/** The embedding rows of each id list, widened exactly from the BF16 table. */
export function readQwen3Embeddings(files: ComponentWeightFiles, c: Qwen3TextConfig, ids: readonly Uint32Array[]): Promise<Float32Array[]> {
  return readQwen3TextEmbeddings(files, c, ids, EMBEDDING);
}

/** `last_hidden_state` `[seq, hidden_size]` of one unpadded prompt, from its embedding rows. */
export async function encodeQwen3(context: KernelContext, c: Qwen3TextConfig, weights: Readonly<Record<string, KernelGpuTensor>>,
  embeddings: Float32Array): Promise<Float32Array> {
  const h = c.hidden_size, seq = embeddings.length / h;
  if (!Number.isInteger(seq) || seq <= 0) throw new Error("Qwen3 prompt embedding shape mismatch");
  const k = await aceStepOps(), rope = rotaryTables(seq, c.head_dim, c.rope_theta);
  const graph = await compileGraph({ context, precomputeConstants: false, inputs: { embeds: { dtype: "float32", shape: [seq, h] } } }, (g, { embeds }) => {
    const layers = aceStepLayers(g, k, weights, c);
    let hidden = embeds!;
    for (let i = 0; i < c.num_hidden_layers; ++i) {
      hidden = qwen3Layer(layers, `layers.${i}`, QWEN3_ATTENTION, hidden, h, c.intermediate_size, rope, { causal: true });
    }
    return { last_hidden_state: layers.norm("norm.weight", hidden, seq, h) };
  });
  try {
    await graph.run({ embeds: embeddings });
    return await graph.outputs.last_hidden_state.read() as Float32Array;
  } finally {
    graph.destroy();
  }
}
