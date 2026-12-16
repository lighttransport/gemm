/** Explicit, local GGUF weight mapping for the Qwen Image 2.1 components. */
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { FLOAT_TYPES } from "../../loaders/gguf-pack.ts";
import { QWEN3_VL_TEXT_EMBEDDING } from "../text_encoders/qwen3.ts";
import { qwen3VLDecoderShapes, type Qwen3VLTextConfig } from "../text_encoders/qwen3_vl.ts";
import { qwenImage21TransformerWeightShapes } from "./qwen-image21-transformer-config.ts";
import type { GGUFTensorIndex } from "../../utils/gguf/reader.ts";
import type { QwenImage21TransformerConfig } from "./qwen-image21-transformer-config.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";
import {
  checkGgufEntry, loadKernelGgufFile, readGgufEmbeddingRows, type GgufWeightMap, type GgufWeights,
} from "../../loaders/gguf-weights.ts";

type Component = "transformer" | "text_encoder";

/** GGUF combines the two 12288-row MLP projections into one 24576-row tensor. */
function sourceName(component: Component, name: string): string {
  if (component === "transformer") {
    const fused = name.replace(/\.img_mlp\.(gate_layer|proj)\.weight$/, ".img_mlp.gate_up.weight");
    return `model.diffusion_model.${fused}`;
  }
  if (name === QWEN3_VL_TEXT_EMBEDDING) return "token_embd.weight";
  const match = /^model\.language_model\.layers\.(\d+)\.(.+)\.weight$/.exec(name);
  if (!match) throw new Error(`No Qwen3-VL GGUF mapping for ${name}`);
  const suffix: Record<string, string> = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
  };
  const mapped = suffix[match[2]];
  if (!mapped) throw new Error(`No Qwen3-VL GGUF mapping for ${name}`);
  return `blk.${match[1]}.${mapped}.weight`;
}

export function qwenImage21GgufMap(component: Component, shapes: Readonly<Record<string, readonly number[]>>): GgufWeightMap {
  const mapped: GgufWeightMap = new Map();
  for (const [name, shape] of Object.entries(shapes)) {
    const source = sourceName(component, name);
    const current = mapped.get(source);
    if (current) {
      if (component !== "transformer" || !source.endsWith(".img_mlp.gate_up.weight")
        || current.shape.length !== 2 || shape.length !== 2
        || current.shape[1] !== shape[1] || current.targets.length !== 1) {
        throw new Error(`Unexpected shared Qwen GGUF tensor ${source}`);
      }
      current.shape = [current.shape[0] + shape[0], shape[1]];
      current.targets.push({ name, rowOffset: current.shape[0] - shape[0] });
    } else {
      mapped.set(source, { shape, targets: [{ name, rowOffset: 0 }] });
    }
  }
  return mapped;
}

export function validateQwenImage21Gguf(source: GGUFTensorIndex, component: Component,
  shapes: Readonly<Record<string, readonly number[]>>): ReturnType<typeof qwenImage21GgufMap> {
  if (component === "text_encoder" && source.metadata["general.architecture"] !== "qwen3vl") {
    throw new Error("Qwen-Image text GGUF must have qwen3vl architecture");
  }
  const mapped = qwenImage21GgufMap(component, shapes);
  for (const [sourceName, { shape, targets }] of mapped) {
    const info = checkGgufEntry(source, sourceName, shape, "Qwen", true);
    if (targets.length === 2 && (!targets[0].name.endsWith(".img_mlp.gate_layer.weight")
      || !targets[1].name.endsWith(".img_mlp.proj.weight"))) {
      throw new Error(`Qwen GGUF ${sourceName}: gate/up order is invalid`);
    }
    if (targets.length === 2 && FLOAT_TYPES.has(info.type)) {
      throw new Error(`Qwen GGUF ${sourceName}: dense fused gate/up is not supported`);
    }
  }
  return mapped;
}

/** Loads source blocks into compact GPU packs; only scalar weights stay dense. The text encoder's
 *  embedding table stays in the file: a prompt reads its rows (readQwenImage21GgufEmbeddings). */
export function loadQwenKernelGguf(context: KernelContext, path: string, component: Component,
  config: Qwen3VLTextConfig | QwenImage21TransformerConfig, reads?: ReadCounter): Promise<GgufWeights<KernelGpuTensor>> {
  return loadKernelGgufFile(context, path, source => {
    if (component === "transformer") {
      return validateQwenImage21Gguf(source, component, qwenImage21TransformerWeightShapes(config as QwenImage21TransformerConfig));
    }
    const text = config as Qwen3VLTextConfig;
    const mapped = validateQwenImage21Gguf(source, component, {
      [QWEN3_VL_TEXT_EMBEDDING]: [text.vocab_size, text.hidden_size], ...qwen3VLDecoderShapes(text),
    });
    mapped.delete(sourceName(component, QWEN3_VL_TEXT_EMBEDDING));
    return mapped;
  }, { reads });
}

/** The prompts' embedding rows from a text GGUF, each row dequantized as read: a prompt reads a
 *  few dozen rows of any GGML type, so the table never goes to the device. */
export function readQwenImage21GgufEmbeddings(path: string, c: Qwen3VLTextConfig,
  prompts: readonly Uint32Array[], reads?: ReadCounter): Promise<Float32Array[]> {
  return readGgufEmbeddingRows(path, sourceName("text_encoder", QWEN3_VL_TEXT_EMBEDDING), c.vocab_size, c.hidden_size, prompts, reads);
}
