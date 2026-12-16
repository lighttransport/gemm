/** LoRA adapters for the Wan denoiser, read the way Diffusers' `WanLoraLoaderMixin` reads them.
 *
 * Besides the layouts the Qwen-Image reader takes, a file may name modules as the original Wan
 * model does under `diffusion_model.` (`blocks.0.self_attn.q`, `blocks.0.ffn.0`, `head.head`,
 * `text_embedding.0`), which map to Diffusers' names, and a layer may carry a bias
 * (`<module>.diff_b`, or PEFT's `<module>.lora_B.bias`): it adds `scale * up(down(x)) + bias`,
 * a Kohya `.alpha` scaling the product only. As in Diffusers, the differences such files hold
 * for norm weights, for the patch embedding's bias, and for a time projection bias that comes
 * without its matrices are not applied. A full weight difference of any other module is refused.
 */
import { loraFromStateDict, readLoraStateDict, type LoraAdapter, type LoraTensor } from "../../loaders/lora-weights.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";

/** An adapter's layers and their biases, keyed by the linear they adapt (for example `blocks.0.attn1.to_q`). */
export interface WanLoraAdapter {
  readonly layers: LoraAdapter;
  readonly biases: ReadonlyMap<string, Float32Array>;
}

const RENAMES: readonly (readonly [RegExp, string])[] = [
  [/^(blocks\.\d+)\.self_attn\./, "$1.attn1."], [/^(blocks\.\d+)\.cross_attn\./, "$1.attn2."],
  [/^(blocks\.\d+\.attn[12])\.([qkv])$/, "$1.to_$2"], [/^(blocks\.\d+\.attn[12])\.o$/, "$1.to_out.0"],
  [/^(blocks\.\d+)\.ffn\.0$/, "$1.ffn.net.0.proj"], [/^(blocks\.\d+)\.ffn\.2$/, "$1.ffn.net.2"],
  [/^head\.head$/, "proj_out"], [/^time_projection\.1$/, "condition_embedder.time_proj"],
  [/^(text|time)_embedding\.0$/, "condition_embedder.$1_embedder.linear_1"], [/^(text|time)_embedding\.2$/, "condition_embedder.$1_embedder.linear_2"],
];

/** Build an adapter from a LoRA state dict; `baseShapes` is `wanTransformerWeightShapes`. */
export function wanLoraFromStateDict(tensors: ReadonlyMap<string, LoraTensor>, metadata: Readonly<Record<string, string>> | null,
  baseShapes: Readonly<Record<string, readonly number[]>>): WanLoraAdapter {
  const original = [...tensors.keys()].some((key) => key.startsWith("diffusion_model."));
  const matrices = new Map<string, LoraTensor>(), biases = new Map<string, Float32Array>();
  for (const [key, tensor] of tensors) {
    const name = key.replace(/^(transformer|diffusion_model)\./, ""), at = name.search(/\.(diff|diff_b|alpha|lora_\w+\.(weight|bias))$/);
    if (at < 0 || !original) {
      if (name.endsWith(".lora_B.bias")) biases.set(name.slice(0, -".lora_B.bias".length), tensor.data);
      else matrices.set(name, tensor);
      continue;
    }
    const module = RENAMES.reduce((renamed, [from, to]) => renamed.replace(from, to), name.slice(0, at)), suffix = name.slice(at);
    if (suffix === ".diff_b" || suffix === ".lora_B.bias") biases.set(module, tensor.data);
    else if (suffix !== ".diff") matrices.set(module + suffix.replace("lora_A", "lora_down").replace("lora_B", "lora_up"), tensor);
    else if (!module.includes("norm")) throw new Error(`LoRA key ${key} carries a full weight difference, which is not supported`);
  }
  const layers = loraFromStateDict(matrices, metadata, baseShapes);
  for (const [module, bias] of biases) {
    if (layers.has(module)) {
      if (bias.length !== baseShapes[`${module}.weight`]![0]) throw new Error(`LoRA module ${module}: its bias has ${bias.length} values`);
    } else if (module.includes("norm") || module === "patch_embedding" || module === "condition_embedder.time_proj") biases.delete(module);
    else throw new Error(`LoRA module ${module} has a bias and no low-rank update`);
  }
  return { layers, biases };
}

/** Read a LoRA safetensors file into an adapter for these denoiser weights. */
export async function readWanLora(location: { root: string; file: string }, baseShapes: Readonly<Record<string, readonly number[]>>,
  reads?: ReadCounter): Promise<WanLoraAdapter> {
  const { tensors, metadata } = await readLoraStateDict(location, reads);
  return wanLoraFromStateDict(tensors, metadata, baseShapes);
}
