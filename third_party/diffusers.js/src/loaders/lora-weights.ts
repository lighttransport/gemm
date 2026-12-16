/** LoRA adapter weights for diffusion denoisers.
 *
 * Accepted key layouts, each optionally prefixed `transformer.`, `diffusion_model.`
 * or `model.diffusion_model.`:
 *   - PEFT / Diffusers: `<module>.lora_A.weight` and `<module>.lora_B.weight`;
 *   - older Diffusers: `<module>.lora.down.weight` and `<module>.lora.up.weight`;
 *   - Kohya-style dotted names: `<module>.lora_down.weight`, `<module>.lora_up.weight`
 *     and an optional `<module>.alpha`.
 * Only the denoiser takes adapters, as in Diffusers. The scale of a layer is PEFT's:
 * `lora_alpha / r` from the file's `lora_adapter_metadata` (or `/ sqrt(r)` with
 * rsLoRA), or `alpha / rank` from a Kohya `.alpha`; without either it is 1. Weights are
 * widened to f32 exactly and stay unfused: the denoiser adds
 * `scale * up(down(x))` to each adapted projection, so the base weights are untouched.
 */

import { assertSourceDtype, sourceBytesToFloat32, type SourceDtype } from "../utils/dtypes/float.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { getPipelineIo } from "../pipelines/pipeline-runtime.ts";
import type { ReadCounter } from "../utils/io/counted-reads.ts";

/** One adapted linear: `y += scale * up(down(x))`. */
interface LoraLayer {
  /** `lora_A`, f32 `[rank, inFeatures]`. */
  readonly down: Float32Array;
  /** `lora_B`, f32 `[outFeatures, rank]`. */
  readonly up: Float32Array;
  readonly rank: number;
  readonly scale: number;
}

/** An adapter's layers, keyed by the denoiser module they adapt (for example
 *  `transformer_blocks.0.attn.to_q`). */
export type LoraAdapter = ReadonlyMap<string, LoraLayer>;

/** One tensor of a LoRA state dict, already widened to f32. */
export interface LoraTensor {
  readonly shape: readonly number[];
  readonly data: Float32Array;
}

const PREFIXES = ["transformer.", "model.diffusion_model.", "diffusion_model."];
const PAIRS: readonly (readonly [string, string])[] = [
  [".lora_A.weight", ".lora_B.weight"],
  [".lora.down.weight", ".lora.up.weight"],
  [".lora_down.weight", ".lora_up.weight"],
];

interface PeftMetadata {
  readonly alpha?: number;
  readonly rank?: number;
  readonly rsLora: boolean;
  readonly alphaPattern: Readonly<Record<string, number>>;
  readonly rankPattern: Readonly<Record<string, number>>;
}

/** The denoiser half of Diffusers' `lora_adapter_metadata` (a PEFT `LoraConfig`). */
function peftMetadata(metadata: Readonly<Record<string, string>> | null): PeftMetadata | undefined {
  const raw = metadata?.lora_adapter_metadata;
  if (raw === undefined) return undefined;
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    throw new Error("LoRA lora_adapter_metadata is not valid JSON");
  }
  const field = (key: string): unknown => parsed[`transformer.${key}`] ?? parsed[key];
  if (field("use_dora") === true) throw new Error("DoRA adapters are not supported");
  const number = (key: string): number | undefined => {
    const value = field(key);
    if (value === undefined || value === null) return undefined;
    if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`LoRA metadata ${key} must be a number`);
    return value;
  };
  const pattern = (key: string): Record<string, number> => {
    const value = field(key);
    if (value === undefined || value === null) return {};
    if (typeof value !== "object" || Object.values(value).some((v) => typeof v !== "number")) {
      throw new Error(`LoRA metadata ${key} must map module patterns to numbers`);
    }
    return value as Record<string, number>;
  };
  return { alpha: number("lora_alpha"), rank: number("r"), rsLora: field("use_rslora") === true,
    alphaPattern: pattern("alpha_pattern"), rankPattern: pattern("rank_pattern") };
}

/** PEFT matches a pattern key against the end of the module name, at a dot boundary. */
function patternValue(patterns: Readonly<Record<string, number>>, module: string): number | undefined {
  for (const [key, value] of Object.entries(patterns)) {
    if (new RegExp(`(^|\\.)${key}$`).test(module)) return value;
  }
  return undefined;
}

/**
 * Build an adapter from a LoRA state dict. `baseShapes` is the denoiser's weight
 * inventory. Every adapted module must name one
 * of its linears, with matching input and output widths.
 */
export function loraFromStateDict(
  tensors: ReadonlyMap<string, LoraTensor>,
  metadata: Readonly<Record<string, string>> | null,
  baseShapes: Readonly<Record<string, readonly number[]>>,
): LoraAdapter {
  const peft = peftMetadata(metadata);
  const byModule = new Map<string, { down?: LoraTensor; up?: LoraTensor; alpha?: number; kohya: boolean }>();
  for (const [key, tensor] of tensors) {
    if (key.includes("dora_scale") || key.includes("lora_magnitude_vector")) throw new Error("DoRA adapters are not supported");
    const prefix = PREFIXES.find((p) => key.startsWith(p));
    if (/^(text_encoder|te\d?|lora_te\d?)[._]/.test(key)) {
      throw new Error(`LoRA key ${key} adapts the text encoder; only the denoiser takes adapters`);
    }
    if (key.startsWith("lora_unet_")) throw new Error(`Flattened Kohya LoRA keys (${key}) are not supported; use dotted module names`);
    const name = prefix ? key.slice(prefix.length) : key;
    let matched = false;
    for (const [downSuffix, upSuffix] of PAIRS) {
      for (const [suffix, role] of [[downSuffix, "down"], [upSuffix, "up"]] as const) {
        if (!name.endsWith(suffix)) continue;
        const module = name.slice(0, -suffix.length);
        const entry = byModule.get(module) ?? { kohya: false };
        if (entry[role]) throw new Error(`LoRA module ${module} has two ${role} weights`);
        entry[role] = tensor;
        entry.kohya ||= downSuffix === ".lora_down.weight";
        byModule.set(module, entry);
        matched = true;
      }
    }
    if (matched) continue;
    if (name.endsWith(".alpha")) {
      if (tensor.data.length !== 1) throw new Error(`LoRA ${key} must be a scalar`);
      const module = name.slice(0, -".alpha".length);
      const entry = byModule.get(module) ?? { kohya: false };
      entry.alpha = tensor.data[0];
      byModule.set(module, entry);
      continue;
    }
    if (name.endsWith(".diff") || name.endsWith(".diff_b") || name.endsWith(".bias")) {
      throw new Error(`LoRA key ${key} carries a full weight or bias difference, which is not supported`);
    }
    throw new Error(`Unrecognized LoRA key ${key}`);
  }

  const layers = new Map<string, LoraLayer>();
  for (const [module, { down, up, alpha, kohya }] of byModule) {
    if (!down || !up) throw new Error(`LoRA module ${module} needs both its down (A) and up (B) weights`);
    const base = baseShapes[`${module}.weight`];
    if (!base || base.length !== 2) {
      throw new Error(`LoRA module ${module} is not a linear of the denoiser`);
    }
    const [outFeatures, inFeatures] = base;
    const rank = down.shape[0];
    if (down.shape.length !== 2 || up.shape.length !== 2 || down.shape[1] !== inFeatures
      || up.shape[0] !== outFeatures || up.shape[1] !== rank || rank <= 0) {
      throw new Error(`LoRA module ${module}: down [${down.shape}] and up [${up.shape}] do not adapt a [${base}] weight`);
    }
    // Diffusers folds a Kohya alpha into the weights and reads only metadata for PEFT keys.
    let scale = 1;
    if (kohya) {
      if (alpha !== undefined) scale = alpha / rank;
    } else if (peft) {
      const r = patternValue(peft.rankPattern, module) ?? peft.rank ?? rank;
      const a = patternValue(peft.alphaPattern, module) ?? peft.alpha ?? r;
      if (r !== rank) throw new Error(`LoRA module ${module} has rank ${rank}, but its metadata says ${r}`);
      scale = peft.rsLora ? a / Math.sqrt(r) : a / r;
    }
    if (!Number.isFinite(scale)) throw new Error(`LoRA module ${module} has a non-finite scale`);
    layers.set(module, { down: down.data, up: up.data, rank, scale });
  }
  if (layers.size === 0) throw new Error("LoRA file has no adapter weights");
  return layers;
}

/** A LoRA safetensors file's tensors, widened to f32, and its metadata. */
export async function readLoraStateDict(location: { root: string; file: string }, reads?: ReadCounter):
Promise<{ tensors: Map<string, LoraTensor>; metadata: Readonly<Record<string, string>> | null }> {
  const source = await getPipelineIo().openSafeTensorsResource(location.root, location.file, { reads });
  try {
    const names = source.names();
    for (const name of names) assertSourceDtype(source.info(name).dtype);
    // One streamed pass, coalesced and several reads at once: an adapter holds a thousand small
    // tensors, and a read apiece is a round trip apiece. A chunk's bytes last only for its callback.
    const read = new Map<string, LoraTensor>();
    await source.streamAll(({ bytes, tensors }) => {
      for (const { name, offset, length } of tensors) {
        const { dtype, shape } = source.info(name);
        read.set(name, { shape, data: sourceBytesToFloat32(dtype as SourceDtype, bytes.slice(offset, offset + length)) });
      }
    });
    return { tensors: new Map(names.map((name) => [name, read.get(name)!])), metadata: source.metadata };
  } finally {
    await source.close();
  }
}

/** Read a LoRA safetensors file into an adapter for these denoiser weights. */
export async function readLora(
  location: { root: string; file: string },
  baseShapes: Readonly<Record<string, readonly number[]>>,
  reads?: ReadCounter,
): Promise<LoraAdapter> {
  const { tensors, metadata } = await readLoraStateDict(location, reads);
  return loraFromStateDict(tensors, metadata, baseShapes);
}

/** One active adapter layer on the device: `y += scale * up(down(x))`. */
export interface LoraGpuLayer {
  /** f32 `[rank, inFeatures]`. */
  readonly down: KernelGpuTensor;
  /** f32 `[outFeatures, rank]`. */
  readonly up: KernelGpuTensor;
  readonly scale: number;
}

/** The active adapters' layers keyed by the module they adapt, applied in order. */
export type LoraGpuLayers = Readonly<Record<string, readonly LoraGpuLayer[]>>;

/** Upload the active adapters' layers, scaled by their weights and `callScale` (Diffusers'
 *  `attention_kwargs["scale"]`). The caller destroys `tensors` once its graphs are done with them. */
export function uploadLora(context: KernelContext, active: readonly { adapter: LoraAdapter; weight: number }[],
  callScale: number): { lora: LoraGpuLayers; tensors: KernelGpuTensor[] } {
  const lora: Record<string, LoraGpuLayer[]> = {};
  const tensors: KernelGpuTensor[] = [];
  try {
    for (const { adapter, weight } of active) {
      for (const [module, layer] of adapter) {
        const down = context.constant({ shape: [layer.rank, layer.down.length / layer.rank], data: layer.down });
        tensors.push(down);
        const up = context.constant({ shape: [layer.up.length / layer.rank, layer.rank], data: layer.up });
        tensors.push(up);
        (lora[module] ??= []).push({ down, up, scale: layer.scale * weight * callScale });
      }
    }
    return { lora, tensors };
  } catch (error) {
    for (const tensor of tensors) tensor.destroy();
    throw error;
  }
}
