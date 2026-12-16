// Each pipeline family declares its supported Hub repositories in checkpoints.ts.
// For a GGUF denoiser, `base` identifies the snapshot with the remaining components.

import { checkpoints as wan } from "../pipelines/wan/checkpoints.ts";
import { checkpoints as qwenImage21 } from "../pipelines/qwenimage21/checkpoints.ts";
import { checkpoints as flux2Klein } from "../pipelines/flux2/checkpoints.ts";
import { checkpoints as flux3Klein } from "../modular_pipelines/flux3/checkpoints.ts";
import { checkpoints as kandinskyImageSR } from "../modular_pipelines/kandinsky_imagesr/checkpoints.ts";
import { checkpoints as aceStep } from "../pipelines/ace_step/checkpoints.ts";
import { checkpoints as dreamLite } from "../pipelines/dreamlite/checkpoints.ts";
import { checkpoints as ideogram46 } from "../pipelines/ideogram4_6/checkpoints.ts";

const MODELS = {
  ...wan,
  ...qwenImage21,
  ...flux2Klein,
  ...flux3Klein,
  ...kandinskyImageSR,
  ...aceStep,
  ...dreamLite,
  ...ideogram46,
};

export type SupportedPipeline = SupportedPipelineOf[keyof SupportedPipelineOf];
export type ModularOnly = Extract<SupportedPipeline, `${string}ModularPipeline`>;
export type StandardPipeline = Exclude<SupportedPipeline, ModularOnly>;

/** Infer the factory result or options from the literal checkpoint ID. */
export type ForCheckpoint<Id extends string, ByClass> = Id extends keyof SupportedPipelineOf
  ? SupportedPipelineOf[Id] extends keyof ByClass ? ByClass[SupportedPipelineOf[Id]] : never
  : ByClass[keyof ByClass];

export interface SupportedPipelineModel {
  readonly kind: "pipeline";
  readonly pipeline: SupportedPipeline;
  /** Source of the remaining components and configs. Defaults to this repository. */
  readonly base?: string;
  /** A single-file denoiser in this repo: the allowed files, the first being the default. */
  readonly gguf?: readonly [string, ...string[]];
  /** Components read from another repo than `base` because their weights are the same there. */
  readonly components?: Readonly<Partial<Record<"text_encoder" | "vae" | "processor", string>>>;
  /** The text encoder's language model from a GGUF instead of the snapshot's weights: the repos
   *  and their allowed files, the first file of the first repo being the default. Its vision tower
   *  still comes from the snapshot. */
  readonly text_encoder_gguf?: readonly [TextEncoderGgufRepo, ...TextEncoderGgufRepo[]];
  /** The denoiser read from a pinned revision of the repo, as its Diffusers `variant`, where the
   *  default branch holds only a larger file. */
  readonly transformer?: { readonly revision: string; readonly variant: string };
}

export interface TextEncoderGgufRepo {
  readonly repo: string;
  readonly files: readonly string[];
}

export interface SupportedLora {
  readonly kind: "lora";
  readonly pipeline: SupportedPipeline;
  /** The adapter files in the repo, the first being `load_lora_weights`' default. */
  readonly weight_names: readonly [string, ...string[]];
  /** The revision `load_lora_weights` reads by default, pinned where the repo's default branch moves. */
  readonly revision?: string;
}

/** A tiny autoencoder (`AutoencoderTiny`) that stands in for a pipeline's VAE. */
export interface SupportedVae {
  readonly kind: "vae";
  readonly pipeline: SupportedPipeline;
  /** The checkpoint files in the repo, the first being `from_pretrained`'s default. */
  readonly weight_names: readonly [string, ...string[]];
}

export type SupportedModel = SupportedPipelineModel | SupportedLora | SupportedVae;

export const SUPPORTED_MODELS: Readonly<Record<string, SupportedModel>> = MODELS;

/** Map literal repository IDs to pipeline classes for `from_pretrained` type inference. */
export type SupportedPipelineOf = {
  [Id in keyof typeof MODELS as (typeof MODELS)[Id] extends { kind: "pipeline" } ? Id : never]: (typeof MODELS)[Id]["pipeline"];
};

/** The registry entry for a repo id, or an error naming what is supported. */
export function supportedModel(repoId: string, expected?: SupportedModel["kind"]): SupportedModel {
  const entry = Object.hasOwn(SUPPORTED_MODELS, repoId) ? SUPPORTED_MODELS[repoId] : undefined;
  if (!entry || (expected && entry.kind !== expected)) {
    const names = Object.entries(SUPPORTED_MODELS).filter(([, model]) => !expected || model.kind === expected).map(([id]) => id);
    throw new Error(`${repoId} is not a supported ${expected ?? "model"}; supported: ${names.join(", ")}`);
  }
  return entry;
}

/** The GGUF file a call asked for, checked against the repo's allowed files. */
export function supportedGgufFile(repoId: string, model: SupportedPipelineModel, requested?: string): string {
  if (!model.gguf) throw new Error(`gguf_file applies to a supported GGUF repo id, not ${repoId}`);
  return allowedFile(repoId, "gguf_file", model.gguf, requested);
}

/** The text-encoder GGUF a call asked for (null: the snapshot's own text encoder) and its repo,
 *  checked against the allowed files; undefined when the checkpoint reads no text-encoder GGUF. */
export function supportedTextEncoderGgufFile(repoId: string, model: SupportedPipelineModel | undefined,
  requested?: string | null): { repo: string; file: string } | undefined {
  if (requested === null) return undefined;
  if (!model?.text_encoder_gguf) {
    if (requested === undefined) return undefined;
    throw new Error(`text_encoder_gguf_file applies to a supported repo id with a GGUF text encoder, not ${repoId}`);
  }
  const file = allowedFile(repoId, "text_encoder_gguf_file", model.text_encoder_gguf.flatMap(({ files }) => files), requested);
  return { repo: model.text_encoder_gguf.find(({ files }) => files.includes(file))!.repo, file };
}

/** The file a call asked for (default the first), checked against the repo's allowed files. */
export function allowedFile(repoId: string, option: string, files: readonly string[], requested?: string): string {
  const file = requested ?? files[0]!;
  if (!files.includes(file)) throw new Error(`${repoId}: unsupported ${option} ${file}; supported: ${files.join(", ")}`);
  return file;
}
