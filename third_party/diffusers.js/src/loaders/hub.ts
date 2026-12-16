// Resolve checkpoints and component files for `from_pretrained` and `from_single_file`.
// The model registry lists the supported Hub repo ids. A snapshot can also be given directly.
import { Tokenizer } from "@huggingface/tokenizers";
import { isNodeRuntime } from "../utils/platform.ts";
import { createBearerFetch } from "../utils/io/hub-url.ts";
import { pathExists } from "../utils/io/file-io.ts";
import { getPipelineIo } from "../pipelines/pipeline-runtime.ts";
import type { ResourceReadOptions } from "../utils/model-io/resource-root-io.ts";
import { repoFile, repoHasFile, resolveLocation, resolveRepo } from "./hf-hub-cache.ts";
import type { FlowMatchEulerConfig } from "../schedulers/scheduling_flow_match_euler_discrete.ts";
import type { GGUFQuantizationConfig } from "../quantizers/quantization.ts";
import { allowedFile, supportedGgufFile, supportedModel, supportedTextEncoderGgufFile } from "./registry.ts";
import type { SupportedModel, SupportedPipeline, SupportedPipelineModel } from "./registry.ts";

const REPO_ID = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/;
const URL_LIKE = /^[a-z][a-z0-9+.-]*:\/\//i;

interface ResolvedPretrained {
  /** The root of the checkpoint snapshot. */
  readonly root: string;
  /** Set when `pretrained_model_name_or_path` was a Hub repo id. */
  readonly repoId?: string;
  readonly model?: SupportedModel;
}

/** A component's `from_pretrained` options. */
export interface FromPretrainedOptions {
  subfolder?: string;
  revision?: string;
}

/** Send the access token only to the Hub, including when a download redirects. */
export function tokenFetch(token: string | undefined): ResourceReadOptions["fetch"] {
  return token ? createBearerFetch(token) : undefined;
}

/** Read a JSON file from a snapshot. */
export function readJson<T>(root: string | URL, rel: string, signal?: AbortSignal, fetch?: ResourceReadOptions["fetch"]): Promise<T> {
  return getPipelineIo().readJsonResource<T>(root, rel, { signal, fetch });
}

/** A snapshot's `model_index.json`, or a modular pipeline's `modular_model_index.json`. */
export async function readModelIndex(
  root: string, file: string, signal?: AbortSignal, fetch?: ResourceReadOptions["fetch"],
): Promise<Record<string, unknown>> {
  signal?.throwIfAborted();
  const index = await readJson<Record<string, unknown>>(root, file, signal, fetch).catch((error: unknown) => {
    signal?.throwIfAborted();
    // The Hub refuses a gated repo's files without a token that has access to it.
    const status = (error as { status?: number }).status;
    if (status === 401 || status === 403) {
      throw new Error(`${root} is gated: accept its terms on the Hub, then pass an access token that can read it as \`token\``, { cause: error });
    }
    throw new Error(`${root} is not a Diffusers snapshot (no readable ${file})`, { cause: error });
  });
  // A cache hit or custom fetch can finish after cancellation.
  signal?.throwIfAborted();
  return index;
}

/** The registry names a repo's pipeline. For a snapshot, each factory prefers its own index.
 *  DiffusionPipeline also recognizes modular-only checkpoints so it can direct callers to ModularPipeline. */
export async function pipelineClassOf(
  path: string,
  options: { revision?: string; token?: string } & Pick<ResourceReadOptions, "signal" | "fetch">,
  kind: "standard" | "modular",
): Promise<unknown> {
  const { revision, signal, fetch = tokenFetch(options.token) } = options;
  signal?.throwIfAborted();
  const { root, model } = await resolvePretrained(path, { kind: "pipeline", revision });
  signal?.throwIfAborted();
  if (model) return model.pipeline;
  const standard = "model_index.json", modular = "modular_model_index.json";
  let firstError: unknown;
  for (const file of kind === "modular" ? [modular, standard] : [standard, modular]) {
    try {
      return (await readModelIndex(root, file, signal, fetch))._class_name;
    } catch (error) {
      signal?.throwIfAborted();
      firstError ??= error;
    }
  }
  throw firstError;
}

/** A snapshot's `model_index.json` or `modular_model_index.json`, checked to name `pipeline`. */
export async function readCheckedModelIndex(root: string, file: string, pipeline: SupportedPipeline,
  signal?: AbortSignal, fetch?: ResourceReadOptions["fetch"]): Promise<Record<string, unknown>> {
  const index = await readModelIndex(root, file, signal, fetch);
  if (index._class_name !== pipeline) throw new Error(`${root} holds ${String(index._class_name)}, not ${pipeline}`);
  return index;
}

export { repoFile, resolveRepo };

/** Skip missing optional files. Surface read errors and invalid JSON for listed files. */
export async function readOptionalJson<T>(root: string, file: string, fetch?: ResourceReadOptions["fetch"]): Promise<T | null> {
  const present = await repoHasFile(root, file, fetch);
  if (present === false) return null;
  return present ? readJson<T>(root, file, undefined, fetch) : getPipelineIo().readJsonResourceOptional<T>(root, file, { fetch });
}

async function isRepoId(value: string): Promise<boolean> {
  if (!REPO_ID.test(value)) return false;
  // A known snapshot path takes precedence over an identically named repo.
  return !(isNodeRuntime() && await pathExists(value).catch(() => false));
}

/** A snapshot that only supplies configs (Diffusers' `config=` argument) can come from
 *  any repo because no weights are read from it. */
async function resolveConfigSnapshot(nameOrPath: string, revision?: string): Promise<string> {
  return await isRepoId(nameOrPath) ? resolveRepo(nameOrPath, revision) : resolveLocation(nameOrPath);
}

/**
 * Resolve `pretrained_model_name_or_path`. A repo id must be a supported model of the expected
 * kind and match the requested pipeline, when given.
 */
export async function resolvePretrained(pretrained_model_name_or_path: string, options: {
  revision?: string;
  kind?: SupportedModel["kind"];
  pipeline?: SupportedPipeline;
} = {}): Promise<ResolvedPretrained> {
  const value = pretrained_model_name_or_path;
  if (!value) throw new Error("pretrained_model_name_or_path must be a non-empty string");
  if (!await isRepoId(value)) return { root: await resolveLocation(value) };
  const model = supportedModel(value, options.kind);
  if (options.pipeline && model.pipeline !== options.pipeline) {
    throw new Error(`${value} is a ${model.pipeline} checkpoint, not a ${options.pipeline}`);
  }
  // A LoRA whose repo's default branch moves is read from its pinned revision unless one is asked for.
  const pinned = model.kind === "lora" ? model.revision : undefined;
  return { root: await resolveRepo(value, options.revision ?? pinned), repoId: value, model };
}

/** A pipeline's `pretrained_model_name_or_path`, its registry entry, and for a GGUF repo id the
 *  denoiser file `gguf_file` names (default: the repo's first supported file). */
export async function resolvePipeline(pretrained_model_name_or_path: string, pipeline: SupportedPipeline,
  options: { revision?: string; gguf_file?: string; text_encoder_gguf_file?: string | null }): Promise<ResolvedPretrained & {
    entry?: SupportedPipelineModel; gguf?: string; textEncoderGguf?: { repo: string; file: string } }> {
  const resolved = await resolvePretrained(pretrained_model_name_or_path, { kind: "pipeline", pipeline, revision: options.revision });
  const entry = resolved.model?.kind === "pipeline" ? resolved.model : undefined;
  if (options.gguf_file !== undefined && !entry?.gguf) throw new Error(`gguf_file applies to a supported GGUF repo id, not ${pretrained_model_name_or_path}`);
  return {
    ...resolved, entry, gguf: entry?.gguf ? supportedGgufFile(resolved.repoId!, entry, options.gguf_file) : undefined,
    textEncoderGguf: supportedTextEncoderGgufFile(resolved.repoId ?? pretrained_model_name_or_path, entry, options.text_encoder_gguf_file),
  };
}

/** GGUF repositories supply the denoiser. Their base snapshot supplies the other components. */
async function componentRoot({ root, model }: ResolvedPretrained, files?: readonly string[]): Promise<string> {
  const base = model?.kind === "pipeline" && model.base ? await resolveRepo(model.base) : root;
  return resolveLocation(base, { files });
}

/** Resolve a component's `from_pretrained` snapshot, optionally restricted to a pipeline. */
export async function resolveSnapshot(path: string, options: {
  revision?: string; pipeline?: SupportedPipeline; files?: readonly string[];
} = {}): Promise<string> {
  const { revision, pipeline, files } = options;
  return componentRoot(await resolvePretrained(path, { kind: "pipeline", revision, pipeline }), files);
}

/** Resolve a file URL, including a Hub file page, for `from_single_file`. */
export function resolveSingleFile(path: string): Promise<string> {
  return resolveLocation(path, { singleFile: true });
}

/** A component: its parsed config and where its weights are. */
export abstract class ComponentBase<Config, Source> {
  readonly config: Config;
  readonly source: Source;

  protected constructor(config: Config, source: Source) {
    this.config = config;
    this.source = source;
  }
}

/** Validate `subfolder` and resolve a component's checkpoint snapshot. */
export async function resolveComponentSnapshot(component: string, path: string, subfolder: string, expected: string,
  options: { pipeline?: SupportedPipeline; revision?: string; files?: readonly string[] } = {}): Promise<string> {
  if (subfolder !== expected) throw new Error(`${component} loads from subfolder "${expected}"`);
  return resolveSnapshot(path, { ...options, files: options.files ?? [`${expected}/config.json`, `${expected}/`] });
}

/** Read a component's `config.json` from its expected subfolder. */
export async function readComponentConfig<C>(component: string, path: string, subfolder: string, expected: string,
  options: { pipeline?: SupportedPipeline; revision?: string; files?: readonly string[]; fetch?: ResourceReadOptions["fetch"] } = {}): Promise<{ config: C; root: string }> {
  const root = await resolveComponentSnapshot(component, path, subfolder, expected, options);
  return { config: await readJson<C>(root, `${expected}/config.json`, undefined, options.fetch), root };
}

/** Load the denoiser config from a snapshot and resolve its separate GGUF weights. */
export async function loadSingleFileGgufConfig<C>(component: string, path: string, options: {
  config: string;
  subfolder?: string;
  quantization_config: GGUFQuantizationConfig;
  token?: string;
}): Promise<{ config: C; source: { readonly gguf: string } }> {
  const { config, subfolder = "transformer", token } = options;
  const filename = URL_LIKE.test(path) ? new URL(path).pathname : path.split(/[?#]/, 1)[0]!;
  if (!filename.endsWith(".gguf")) throw new Error("from_single_file loads a .gguf file");
  if (subfolder !== "transformer") throw new Error(`${component} reads its config from subfolder "transformer"`);
  const root = await resolveConfigSnapshot(config);
  return { config: await readJson<C>(root, "transformer/config.json", undefined, tokenFetch(token)), source: { gguf: await resolveSingleFile(path) } };
}

/** Load a pipeline's named components in parallel. A supplied instance can replace any loader. */
export async function loadComponents<T extends Record<string, unknown>>(components: T, signal?: AbortSignal) {
  const entries = await Promise.all(Object.entries(components).map(async ([name, component]) => [name, await component] as const));
  signal?.throwIfAborted();
  return Object.fromEntries(entries) as { [K in keyof T]: Awaited<T[K]> };
}

/** A standard pipeline's snapshot (a GGUF repo's base snapshot), its `model_index.json`, and readers
 *  for its tokenizer and scheduler config. Call only the readers needed for this pipeline. */
export async function readPipelineSnapshot<SchedulerConfig = FlowMatchEulerConfig>(
  pretrained_model_name_or_path: string,
  pipeline: SupportedPipeline,
  options: { revision?: string; gguf_file?: string; text_encoder_gguf_file?: string | null; scheduler?: unknown; signal?: AbortSignal; token?: string },
  { tokenizer = true }: { tokenizer?: boolean } = {},
): Promise<{
  root: string;
  repoRoot: string;
  repoId?: string;
  entry?: SupportedPipelineModel;
  gguf?: string;
  textEncoderGguf?: { repo: string; file: string };
  index: Record<string, unknown>;
  readTokenizer(): Promise<Tokenizer>;
  readSchedulerConfig(): Promise<SchedulerConfig>;
}> {
  const resolved = await resolvePipeline(pretrained_model_name_or_path, pipeline, options);
  const root = await componentRoot(resolved, [
    "model_index.json",
    ...(options.scheduler ? [] : ["scheduler/scheduler_config.json"]),
    ...(tokenizer ? ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"] : []),
  ]);
  const fetch = tokenFetch(options.token);
  const index = await readCheckedModelIndex(root, "model_index.json", pipeline, options.signal, fetch);
  return {
    root, repoRoot: resolved.root, repoId: resolved.repoId, entry: resolved.entry,
    gguf: resolved.gguf, textEncoderGguf: resolved.textEncoderGguf, index,
    readTokenizer: () => Promise.all([
      readJson<object>(root, "tokenizer/tokenizer.json", options.signal, fetch),
      readJson<object>(root, "tokenizer/tokenizer_config.json", options.signal, fetch),
    ]).then(([json, config]) => new Tokenizer(json, config)),
    readSchedulerConfig: () => readJson<SchedulerConfig>(root, "scheduler/scheduler_config.json", options.signal, fetch),
  };
}

/** A modular-only pipeline's snapshot (a GGUF repo's base snapshot), checked against its
 *  `modular_model_index.json`, and its resolved GGUF file when the repo is one. */
export async function readModularPipelineSnapshot(
  pretrained_model_name_or_path: string,
  pipeline: SupportedPipeline,
  options: { revision?: string; gguf_file?: string; signal?: AbortSignal; token?: string },
): Promise<{ root: string; gguf: string | undefined }> {
  const resolved = await resolvePipeline(pretrained_model_name_or_path, pipeline, options);
  const root = await componentRoot(resolved, ["modular_model_index.json"]);
  await readCheckedModelIndex(root, "modular_model_index.json", pipeline, options.signal, tokenFetch(options.token));
  const gguf = resolved.gguf && await repoFile(resolved.root, resolved.gguf);
  options.signal?.throwIfAborted();
  return { root, gguf };
}

/** The file of a supported repo's text-encoder GGUF. */
export async function resolveTextEncoderGguf(textEncoderGguf: { repo: string; file: string } | undefined): Promise<string | undefined> {
  if (!textEncoderGguf) return undefined;
  return repoFile(await resolveRepo(textEncoderGguf.repo), textEncoderGguf.file);
}

/** `load_lora_weights`' repo, and its `weight_name`: for a supported repo id, one of its files (default the first). */
export async function resolveLora(path: string, pipeline: SupportedPipeline,
  options: { revision?: string; weight_name?: string }): Promise<{ root: string; file: string }> {
  const resolved = await resolvePretrained(path, { kind: "lora", pipeline, revision: options.revision });
  const weightName = resolved.model?.kind === "lora"
    ? allowedFile(resolved.repoId!, "weight_name", resolved.model.weight_names, options.weight_name)
    : options.weight_name;
  return resolveLoraFile(resolved.root, weightName);
}

/** Split a LoRA file or snapshot into a root and a file, preserving signed queries. */
export function resolveLoraFile(path: string, weightName?: string): { root: string; file: string } {
  const url = URL_LIKE.test(path) ? new URL(path) : undefined;
  const trimmed = (url ? url.origin + url.pathname : path).replace(/[\\/]+$/, "");
  if (trimmed.endsWith(".safetensors")) {
    const cut = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
    const file = trimmed.slice(cut + 1);
    if (weightName !== undefined && weightName !== file && (!url || weightName !== decodeURIComponent(file))) {
      throw new Error("weight_name must match the LoRA file name");
    }
    return { root: cut < 0 ? "." : trimmed.slice(0, cut) || "/", file: file + (url?.search ?? "") };
  }
  const file = weightName ?? "pytorch_lora_weights.safetensors";
  if (file.includes("/") || file.includes("\\") || !file.endsWith(".safetensors")) {
    throw new Error("weight_name must be a .safetensors file name");
  }
  return { root: trimmed, file: file + (url?.search ?? "") };
}
