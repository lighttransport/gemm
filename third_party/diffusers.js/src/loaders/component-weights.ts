/** Stream a Diffusers component's safetensors weights one shard at a time. */

import type { TensorByteSource } from "../utils/weights/stream.ts";
import type { ResourceReadOptions, ResourceRoot } from "../utils/model-io/resource-root-io.ts";
import type { LazySafeTensors } from "../utils/safetensors/lazy-reader.ts";
import { ShardedSafeTensors } from "../utils/safetensors/sharded-reader.ts";
import { getPipelineIo } from "../pipelines/pipeline-runtime.ts";
import { readComponentConfig, readOptionalJson, tokenFetch } from "./hub.ts";
import type { SupportedPipeline } from "./registry.ts";
import type { StreamedComponent as Component } from "../pipelines/streamed-pipeline.ts";
import { sameShape } from "../utils/tensor.ts";
import type { ReadCounter } from "../utils/io/counted-reads.ts";

type WeightDtype = "BF16" | "F16" | "F32" | "U8";

/** The weight's dtype, once its dtype and shape (or total element count) are what the caller expects. */
export function checkedWeightDtype<D extends WeightDtype>(
  source: Pick<TensorByteSource, "has" | "info">,
  name: string,
  expected: readonly number[] | number,
  dtypes: readonly D[],
): D {
  if (!source.has(name)) throw new Error(`Missing weight ${name}`);
  const info = source.info(name);
  const shapeOk = typeof expected === "number"
    ? info.shape.reduce((a, b) => a * b, 1) === expected
    : sameShape(expected, info.shape);
  if (!dtypes.includes(info.dtype as D) || !shapeOk) {
    const want = typeof expected === "number" ? `with ${expected} values` : `[${expected}]`;
    throw new Error(`Weight ${name}: expected ${dtypes.join(" or ")} ${want}, got ${info.dtype} [${info.shape}]`);
  }
  return info.dtype as D;
}

/** Look up a weight by name, throwing `Missing <label> weight <name>` when absent. */
export function requireWeight<T>(weights: Readonly<Record<string, T>>, label: string): (name: string) => T {
  return (name) => {
    const value = weights[name];
    if (value === undefined) throw new Error(`Missing ${label} weight ${name}`);
    return value;
  };
}

/** A component's safetensors weights: the snapshot root holding its folder, and the tensor-to-shard
 *  map of its `*.safetensors.index.json`, or null when the component is one file. */
export interface ComponentWeightFiles {
  readonly root: string;
  readonly weight_map: Readonly<Record<string, string>> | null;
  /** Diffusers' `variant` of a one-file component: `diffusion_pytorch_model.<variant>.safetensors`. */
  readonly variant?: string;
  /** Told what is read from them, for a download's progress. */
  readonly reads?: ReadCounter;
  /** Per-prompt reads can be cancelled independently of weight-loading progress. */
  readonly signal?: AbortSignal;
  /** Reads the files, e.g. with a gated repo's `token`. */
  readonly fetch?: ResourceReadOptions["fetch"];
}

function weightFilename(component: Component, variant?: string): string {
  const base = component === "text_encoder" ? "model" : "diffusion_pytorch_model";
  return `${base}${variant ? `.${variant}` : ""}.safetensors`;
}

/** Read a component's shard index once, as it loads; null for a single-file component. In a
 *  browser the Hub's file list says which, so a single file never draws a 404 for the index. */
export async function readComponentWeightMap(root: string, component: Component,
  fetch?: ResourceReadOptions["fetch"]): Promise<Readonly<Record<string, string>> | null> {
  const path = `${component}/${weightFilename(component)}.index.json`;
  const index = await readOptionalJson<{ weight_map?: Record<string, string> }>(root, path, fetch);
  if (!index?.weight_map) return null;
  for (const filename of Object.values(index.weight_map)) {
    if (!/^[A-Za-z0-9._-]+\.safetensors$/.test(filename)) throw new Error(`Invalid safetensors shard name in ${component} index`);
  }
  return index.weight_map;
}

/** A component's `from_pretrained`: its config and weight files, from a snapshot of a supported checkpoint. */
export async function readComponentFiles<C>(pipeline: SupportedPipeline, name: string, path: string, subfolder: string, expected: Component,
  revision?: string, token?: string): Promise<{ config: C; source: ComponentWeightFiles }> {
  const fetch = tokenFetch(token);
  const { config, root } = await readComponentConfig<C>(name, path, subfolder, expected, { pipeline, revision, fetch });
  return { config, source: { root, weight_map: await readComponentWeightMap(root, expected, fetch), fetch } };
}

/** Open a component's weights for `read`, and close them once it settles. */
export async function readComponentWeights<T>(
  { root, weight_map, reads, variant, signal = reads?.signal, fetch }: ComponentWeightFiles,
  component: Component,
  read: (source: ShardedSafeTensors) => Promise<T>,
): Promise<T> {
  const source = await ShardedSafeTensors.open({
    weightMap: weight_map,
    filename: weightFilename(component, variant),
    openShard: (file) => getPipelineIo().openSafeTensorsResource(root, `${component}/${file}`, { reads, signal, fetch }),
  });
  try {
    return await read(source);
  } finally {
    await source.close();
  }
}

/** Read a single-file VAE checkpoint and close it once the uploads settle. */
export async function withVaeSafeTensors<T>({ root, fetch }: { readonly root: ResourceRoot; readonly fetch?: ResourceReadOptions["fetch"] },
  reads: ReadCounter, load: (source: LazySafeTensors) => Promise<T>): Promise<T> {
  const source = await getPipelineIo().openSafeTensorsResource(root, "vae/diffusion_pytorch_model.safetensors", { reads, signal: reads.signal, fetch });
  try {
    return await load(source);
  } finally {
    await source.close();
  }
}
