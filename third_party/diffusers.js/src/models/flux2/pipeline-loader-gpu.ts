import type { ResourceReadOptions } from "../../utils/model-io/resource-root-io.ts";
import type { SafeTensorsOpenOptions } from "../../utils/safetensors/lazy-open.ts";
import type { Flux2Components } from "./flux2-components.ts";
import type { LoadProgressEvent } from "../../pipelines/progress.ts";

/** The browser cache the checkpoints' files are kept in. */
export const FLUX2_CACHE_NAME = "bonsai-image-v1";

// The safetensors open options, since all three components load from safetensors; `onProgress`
// reports pipeline-shaped progress rather than per-file bytes.
export interface PipelineLoadGpuOptions extends Omit<SafeTensorsOpenOptions, "onProgress" | "fetch" | "cacheStorage" | "cacheName" | "signal"> {
  onProgress?: ((event: LoadProgressEvent) => void) | null;
  fetch?: ResourceReadOptions["fetch"] | null;
  cacheStorage?: CacheStorage | null;
  cacheName?: string | null;
  signal?: AbortSignal | null;
  /** Supplied components replace the snapshot defaults. Set a component to null to skip it.
   *  Load the text encoder separately to release its buffers before loading the denoiser. */
  components?: Flux2Components | null;
}

/** The read options every resource of one pipeline load is fetched with. */
export function pipelineIoOptions(options: Pick<PipelineLoadGpuOptions,
  "fetch" | "cacheStorage" | "cacheName" | "cache" | "force" | "signal" | "requireRangeRequests">): SafeTensorsOpenOptions {
  const ioOptions: SafeTensorsOpenOptions = {
    force: options.force ?? false,
    requireRangeRequests: options.requireRangeRequests ?? true,
  };
  if (options.fetch) ioOptions.fetch = options.fetch;
  if (options.cacheStorage) ioOptions.cacheStorage = options.cacheStorage;
  if (options.cacheName) ioOptions.cacheName = options.cacheName;
  if (options.cache !== undefined) ioOptions.cache = options.cache;
  if (options.signal) ioOptions.signal = options.signal;
  return ioOptions;
}
