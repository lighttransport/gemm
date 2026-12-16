import { LazySafeTensors } from "./lazy-reader.ts";
import type { ByteProgressEvent, ByteSource } from "../io/byte-source.ts";
import {
  HEADER_LEN_BYTES,
  buildTensorIndex,
  type SafeTensorsHeader,
} from "./metadata.ts";
import { readSafetensorsHeader } from "./header-reader.ts";
import { openWeightCache, withByteRangeCache, type ByteRangeCache } from "../io/byte-range-cache.ts";
import type { HttpRangeSourceOptions } from "../io/http-byte-source.ts";
import { countReads, type ReadCounter } from "../io/counted-reads.ts";
import type { ResourceReadOptions } from "../io/resource-url.ts";

const DEFAULT_HEADER_PROBE_BYTES = 256 << 10;
export const DEFAULT_LAZY_DB_NAME = "safetensors-cache-v1";

export interface TensorChunkCacheMeta {
  size: number;
  dataStart: number;
  header: SafeTensorsHeader;
  acceptsRanges?: boolean;
  resourceIdentity?: string;
}

function validateTensorChunkCacheMeta(meta: unknown): TensorChunkCacheMeta | null {
  const candidate = meta as TensorChunkCacheMeta | null;
  return candidate?.header && Number.isFinite(candidate.size) && Number.isFinite(candidate.dataStart)
    && (candidate.resourceIdentity === undefined || typeof candidate.resourceIdentity === "string")
    ? candidate
    : null;
}

export interface SafeTensorsOpenOptions extends ResourceReadOptions, HttpRangeSourceOptions {
  /** Read from a pre-opened source instead of opening the URL. Disables caching. */
  source?: ByteSource;
  chunkCache?: ByteRangeCache | null;
  headerProbeBytes?: number;
  onProgress?: (event: ByteProgressEvent) => void;
  /** Told each range read, from the network or the cache, for a download's progress. */
  reads?: ReadCounter;
}

type OpenSafeTensorsSource = (
  url: string | URL,
  options: SafeTensorsOpenOptions,
  range: HttpRangeSourceOptions,
) => Promise<ByteSource>;

export async function openSafeTensorsLazyWithSource(
  url: string | URL,
  options: SafeTensorsOpenOptions = {},
  openSource: OpenSafeTensorsSource,
): Promise<LazySafeTensors> {
  const { source, reads, headerProbeBytes = DEFAULT_HEADER_PROBE_BYTES } = options;
  const { cache, cacheKey, meta } = await openWeightCache(url, options, DEFAULT_LAZY_DB_NAME, validateTensorChunkCacheMeta);
  const base = source ?? await openSource(url, options, meta ? {
    requireRangeRequests: options.requireRangeRequests,
    knownSize: meta.size,
    knownAcceptsRanges: meta.acceptsRanges ?? true,
    knownResourceIdentity: meta.resourceIdentity,
  } : options);
  try {
    const cached = cache && /^https?:/i.test(base.url) ? withByteRangeCache(base, { cache, cacheKey }) : base;
    const input = reads ? countReads(cached, reads) : cached;
    const { header, dataStart } = meta ?? await readSafetensorsHeader(input, headerProbeBytes);
    const size = meta?.size ?? input.size;
    const dataLength = size == null ? null : size - dataStart;
    const index = buildTensorIndex(header, dataLength);
    if (!meta && cache && size != null) {
      cache.putMeta(cacheKey, {
        size, dataStart, header, acceptsRanges: input.acceptsRanges, resourceIdentity: input.resourceIdentity,
      } satisfies TensorChunkCacheMeta).catch(() => {});
    }
    return new LazySafeTensors({ source: input, ...index, dataStart, dataLength, headerByteLength: dataStart - HEADER_LEN_BYTES });
  } catch (error) {
    try { await base.close(); } catch { /* Preserve the initialization error. */ }
    throw error;
  }
}
