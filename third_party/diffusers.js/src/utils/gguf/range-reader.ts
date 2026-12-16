import {
  GGUFHeader,
  validateRelativeTensorRange,
  type GGUFMetadata,
  type GGUFTensorInfo,
  type GGUFTensorIndex,
  type StreamTensorRangeOptions,
} from "./reader.ts";
import { readGGUFHeaderBytes } from "./read-header.ts";
import { openByteSource } from "../io/byte-source-open.ts";
import { withByteRangeCache, openWeightCache, type ByteRangeCache } from "../io/byte-range-cache.ts";
import { readCachedWeightRange, streamRangeChunks } from "../io/stream-range-chunks.ts";
import { CountedRanges, type RangeEntry } from "../io/chunking.ts";
import { closeSources } from "../io/drain.ts";
import type { ByteSource } from "../io/byte-source.ts";
import { countReads, type ReadCounter } from "../io/counted-reads.ts";
import type { DirectByteDestination } from "../io/direct-byte-destination.ts";

export const GGUF_LAZY_DB_NAME = "gguf-cache-v1";
const MAX_CACHED_HEADER_BYTES = 32 << 20;

/** A cached header and file size let the reader reopen an unchanged file without fetching its header. */
interface GGUFHeaderMeta {
  size: number;
  headerBytes: Uint8Array;
  acceptsRanges?: boolean;
  resourceIdentity?: string;
}

function validateGGUFHeaderMeta(meta: unknown): GGUFHeaderMeta | null {
  const candidate = meta as GGUFHeaderMeta | null;
  return candidate?.headerBytes
    && Number.isFinite(candidate.size)
    && (candidate.resourceIdentity === undefined || typeof candidate.resourceIdentity === "string")
    ? candidate
    : null;
}

export interface OpenLazyGGUFOptions {
  /** Custom fetch (e.g. to attach an `Authorization` header for gated repos). */
  fetch?: (input: string, init?: RequestInit) => Promise<Response>;
  /** Abort the header read. */
  signal?: AbortSignal;
  /** Read from an existing byte source without opening `url` or caching the result. */
  source?: ByteSource;
  /** Exact GGUF header from an explicitly supplied source that already has it in memory. */
  sourceHeader?: Uint8Array;
  /** Persistent byte-range chunk cache. Default: IndexedDB (browser) keyed by `cacheName`; null in Node. */
  chunkCache?: ByteRangeCache | null;
  /** Disable the chunk cache (always read from the source). */
  cache?: boolean;
  /** Ignore cached chunks/header (re-fetch + overwrite). */
  force?: boolean;
  /** Cache key (defaults to the url) and IndexedDB database name. */
  cacheKey?: string;
  cacheName?: string;
  /** Told each range read, from the network or the cache, for a download's progress. */
  reads?: ReadCounter;
}

/** Open the header and its byte source together so subsequent reads share the same cache. */
export async function openGGUFSource(url: string | URL, options: OpenLazyGGUFOptions): Promise<{ header: GGUFHeader; source: ByteSource }> {
  const { source, fetch, signal, reads } = options;
  const { cache, cacheKey, meta } = await openWeightCache(url, options, GGUF_LAZY_DB_NAME, validateGGUFHeaderMeta);
  const base = await openByteSource(url, { source, fetch, signal }, meta ? {
    knownSize: meta.size,
    knownAcceptsRanges: meta.acceptsRanges ?? true,
    knownResourceIdentity: meta.resourceIdentity,
  } : {});
  try {
    const supplied = source && options.sourceHeader;
    if (supplied) signal?.throwIfAborted();
    const bytes = supplied ?? meta?.headerBytes ?? await readGGUFHeaderBytes(base, signal);
    const header = new GGUFHeader(bytes);
    if (!meta && cache && base.size != null && base.acceptsRanges && bytes.byteLength <= MAX_CACHED_HEADER_BYTES) {
      cache.putMeta(cacheKey, {
        size: base.size, headerBytes: bytes, acceptsRanges: base.acceptsRanges, resourceIdentity: base.resourceIdentity,
      } satisfies GGUFHeaderMeta).catch(() => {});
    }
    const input = cache ? withByteRangeCache(base, { cache, cacheKey }) : base;
    const counted = reads ? countReads(input, reads) : input;
    if (!meta && !supplied) reads?.read(base.url, 0, bytes.byteLength, false);
    return { header, source: counted };
  } catch (error) {
    await closeSources([base]).catch(() => {});
    throw error;
  }
}

/** Parse a GGUF header once and read individual tensors from the same byte source until close(). */
export class GGUFRangeReader implements GGUFTensorIndex {
  protected readonly header: GGUFHeader;
  protected source: ByteSource;
  /** Set by the loader to receive per-read byte deltas (download progress) across all reads. */
  onByteProgress: ((delta: number) => void) | null = null;
  /** The read plan (see planReads), in file order. */
  protected plan: readonly RangeEntry[] | null = null;
  /** Ranges counted toward download progress for the current plan. */
  protected countedChunks = new CountedRanges();

  protected constructor(header: GGUFHeader, source: ByteSource) {
    this.header = header;
    this.source = source;
  }

  get supportsDirectDestinations(): true | undefined {
    return this.source.readRangeInto
      && this.source.writeTensorAcceptsEphemeralBytes === true
      ? true
      : undefined;
  }

  static async open(url: string | URL, options: OpenLazyGGUFOptions = {}): Promise<GGUFRangeReader> {
    const { header, source } = await openGGUFSource(url, options);
    return new GGUFRangeReader(header, source);
  }

  get metadata(): GGUFMetadata {
    return this.header.metadata;
  }

  names(): string[] {
    return this.header.names();
  }

  has(name: string): boolean {
    return this.header.has(name);
  }

  info(name: string): GGUFTensorInfo {
    return this.header.info(name);
  }

  /**
   * Declare all tensors the loader will read before the first pass. This lets multiple
   * passes share chunk boundaries, so later reads can reuse previously cached bytes.
   * Missing optional tensors are ignored. Include only tensors the load needs, because
   * unused entries can trigger unnecessary downloads. A new call replaces the plan.
   * Pass no names to clear it. The plan has no effect without a retaining cache.
   */
  planReads(names: readonly string[] = []): void {
    const entries = names.filter((name) => this.header.has(name)).map((name) => {
      const info = this.header.info(name);
      const begin = this.header.dataStart + info.offset;
      return { name, begin, end: begin + info.byteLength };
    });
    this.plan = entries.length > 0 ? entries.sort((a, b) => a.begin - b.begin) : null;
    this.countedChunks = new CountedRanges();
  }

  /**
   * {@link planReads} for a loader that then reads its tensors one at a time. Where reads are kept (a
   * browser's chunk cache), the first read the cache cannot serve streams the whole plan into it,
   * coalesced and several requests at once, and that read and every later one are served from the
   * cache; otherwise each tensor would be a request of its own, made in turn. A load whose plan is
   * already cached never reaches past the cache, so it never pays for the pass. Call it once, on a
   * source opened for this load.
   */
  planSequentialReads(names: readonly string[]): void {
    this.planReads(names);
    const source = this.source, plan = this.plan;
    if (!plan || !source.retainsWrittenTensors) return;
    let streamed: Promise<void> | undefined;
    const served = new Set<string>(); // ranges handed out from the cache, which need no write back
    const fromCache = async (begin: number, end: number, signal?: AbortSignal): Promise<Uint8Array | null> => {
      streamed ??= streamRangeChunks(source, plan, () => {}, {
        signal, onByteProgress: this.onByteProgress ?? undefined, coalesceAgainst: plan, countedChunks: this.countedChunks,
      });
      await streamed;
      const bytes = await source.readTensor(begin, end);
      if (bytes?.byteLength !== end - begin) return null;
      served.add(`${begin}:${end}`);
      return bytes;
    };
    // Every read lands in the cache first, so there is no direct read into caller-owned storage.
    const { readRangeInto: _, ...rest } = source;
    this.source = {
      ...rest,
      readRange: async (begin, end, options) => (await fromCache(begin, end, options?.signal)) ?? source.readRange(begin, end, options),
      writeTensor: async (begin, end, bytes) => served.delete(`${begin}:${end}`) || source.writeTensor(begin, end, bytes),
    };
  }

  /** Read this tensor's bytes — from the cache if present, else one ranged request (then cache it). */
  async tensorBytes(name: string, options: { signal?: AbortSignal } = {}): Promise<Uint8Array> {
    const info = this.header.info(name);
    const begin = this.header.dataStart + info.offset;
    return this.#readCachedRange(begin, begin + info.byteLength, options.signal);
  }

  /** Read a tensor in bounded chunks, reusing cached ranges. */
  async tensorByteRange(name: string, relBegin: number, relEnd: number, options: { signal?: AbortSignal } = {}): Promise<Uint8Array> {
    const info = this.header.info(name);
    validateRelativeTensorRange(info, relBegin, relEnd);
    const begin = this.header.dataStart + info.offset;
    return this.#readCachedRange(begin + relBegin, begin + relEnd, options.signal);
  }

  /** Stream one exact tensor-relative range through the shared cache/direct-I/O transaction. */
  async streamTensorRange(
    name: string,
    relBegin: number,
    relEnd: number,
    receive: (
      bytes: Uint8Array,
      directDestination?: DirectByteDestination,
    ) => unknown | Promise<unknown>,
    options: StreamTensorRangeOptions = {},
  ): Promise<void> {
    const info = this.header.info(name);
    validateRelativeTensorRange(info, relBegin, relEnd);
    const tensorBegin = this.header.dataStart + info.offset;
    const begin = tensorBegin + relBegin;
    const end = tensorBegin + relEnd;
    if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end)) {
      throw new RangeError(`Absolute byte range for tensor ${name} is outside the safe integer range`);
    }
    await streamRangeChunks(
      this.source,
      [{ name, begin, end }],
      ({ bytes, directDestination }) => receive(bytes, directDestination),
      {
        signal: options.signal,
        onByteProgress: this.onByteProgress ?? undefined,
        countedChunks: this.countedChunks,
        directDestinations: options.directDestination
          ? new Map([[name, options.directDestination]])
          : undefined,
      },
    );
  }

  async #readCachedRange(begin: number, end: number, signal?: AbortSignal): Promise<Uint8Array> {
    // Tied weights may read the same bytes twice. Count them once per plan.
    const counted = this.countedChunks.read(begin, end, (delta) => this.onByteProgress?.(delta));
    const bytes = await readCachedWeightRange(this.source, begin, end, { signal, onByteProgress: counted.received });
    counted.finish();
    return bytes;
  }

  /** Release the byte source. Idempotent at the source level. */
  async close(): Promise<void> {
    await this.source.close();
  }
}
