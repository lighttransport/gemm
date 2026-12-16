// Store parsed headers and absolute byte ranges in IndexedDB. A cached range can
// serve any smaller read it contains, even when the next load groups tensors differently.

import { errorMessage, toArrayBuffer } from "./bytes.ts";
import { probeRemoteResource } from "./http-byte-source.ts";
import type { ResourceReadOptions } from "./resource-url.ts";
import type { ByteRangeOptions, ByteSource } from "./byte-source.ts";
import { DirectByteReadUnavailableError } from "./direct-byte-destination.ts";

const DB_STORE_NAME = "chunks";
const META_STORE_NAME = "meta";

export interface ByteRangeCache {
  /** True only when `put` no longer retains/reads `bytes` once its promise
   * settles. Omitted by default for compatibility with retaining custom
   * caches, which makes direct mapped destinations fail closed. */
  readonly acceptsEphemeralBytes?: true;
  /** Cached bytes for [begin, end) of `key`, or null on a miss. */
  get(key: string, begin: number, end: number): Promise<Uint8Array | null>;
  /** Store the bytes for [begin, end) of `key`. */
  put(key: string, begin: number, end: number, bytes: Uint8Array): Promise<unknown>;
  /** The per-file metadata blob (a parsed header descriptor), or null. The caller casts to its format's shape. */
  getMeta(key: string): Promise<unknown>;
  /** Store the per-file metadata blob. */
  putMeta(key: string, value: unknown): Promise<unknown>;
  /** Drop a stale file's metadata and all its chunks. A store without this method is
   *  bypassed when the file changes. */
  delete?(key: string): Promise<unknown>;
  /** The `[begin, end)` ranges of `key` stored, sorted by begin (they may overlap). Optional. */
  ranges?(key: string): Promise<ReadonlyArray<readonly [number, number]>>;
  /** Every key with a meta blob stored. Optional. */
  keys?(): Promise<string[]>;
}

/** Cache tensor reads by file and byte range. Forced reads bypass the cache but still write to it. */
export function withByteRangeCache(
  source: ByteSource,
  { cache, cacheKey = source.url, force = false }: { cache: ByteRangeCache; cacheKey?: string; force?: boolean },
): ByteSource {
  const wrapped: ByteSource = {
    ...source,
    writeTensorAcceptsEphemeralBytes:
      cache.acceptsEphemeralBytes === true ? true : undefined,
    retainsWrittenTensors: true,
    async readTensor(begin: number, end: number): Promise<Uint8Array | null> {
      if (force) return null;
      try {
        return await cache.get(cacheKey, begin, end);
      } catch (error) {
        if (typeof console !== "undefined") console.warn(`byte-range cache read failed, falling back to the source: ${errorMessage(error)}`);
        return null;
      }
    },
    async writeTensor(begin: number, end: number, bytes: Uint8Array): Promise<void> {
      try {
        // Store a tight copy (the slice may be a view into a larger coalesced chunk buffer).
        const copy = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength ? bytes : new Uint8Array(bytes);
        await cache.put(cacheKey, begin, end, copy);
      } catch (error) {
        if (typeof console !== "undefined") console.warn(`byte-range cache write failed: ${errorMessage(error)}`);
      }
    },
  };
  if (source.readRangeInto) {
    wrapped.readRangeInto = async (
      begin: number,
      end: number,
      destination: Uint8Array,
      options?: ByteRangeOptions,
    ): Promise<void> => {
      const readRangeInto = source.readRangeInto;
      if (!readRangeInto) {
        delete wrapped.readRangeInto;
        throw new DirectByteReadUnavailableError(
          "The wrapped source disabled direct response-body reads",
        );
      }
      try {
        await readRangeInto.call(source, begin, end, destination, options);
      } finally {
        // Some transports learn only from the first response that direct
        // caller-owned storage is unavailable. Mirror that dynamic capability
        // change through cache wrappers so later chunks do not reopen mapped
        // destinations around an already-disabled source.
        if (!source.readRangeInto) delete wrapped.readRangeInto;
      }
    };
  } else {
    delete wrapped.readRangeInto;
  }
  return wrapped;
}

const _dbPromises = new Map<string, Promise<IDBDatabase>>();

/** Find a range containing [begin, end) among ranges sorted by start offset. */
export function findContainingRange(
  ranges: ReadonlyArray<readonly [number, number]>,
  begin: number,
  end: number,
): readonly [number, number] | null {
  // Start at the last range beginning at or before the request. A shorter
  // range can sit inside an earlier, longer one, so check earlier spans too.
  let lo = 0, hi = ranges.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ranges[mid][0] <= begin) lo = mid + 1;
    else hi = mid;
  }
  for (let i = lo - 1; i >= 0; --i) if (ranges[i][1] >= end) return ranges[i];
  return null;
}

/** Cache byte ranges in IndexedDB when available. Keep the last decoded chunk in
 *  memory for adjacent tensor reads from the same span. */
export function defaultByteRangeCache(dbName: string): ByteRangeCache | null {
  if (typeof indexedDB === "undefined") return null;
  // Per-key sorted [begin, end) list of stored chunk ranges (built on first sub-range miss).
  const rangeIndex = new Map<string, Promise<Array<[number, number]>>>();
  let lastChunk: { key: string; begin: number; end: number; bytes: Uint8Array } | null = null;
  let storeArrayBuffers = false;
  // Skip unreadable blobs until a successful write replaces them.
  const undecodable = new Set<string>();

  async function readExact(db: IDBDatabase, key: string, begin: number, end: number): Promise<Uint8Array | null> {
    const id = `${key}:${begin}:${end}`;
    if (undecodable.has(id)) return null;
    const store = db.transaction(DB_STORE_NAME, "readonly").objectStore(DB_STORE_NAME);
    const stored: Blob | ArrayBuffer | undefined = await idbRequest(store.get([key, begin, end]));
    if (!stored) return null;
    if (stored instanceof ArrayBuffer) return new Uint8Array(stored);
    try {
      return new Uint8Array(await stored.arrayBuffer());
    } catch (error) {
      undecodable.add(id);
      throw error;
    }
  }

  const rangesFor = (db: IDBDatabase, key: string): Promise<Array<[number, number]>> => {
    let cached = rangeIndex.get(key);
    if (!cached) {
      cached = idbRequest(
        db.transaction(DB_STORE_NAME, "readonly").objectStore(DB_STORE_NAME)
          .getAllKeys(IDBKeyRange.bound([key], [key, [], []])),
      ).then((keys) =>
        (keys as Array<[string, number, number]>)
          .map(([, b, e]) => [b, e] as [number, number])
          .sort((a, b) => a[0] - b[0]),
      );
      rangeIndex.set(key, cached);
    }
    return cached;
  };

  return {
    // Blob construction and IndexedDB's structured clone snapshot the supplied bytes.
    acceptsEphemeralBytes: true,
    async get(key, begin, end) {
      const db = await openIdb(dbName);
      const exact = await readExact(db, key, begin, end);
      if (exact) return exact;
      if (lastChunk && lastChunk.key === key && lastChunk.begin <= begin && end <= lastChunk.end) {
        return lastChunk.bytes.subarray(begin - lastChunk.begin, end - lastChunk.begin);
      }
      const containing = findContainingRange(await rangesFor(db, key), begin, end);
      if (!containing) return null;
      const chunk = await readExact(db, key, containing[0], containing[1]).catch(() => null);
      if (!chunk) return null;
      lastChunk = { key, begin: containing[0], end: containing[1], bytes: chunk };
      return chunk.subarray(begin - containing[0], end - containing[0]);
    },
    async put(key, begin, end, bytes) {
      const db = await openIdb(dbName);
      const buffer = toArrayBuffer(bytes);
      const id = `${key}:${begin}:${end}`;
      const store = async (value: Blob | ArrayBuffer): Promise<void> => {
        await idbRequest(db.transaction(DB_STORE_NAME, "readwrite").objectStore(DB_STORE_NAME).put(value, [key, begin, end]));
        rangeIndex.delete(key); // rebuilt lazily on the next sub-range lookup
        if (lastChunk?.key === key && lastChunk.begin === begin && lastChunk.end === end) lastChunk = null;
        undecodable.delete(id);
      };
      // A Blob write can succeed even when the browser cannot read it back. Repair just this range.
      if (undecodable.has(id)) return store(buffer);
      if (!storeArrayBuffers) {
        try {
          await store(new Blob([buffer]));
          return;
        } catch (error) {
          // Some IndexedDB implementations can clone buffers even when Blob storage fails.
          if (typeof error !== "object" || error === null || !("name" in error)
            || (error.name !== "UnknownError" && error.name !== "DataCloneError")) throw error;
        }
      }
      await store(buffer);
      storeArrayBuffers = true;
    },
    async getMeta(key) {
      const db = await openIdb(dbName);
      const result = await idbRequest(db.transaction(META_STORE_NAME, "readonly").objectStore(META_STORE_NAME).get(key));
      return result ?? null;
    },
    async putMeta(key, value) {
      const db = await openIdb(dbName);
      await idbRequest(db.transaction(META_STORE_NAME, "readwrite").objectStore(META_STORE_NAME).put(value, key));
    },
    async ranges(key) {
      return rangesFor(await openIdb(dbName), key);
    },
    async keys() {
      const db = await openIdb(dbName);
      const keys = await idbRequest(db.transaction(META_STORE_NAME, "readonly").objectStore(META_STORE_NAME).getAllKeys());
      return keys.filter((key): key is string => typeof key === "string");
    },
    async delete(key) {
      const db = await openIdb(dbName);
      rangeIndex.delete(key);
      if (lastChunk?.key === key) lastChunk = null;
      // Chunk keys are [key, begin, end]; an array upper-bound member ([]) sorts after every number,
      // so this range spans exactly this key's chunks.
      const chunkRange = IDBKeyRange.bound([key], [key, [], []]);
      const tx = db.transaction([DB_STORE_NAME, META_STORE_NAME], "readwrite");
      tx.objectStore(DB_STORE_NAME).delete(chunkRange);
      tx.objectStore(META_STORE_NAME).delete(key);
      await new Promise<void>((resolve, reject) => {
        tx.oncomplete = () => resolve();
        tx.onabort = () => reject(tx.error);
      });
    },
  };
}

function idbRequest<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function openIdb(dbName: string): Promise<IDBDatabase> {
  const cached = _dbPromises.get(dbName);
  if (cached) return cached;
  const p = new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(dbName, 2);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(DB_STORE_NAME)) db.createObjectStore(DB_STORE_NAME);
      if (!db.objectStoreNames.contains(META_STORE_NAME)) db.createObjectStore(META_STORE_NAME);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error("indexedDB open blocked"));
  });
  _dbPromises.set(dbName, p);
  return p;
}

/**
 * Reuse the header and chunks together. A size change or a new strong validator
 * invalidates both. Offline reads may use the cached bytes, but only a verified
 * identity can authorize reuse of numerical state derived from those weights.
 */
export async function openWeightCache<T extends { size: number; resourceIdentity?: string }>(
  url: string | URL,
  options: ResourceReadOptions & { chunkCache?: ByteRangeCache | null; source?: ByteSource },
  defaultName: string,
  validate: (meta: unknown) => T | null,
): Promise<{ cache: ByteRangeCache | null; cacheKey: string; meta: T | null }> {
  const { cacheKey = String(url) } = options;
  const disabled = { cache: null, cacheKey, meta: null };
  if (options.cache === false || options.source) return disabled;
  try {
    const cache = options.chunkCache ?? defaultByteRangeCache(options.cacheName ?? defaultName);
    if (!cache) return disabled;
    const stored = options.force ? null : await cache.getMeta(cacheKey);
    const meta = stored == null ? null : validate(stored);
    if (meta) {
      const href = String(url);
      const current = /^https?:/i.test(href) ? await probeRemoteResource(href, options) : null;
      const sizeMatches = current?.size == null || current.size === meta.size;
      const identity = current?.resourceIdentity;
      if (sizeMatches && (identity === undefined || identity === meta.resourceIdentity)) {
        return { cache, cacheKey, meta: { ...meta, resourceIdentity: identity } };
      }
    }
    // Even a missing header can leave orphan chunks after an interrupted write.
    // Clear them before associating the key with a fresh header.
    if (!cache.delete) return disabled;
    await cache.delete(cacheKey);
    return { cache, cacheKey, meta: null };
  } catch (error) {
    if (typeof console !== "undefined") console.warn(`byte-range cache unavailable: ${errorMessage(error)}`);
    return disabled;
  }
}
