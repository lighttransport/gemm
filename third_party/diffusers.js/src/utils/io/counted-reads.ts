// How much of its files a load has read, from the network or a cache: what a download's progress
// is. A reader can read a range more than once (a GGUF loader's passes, re-served from the chunk
// cache), so each file's bytes count once, however often they are read.
import type { ByteRangeOptions, ByteSource } from "./byte-source.ts";
import { CountedRanges } from "./chunking.ts";
import { DirectByteReadUnavailableError } from "./direct-byte-destination.ts";

/** Told what a load reads, as it reads it. */
export interface ReadCounter {
  /** `file`, of `size` bytes (null when unknown), opened for reading. */
  opened(file: string, size: number | null): void;
  /** Bytes `[begin, end)` of `file` read, from a cache when `fromCache`. */
  read(file: string, begin: number, end: number, fromCache: boolean): void;
  /** Stops the load: a read in flight through `countReads` aborts, and none starts after. */
  readonly signal?: AbortSignal;
}

/** `source`, telling `counter` each range read from it: a cache hit (`readTensor`) or a read. A
 *  read's bytes count as they arrive, so a large range moves the progress while it downloads. */
export function countReads(source: ByteSource, counter: ReadCounter): ByteSource {
  counter.opened(source.url, source.size);
  const stop = counter.signal;
  const reading = (begin: number, end: number, options: ByteRangeOptions = {}): ByteRangeOptions => {
    stop?.throwIfAborted();
    let received = 0;
    return {
      ...options,
      signal: stop && options.signal ? AbortSignal.any([stop, options.signal]) : stop ?? options.signal,
      onByteProgress: (delta) => {
        options.onByteProgress?.(delta);
        // A body arrives in order; a retried read takes its bytes back first (a negative delta).
        received = Math.min(end - begin, Math.max(0, received + delta));
        if (received > 0) counter.read(source.url, begin, begin + received, false);
      },
    };
  };
  const counted: ByteSource = {
    ...source,
    async readRange(begin: number, end: number, options?: ByteRangeOptions): Promise<Uint8Array> {
      const bytes = await source.readRange(begin, end, reading(begin, end, options));
      counter.read(source.url, begin, end, false);
      return bytes;
    },
    async readTensor(begin: number, end: number): Promise<Uint8Array | null> {
      stop?.throwIfAborted();
      const bytes = await source.readTensor(begin, end);
      if (bytes) counter.read(source.url, begin, end, true);
      return bytes;
    },
  };
  if (source.readAll) {
    const readAll = source.readAll;
    counted.readAll = async (options) => {
      const bytes = await readAll.call(source, reading(0, source.size ?? Infinity, options));
      counter.read(source.url, 0, bytes.byteLength, false);
      return bytes;
    };
  }
  if (source.readRangeInto) {
    counted.readRangeInto = async (begin, end, destination, options) => {
      const readRangeInto = source.readRangeInto;
      // A transport can find out mid-load that it cannot fill caller-owned storage, and drops the
      // method (see withByteRangeCache): mirror that, so later reads take readRange.
      if (!readRangeInto) {
        delete counted.readRangeInto;
        throw new DirectByteReadUnavailableError("The counted source disabled direct response-body reads");
      }
      try {
        await readRangeInto.call(source, begin, end, destination, reading(begin, end, options));
        counter.read(source.url, begin, end, false);
      } finally {
        if (!source.readRangeInto) delete counted.readRangeInto;
      }
    };
  }
  return counted;
}

/** Progress over everything read through a counter: `loaded`, the distinct bytes read so far, and
 *  `total`, the size of the files opened (a load can read less than all of them). */
export interface ReadProgress {
  readonly loaded: number;
  readonly total: number;
  readonly fromCache: boolean;
}

/** A counter that adds up the distinct bytes read across its files, calling `report` as it grows;
 *  `signal` stops the reads it counts. */
export function readProgress(report: (progress: ReadProgress) => void, signal?: AbortSignal): ReadCounter {
  const files = new Map<string, CountedRanges>();
  let loaded = 0, total = 0;
  return {
    signal,
    opened(file, size) {
      if (files.has(file)) return;
      files.set(file, new CountedRanges());
      total += size ?? 0;
    },
    read(file, begin, end, fromCache) {
      const added = files.get(file)?.add(begin, end) ?? 0;
      if (added === 0) return;
      loaded += added;
      report({ loaded, total, fromCache });
    },
  };
}
