// Coalesce tensor ranges into bounded reads. A complete cache hit needs only the
// requested tensors. On a miss, cache the entire span for later passes.

import { CountedRanges, packIntoChunks, type RangeEntry } from "./chunking.ts";
import type { ByteProgressEvent, ByteRangeOptions, ByteSource } from "./byte-source.ts";
import {
  abortDirectDestination, DirectByteReadUnavailableError,
  type DirectByteDestination, type DirectByteDestinationFactory,
} from "./direct-byte-destination.ts";
import { drainAll } from "./drain.ts";

const DEFAULT_CHUNK_MAX_BYTES = 24 << 20;
const DEFAULT_CHUNK_MAX_GAP = 1 << 20;
const DEFAULT_BYTE_BUDGET = 96 << 20;
const DEFAULT_CONCURRENCY = 32;

interface StreamedRangeChunk {
  /** Absolute file byte range of the coalesced read. */
  begin: number;
  end: number;
  /** The chunk's bytes (from cache or network); tensor `t`'s bytes are `bytes.subarray(t.begin - begin, t.end - begin)`. */
  bytes: Uint8Array;
  /** The tensors in this chunk, with their absolute begin/end. */
  tensors: readonly RangeEntry[];
  /** Set only when bytes alias an author-declared direct destination. */
  directDestination?: DirectByteDestination;
}

interface StreamRangeChunksOptions {
  /** Hard cap on simultaneous in-flight reads. */
  concurrency?: number;
  chunkMaxBytes?: number;
  chunkMaxGap?: number;
  /** Maximum bytes admitted across concurrent chunks. Oversized chunks are
   * still admitted alone. Defaults to a browser-safe 96 MiB. */
  byteBudget?: number;
  /** A multi-pass load can coalesce against all its ranges. A retaining cache keeps
   * the gaps from the first request, so later passes reuse the same spans. */
  coalesceAgainst?: readonly RangeEntry[];
  /**
   * Share this set across all passes of a load. It prevents repeated reads of the
   * same tensor or overlapping chunks from inflating `onByteProgress`.
   */
  countedChunks?: CountedRanges;
  signal?: AbortSignal;
  onProgress?: (event: ByteProgressEvent) => void;
  /** Per-read byte deltas as they arrive (network streaming) — sum across streams for a global byte total. */
  onByteProgress?: (delta: number) => void;
  directDestinations?: ReadonlyMap<string, DirectByteDestinationFactory>;
}

/** A header probe may stop at EOF. A weight range must be complete before caching or uploading it. */
export async function readWeightRange(source: ByteSource, begin: number, end: number, options?: ByteRangeOptions) {
  const bytes = await source.readRange(begin, end, options);
  options?.signal?.throwIfAborted();
  if (bytes.byteLength !== end - begin) {
    throw new Error(`Range [${begin}, ${end}) returned ${bytes.byteLength} bytes, expected ${end - begin}`);
  }
  return bytes;
}

export async function readCachedWeightRange(source: ByteSource, begin: number, end: number, options?: ByteRangeOptions) {
  const cached = await source.readTensor(begin, end);
  options?.signal?.throwIfAborted();
  if (cached?.byteLength === end - begin) return cached;
  const bytes = await readWeightRange(source, begin, end, options);
  await source.writeTensor(begin, end, bytes);
  return bytes;
}

export async function streamRangeChunks(
  source: ByteSource,
  entries: readonly RangeEntry[],
  onChunk: (chunk: StreamedRangeChunk) => unknown | Promise<unknown>,
  {
    concurrency = DEFAULT_CONCURRENCY,
    chunkMaxBytes = DEFAULT_CHUNK_MAX_BYTES,
    chunkMaxGap = DEFAULT_CHUNK_MAX_GAP,
    byteBudget = DEFAULT_BYTE_BUDGET,
    signal,
    onProgress,
    onByteProgress,
    directDestinations,
    coalesceAgainst,
    countedChunks,
  }: StreamRangeChunksOptions = {},
): Promise<void> {
  if (entries.length === 0) return;
  if (!(concurrency > 0)) throw new RangeError("concurrency must be positive");
  // Isolate mapped destinations on local sources. Over HTTP the extra round trips
  // cost more than the saved copy. Exact singleton chunks can still map directly.
  const isolateDirectDestinations = !/^https?:/i.test(source.url)
    && source.readRangeInto
    && source.writeTensorAcceptsEphemeralBytes === true
    && directDestinations?.size
    ? directDestinations
    : undefined;
  const packOptions = { maxBytes: chunkMaxBytes, maxGap: chunkMaxGap };
  // A read plan only helps when the filler it pulls in is retained for the passes that want it.
  const plan = coalesceAgainst?.length && source.retainsWrittenTensors ? coalesceAgainst : undefined;
  const chunks = plan
    ? planStreamChunks(entries, plan, packOptions)
    : packIntoChunks(entries, { ...packOptions, isolate: isolateDirectDestinations });
  const totalBytes = chunks.reduce((s, c) => s + (c.end - c.begin), 0);
  let loaded = 0;

  const processChunk = async (idx: number) => {
    const { begin, end, tensors } = chunks[idx];
    const chunkSize = end - begin;
    const counted = countedChunks?.read(begin, end, onByteProgress);
    let reported = 0;
    const readOptions = {
      signal,
      onByteProgress(delta: number) {
        reported += delta;
        loaded += delta;
        (counted?.received ?? onByteProgress)?.(delta);
        onProgress?.({ loaded, total: totalBytes, fromCache: false, range: [begin, end], inFlight: true });
      },
    };
    const finishRead = (fromCache: boolean) => {
      if (fromCache && !counted) onByteProgress?.(chunkSize);
      counted?.finish();
    };
    const finishChunk = (fromCache: boolean) => {
      loaded += chunkSize - reported;
      onProgress?.({ loaded, total: totalBytes, fromCache, range: [begin, end] });
    };
    const cache = async (bytes: Uint8Array) => {
      try {
        await source.writeTensor(begin, end, bytes);
      } catch {
        // Persistence is optional. An upload can still use the bytes.
      }
    };

    const onlyTensor = tensors.length === 1 ? tensors[0] : undefined;
    // A concurrent request can disable direct reads during the cache probe.
    const readRangeInto = source.readRangeInto;
    const destination = onlyTensor?.begin === begin && onlyTensor.end === end
      && readRangeInto && source.writeTensorAcceptsEphemeralBytes
      ? directDestinations?.get(onlyTensor.name)?.() : null;
    if (destination && readRangeInto) {
      // A commit can detach the mapped buffer. Finish the cache write first.
      let reading = false;
      try {
        const { bytes } = destination;
        if (bytes.byteLength !== chunkSize) {
          throw new Error(`Direct destination for ${onlyTensor!.name} has ${bytes.byteLength} bytes; expected ${chunkSize}`);
        }
        const hit = await source.readTensor(begin, end);
        signal?.throwIfAborted();
        const fromCache = hit?.byteLength === chunkSize;
        if (fromCache) bytes.set(hit);
        else {
          reading = true;
          await readRangeInto.call(source, begin, end, bytes, readOptions);
          reading = false;
          await cache(bytes);
        }
        finishRead(fromCache);
        signal?.throwIfAborted();
        await onChunk({ begin, end, bytes, tensors, directDestination: destination });
        finishChunk(fromCache);
        return;
      } catch (error) {
        await abortDirectDestination(destination);
        // Only an unavailable transport before body I/O permits a buffered retry.
        if (!reading || !(error instanceof DirectByteReadUnavailableError)) throw error;
      }
    }

    const cached = await drainAll(tensors.map(async (t) => source.readTensor(t.begin, t.end)));
    signal?.throwIfAborted();
    const allCached = cached.every((bytes, i) => bytes?.length === tensors[i].end - tensors[i].begin);
    let chunkBegin = begin;
    let chunkEnd = end;
    let bytes: Uint8Array;
    if (allCached) {
      // A cached pass needs only its requested tensors, without the plan's filler.
      chunkBegin = tensors[0].begin;
      chunkEnd = tensors.reduce((max, t) => Math.max(max, t.end), chunkBegin);
      if (onlyTensor) bytes = cached[0]!;
      else {
        bytes = new Uint8Array(chunkEnd - chunkBegin);
        tensors.forEach((t, i) => bytes.set(cached[i]!, t.begin - chunkBegin));
      }
    } else {
      bytes = await readWeightRange(source, begin, end, readOptions);
    }
    finishRead(allCached);
    signal?.throwIfAborted();
    // Buffered bytes can be cached and consumed concurrently. Keep them alive for both.
    const consume = Promise.resolve().then(() => onChunk({ begin: chunkBegin, end: chunkEnd, bytes, tensors }));
    if (allCached) await consume;
    else await drainAll([consume, cache(bytes)]);
    finishChunk(allCached);
  };

  // Admit an oversized tensor alone. On abort or failure stop admission immediately,
  // then drain all outstanding reads and uploads before releasing the caller's resources.
  await new Promise<void>((resolve, reject) => {
    let next = 0;
    let active = 0;
    let bytes = 0;
    let failure: { error: unknown } | undefined;
    const abort = () => { failure ??= { error: signal?.reason ?? new Error("aborted") }; };
    if (signal?.aborted) abort();
    else signal?.addEventListener("abort", abort, { once: true });

    function pump(): void {
      while (!failure && next < chunks.length && active < concurrency) {
        const size = chunks[next].end - chunks[next].begin;
        if (active && bytes + size > byteBudget) break;
        active++;
        bytes += size;
        const finish = () => {
          active--;
          bytes -= size;
          pump();
        };
        processChunk(next++).then(finish, (error) => {
          failure ??= { error };
          finish();
        });
      }
      if (active) return;
      signal?.removeEventListener("abort", abort);
      if (failure) reject(failure.error);
      else resolve();
    }
    pump();
  });
}

type PackedRangeChunk = ReturnType<typeof packIntoChunks>[number];

/** Reuse the plan's read boundaries, including gaps. Read entries outside the plan separately. */
function planStreamChunks(
  entries: readonly RangeEntry[],
  plan: readonly RangeEntry[],
  options: { readonly maxBytes: number; readonly maxGap: number },
): PackedRangeChunk[] {
  const planChunks = packIntoChunks(plan, options);
  // Plan chunks are disjoint and ordered, so an entry's chunk is found by the last chunk beginning
  // at or before it — a binary search over chunk starts.
  const starts = planChunks.map((chunk) => chunk.begin);
  const chunkFor = (entry: RangeEntry): PackedRangeChunk | undefined => {
    let lo = 0;
    let hi = starts.length - 1;
    let found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (starts[mid] <= entry.begin) { found = mid; lo = mid + 1; } else { hi = mid - 1; }
    }
    const chunk = found === -1 ? undefined : planChunks[found];
    return chunk && entry.end <= chunk.end ? chunk : undefined;
  };

  const grouped = new Map<PackedRangeChunk, RangeEntry[]>();
  const standalone: RangeEntry[] = [];
  for (const entry of entries) {
    const chunk = chunkFor(entry);
    if (!chunk) { standalone.push(entry); continue; }
    const members = grouped.get(chunk);
    if (members) members.push(entry); else grouped.set(chunk, [entry]);
  }

  const out: PackedRangeChunk[] = [...grouped].map(([chunk, tensors]) => ({
    begin: chunk.begin,
    end: chunk.end,
    tensors: tensors.sort((a, b) => a.begin - b.begin),
  }));
  out.push(...packIntoChunks(standalone, options));
  return out.sort((a, b) => a.begin - b.begin);
}
