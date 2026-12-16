// Coalesce a set of file byte-ranges into a smaller set of contiguous reads.
//
// A weight file (safetensors, GGUF) stores many tensors back-to-back. Reading each tensor with its
// own ranged request is N round-trips; over a network that latency dominates. packIntoChunks groups
// ranges that are adjacent (gap <= maxGap) and not too large (combined <= maxBytes) into one chunk,
// so a streamer can issue ONE read per chunk and slice each tensor out of the result. Tensors that
// are far apart (e.g. dense weights interleaved with separately-packed ones) stay in their own chunk,
// so a chunk never spans a large unwanted gap.

/**
 * The set of file ranges a load has already counted toward byte progress.
 *
 * Multiple passes and tied weights can read the same bytes with different boundaries.
 * Merge covered intervals so each byte contributes to progress only once.
 */
export class CountedRanges {
  /** Disjoint, sorted, non-adjacent covered intervals. */
  readonly #spans: Array<{ begin: number; end: number }> = [];

  /** True when [begin, end) has already been counted in full. */
  covered(begin: number, end: number): boolean {
    for (const span of this.#spans) {
      if (span.begin > begin) break;
      if (end <= span.end) return true;
    }
    return false;
  }

  /**
   * Record [begin, end) and return how many bytes were not covered before this call.
   *
   * The update and count are one synchronous operation. Concurrent async readers can
   * therefore commit overlapping completed reads without a separate covered/add race.
   */
  add(begin: number, end: number): number {
    if (end <= begin) return 0;
    let low = 0;
    while (low < this.#spans.length && this.#spans[low].end < begin) low += 1;
    let high = low;
    let mergedBegin = begin;
    let mergedEnd = end;
    let overlapBytes = 0;
    while (high < this.#spans.length && this.#spans[high].begin <= end) {
      const span = this.#spans[high];
      overlapBytes += Math.max(0, Math.min(end, span.end) - Math.max(begin, span.begin));
      mergedBegin = Math.min(mergedBegin, span.begin);
      mergedEnd = Math.max(mergedEnd, span.end);
      high += 1;
    }
    this.#spans.splice(low, high - low, { begin: mergedBegin, end: mergedEnd });
    return end - begin - overlapBytes;
  }

  /**
   * Count one read of [begin, end) as its bytes arrive: `received` takes each progress delta and
   * `finish` runs once the read has succeeded. A read delivers its range in order, so its first n
   * bytes are [begin, begin + n): each delta adds that stretch, and `report` hears only the bytes no
   * other read counted first. The bar then moves with the download rather than a whole chunk at a
   * time, and still totals the file. A stalled read that starts over takes its bytes back with a
   * negative delta; they stay counted, and nothing more is reported until the retry passes the point
   * the read had reached. `finish` counts whatever the read never reported (a cache hit, or a source
   * without progress).
   */
  read(begin: number, end: number, report: ((delta: number) => void) | undefined) {
    let received = 0;
    let counted = 0;
    return {
      received: (delta: number): void => {
        received = Math.min(end - begin, received + delta);
        if (received <= counted) return;
        const added = this.add(begin + counted, begin + received);
        counted = received;
        if (added > 0) report?.(added);
      },
      finish: (): void => {
        const added = this.add(begin, end);
        if (added > 0) report?.(added);
      },
    };
  }
}

export interface RangeEntry {
  readonly name: string;
  /** Absolute file byte offset of this tensor's first byte. */
  readonly begin: number;
  /** Absolute file byte offset one past its last byte. */
  readonly end: number;
}

interface PackedRangeChunk {
  readonly begin: number;
  readonly end: number;
  readonly tensors: readonly RangeEntry[];
}

interface PackChunkOptions {
  /** Max combined byte span of one chunk (a coalesced read never exceeds this). */
  readonly maxBytes: number;
  /** Max gap between two tensors to still merge them into one read (filler bytes tolerated). */
  readonly maxGap: number;
  /** Leave these ranges alone and never merge their neighbours across them. */
  readonly isolate?: { has(name: string): boolean };
}

/**
 * Group byte-ranges into coalesced read chunks. Input need not be sorted — entries are ordered by
 * file offset first. Each chunk's `tensors` keep their absolute begin/end so the caller can slice
 * them out of the chunk read with `tensor.begin - chunk.begin`.
 */
export function packIntoChunks(entries: readonly RangeEntry[], { maxBytes, maxGap, isolate }: PackChunkOptions): PackedRangeChunk[] {
  const sorted = [...entries].sort((a, b) => a.begin - b.begin);
  const out: PackedRangeChunk[] = [];
  let cur: { begin: number; end: number; tensors: RangeEntry[] } | null = null;
  for (const entry of sorted) {
    if (isolate?.has(entry.name)) {
      if (cur) out.push(cur);
      out.push({ begin: entry.begin, end: entry.end, tensors: [entry] });
      cur = null;
    } else if (cur && entry.begin - cur.end <= maxGap && entry.end - cur.begin <= maxBytes) {
      cur.end = Math.max(cur.end, entry.end);
      cur.tensors.push(entry);
    } else {
      if (cur) out.push(cur);
      cur = { begin: entry.begin, end: entry.end, tensors: [entry] };
    }
  }
  if (cur) out.push(cur);
  return out;
}
