import { concatBytes } from "./bytes.ts";
import { isNodeRuntime } from "../platform.ts";
import type { ByteSource, ByteRangeOptions } from "./byte-source.ts";
import { DirectByteReadUnavailableError } from "./direct-byte-destination.ts";

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface HttpByteSourceOptions extends ByteRangeOptions {
  fetch?: FetchLike;
  /** Override the adaptive stall policy with a fixed per-range idle timeout on every attempt. */
  stallTimeoutMs?: number;
}

// Recover quickly from a single stalled CDN request, then allow a slow link more time.
const STALL_TIMEOUTS_MS = [10_000, 30_000, 60_000];
// A busy file must not keep a genuinely stuck range alive indefinitely.
const MAX_RANGE_IDLE_MS = 120_000;

class RangeStallError extends Error {
  override name = "TimeoutError";
}

/**
 * Browsers can queue ranges while others are streaming. By default, let progress on the
 * same file extend the wait for a queued range. Roll back reported bytes before retrying
 * and always respect the caller's abort.
 */
async function withStallRetry<T>(
  outer: AbortSignal | undefined,
  onByteProgress: ((delta: number) => void) | null,
  file: { lastByte: number; stallTimeoutMs?: number },
  label: string,
  attempt: (signal: AbortSignal, progress: ((delta: number) => void) | null, alive: () => void) => Promise<T>,
): Promise<T> {
  for (let tries = 1; ; tries++) {
    outer?.throwIfAborted();
    const timeoutMs = file.stallTimeoutMs ?? STALL_TIMEOUTS_MS[tries - 1];
    const controller = new AbortController();
    const stalled = new RangeStallError(`${label} delivered nothing for ${timeoutMs} ms`);
    let lastByte = performance.now();
    // Recheck the deadline when the timer fires instead of replacing it for every chunk.
    const check = (): void => {
      const deadline = file.stallTimeoutMs === undefined
        ? Math.min(lastByte + MAX_RANGE_IDLE_MS, Math.max(lastByte, file.lastByte) + timeoutMs)
        : lastByte + timeoutMs;
      const remaining = deadline - performance.now();
      if (remaining > 0) timer = setTimeout(check, Math.ceil(remaining));
      else controller.abort(stalled);
    };
    let timer = setTimeout(check, timeoutMs);
    const alive = (): void => {
      file.lastByte = lastByte = performance.now();
    };
    const forward = (): void => controller.abort(outer?.reason);
    outer?.addEventListener("abort", forward, { once: true });
    let reported = 0;
    try {
      return await attempt(controller.signal, onByteProgress && ((delta: number) => {
        reported += delta;
        onByteProgress(delta);
      }), alive);
    } catch (error) {
      if (controller.signal.reason !== stalled || outer?.aborted) throw error;
      if (tries === STALL_TIMEOUTS_MS.length) throw new RangeStallError(`${label} stalled ${tries} times`, { cause: stalled });
      if (reported !== 0) onByteProgress?.(-reported);
    } finally {
      clearTimeout(timer);
      outer?.removeEventListener("abort", forward);
    }
  }
}

export interface HttpRangeSourceOptions {
  requireRangeRequests?: boolean;
  knownSize?: number | null;
  knownAcceptsRanges?: boolean;
  /** Identity recovered from trusted cached header metadata. */
  knownResourceIdentity?: string;
}

interface HttpResourceProbe {
  size: number | null;
  acceptsRanges: boolean;
  resourceIdentity?: string;
}

export interface RemoteResourceIdentityProbe {
  readonly size: number | null;
  readonly resourceIdentity?: string;
}

function canonicalResponseUrl(response: Response, fallback: string): string {
  const resolved = response.url || fallback;
  try {
    const url = new URL(resolved);
    url.hash = "";
    url.search = "";
    return url.toString();
  } catch {
    return resolved;
  }
}

function immutableHubRevision(url: string): string | undefined {
  try {
    const parsed = new URL(url);
    if (parsed.hostname !== "huggingface.co") return undefined;
    const parts = parsed.pathname.split("/").filter(Boolean);
    const resolve = parts.indexOf("resolve");
    if (resolve >= 0 && /^[0-9a-f]{40,64}$/i.test(parts[resolve + 1] ?? "")) return parts[resolve + 1].toLowerCase();
    const cached = parts.indexOf("resolve-cache");
    return cached >= 0
      ? parts.slice(cached + 1).find((part) => /^[0-9a-f]{40,64}$/i.test(part))?.toLowerCase()
      : undefined;
  } catch {
    return undefined;
  }
}

function responseResourceIdentity(response: Response, fallback: string): string | undefined {
  const resolved = canonicalResponseUrl(response, fallback);
  const etag = response.headers.get("etag")?.trim();
  if (etag && !/^W\//i.test(etag)) return `http|${resolved}|etag=${etag}`;
  const revision = immutableHubRevision(resolved) ?? immutableHubRevision(fallback);
  return revision ? `http|${resolved}|revision=${revision}` : undefined;
}

export async function openHttpByteSourceForUrl(
  url: string | URL,
  options: HttpByteSourceOptions = {},
  sourceOptions: HttpRangeSourceOptions = {},
): Promise<ByteSource> {
  const href = url instanceof URL ? url.toString() : String(url);
  if (!/^https?:/i.test(href)) {
    throw new Error(`Expected http(s) safetensors URL, got: ${href}`);
  }
  return openHttpByteSource(href, options, sourceOptions);
}

// Learn the resource's size + range support: HEAD first (cheapest), falling back to a 1-byte
// ranged GET when HEAD is rejected — signed-URL hosts (e.g. the Hub's CAS bridge redirect target)
// sign GET only and 403 every HEAD; a 206's Content-Range carries the total ("bytes 0-0/TOTAL").
async function probeSizeAndRanges(
  url: string,
  fetchImpl: NonNullable<HttpByteSourceOptions["fetch"]>,
  signal: AbortSignal | undefined,
): Promise<HttpResourceProbe> {
  let head: Response | null = null;
  try {
    head = await fetchImpl(url, { method: "HEAD", signal });
  } catch { /* some hosts reset HEAD outright — fall through to the range probe */ }
  if (head?.ok) {
    const totalHeader = head.headers.get("content-length");
    const size = totalHeader === null ? null : Number(totalHeader);
    if (totalHeader !== null && !Number.isFinite(size)) {
      throw new Error(`Invalid content-length header: ${totalHeader}`);
    }
    return {
      size,
      acceptsRanges: (head.headers.get("accept-ranges") ?? "").toLowerCase().includes("bytes"),
      resourceIdentity: responseResourceIdentity(head, url),
    };
  }
  const probe = await fetchImpl(url, { headers: { Range: "bytes=0-0" }, signal });
  if (probe.status === 206) {
    await probe.arrayBuffer(); // the single probed byte
    const total = Number(probe.headers.get("content-range")?.split("/").pop());
    return {
      size: Number.isFinite(total) ? total : null,
      acceptsRanges: true,
      resourceIdentity: responseResourceIdentity(probe, url),
    };
  }
  if (probe.ok) {
    // 200: the server ignored Range — no range support; don't consume the full body.
    await cancelResponseBody(probe);
    const totalHeader = probe.headers.get("content-length");
    const size = totalHeader === null ? null : Number(totalHeader);
    return {
      size: Number.isFinite(size ?? NaN) ? size : null,
      acceptsRanges: false,
      resourceIdentity: responseResourceIdentity(probe, url),
    };
  }
  throw new Error(`HEAD ${url} failed${head ? ` (${head.status} ${head.statusText})` : ""} and the range probe returned ${probe.status}`);
}

/**
 * Best-effort probe of a remote file's CURRENT size (HEAD, falling back to a 1-byte ranged GET
 * for hosts that reject HEAD). Returns null when the size can't be learned — unreachable host,
 * offline, timeout — so a caller validating a cache can distinguish "changed" from "unknown".
 */
export async function probeRemoteSize(
  url: string,
  options: { fetch?: FetchLike; signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<number | null> {
  return (await probeRemoteResource(url, options))?.size ?? null;
}

/** Best-effort probe of the current immutable validator as well as the byte length. */
export async function probeRemoteResource(
  url: string,
  options: { fetch?: FetchLike; signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<RemoteResourceIdentityProbe | null> {
  const fetchImpl = options.fetch ?? ((input: string, init?: RequestInit) => fetch(input, init));
  const timeout = AbortSignal.timeout(options.timeoutMs ?? 4000);
  const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout;
  try {
    const { size, resourceIdentity } = await probeSizeAndRanges(url, fetchImpl, signal);
    return { size, resourceIdentity };
  } catch {
    return null;
  }
}

export async function openHttpByteSource(
  url: string,
  options: HttpByteSourceOptions,
  {
    requireRangeRequests = false,
    knownSize = undefined,
    knownAcceptsRanges = undefined,
    knownResourceIdentity = undefined,
  }: HttpRangeSourceOptions = {},
): Promise<ByteSource> {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") {
    throw new Error("No fetch implementation available; pass options.fetch");
  }

  let size: number | null | undefined = knownSize;
  let acceptsRanges: boolean | undefined = knownAcceptsRanges;
  let resourceIdentity = knownResourceIdentity;
  if (size === undefined) {
    const probe = await probeSizeAndRanges(url, fetchImpl, options.signal);
    size = probe.size;
    acceptsRanges = probe.acceptsRanges;
    resourceIdentity = probe.resourceIdentity;
  } else {
    acceptsRanges = acceptsRanges !== false;
  }

  if (requireRangeRequests && !acceptsRanges) {
    throw new Error(`Range requests are required for ${url}, but the server did not advertise Accept-Ranges: bytes`);
  }

  const activity = { lastByte: 0, stallTimeoutMs: options.stallTimeoutMs };
  // Where ranged reads go. A Hub file answers each request with a redirect to a signed CDN location;
  // once one range has followed it, the rest go there directly instead of paying the redirect (and,
  // with a token, a CORS preflight) on every chunk. A refused signed location (expired) is dropped and
  // the original URL resolves a fresh one.
  let rangeUrl = url;
  const fetchRange = async (begin: number, end: number, signal: AbortSignal): Promise<Response> => {
    const init = { headers: { Range: `bytes=${begin}-${end - 1}` }, signal };
    if (rangeUrl !== url) {
      const response = await fetchImpl(rangeUrl, init);
      if (response.status !== 401 && response.status !== 403 && response.status !== 410) return response;
      await cancelResponseBody(response);
      rangeUrl = url;
    }
    const response = await fetchImpl(url, init);
    if (response.status === 206 && response.redirected && response.url && response.url !== url) rangeUrl = response.url;
    return response;
  };
  async function readRange(begin: number, end: number, opts: ByteRangeOptions = {}, destination?: Uint8Array) {
    validateRange(begin, end);
    const length = end - begin;
    if (destination && destination.byteLength !== length) {
      throw new RangeError(`Destination has ${destination.byteLength} bytes; expected ${length} for range [${begin}, ${end})`);
    }
    if (!length) return destination ?? new Uint8Array();
    const outer = opts.signal ?? options.signal;
    outer?.throwIfAborted();
    if (destination && !source.readRangeInto) {
      throw new DirectByteReadUnavailableError("Direct response-body reads were disabled after a non-streaming response");
    }

    const label = `Range ${begin}-${end - 1} of ${url}`;
    return withStallRetry(outer, opts.onByteProgress ?? null, activity, label, async (signal, progress, alive) => {
      const response = acceptsRanges ? await fetchRange(begin, end, signal) : await fetchImpl(url, { signal });
      if (acceptsRanges ? response.status !== 206 && response.status !== 200 : !response.ok) {
        await cancelResponseBody(response);
        throw new Error(`${acceptsRanges ? label : `GET ${url}`} failed: ${response.status}`);
      }
      const partial = acceptsRanges && response.status === 206;
      if (!partial && requireRangeRequests) {
        await cancelResponseBody(response);
        throw new Error(`${label} returned 200 instead of 206; refusing full-response fallback`);
      }
      if (destination && !response.body?.getReader) {
        // Future chunks should skip mapped allocation and use the buffered path.
        delete source.readRangeInto;
        await cancelResponseBody(response);
        throw new DirectByteReadUnavailableError("Direct response-body reads require a streaming response body");
      }

      // If the server ignored Range, retain and report only the requested window.
      // The discarded prefix still counts as download activity.
      const out = destination ?? new Uint8Array(length);
      const start = partial ? 0 : begin;
      let copied = 0;
      const loaded = await consumeBody(response, signal, (chunk, offset) => {
        if (chunk.length) alive();
        const next = offset + chunk.length;
        if (partial && next > length) throw lengthError(next);
        const from = Math.max(start, offset);
        const to = Math.min(start + length, next);
        if (to <= from) return;
        out.set(chunk.subarray(from - offset, to - offset), copied);
        copied += to - from;
        progress?.(to - from);
      });
      if (partial && loaded !== length) throw lengthError(loaded);
      if (destination && copied !== length) {
        throw new Error(`Full response has ${loaded} bytes; range [${begin}, ${end}) is unavailable`);
      }
      return copied === length ? out : out.subarray(0, copied);
    });

    function lengthError(actual: number) {
      return new Error(destination ? `Response returned ${actual} bytes; expected ${length}`
        : `Range ${begin}-${end - 1} returned ${actual} bytes`);
    }
  }

  const source: ByteSource = {
    url,
    size: size ?? null,
    acceptsRanges,
    resourceIdentity,
    writeTensorAcceptsEphemeralBytes: true,
    readRange,
    async readRangeInto(begin, end, destination, opts) {
      await readRange(begin, end, opts, destination);
    },
    async readAll(rangeOptions: ByteRangeOptions = {}): Promise<Uint8Array> {
      const signal = rangeOptions.signal ?? options.signal;
      const onProgress = rangeOptions.onProgress ?? options.onProgress;
      const response = await fetchImpl(url, { signal });
      if (!response.ok) throw new Error(`GET ${url} failed: ${response.status}`);
      const total = Number.isFinite(size) ? size ?? null : null;
      const out = new Uint8Array(total ?? 0);
      const parts: Uint8Array[] = [];
      const loaded = await consumeBody(response, signal, (chunk, offset) => {
        const next = offset + chunk.length;
        if (next <= out.length) out.set(chunk, offset);
        else {
          if (!parts.length && offset) parts.push(out.subarray(0, offset));
          parts.push(chunk);
        }
        onProgress?.({ loaded: next, total, fromCache: false });
      });
      return parts.length ? concatBytes(parts, loaded) : out.subarray(0, loaded);
    },
    async readTensor(): Promise<null> {
      return null;
    },
    async writeTensor(): Promise<void> {},
    async close(): Promise<void> {},
  };
  return source;
}

/** Consume chunks in order. Abort and callback failures must release the response. */
async function consumeBody(
  response: Response,
  signal: AbortSignal | undefined,
  consume: (chunk: Uint8Array, offset: number) => void,
): Promise<number> {
  if (!response.body?.getReader) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    signal?.throwIfAborted();
    consume(bytes, 0);
    return bytes.length;
  }
  const reader = response.body.getReader();
  let offset = 0;
  try {
    while (true) {
      signal?.throwIfAborted();
      const { done, value } = await reader.read();
      signal?.throwIfAborted();
      if (done) return offset;
      consume(value, offset);
      offset += value.length;
    }
  } catch (error) {
    try { await reader.cancel(error); } catch { /* Preserve the read failure. */ }
    throw error;
  } finally {
    reader.releaseLock?.();
  }
}

async function cancelResponseBody(response: Response): Promise<void> {
  try {
    await response.body?.cancel();
  } catch {
    // Cancellation is best-effort. Preserve the transport decision/error that
    // made the body unusable rather than replacing it with cleanup failure.
  }
}

/** A macrotask boundary — unlike `await`-ing a microtask (a stream read), this hands control back to
 *  the event loop so the browser can run rAF callbacks and paint. */
export function yieldMacrotask(): Promise<void> {
  return new Promise<void>((resolve) => setTimeout(resolve, 0));
}

/** Returns a throttled yielder: call it with each tensor's byte size during a weight upload, and it
 *  hands a macrotask back to the event loop every ~`everyBytes` so the synchronous dequant/pack of a
 *  large model doesn't freeze the page mid-load.
 *
 *  Under Node there is no frame to keep responsive and `setTimeout(0)` is not free — it costs a real
 *  timer tick (~1ms here), which a multi-GB load pays a hundred times over on the same thread that
 *  is doing the reading. So there the yielder is a no-op. */
export function makeUploadYielder(everyBytes = 8 * 1024 * 1024): (bytes: number) => Promise<void> {
  if (isNodeRuntime()) return () => Promise.resolve();
  let since = 0;
  return (bytes: number) => {
    since += bytes;
    if (since < everyBytes) return Promise.resolve();
    since = 0;
    return yieldMacrotask();
  };
}

function validateRange(begin: number, end: number): void {
  if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || begin < 0 || end < begin) {
    throw new RangeError(`Invalid byte range [${begin}, ${end})`);
  }
}
