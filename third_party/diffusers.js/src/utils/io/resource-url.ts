// Resolve resource URLs and cache HTTP responses independently of the file format.
import { errorMessage } from "./bytes.ts";

export type ResourceRoot = string | URL;

/** Shared options for reading snapshot resources. */
export interface ResourceReadOptions {
  /** Cache bucket key; defaults to the resolved URL. */
  cacheKey?: string;
  /** Cache Storage for small HTTP resources. Defaults to `globalThis.caches` when available. */
  cacheStorage?: CacheStorage;
  /** Cache bucket name; each reader supplies its own default. */
  cacheName?: string;
  /** Set false to bypass the cache entirely. */
  cache?: boolean;
  /** Ignore cached entries and overwrite them. */
  force?: boolean;
  signal?: AbortSignal;
  fetch?: (input: string, init?: RequestInit) => Promise<Response>;
}

export class ResourceFetchError extends Error {
  url: string;
  status: number;
  statusText: string;

  constructor(url: string, response: Response) {
    super(`GET ${url} failed: ${response.status} ${response.statusText}`);
    this.name = "ResourceFetchError";
    this.url = url;
    this.status = response.status;
    this.statusText = response.statusText;
  }
}

export function resolveUrlResource(root: ResourceRoot, rel: string): string {
  const base = ensureTrailingSlash(String(root));
  if (isUrlLike(base)) return new URL(rel, base).toString();
  // Local snapshot roots (local patch #2): without a page to resolve against
  // (Node), join on disk instead of requiring a base URL. With one (browser),
  // relative snapshot paths keep resolving against the page as before.
  const pageBase = globalThis.location?.href;
  if (typeof pageBase === "string") return new URL(rel, new URL(base, pageBase)).toString();
  return `${base.replace(/\/+$/, "")}/${rel.replace(/^\/+/, "")}`;
}

export async function fetchCachedText(url: string, options: ResourceReadOptions = {}): Promise<string> {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") throw new Error("No fetch implementation available");
  const cache = options.cache === false ? null : await openNamedCache(options, "resource-cache-v1");
  if (cache && !options.force) {
    try {
      const hit = await cache.match(url);
      if (hit) return await hit.text();
    } catch {
      // A browser can evict a cached response or restrict access after opening the cache.
    }
  }
  const response = await fetchImpl(url, { signal: options.signal });
  if (!response.ok) throw new ResourceFetchError(url, response);
  if (cache) {
    try {
      await cache.put(url, response.clone());
    } catch (error) {
      if (typeof console !== "undefined") console.warn(`resource cache write failed: ${errorMessage(error)}`);
    }
  }
  return response.text();
}

export function isHttpResource(value: ResourceRoot): boolean {
  if (value instanceof URL) return value.protocol === "http:" || value.protocol === "https:";
  return /^https?:/i.test(value);
}

export function isUrlLike(value: string): boolean {
  return /^[a-z][a-z0-9+.-]*:/i.test(value);
}

export function ensureTrailingSlash(value: string): string {
  return value.endsWith("/") ? value : `${value}/`;
}

/** Open a browser cache when storage is available. The suffix also applies to custom names. */
export async function openNamedCache(
  options: { cacheStorage?: CacheStorage; cacheName?: string },
  defaultName: string,
  suffix = "",
): Promise<Cache | null> {
  try {
    const storage = options.cacheStorage ?? globalThis.caches;
    return storage?.open ? await storage.open((options.cacheName ?? defaultName) + suffix) : null;
  } catch {
    // Access to Cache Storage may be denied even when the API is present.
    return null;
  }
}
