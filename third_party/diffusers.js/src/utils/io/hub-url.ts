/** The Hugging Face Hub origin. */
export const HF_BASE = "https://huggingface.co";

/** True for an absolute http(s) URL. */
export function isHttpUrl(value: unknown): boolean {
  return typeof value === "string" && /^https?:/i.test(value);
}

/** A value that is already a concrete location (URL or absolute/relative path) — used verbatim rather
 *  than expanded as a bare "org/name" repo id. */
export function isConcreteLocation(value: string): boolean {
  return isHttpUrl(value) || value.startsWith("/") || value.startsWith(".");
}

interface ResolveHubUrlOptions {
  /** Branch/tag/commit (default "main"). */
  revision?: string;
  /** A file to resolve within the repo/folder (e.g. a GGUF filename). Omit to resolve the root. */
  file?: string;
}

/**
 * Resolve a repo id ("org/name"), an HF URL, or a relative/absolute path to a concrete URL.
 *   - bare repo id → `${HF_BASE}/${id}/resolve/${revision}` (+ `/${file}` when given);
 *   - a string already pointing AT the target file (same extension as `file`) → verbatim;
 *   - any other concrete location → verbatim when no `file`, else `${location}/${file}`.
 */
export function resolveHubUrl(model: string, options: ResolveHubUrlOptions = {}): string {
  const { revision = "main", file } = options;
  const ext = file ? file.slice(file.lastIndexOf(".")).toLowerCase() : "";
  // Already the target file (right extension), even a bare path/id like "x.gguf" → use as-is.
  if (ext && model.toLowerCase().endsWith(ext)) return model;
  if (isConcreteLocation(model)) {
    return file ? `${trimTrailingSlash(model)}/${file}` : model;
  }
  const root = `${HF_BASE}/${model}/resolve/${revision}`;
  return file ? `${root}/${file}` : root;
}

export function trimTrailingSlash(value: string): string {
  return value.endsWith("/") ? value.slice(0, -1) : value;
}

/** True for an https URL on the Hub's own origin: the only requests a Hub token is for. The signed CDN
 *  location a Hub file redirects to (cdn-lfs.huggingface.co, cas-bridge.xethub.hf.co) carries its own
 *  authorization, and no other host should ever see the token. */
function isHubUrl(input: string): boolean {
  try {
    return new URL(input).origin === HF_BASE;
  } catch {
    return false;
  }
}

/** A fetch wrapper that attaches `Authorization: Bearer <token>` to Hub requests (for gated/private HF
 *  repos). The token lives only in the returned closure and the per-request header — never bundled or
 *  persisted. Requests to other hosts go out without it. */
export function createBearerFetch(token: string): (input: string, init?: RequestInit) => Promise<Response> {
  return (input, init = {}) => {
    if (!isHubUrl(input)) return globalThis.fetch(input, init);
    const headers = new Headers(init.headers);
    headers.set("Authorization", `Bearer ${token}`);
    return globalThis.fetch(input, { ...init, headers });
  };
}
