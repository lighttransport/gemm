// Resolve Hub files over HTTP. The range reader caches downloaded chunks in IndexedDB.
import { HF_BASE, resolveHubUrl } from "../utils/io/hub-url.ts";
import { resolveUrlResource } from "../utils/io/resource-url.ts";

export async function resolveRepo(repoId: string, revision = "main"): Promise<string> {
  return resolveHubUrl(repoId, { revision: encodeURIComponent(revision) });
}

export async function repoFile(root: string, file: string): Promise<string> {
  return resolveUrlResource(root, file);
}

/** A snapshot or file can be relative to the page. Normalize absolute Hub file links
 *  without re-encoding a signed query or a revision containing slashes. */
export async function resolveLocation(path: string, { singleFile }: { files?: readonly string[]; singleFile?: boolean } = {}): Promise<string> {
  // The byte reader needs an absolute URL. Resolve relative links with queries before splitting the filename.
  if (!singleFile && !/[?#]/.test(path) && !/^[a-z][a-z0-9+.-]*:\/\//i.test(path)) return path;
  const url = new URL(path, globalThis.location?.href);
  if (url.protocol !== "https:" && url.protocol !== "http:") throw new Error("Expected an HTTP or HTTPS URL");
  if (url.origin === HF_BASE) url.pathname = url.pathname.replace(/^(\/[^/]+\/[^/]+)\/blob\//, "$1/resolve/");
  url.hash = "";
  return url.href;
}

const HUB_ROOT = new RegExp(`^${HF_BASE.replace(/[.]/g, "\\.")}/([^/]+/[^/]+)/resolve/([^/]+)$`);

/** Use the Hub listing to skip missing optional files. Fall back to a direct read
 *  if the snapshot has no listing or the listing is unavailable. */
export async function repoHasFile(root: string, path: string, request: (url: string) => Promise<Response> = fetch): Promise<boolean | null> {
  const match = HUB_ROOT.exec(root.replace(/\/+$/, ""));
  if (!match) return null;
  try {
    const response = await request(`${HF_BASE}/api/models/${match[1]}/revision/${match[2]}`);
    if (!response.ok) return null;
    const { siblings } = await response.json() as { siblings?: readonly { rfilename: string }[] };
    return siblings ? siblings.some(({ rfilename }) => rfilename === path) : null;
  } catch {
    return null;
  }
}
