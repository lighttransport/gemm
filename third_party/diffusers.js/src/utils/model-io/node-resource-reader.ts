// Local snapshot reader for filesystem roots (local patch #2, see PATCHES.md).
// The HTTP reader resolves every root as a URL; a local directory (or file: URL)
// instead joins paths on disk and ranges over fs handles via file-io.ts, whose
// Node implementation the node build aliases in. In the browser build these
// calls reach the file-io.browser stub and throw its "requires a URL" error,
// exactly as a local path did before.
import { openFileByteSource, readTextFile } from "../io/file-io.ts";
import { openSafeTensorsLazyWithSource, type SafeTensorsOpenOptions } from "../safetensors/lazy-open.ts";
import type { LazySafeTensors } from "../safetensors/lazy-reader.ts";
import type { ResourceReadOptions, ResourceRoot } from "../io/resource-url.ts";
import { createResourceRootIo, type ResourceRootIo } from "./resource-root-io.ts";

let io: ResourceRootIo | undefined;
export function getNodeResourceRootIo(): ResourceRootIo {
  return io ??= createResourceRootIo({ readTextResource, openSafeTensorsResource });
}

function localPath(root: ResourceRoot, rel: string): string {
  const base = `${root}`.replace(/\/+$/, "");
  return rel ? `${base}/${rel.replace(/^\/+/, "")}` : base;
}

async function readTextResource(
  root: ResourceRoot,
  rel: string,
  _options: ResourceReadOptions = {},
): Promise<string> {
  return readTextFile(localPath(root, rel));
}

async function openSafeTensorsResource(
  root: ResourceRoot,
  rel: string,
  options: SafeTensorsOpenOptions = {},
): Promise<LazySafeTensors> {
  return openSafeTensorsLazyWithSource(localPath(root, rel), options, (url, opts) =>
    openFileByteSource(url, opts));
}
