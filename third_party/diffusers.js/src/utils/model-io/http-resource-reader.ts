import { openHttpByteSourceForUrl } from "../io/http-byte-source.ts";
import type { LazySafeTensors } from "../safetensors/lazy-reader.ts";
import { openSafeTensorsLazyWithSource, type SafeTensorsOpenOptions } from "../safetensors/lazy-open.ts";
import {
  fetchCachedText,
  resolveUrlResource,
  type ResourceReadOptions,
  type ResourceRoot,
} from "../io/resource-url.ts";
import { createResourceRootIo, type ResourceRootIo } from "./resource-root-io.ts";

// A bundler can drop the reader when a consumer imports only math or image utilities.
let io: ResourceRootIo | undefined;
export function getHttpResourceRootIo(): ResourceRootIo {
  return io ??= createResourceRootIo({ readTextResource, openSafeTensorsResource });
}

async function readTextResource(
  root: ResourceRoot,
  rel: string,
  options: ResourceReadOptions = {},
): Promise<string> {
  return fetchCachedText(resolveUrlResource(root, rel), options);
}

// Open a safetensors file with HTTP range requests.
async function openSafeTensorsResource(
  root: ResourceRoot,
  rel: string,
  options: SafeTensorsOpenOptions = {},
): Promise<LazySafeTensors> {
  return openSafeTensorsLazyWithSource(resolveUrlResource(root, rel), options, openHttpByteSourceForUrl);
}
