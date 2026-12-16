// Read configuration, tokenizer and weight files relative to the same snapshot root.
import type { LazySafeTensors } from "../safetensors/lazy-reader.ts";
import type { SafeTensorsOpenOptions } from "../safetensors/lazy-open.ts";
import type { ResourceReadOptions, ResourceRoot } from "../io/resource-url.ts";

export type { ResourceReadOptions, ResourceRoot };

type ReadTextResource = (
  root: ResourceRoot,
  rel: string,
  options?: ResourceReadOptions,
) => Promise<string>;

type OpenSafeTensorsResource = (
  root: ResourceRoot,
  rel: string,
  options?: SafeTensorsOpenOptions,
) => Promise<LazySafeTensors>;

export interface ResourceRootIo {
  readJsonResource<T = unknown>(root: ResourceRoot, rel: string, options?: ResourceReadOptions): Promise<T>;
  readJsonResourceOptional<T = unknown>(root: ResourceRoot, rel: string, options?: ResourceReadOptions): Promise<T | null>;
  readTextResource: ReadTextResource;
  readTextResourceOptional(root: ResourceRoot, rel: string, options?: ResourceReadOptions): Promise<string | null>;
  openSafeTensorsResource: OpenSafeTensorsResource;
}

export function createResourceRootIo({
  readTextResource,
  openSafeTensorsResource,
}: {
  readTextResource: ReadTextResource;
  openSafeTensorsResource: OpenSafeTensorsResource;
}): ResourceRootIo {
  async function readJsonResource<T = unknown>(
    root: ResourceRoot,
    rel: string,
    options?: ResourceReadOptions,
  ): Promise<T> {
    return JSON.parse(await readTextResource(root, rel, options)) as T;
  }

  async function readJsonResourceOptional<T = unknown>(
    root: ResourceRoot,
    rel: string,
    options?: ResourceReadOptions,
  ): Promise<T | null> {
    return readOptional(() => readJsonResource<T>(root, rel, options));
  }

  async function readTextResourceOptional(
    root: ResourceRoot,
    rel: string,
    options?: ResourceReadOptions,
  ): Promise<string | null> {
    return readOptional(() => readTextResource(root, rel, options));
  }

  return Object.freeze({
    readJsonResource,
    readJsonResourceOptional,
    readTextResource,
    readTextResourceOptional,
    openSafeTensorsResource,
  });
}

async function readOptional<T>(read: () => Promise<T>): Promise<T | null> {
  try {
    return await read();
  } catch (error) {
    if (!isMissingResourceError(error)) throw error;
    return null;
  }
}

function isMissingResourceError(error: unknown): error is { code?: string; status?: number } {
  return typeof error === "object" && error !== null &&
    ((error as { code?: string }).code === "ENOENT" || (error as { status?: number }).status === 404);
}
