import { openHttpByteSource, type HttpByteSourceOptions, type HttpRangeSourceOptions } from "./http-byte-source.ts";
import type { ByteSource } from "./byte-source.ts";
import { isHttpResource } from "./resource-url.ts";
import { openFileByteSource } from "./file-io.ts";

export interface OpenByteSourceOptions extends HttpByteSourceOptions {
  source?: ByteSource;
}

export async function openByteSource(
  url: string | URL,
  options: OpenByteSourceOptions = {},
  sourceOptions: HttpRangeSourceOptions = {},
): Promise<ByteSource> {
  if (options.source) return options.source;
  if (typeof url !== "string" && !(url instanceof URL)) throw new Error("url must be a string or URL");
  if (isHttpResource(url)) return openHttpByteSource(String(url), options, sourceOptions);
  if (url instanceof URL && url.protocol !== "file:") throw new Error(`Unsupported URL protocol: ${url.protocol}`);
  const file = typeof url === "string" && url.startsWith("file:") ? new URL(url) : url;
  return openFileByteSource(file, options);
}
