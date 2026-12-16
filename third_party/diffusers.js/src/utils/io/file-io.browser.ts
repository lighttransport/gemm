// Browser builds accept URLs. Reject filesystem operations before attempting a read.
import type { ByteRangeOptions, ByteSource } from "./byte-source.ts";

export function unavailable(path: string | URL): never {
  throw new Error(`Cannot use local path ${String(path)}: this build requires a URL`);
}

export async function pathExists(path: string): Promise<boolean> {
  return unavailable(path);
}

export async function writeFile(path: string, _data: Uint8Array): Promise<void> {
  return unavailable(path);
}

export async function openFileByteSource(input: string | URL, _options: ByteRangeOptions = {}): Promise<ByteSource> {
  return unavailable(input);
}

/** Node build only (local patch #2): the browser build has no filesystem. */
export async function readTextFile(path: string | URL): Promise<string> {
  return unavailable(path);
}
