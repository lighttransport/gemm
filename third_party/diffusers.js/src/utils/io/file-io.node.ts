// Node.js filesystem implementation (local patch #2, see PATCHES.md).
// Selected only by the node flavor of build.mjs, which aliases
// "./file-io.ts" here; the browser build keeps file-io.browser.ts.
// @types/node is not a dependency, so the builtin imports are untyped.
import type { ByteRangeOptions, ByteSource } from "./byte-source.ts";
// @ts-expect-error - node builtin, resolved by the node build
import { open, readFile, stat, writeFile as fsWriteFile } from "node:fs/promises";
// @ts-expect-error - node builtin, resolved by the node build
import { fileURLToPath } from "node:url";

function toPath(input: string | URL): string {
  if (typeof input === "string") return input.startsWith("file:") ? fileURLToPath(input) : input;
  return fileURLToPath(input);
}

export async function pathExists(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

export async function writeFile(path: string, data: Uint8Array): Promise<void> {
  await fsWriteFile(path, data);
}

export async function readTextFile(path: string | URL): Promise<string> {
  return readFile(toPath(path), "utf8");
}

export async function openFileByteSource(input: string | URL, _options: ByteRangeOptions = {}): Promise<ByteSource> {
  const path = toPath(input);
  const handle = await open(path, "r");
  try {
    const { size } = await handle.stat();
    const source: ByteSource = {
      url: path,
      size,
      acceptsRanges: true,
      async readRange(begin: number, end: number, options: ByteRangeOptions = {}): Promise<Uint8Array> {
        options.signal?.throwIfAborted();
        const length = end - begin;
        const buffer = new Uint8Array(length);
        let read = 0;
        while (read < length) {
          const { bytesRead } = await handle.read(buffer, read, length - read, begin + read);
          if (bytesRead === 0) break;
          read += bytesRead;
        }
        options.onByteProgress?.(read);
        return buffer.subarray(0, read);
      },
      async readRangeInto(begin, end, destination, options: ByteRangeOptions = {}): Promise<void> {
        const bytes = await source.readRange(begin, end, options);
        destination.set(bytes);
      },
      async readAll(options: ByteRangeOptions = {}): Promise<Uint8Array> {
        return source.readRange(0, size, options);
      },
      async readTensor(): Promise<Uint8Array | null> {
        return null;
      },
      async writeTensor(): Promise<unknown> {
        return undefined;
      },
      async close(): Promise<unknown> {
        await handle.close();
        return undefined;
      },
    };
    return source;
  } catch (error) {
    await handle.close().catch(() => {});
    throw error;
  }
}
