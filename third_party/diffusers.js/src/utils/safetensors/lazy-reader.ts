import {
  SafeTensorsError,
  type SafeTensorsMetadata,
  type TensorInfo,
} from "./metadata.ts";
import type { RangeEntry } from "../io/chunking.ts";
import { readCachedWeightRange, readWeightRange, streamRangeChunks } from "../io/stream-range-chunks.ts";
import type { TensorByteSource, WeightChunk, WeightSource, WeightSourceStreamOptions } from "../weights/stream.ts";
import type { ByteRangeOptions, ByteSource } from "../io/byte-source.ts";

interface LazySafeTensorsOptions {
  source: ByteSource;
  dataStart: number;
  metadata: SafeTensorsMetadata;
  tensors: Map<string, TensorInfo>;
  headerByteLength: number;
  dataLength: number | null;
}

type SafeTensorPublicInfo = Omit<TensorInfo, "elementCount">;

export interface SafeTensorsChunk extends WeightChunk {
  begin: number;
  end: number;
}

export interface StreamAllOptions extends Omit<WeightSourceStreamOptions, "names"> {
  chunkMaxGap?: number;
  names?: readonly string[] | null;
}

export class LazySafeTensors implements WeightSource, TensorByteSource {
  #source: ByteSource;
  #dataStart: number;
  #tensors: Map<string, TensorInfo>;

  metadata: SafeTensorsMetadata;
  url: string;
  totalSize: number | null;
  headerByteLength: number;
  dataByteLength: number | null;

  get supportsDirectDestinations(): true | undefined {
    return this.#source.readRangeInto
      && this.#source.writeTensorAcceptsEphemeralBytes === true
      ? true
      : undefined;
  }

  constructor({ source, dataStart, metadata, tensors, headerByteLength, dataLength }: LazySafeTensorsOptions) {
    this.#source = source;
    this.#dataStart = dataStart;
    this.#tensors = tensors;
    this.metadata = metadata;
    this.url = source.url;
    this.totalSize = source.size;
    this.headerByteLength = headerByteLength;
    this.dataByteLength = dataLength ?? (source.size == null ? null : source.size - dataStart);
  }

  names(): string[] { return [...this.#tensors.keys()]; }
  has(name: string): boolean { return this.#tensors.has(name); }

  info(name: string): SafeTensorPublicInfo {
    const info = this.#requireInfo(name);
    return {
      dtype: info.dtype,
      shape: [...info.shape],
      dataOffsets: [...info.dataOffsets],
    };
  }

  byteLength(name: string): number {
    const info = this.#requireInfo(name);
    return info.dataOffsets[1] - info.dataOffsets[0];
  }

  async tensorBytes(name: string, options?: ByteRangeOptions): Promise<Uint8Array> {
    const [begin, end] = this.#requireInfo(name).dataOffsets;
    return this.#read(begin, end, options);
  }

  #read(begin: number, end: number, options?: ByteRangeOptions): Promise<Uint8Array> {
    return readCachedWeightRange(this.#source, this.#dataStart + begin, this.#dataStart + end, options);
  }

  /** Bytes `[begin, end)` of one tensor's data, e.g. a few rows of an embedding
   *  table, read without the rest of the tensor. */
  async tensorByteRange(name: string, begin: number, end: number, options?: ByteRangeOptions): Promise<Uint8Array> {
    const info = this.#requireInfo(name);
    const length = info.dataOffsets[1] - info.dataOffsets[0];
    if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || begin < 0 || end < begin || end > length) {
      throw new SafeTensorsError(`Byte range [${begin}, ${end}) is outside tensor ${name} (${length} bytes)`);
    }
    const absBegin = this.#dataStart + info.dataOffsets[0];
    return readWeightRange(this.#source, absBegin + begin, absBegin + end, options);
  }

  async batchBytes(names: readonly string[], options?: ByteRangeOptions): Promise<Map<string, Uint8Array>> {
    if (names.length === 0) return new Map();
    const infos: [string, TensorInfo][] = names.map((name) => [name, this.#requireInfo(name)]);
    let begin = Infinity;
    let end = 0;
    for (const [, info] of infos) {
      if (info.dataOffsets[0] < begin) begin = info.dataOffsets[0];
      if (info.dataOffsets[1] > end) end = info.dataOffsets[1];
    }
    // Cache-aware (mirrors tensorBytes): the coalesced [begin,end) span is deterministic for a given
    // name-set, so its byte-range cache key is stable across loads — a full re-load hits the persistent
    // (IndexedDB) cache instead of re-downloading. Plain file/HTTP sources no-op these hooks.
    const bytes = await this.#read(begin, end, options);
    const out = new Map<string, Uint8Array>();
    for (const [name, info] of infos) {
      out.set(name, bytes.subarray(info.dataOffsets[0] - begin, info.dataOffsets[1] - begin));
    }
    return out;
  }

  async streamAll(
    onChunk: (chunk: SafeTensorsChunk) => unknown | Promise<unknown>,
    { names, ...options }: StreamAllOptions = {},
  ): Promise<void> {
    const entries: RangeEntry[] = [];
    for (const name of names == null ? this.#tensors.keys() : new Set(names)) {
      const [begin, end] = this.#requireInfo(name).dataOffsets;
      if (begin < end) entries.push({ name, begin: this.#dataStart + begin, end: this.#dataStart + end });
    }
    await streamRangeChunks(this.#source, entries, chunk => onChunk({
      ...chunk,
      tensors: chunk.tensors.map(t => ({ name: t.name, offset: t.begin - chunk.begin, length: t.end - t.begin })),
    }), options);
  }

  async close(): Promise<void> {
    await this.#source.close();
  }

  #requireInfo(name: string): TensorInfo {
    const info = this.#tensors.get(name);
    if (!info) throw new SafeTensorsError(`Unknown tensor: ${name}`);
    return info;
  }
}
