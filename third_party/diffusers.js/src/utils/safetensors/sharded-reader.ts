// Stream shards in file order with cumulative progress. Pending tensor groups
// can span files, while the range reader only buffers one shard at a time.

import { closeSources } from "../io/drain.ts";
import { SafeTensorsError } from "./metadata.ts";
import type { LazySafeTensors, SafeTensorsChunk, StreamAllOptions } from "./lazy-reader.ts";
import type { TensorByteSource, WeightSource } from "../weights/stream.ts";
import type { ByteRangeOptions } from "../io/byte-source.ts";

export interface ShardedSafeTensorsOptions {
  /** file name -> open shard. Iteration order is the streaming order. */
  shards: ReadonlyMap<string, LazySafeTensors>;
  /** Tensor name -> file name, with any excluded entries already removed. */
  weightMap: Readonly<Record<string, string>>;
  /** Ignore excluded tensors in the headers of opened shards. */
  exclude?: (name: string) => boolean;
}

export class ShardedSafeTensors implements WeightSource, TensorByteSource {
  #shards: ReadonlyMap<string, LazySafeTensors>;
  #owner: Map<string, LazySafeTensors>;

  constructor({ shards, weightMap, exclude }: ShardedSafeTensorsOptions) {
    this.#shards = shards;
    this.#owner = new Map();
    // Every mapped tensor must exist in its declared shard, and every included header
    // tensor must map back to that shard. Report stale checkpoints before loading weights.
    const filesByTensor = new Map(Object.entries(weightMap));
    for (const [name, file] of filesByTensor) {
      const shard = shards.get(file);
      if (!shard) throw new SafeTensorsError(`weight_map sends ${name} to unopened shard ${file}`);
      if (!shard.has(name)) throw new SafeTensorsError(`Shard ${file} is missing ${name} declared by weight_map`);
      this.#owner.set(name, shard);
    }
    for (const [file, shard] of shards) {
      for (const name of shard.names()) {
        if (filesByTensor.get(name) !== file && !exclude?.(name)) {
          throw new SafeTensorsError(`Shard ${file} declares ${name}, which weight_map does not send to it`);
        }
      }
    }
  }

  /** Open the indexed shards, or derive the map from a single file's header. A failure closes
   *  every opened shard. Shards referenced only by excluded tensors are skipped. */
  static async open({ weightMap, filename = "model.safetensors", openShard, exclude }: {
    weightMap?: Readonly<Record<string, string>> | null;
    filename?: string;
    openShard: (file: string) => Promise<LazySafeTensors>;
    exclude?: (name: string) => boolean;
  }): Promise<ShardedSafeTensors> {
    const filtered: Record<string, string> = Object.create(null);
    const shards = new Map<string, LazySafeTensors>();
    try {
      if (weightMap) {
        for (const [name, file] of Object.entries(weightMap)) {
          if (!exclude?.(name)) filtered[name] = file;
        }
        const files = [...new Set(Object.values(filtered))].sort();
        // Wait for every open so rollback also sees shards that finish after a rejection.
        const results = await Promise.allSettled(files.map(async (file) => openShard(file)));
        for (const [i, result] of results.entries()) {
          if (result.status === "fulfilled") shards.set(files[i], result.value);
        }
        const failed = results.find((result) => result.status === "rejected");
        if (failed) throw failed.reason;
      } else {
        const shard = await openShard(filename);
        shards.set(filename, shard);
        for (const name of shard.names()) {
          if (!exclude?.(name)) filtered[name] = filename;
        }
      }
      return new ShardedSafeTensors({ shards, weightMap: filtered, exclude });
    } catch (error) {
      await closeSources(shards.values()).catch(() => {});
      throw error;
    }
  }

  get supportsDirectDestinations(): true | undefined {
    for (const shard of this.#shards.values()) {
      if (!shard.supportsDirectDestinations) return undefined;
    }
    return true;
  }

  names(): string[] { return [...this.#owner.keys()]; }
  has(name: string): boolean { return this.#owner.has(name); }

  info(name: string): ReturnType<LazySafeTensors["info"]> {
    return this.#requireShard(name).info(name);
  }

  byteLength(name: string): number {
    return this.#requireShard(name).byteLength(name);
  }

  tensorBytes(name: string, options?: ByteRangeOptions): Promise<Uint8Array> {
    return this.#requireShard(name).tensorBytes(name, options);
  }

  tensorByteRange(name: string, begin: number, end: number, options?: ByteRangeOptions): Promise<Uint8Array> {
    return this.#requireShard(name).tensorByteRange(name, begin, end, options);
  }

  async batchBytes(names: readonly string[], options?: ByteRangeOptions): Promise<Map<string, Uint8Array>> {
    // Coalescing is only meaningful within one file; split the request per shard.
    const perShard = this.#byShard(names);
    const out = new Map<string, Uint8Array>();
    for (const [shard, shardNames] of perShard) {
      for (const [name, bytes] of await shard.batchBytes(shardNames, options)) out.set(name, bytes);
    }
    return out;
  }

  async streamAll(
    onChunk: (chunk: SafeTensorsChunk) => unknown | Promise<unknown>,
    { names = null, onProgress, ...rest }: StreamAllOptions = {},
  ): Promise<void> {
    const groups = this.#byShard(names ?? this.names());
    const plan = [];
    let total = 0;
    for (const shard of this.#shards.values()) {
      const selected = groups.get(shard);
      if (!selected) continue;
      plan.push({ shard, selected, base: total });
      for (const name of selected) total += shard.byteLength(name);
    }
    for (const { shard, selected, base } of plan) {
      await shard.streamAll(onChunk, {
        ...rest, names: selected,
        onProgress: onProgress && (event => onProgress({ ...event, loaded: base + event.loaded, total })),
      });
    }
  }

  #byShard(names: readonly string[]) {
    const groups = new Map<LazySafeTensors, string[]>();
    for (const name of new Set(names)) {
      const shard = this.#requireShard(name);
      const group = groups.get(shard);
      if (group) group.push(name);
      else groups.set(shard, [name]);
    }
    return groups;
  }

  close(): Promise<void> {
    return closeSources(this.#shards.values());
  }

  #requireShard(name: string): LazySafeTensors {
    const shard = this.#owner.get(name);
    if (!shard) throw new SafeTensorsError(`Unknown tensor: ${name}`);
    return shard;
  }
}
