import type { ByteProgressEvent } from "../io/byte-source.ts";
import {
  abortDirectDestination, type DirectByteDestination, type DirectByteDestinationFactory,
} from "../io/direct-byte-destination.ts";
import { drainAll } from "../io/drain.ts";

export interface TensorByteSource {
  has(name: string): boolean;
  info(name: string): {
    dtype: string;
    shape: readonly number[];
  };
  tensorBytes(name: string): Uint8Array | Promise<Uint8Array>;
  close(): unknown | Promise<unknown>;
}

interface TensorChunkInfo {
  name: string;
  offset: number;
  length: number;
}

export interface WeightChunk {
  bytes: Uint8Array;
  tensors: readonly TensorChunkInfo[];
  /** Present only for an exact, single-tensor direct-destination read. */
  directDestination?: DirectByteDestination;
}

export interface WeightSource {
  /** True only when this source enforces the exact-chunk and ephemeral-cache
   * guarantees required by `directDestinations`. Omitted sources receive the
   * unchanged buffered stream options. */
  readonly supportsDirectDestinations?: true;
  streamAll(
    receive: (chunk: WeightChunk) => unknown | Promise<unknown>,
    options?: WeightSourceStreamOptions,
  ): unknown | Promise<unknown>;
  close(): unknown | Promise<unknown>;
  closeTarget?: unknown;
}

export interface WeightSourceStreamOptions {
  concurrency?: number;
  chunkMaxBytes?: number;
  names?: readonly string[];
  onProgress?: (event: ByteProgressEvent) => void;
  signal?: AbortSignal;
  /** Direct destinations require an exact, single-tensor chunk. */
  directDestinations?: ReadonlyMap<string, DirectByteDestinationFactory>;
}

export type WeightProgressEvent =
  | { phase: "tensor"; processed: number; total: number; name: string; label: string }
  | (ByteProgressEvent & { phase: "bytes" })
  | { phase: "loaded"; bytes: number | null; wallMs: number; hostMs: number };

export type WeightProgressHandler = (event: WeightProgressEvent) => void;

export interface WeightStreamOptions {
  concurrency?: number;
  chunkMaxBytes?: number;
  onProgress?: WeightProgressHandler | null;
  signal?: AbortSignal;
}

interface Handler<C> {
  label: string;
  state: "pending" | "receiving" | "complete";
  run(bytes: Uint8Array, context: C): unknown;
  open?: DirectByteDestinationFactory;
  accept?: (value: unknown, context: C) => unknown;
}

/** Stream into named handlers. Groups retain their bytes only until the last member arrives. */
export class WeightStream<C = void> {
  protected readonly handlers = new Map<string, Handler<C>>();
  #progress?: WeightProgressHandler | null;
  #completed = 0;
  #active = 0;
  #since = 0;
  #hostMs = 0;

  protected clear(): void {
    this.handlers.clear();
    this.#completed = this.#hostMs = 0;
  }

  register(name: string, run: Handler<C>["run"], label = name): Handler<C> {
    if (this.handlers.has(name)) throw new Error(`Duplicate weight handler for tensor: ${name}`);
    const handler: Handler<C> = { label, run, state: "pending" };
    this.handlers.set(name, handler);
    return handler;
  }

  group(names: readonly string[], run: (values: Record<string, Uint8Array>, context: C) => unknown, label?: string): void {
    const values: Record<string, Uint8Array> = Object.create(null);
    let remaining = names.length;
    for (const name of names) {
      this.register(name, async (bytes, context) => {
        values[name] = bytes;
        if (--remaining) return;
        try {
          await run(values, context);
        } finally {
          for (const key of names) delete values[key];
        }
      }, label);
    }
  }

  names(): string[] {
    return [...this.handlers.keys()];
  }

  directDestinations(): ReadonlyMap<string, DirectByteDestinationFactory> {
    const destinations = new Map<string, DirectByteDestinationFactory>();
    for (const [name, handler] of this.handlers) {
      if (handler.open) destinations.set(name, handler.open);
    }
    return destinations;
  }

  async onChunk({ bytes, tensors, directDestination }: WeightChunk, context: C): Promise<void> {
    if (directDestination) {
      const t = tensors.length === 1 ? tensors[0] : undefined;
      if (!t || t.offset !== 0 || t.length !== bytes.byteLength || bytes !== directDestination.bytes) {
        await abortDirectDestination(directDestination);
        throw new Error("A direct weight destination requires one exact, unsliced tensor chunk");
      }
      return this.#receive(t.name, bytes, context, directDestination);
    }
    await drainAll(tensors.map(({ name, offset, length }) =>
      this.#receive(name, bytes.subarray(offset, offset + length), context)));
  }

  async #receive(name: string, bytes: Uint8Array, context: C, destination?: DirectByteDestination): Promise<void> {
    const handler = this.handlers.get(name);
    if (destination && !handler?.accept) {
      await abortDirectDestination(destination);
      throw new Error(`Weight stream has no direct handler for tensor: ${name}`);
    }
    if (!handler) return;
    if (handler.state !== "pending") {
      if (destination) await abortDirectDestination(destination);
      throw new Error(`Weight stream received tensor ${name} more than once`);
    }
    handler.state = "receiving";
    // Count the union of overlapping handler intervals so host time never exceeds wall time.
    if (this.#active++ === 0) this.#since = performance.now();
    try {
      if (destination) await commit(destination, value => handler.accept!(value, context));
      else await handler.run(bytes, context);
    } finally {
      if (--this.#active === 0) this.#hostMs += performance.now() - this.#since;
    }
    handler.state = "complete";
    this.#completed++;
    this.#progress?.({ phase: "tensor", processed: this.#completed, total: this.handlers.size, name, label: handler.label });
  }

  assertComplete(): void {
    if (this.#completed === this.handlers.size) return;
    const missing = this.names().filter(name => this.handlers.get(name)!.state !== "complete");
    throw new Error(`Weight stream incomplete - ${missing.length} tensor(s) unfinished (first: ${missing.slice(0, 5).join(", ")})`);
  }

  async load(
    source: WeightSource,
    context: C,
    { concurrency, chunkMaxBytes, onProgress, signal }: WeightStreamOptions,
    finish?: () => Promise<void>,
  ): Promise<void> {
    const started = performance.now();
    let bytes: number | null = null;
    this.#progress = onProgress;
    try {
      await source.streamAll(chunk => this.onChunk(chunk, context), {
        names: this.names(), concurrency, chunkMaxBytes, signal,
        directDestinations: source.supportsDirectDestinations ? this.directDestinations() : undefined,
        onProgress(event) {
          bytes = event.loaded;
          onProgress?.({ ...event, phase: "bytes" });
        },
      });
      this.assertComplete();
      await finish?.();
      onProgress?.({ phase: "loaded", bytes, wallMs: performance.now() - started, hostMs: this.#hostMs });
    } finally {
      this.#progress = null;
    }
  }
}

/** A failed commit owns an open destination. A failed assignment owns its committed value. */
async function commit(destination: DirectByteDestination, accept: (value: unknown) => unknown): Promise<void> {
  let value: unknown;
  try {
    value = await destination.commit();
  } catch (error) {
    await abortDirectDestination(destination);
    throw error;
  }
  try {
    await accept(value);
  } catch (error) {
    try { await destination.rollback(value); } catch { /* Keep the assignment error. */ }
    throw error;
  }
}
