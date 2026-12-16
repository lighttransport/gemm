// Byte ranges use half-open offsets [begin, end). Readers can reuse cached ranges
// through readTensor and persist newly fetched bytes through writeTensor.

export interface ByteProgressEvent {
  loaded: number;
  total: number | null;
  fromCache?: boolean;
  range?: readonly [number, number];
  inFlight?: boolean;
}

export interface ByteRangeOptions {
  signal?: AbortSignal;
  onByteProgress?: (delta: number) => void;
  onProgress?: (event: ByteProgressEvent) => void;
}

export interface ByteSource {
  url: string;
  size: number | null;
  acceptsRanges?: boolean;
  /**
   * Stable identity for the exact bytes served by this source. HTTP sources
   * expose this only when the probe resolved an immutable Hub revision or a
   * strong ETag. Callers must treat absence as "identity unknown", never fall
   * back to URL/size when reusing derived numerical state.
   */
  readonly resourceIdentity?: string;
  readRange(begin: number, end: number, options?: ByteRangeOptions): Promise<Uint8Array>;
  /**
   * Read exactly `[begin, end)` into caller-owned storage. Sources expose this
   * only when they can fill the destination without first materializing the
   * same range in a second host buffer. The destination length MUST equal the
   * requested range length; short and overflowing bodies reject.
   */
  readRangeInto?(
    begin: number,
    end: number,
    destination: Uint8Array,
    options?: ByteRangeOptions,
  ): Promise<void>;
  /**
   * Read `begins.length` ranges of `length` bytes each into `destination`, back to back in the
   * order given. Sources expose this where many small reads cost less issued together than one
   * `readRange` each. The reads are neither cached nor reported as progress.
   */
  readRangesInto?(
    begins: ArrayLike<number>,
    length: number,
    destination: Uint8Array,
    options?: ByteRangeOptions,
  ): Promise<void>;
  readAll?(options?: ByteRangeOptions): Promise<Uint8Array>;
  readTensor(begin: number, end: number): Promise<Uint8Array | null>;
  /**
   * True only when `writeTensor` stops retaining/reading its supplied view
   * before the returned promise settles. Direct destinations may be detached
   * immediately afterward, so an effective source (including any cache
   * wrapper) MUST explicitly advertise this capability to receive one.
   */
  readonly writeTensorAcceptsEphemeralBytes?: true;
  /** Persist `bytes` for this range. Without the capability above, existing
   * implementations remain free to retain the view after resolution. */
  writeTensor(begin: number, end: number, bytes: Uint8Array): Promise<unknown>;
  /**
   * True only when `writeTensor` actually RETAINS what it is given, so a later `readTensor` of any
   * sub-range of a written span hits. Plain file/HTTP sources no-op both hooks, so this is absent
   * for them. A caller may only read bytes BEYOND what it was asked for — coalescing across a read
   * plan, say — when this is set: without retention those extra bytes are simply re-downloaded by
   * whoever wanted them, turning one wasteful read into two.
   */
  readonly retainsWrittenTensors?: true;
  close(): Promise<unknown>;
}
