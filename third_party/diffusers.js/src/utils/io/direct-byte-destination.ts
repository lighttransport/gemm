/**
 * Caller-owned byte storage that a range source may fill directly. The
 * transport treats committed values as opaque. The destination owns both
 * sides of its transaction: abort discards an open destination, while rollback
 * discards the exact value returned by a successful commit if a later consumer
 * step rejects.
 */
export interface DirectByteDestination {
  readonly bytes: Uint8Array;
  commit(): unknown | Promise<unknown>;
  rollback(value: unknown): unknown | Promise<unknown>;
  abort(): unknown | Promise<unknown>;
}

export type DirectByteDestinationFactory =
  () => DirectByteDestination | null;

/** A direct transport learned, before consuming response bytes, that it cannot
 * fill caller-owned storage. The range streamer aborts the destination and
 * retries through the unchanged buffered path. */
export class DirectByteReadUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DirectByteReadUnavailableError";
  }
}

/** Cleanup is idempotent and must preserve the original read or upload failure. */
export async function abortDirectDestination(destination: DirectByteDestination): Promise<void> {
  try {
    await destination.abort();
  } catch {}
}
