import { rethrowAfterCleanup, throwCleanupErrors } from "./cleanup-errors.ts";

type SessionPoolEntryState =
  | "building"
  | "ready"
  | "dispose-failed";

interface SessionPoolEntry<S> {
  state: SessionPoolEntryState;
  promise: Promise<S>;
  session?: S;
  invalidation?: Error;
}

/**
 * A keyed, single-flight session pool. Releasing a pending build disposes its eventual result.
 * A capacity bounds ready sessions in least-recently-used order, leaving builds in flight.
 */
export class SessionPool<K, S> {
  #entries = new Map<K, SessionPoolEntry<S>>();
  #closed = false;
  readonly #dispose: (session: S) => void;
  readonly #capacity: number;

  constructor(
    dispose: (session: S) => void = (session) =>
      (session as { dispose(): void }).dispose(),
    capacity = Infinity,
  ) {
    this.#dispose = dispose;
    this.#capacity = Math.max(1, capacity);
  }

  /** Build once per key. Pre-eviction frees a ready LRU slot before starting the build. */
  getOrBuild(key: K, build: () => S | Promise<S>, { evictBeforeBuild = false } = {}): Promise<S> {
    if (this.#closed) {
      return Promise.reject<S>(
        new Error("SessionPool is closed"),
      );
    }
    const existing = this.#entries.get(key);
    if (existing?.state === "dispose-failed") {
      return Promise.reject(
        new Error(
          "SessionPool entry cannot be reused until its failed disposal is retried",
        ),
      );
    }
    if (existing) {
      this.#touch(key, existing);
      return existing.promise;
    }

    let entry: SessionPoolEntry<S>;
    const promise = Promise.resolve()
      .then(() => {
        if (!entry.invalidation && evictBeforeBuild) this.#evictIfFull();
        if (entry.invalidation) throw entry.invalidation;
        return build();
      })
      .then((session) => {
        try {
          if (!entry.invalidation) this.#evictIfFull();
          if (entry.invalidation) throw entry.invalidation;
        } catch (error) {
          rethrowAfterCleanup(error, () => this.#dispose(session), entry.invalidation
            ? "Invalidated session build and cleanup both failed"
            : "Session publication and cleanup both failed");
        }
        entry.state = "ready";
        entry.session = session;
        this.#touch(key, entry);
        return session;
      })
      .catch((error) => {
        // Never let an older failed/invalidated build erase a replacement that
        // was installed for the same key after release().
        if (this.#entries.get(key) === entry) this.#entries.delete(key);
        throw error;
      });
    entry = { state: "building", promise };
    this.#entries.set(key, entry);
    return promise;
  }

  has(key: K): boolean { return this.#entries.has(key); }

  #evictIfFull(): void {
    if (this.#entries.size > this.#capacity) {
      const ready = [...this.#entries].filter(([, current]) => current.state !== "building");
      if (ready.length >= this.#capacity) this.release(ready[0][0]);
    }
  }

  #touch(key: K, entry: SessionPoolEntry<S>): void {
    if (this.#capacity < Infinity) {
      this.#entries.delete(key);
      this.#entries.set(key, entry);
    }
  }

  /** Failed disposals remain blocked from reuse until a subsequent release succeeds. */
  release(key: K): void {
    const entry = this.#entries.get(key);
    if (entry) this.#release(key, entry, "SessionPool entry was released while its session was building");
  }

  #release(key: K, entry: SessionPoolEntry<S>, pendingMessage: string): void {
    if (entry.state === "building") {
      this.#entries.delete(key);
      entry.invalidation = new Error(pendingMessage);
      return;
    }
    try {
      this.#dispose(entry.session as S);
      this.#entries.delete(key);
    } catch (error) {
      entry.state = "dispose-failed";
      throw error;
    }
  }

  /**
   * Dispose every ready session and invalidate every pending build. All ready
   * sessions are attempted even when one disposer throws; multiple failures are
   * reported together. The pool stays usable afterwards.
   */
  disposeAll(): void {
    this.#disposeEntries(
      "SessionPool was disposed while its session was building",
    );
  }

  /**
   * Permanently close an owned child pool. Unlike disposeAll(), later builds are
   * rejected. This closes the small race between resolving a nested pool and
   * using it after its parent entry has already been released. Repeated calls
   * retry any ready-session disposal that previously failed.
   */
  close(pendingMessage = "SessionPool was closed while its session was building"): void {
    this.#closed = true;
    this.#disposeEntries(pendingMessage);
  }

  #disposeEntries(pendingMessage: string): void {
    const errors: unknown[] = [];
    for (const [key, entry] of this.#entries) {
      try {
        this.#release(key, entry, pendingMessage);
      } catch (error) {
        errors.push(error);
      }
    }
    throwCleanupErrors(errors, "Multiple pooled sessions failed to dispose");
  }
}
