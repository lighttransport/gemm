// Scoped GPU-resource ownership: `track()` ties a tensor or buffer's lifetime to
// the scope, `keep()` releases it back to the caller. Structural predicates, not
// imports of the concrete types, so this stays usable from every host.

/**
 * Minimum upload size in bytes for using a direct mapped GPU buffer rather than
 * `queue.writeBuffer` (below this threshold, `writeBuffer` costs less than creating
 * a mapped staging buffer).
 */
export const DIRECT_MAPPED_UPLOAD_MIN_BYTES = 64 * 1024;

interface Destroyable {
  destroy(): void;
}

interface TensorLike extends Destroyable {
  shape: readonly number[];
  dtype: string;
  buffer: Destroyable;
}

interface GpuBufferLike extends Destroyable {
  mapAsync(...args: unknown[]): unknown;
  getMappedRange(...args: unknown[]): unknown;
}

export interface GpuResourceScope {
  track<T>(value: T): T;
  keep<T>(value: T): T;
  destroy(): void;
  readonly size: number;
}

export function destroyGpuResourceTree(value: unknown, seen = new Set<unknown>()): void {
  visitGpuResourceTree(value, seen, resource => resource.destroy());
}

export function createGpuResourceScope(): GpuResourceScope {
  const resources: object[] = [];
  const kept = new Set<unknown>();
  let destroyed = false;

  return {
    track(value) {
      if (destroyed) throw new Error("Cannot track GPU resources after scope.destroy()");
      if (value != null && typeof value === "object") resources.push(value);
      return value;
    },

    keep(value) {
      visitGpuResourceTree(value, kept);
      return value;
    },

    destroy() {
      if (destroyed) return;
      destroyed = true;
      const seen = new Set(kept);
      for (let i = resources.length - 1; i >= 0; --i) {
        destroyGpuResourceTree(resources[i], seen);
      }
      resources.length = 0;
      kept.clear();
    },

    get size() {
      return resources.length;
    },
  };
}

/** @internal Mark shared resources once. With a destructor, also release leaves and clear collections. */
export function visitGpuResourceTree(value: unknown, seen: Set<unknown>, destroy?: (resource: Destroyable) => void): void {
  if (value == null || typeof value !== "object") return;
  if (seen.has(value)) return;
  seen.add(value);

  if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return;
  if (isTensorLike(value) || isMappableBuffer(value)) {
    destroy?.(value);
    return;
  }

  if (value instanceof Map || value instanceof Set) {
    for (const item of value.values()) visitGpuResourceTree(item, seen, destroy);
    if (destroy) value.clear();
    return;
  }

  for (const key of Object.keys(value)) {
    visitGpuResourceTree((value as Record<string, unknown>)[key], seen, destroy);
  }
}

function isTensorLike(value: object): value is TensorLike {
  const candidate = value as Partial<TensorLike>;
  return Array.isArray(candidate.shape) &&
    typeof candidate.dtype === "string" &&
    typeof candidate.destroy === "function" &&
    candidate.buffer != null &&
    typeof candidate.buffer.destroy === "function";
}

function isMappableBuffer(value: object): value is GpuBufferLike {
  const candidate = value as Partial<GpuBufferLike>;
  return typeof candidate.destroy === "function" &&
    typeof candidate.mapAsync === "function" &&
    typeof candidate.getMappedRange === "function";
}
