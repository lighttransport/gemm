/** Preserve a singleton cleanup error's identity; aggregate multiple failures. */
export function throwCleanupErrors(
  errors: readonly unknown[],
  aggregateMessage: string,
): void {
  if (errors.length === 1) throw errors[0];
  if (errors.length > 1) throw new AggregateError(errors, aggregateMessage);
}

export function rethrowAfterCleanup(error: unknown, cleanup: () => void, message: string): never {
  try {
    cleanup();
  } catch (cleanupError) {
    throw new AggregateError([error, cleanupError], message);
  }
  throw error;
}

/**
 * Best-effort transactional rollback whose cleanup failures must not replace the operation error.
 * Cleanup runs newest-first and always attempts every resource.
 */
export function rollbackAndRethrow<T>(
  primaryError: unknown,
  resources: readonly T[],
  destroy: (resource: T) => void,
): never {
  for (let index = resources.length - 1; index >= 0; --index) {
    try {
      destroy(resources[index]);
    } catch {
      // The caller needs the allocation/upload failure that initiated rollback. A cleanup error is
      // secondary, but must not prevent the remaining resources from being released.
    }
  }
  throw primaryError;
}
