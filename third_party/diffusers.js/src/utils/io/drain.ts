/** Drain sibling tasks before propagating the first rejection, even if its reason was undefined. */
export async function drainAll<T>(tasks: readonly Promise<T>[]): Promise<T[]> {
  try {
    return await Promise.all(tasks);
  } catch (error) {
    await Promise.allSettled(tasks);
    throw error;
  }
}

/** Close every source, preserving the first failure in file order. */
export async function closeSources(sources: Iterable<{ close(): unknown } | null>): Promise<void> {
  const results = await Promise.allSettled(Array.from(sources, async source => source?.close()));
  for (const result of results) if (result.status === "rejected") throw result.reason;
}
