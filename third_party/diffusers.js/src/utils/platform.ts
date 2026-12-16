/** Detect Node without requiring its ambient types in a browser build. */
export function isNodeRuntime(): boolean {
  const { process } = globalThis as { process?: { versions?: { node?: string } } };
  return Boolean(process?.versions?.node);
}
