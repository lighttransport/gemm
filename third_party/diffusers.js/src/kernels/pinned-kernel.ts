import type { Kernel } from "@huggingface/kernels";
import { getKernel } from "../pipelines/pipeline-runtime.ts";
import { kernelRevisions, type PinnedKernelContracts } from "./revisions.ts";

type KernelId = keyof PinnedKernelContracts;
/** Distribute over IDs so each handle keeps its own call signature. */
export type PinnedKernel<Id extends KernelId> = { [K in Id]: Kernel<PinnedKernelContracts[K]> }[Id];

// Each ID has one fixed revision and contract. Share handles across groups and direct loads.
const handles = new Map<KernelId, Promise<unknown>>();

export function pinnedKernel<K extends KernelId>(id: K): Promise<PinnedKernel<K>> {
  let pending = handles.get(id);
  if (!pending) {
    pending = getKernel(`webgpu-kernels/${id}`, {
      revision: kernelRevisions[id], expectedOpId: id,
    }).catch(error => { handles.delete(id); throw error; });
    handles.set(id, pending);
  }
  return pending as Promise<PinnedKernel<K>>;
}

type KernelSource = KernelId | (() => Promise<unknown>);
type LoadedSource<S extends KernelSource> = S extends KernelId ? PinnedKernel<S>
  : S extends () => Promise<infer Result> ? Result : never;

/** Load pinned IDs and nested groups together on first use, retrying failed groups. */
export function kernelGroup<const Sources extends Record<string, KernelSource>>(sources: Sources) {
  type Handles = { [Name in keyof Sources]: LoadedSource<Sources[Name]> };
  let group: Promise<Handles> | undefined;
  return () => group ??= Promise.all(Object.entries(sources).map(async ([name, source]) =>
    [name, await (typeof source === "string" ? pinnedKernel(source) : source())] as const))
    .then(entries => Object.fromEntries(entries) as Handles)
    .catch(error => { group = undefined; throw error; });
}
