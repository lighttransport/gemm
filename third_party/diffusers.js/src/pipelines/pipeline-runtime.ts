// Create a WebGPU context for pipelines without a supplied device and read
// weights (local patch #2: over HTTP, or from a local snapshot directory when
// the runtime provides one -- see utils/model-io/node-resource-reader.ts).
import { createContext, type KernelContext } from "@huggingface/kernels";
import { getHttpResourceRootIo } from "../utils/model-io/http-resource-reader.ts";
import { getNodeResourceRootIo } from "../utils/model-io/node-resource-reader.ts";
import { isHttpResource, type ResourceRoot } from "../utils/io/resource-url.ts";
import { isNodeRuntime } from "../utils/platform.ts";
import type { ResourceRootIo } from "../utils/model-io/resource-root-io.ts";
export { getKernel } from "@huggingface/kernels";

/** HTTP roots download/cache as before; local directory roots read from disk. */
export const getPipelineIo: () => ResourceRootIo = () => ({
  readJsonResource: (root, rel, options) => ioFor(root).readJsonResource(root, rel, options),
  readJsonResourceOptional: (root, rel, options) => ioFor(root).readJsonResourceOptional(root, rel, options),
  readTextResource: (root, rel, options) => ioFor(root).readTextResource(root, rel, options),
  readTextResourceOptional: (root, rel, options) => ioFor(root).readTextResourceOptional(root, rel, options),
  openSafeTensorsResource: (root, rel, options) => ioFor(root).openSafeTensorsResource(root, rel, options),
});

function ioFor(root: ResourceRoot): ResourceRootIo {
  return isHttpResource(root) ? getHttpResourceRootIo() : getNodeResourceRootIo();
}

/** A context on a device made for one pipeline. `release` destroys both. */
export async function createPipelineDevice(): Promise<{ readonly context: KernelContext; release(): Promise<void> }> {
  const context = await createContext();
  return { context, release: () => context.destroy() };
}

/** A GPU to check a checkpoint against, released after the check, or why this browser has none. */
export async function pipelineDevice(): Promise<{ readonly device: object; release(): Promise<unknown> } | { readonly reason: string }> {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return {
    reason: isNodeRuntime()
      ? "WebGPU isn't available in this Node process. Install a WebGPU implementation (e.g. `webgpu`) and expose it as navigator.gpu before loading."
      : "WebGPU isn't available in this browser. Try a recent Chrome or Edge.",
  };
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
  return adapter ? { device: adapter, release: async () => {} } : { reason: "No WebGPU adapter is available on this device." };
}
