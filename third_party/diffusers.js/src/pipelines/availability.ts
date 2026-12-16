// Check whether a streamed pipeline recognizes the checkpoint and can get a
// WebGPU device. The output dimensions determine the eventual activation sizes.
import { pipelineDevice } from "./pipeline-runtime.ts";
import { resolvePipeline } from "../loaders/hub.ts";
import type { SupportedPipeline } from "../loaders/registry.ts";

export interface PipelineAvailability {
  readonly ok: boolean;
  /** Why not, to show the user. */
  readonly reason?: string;
}

export async function checkStreamedPipelineAvailability(pretrained_model_name_or_path: string, pipeline: SupportedPipeline,
  options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
  try {
    await resolvePipeline(pretrained_model_name_or_path, pipeline, options);
  } catch (error) {
    return { ok: false, reason: error instanceof Error ? error.message : String(error) };
  }
  const gpu = await pipelineDevice();
  return "reason" in gpu ? { ok: false, reason: gpu.reason } : gpu.release().then(() => ({ ok: true }));
}
