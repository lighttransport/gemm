import type { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import type { Flux2Transformer2DModelGpu } from "../../models/flux2/flux2-transformer-gpu.ts";
import type { KernelGpuTensor } from "@huggingface/kernels";
import { createGpuResourceScope } from "../../utils/gpu-resources.ts";
import { makeGpuPhaseFences } from "./gpu-phase-fences.ts";
import type { PipelineStage } from "../progress.ts";
import {
  FlowMatchEulerDiscreteScheduler,
  computeEmpiricalMu,
  type FlowMatchEulerConfig,
} from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { normalizeFlux2ImageSize, type Flux2PackedLatents } from "../../models/flux2/latent-utils.ts";

interface Flux2Runtime {
  /** Resolves when all work submitted so far has completed. */
  queueIdle(): Promise<void>;
}

/** A phase line of the generation, under the progress stage it belongs to. */
export type Flux2PhaseLog = (stage: PipelineStage, message: string, step?: number, total?: number) => void;

interface Flux2DenoisingSchedulerOptions {
  height: number;
  width: number;
  numInferenceSteps: number;
  /** Explicit sigmas; `mu` still follows `numInferenceSteps`, as in Diffusers. */
  sigmas?: readonly number[] | null;
}

interface RunFlux2DenoisingStepsOptions {
  rt: Flux2Runtime;
  transformer: Pick<Flux2Transformer2DModelGpu, "context" | "projectEncoderHiddenStates" | "forward">;
  scheduler: FlowMatchEulerDiscreteScheduler;
  hsPackedT: KernelGpuTensor;
  encoderHiddenStatesT: KernelGpuTensor;
  imgIds: Float32Array;
  txtIds: Float32Array;
  latents: Pick<Flux2PackedLatents, "imageSeq" | "patchedC">;
  numInferenceSteps?: number | null;
  logStep?: ((step: number, timestep: number) => void) | null;
  onStepEnd?: ((step: number, timestep: number, context: { latents: KernelGpuTensor }) => unknown | Promise<unknown>) | null;
  /** True completion callback: fires when step's GPU work has actually finished (non-blocking
   *  fence), with the wall ms the queue spent on it. logStep, by contrast, fires at SUBMISSION. */
  onStepDone?: ((step: number, stepMs: number) => void) | null;
  /** Checked before each step; with a signal, each step waits for the one before it to finish, so
   *  at most one step is queued when it aborts. */
  signal?: AbortSignal | null;
}

interface DecodeFlux2PackedLatentsOptions {
  rt: Flux2Runtime;
  vae: Pick<AutoencoderKLFlux2Gpu, "decodeRgb">;
  hsPackedT: KernelGpuTensor;
  latents: Pick<Flux2PackedLatents, "latentC" | "latentH" | "latentW">;
  log?: Flux2PhaseLog | null;
}

export function makeFlux2DenoisingScheduler(
  schedulerConfig: FlowMatchEulerConfig,
  { height, width, numInferenceSteps, sigmas = null }: Flux2DenoisingSchedulerOptions,
  scheduler = new FlowMatchEulerDiscreteScheduler(schedulerConfig),
): FlowMatchEulerDiscreteScheduler {
  const size = normalizeFlux2ImageSize(height, width);
  const mu = computeEmpiricalMu((size.height / 16) * (size.width / 16), numInferenceSteps);
  const schedule = sigmas ?? makeFlux2KleinSigmas(numInferenceSteps);
  scheduler.setTimesteps({ numInferenceSteps: schedule.length, mu, sigmas: schedule });
  return scheduler;
}

export function makeFlux2KleinSigmas(numInferenceSteps: number): Float32Array {
  if (!Number.isInteger(numInferenceSteps) || numInferenceSteps <= 0) {
    throw new Error("num_inference_steps must be a positive integer");
  }
  const sigmas = new Float32Array(numInferenceSteps);
  if (numInferenceSteps === 1) {
    sigmas[0] = 1.0;
    return sigmas;
  }
  const end = 1.0 / numInferenceSteps;
  const step = (end - 1.0) / (numInferenceSteps - 1);
  for (let i = 0; i < numInferenceSteps; ++i) sigmas[i] = 1.0 + i * step;
  return sigmas;
}

export async function runFlux2DenoisingSteps({
  rt,
  transformer,
  scheduler,
  hsPackedT,
  encoderHiddenStatesT,
  imgIds,
  txtIds,
  latents,
  numInferenceSteps = null,
  logStep = null,
  onStepEnd = null,
  onStepDone = null,
  signal = null,
}: RunFlux2DenoisingStepsOptions): Promise<void> {
  const steps = numInferenceSteps ?? scheduler.numInferenceSteps;
  if (steps === null || scheduler.timesteps === null) throw new Error("scheduler.setTimesteps must be called before denoising");
  const fences = onStepDone ? makeGpuPhaseFences(rt) : null;
  const axpy = await pinnedKernel("com.xenova.Axpy");
  const sample = transformer.context.fromGpuBuffer(hsPackedT.buffer, hsPackedT);
  const denoiseScope = createGpuResourceScope();
  try {
    const contextT = await transformer.projectEncoderHiddenStates(encoderHiddenStatesT, { scope: denoiseScope });
    // Leading no-op mark: absorbs whatever is still draining on the queue (weight-upload
    // copies, the context projection) so step 0's fence delta measures step 0 alone.
    fences?.mark(() => {});
    for (let step = 0; step < steps; ++step) {
      if (signal) {
        if (step > 0) await rt.queueIdle();
        signal.throwIfAborted();
      }
      const t = scheduler.timesteps[step] / 1000;
      logStep?.(step, t);
      const predT = await transformer.forward({ hiddenStatesT: hsPackedT, contextT, timestep: t, imgIds, txtIds });
      const prediction = transformer.context.fromGpuBuffer(predT.buffer, predT);
      await axpy({ xT: sample, yT: prediction }, {
        args: { count: latents.imageSeq * latents.patchedC, alpha: scheduler.stepDelta(step) }, output: "gpu",
      });
      fences?.mark((stepMs) => onStepDone!(step, stepMs));
      await onStepEnd?.(step, scheduler.timesteps[step], { latents: sample });
    }
  } finally {
    denoiseScope.destroy();
  }
}

/** The decoded image as 8-bit interleaved RGB. */
export interface Flux2DecodedImage {
  rgb: Uint8Array;
  width: number;
  height: number;
}

export async function decodeFlux2PackedLatentsToRgb({
  rt,
  vae,
  hsPackedT,
  latents,
  log = null,
}: DecodeFlux2PackedLatentsOptions): Promise<Flux2DecodedImage> {
  // Leading no-op mark: the decode ops are enqueued while the denoise steps may still be
  // running; absorbing that drain here lets the next mark report the decode phase alone.
  const fences = log ? makeGpuPhaseFences(rt) : null;
  fences?.mark(() => {});
  log?.("vae", "vae decode submitted");
  let gpuDone = 0;
  let readbackStart = 0;
  const decoded = await vae.decodeRgb(hsPackedT, latents.latentH, latents.latentW, () => {
    fences?.mark((phaseMs) => {
      gpuDone = performance.now();
      log?.("vae", `vae decode + to-RGB done — ${phaseMs.toFixed(0)}ms`);
    });
    readbackStart = performance.now();
  });
  // The read waits for the decode work itself; count only the copy+map after the GPU finished.
  const readbackMs = performance.now() - Math.max(readbackStart, gpuDone);
  log?.("vae", `readback ${readbackMs.toFixed(0)}ms`);
  return decoded;
}
