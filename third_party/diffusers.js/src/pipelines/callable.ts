import type { KernelGpuTensor } from "@huggingface/kernels";
import type { FlowMatchEulerDiscreteScheduler } from "../schedulers/scheduling_flow_match_euler_discrete.ts";
import type { PipelineProgressCallback } from "./progress.ts";

// Python pipelines run by calling the instance, `pipe(prompt=...)`. A JS class cannot make its
// instances callable directly, so the constructor returns a function whose prototype chain is the
// subclass's: `pipe({ prompt })` runs `_call`, and `pipe instanceof Sub`, its methods, getters and
// `#private` fields all work as on an ordinary instance.

export interface Callable<Args extends unknown[], Result> {
  (...args: Args): Result;
}

export abstract class Callable<Args extends unknown[], Result> {
  constructor() {
    const closure = function (...args: Args): Result {
      return (closure as unknown as Callable<Args, Result>)._invoke(args);
    };
    return Object.setPrototypeOf(closure, new.target.prototype) as Callable<Args, Result>;
  }

  /** What calling the instance does. */
  abstract _call(...args: Args): Result;

  /** Runs `_call`; a base class wraps every call here. */
  protected _invoke(args: Args): Result {
    return this._call(...args);
  }
}

/** `callback_on_step_end`: runs after every denoising step; returning `{ latents }` replaces them. */
export type StepEndCallback<Pipe> = (pipe: Pipe, step: number, timestep: number,
  callback_kwargs: { latents?: Float32Array }) => { latents?: Float32Array } | void | Promise<{ latents?: Float32Array } | void>;

export interface DenoisingOptions<Pipe> {
  /** Runs after each denoising step. Returning latents replaces the current latents. */
  callback_on_step_end?: StepEndCallback<Pipe>;
  /** Request the current latents as a callback input. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** Not in Diffusers: called as each stage starts and after each denoising step. */
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: rejects with the signal's reason between stages and denoising steps. */
  signal?: AbortSignal;
}

export async function denoise<Pipe>(pipe: Pipe,
  { callback_on_step_end, callback_on_step_end_tensor_inputs = [], progress_callback, signal }: DenoisingOptions<Pipe>,
  schedule: { readonly timesteps: Float32Array | null; stepCpu(modelOutput: Float32Array, stepIndex: number, sample: Float32Array): Float32Array },
  latents: Float32Array,
  predict: (latents: Float32Array, timestep: number, index: number) => Promise<Float32Array>): Promise<Float32Array> {
  const timesteps = schedule.timesteps!;
  for (let index = 0; index < timesteps.length; ++index) {
    signal?.throwIfAborted();
    const timestep = timesteps[index]!;
    latents = schedule.stepCpu(await predict(latents, timestep, index), index, latents);
    if (callback_on_step_end) {
      const kwargs = callback_on_step_end_tensor_inputs.length ? { latents } : {};
      latents = replacedLatents(await callback_on_step_end(pipe, index, timestep, kwargs), latents.length) ?? latents;
    }
    progress_callback?.("denoise", index + 1, timesteps.length);
  }
  return latents;
}

/** The compiled step updates sample in place. Only a callback asking for latents needs a readback. */
export async function denoiseEuler<Pipe>(pipe: Pipe,
  { callback_on_step_end, callback_on_step_end_tensor_inputs = [], progress_callback, signal }: DenoisingOptions<Pipe>,
  schedule: FlowMatchEulerDiscreteScheduler, sample: Pick<KernelGpuTensor, "size" | "read" | "write">,
  step: (timestep: number, sigmas: Float32Array, index: number) => Promise<void>): Promise<void> {
  const timesteps = schedule.timesteps!, sigmas = schedule.sigmas!;
  for (const [index, timestep] of timesteps.entries()) {
    signal?.throwIfAborted();
    await step(timestep, sigmas.subarray(index, index + 2), index);
    if (callback_on_step_end) {
      const current = callback_on_step_end_tensor_inputs.length ? await sample.read() as Float32Array : undefined;
      const result = await callback_on_step_end(pipe, index, timestep, current ? { latents: current } : {});
      // A callback can edit its input in place or return a replacement.
      const updated = replacedLatents(result, sample.size) ?? current;
      if (updated) sample.write(updated);
    }
    progress_callback?.("denoise", index + 1, timesteps.length);
  }
}

/** The latents a `callback_on_step_end` returned, or undefined when it kept them. */
export function replacedLatents(replaced: { latents?: Float32Array } | void, length: number): Float32Array | undefined {
  if (replaced?.latents === undefined) return undefined;
  if (replaced.latents.length !== length) {
    throw new Error(`callback_on_step_end must return latents of ${length} values`);
  }
  return replaced.latents;
}
