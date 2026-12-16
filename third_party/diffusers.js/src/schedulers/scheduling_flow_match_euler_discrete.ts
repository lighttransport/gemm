// Deterministic flow matching with Euler steps. Supports a fixed shift or a
// sequence-dependent exponential shift, with optional terminal rescaling.
// See diffusers.schedulers.scheduling_flow_match_euler_discrete.

export interface FlowMatchEulerConfig {
  num_train_timesteps: number;
  shift: number;
  use_dynamic_shifting: boolean;
  base_image_seq_len: number;
  max_image_seq_len: number;
  base_shift: number;
  max_shift: number;
  shift_terminal: number | null;
  time_shift_type: string;
  invert_sigmas: boolean;
  stochastic_sampling: boolean;
  use_beta_sigmas: boolean;
  use_exponential_sigmas: boolean;
  use_karras_sigmas: boolean;
}

interface SetTimestepsOptions {
  numInferenceSteps?: number | null;
  mu?: number | null;
  sigmas?: ArrayLike<number> | null;
}

// Empirical mu mapping copied verbatim from diffusers.pipelines.flux2.pipeline_flux2.compute_empirical_mu.
export function computeEmpiricalMu(imageSeqLen: number, numSteps: number): number {
  const a1 = 8.73809524e-5, b1 = 1.89833333;
  const a2 = 0.00016927,    b2 = 0.45666666;
  if (imageSeqLen > 4300) return a2 * imageSeqLen + b2;
  const m200 = a2 * imageSeqLen + b2;
  const m10  = a1 * imageSeqLen + b1;
  const a = (m200 - m10) / 190.0;
  const b = m200 - 200.0 * a;
  return a * numSteps + b;
}

// Exponential time shift: σ_shifted = exp(mu) / (exp(mu) + (1/t - 1)^σ).
// In Flux2 the `sigma` argument is always 1.0 (called as `time_shift(mu, 1.0, sigmas)`).
export function exponentialTimeShift(mu: number, t: number, sigmaPower?: number): number;
export function exponentialTimeShift(mu: number, t: Float32Array, sigmaPower?: number): Float32Array;
export function exponentialTimeShift(
  mu: number,
  t: number | Float32Array,
  sigmaPower = 1.0,
): number | Float32Array {
  const e = Math.exp(mu);
  // Element-wise; t is a Float32Array (or scalar).
  if (typeof t === "number") {
    return e / (e + Math.pow(1 / t - 1, sigmaPower));
  }
  const out = new Float32Array(t.length);
  for (let i = 0; i < t.length; ++i) {
    out[i] = e / (e + Math.pow(1 / t[i] - 1, sigmaPower));
  }
  return out;
}

export class FlowMatchEulerDiscreteScheduler {
  /** The config this scheduler was built from, as Diffusers' `scheduler.config`. */
  readonly config: Readonly<FlowMatchEulerConfig>;
  sigmas: Float32Array | null = null;
  timesteps: Float32Array | null = null;
  numInferenceSteps: number | null = null;

  constructor(config: Partial<FlowMatchEulerConfig> = {}) {
    const {
      num_train_timesteps = 1000,
      shift = 1.0,
      use_dynamic_shifting = false,
      base_image_seq_len = 256,
      max_image_seq_len = 4096,
      base_shift = 0.5,
      max_shift = 1.15,
      shift_terminal = null,
      time_shift_type = "exponential",
      invert_sigmas = false,
      stochastic_sampling = false,
      use_beta_sigmas = false,
      use_exponential_sigmas = false,
      use_karras_sigmas = false,
    } = config;
    this.config = Object.freeze({
      num_train_timesteps, shift, use_dynamic_shifting, base_image_seq_len, max_image_seq_len, base_shift, max_shift,
      shift_terminal, time_shift_type, invert_sigmas, stochastic_sampling, use_beta_sigmas, use_exponential_sigmas, use_karras_sigmas,
    });
    if (time_shift_type !== "exponential") {
      throw new Error(`Unsupported time_shift_type: ${time_shift_type}`);
    }
    if (use_beta_sigmas || use_exponential_sigmas || use_karras_sigmas) {
      throw new Error("Alternative sigma schedules not implemented");
    }
    if (shift_terminal !== null && (!Number.isFinite(shift_terminal) || shift_terminal < 0 || shift_terminal >= 1)) {
      throw new Error("shift_terminal must be in [0, 1)");
    }
    if (invert_sigmas) {
      throw new Error("invert_sigmas not implemented");
    }
    if (stochastic_sampling) {
      throw new Error("stochastic_sampling not implemented");
    }
  }

  /** Diffusers' `FlowMatchEulerDiscreteScheduler.from_config(config, **kwargs)`: `overrides`
   *  replace config entries, e.g. `from_config(pipe.scheduler.config, { shift: 3 })`. */
  static from_config(config: Partial<FlowMatchEulerConfig> = {}, overrides: Partial<FlowMatchEulerConfig> = {}): FlowMatchEulerDiscreteScheduler {
    return new FlowMatchEulerDiscreteScheduler({ ...config, ...overrides });
  }

  // Mirrors diffusers' `set_timesteps(..., mu=...)` for the subset used by Flux2.
  setTimesteps({ numInferenceSteps = null, mu = null, sigmas = null }: SetTimestepsOptions): void {
    const { use_dynamic_shifting, shift, shift_terminal, num_train_timesteps: T } = this.config;
    if (use_dynamic_shifting && mu === null) {
      throw new Error("mu is required when use_dynamic_shifting=true");
    }

    if (sigmas !== null) {
      numInferenceSteps ??= sigmas.length;
      if (sigmas.length !== numInferenceSteps) {
        throw new Error("sigmas length must match numInferenceSteps");
      }
    }
    if (typeof numInferenceSteps !== "number" || !Number.isInteger(numInferenceSteps) || numInferenceSteps <= 0) {
      throw new Error("numInferenceSteps must be a positive integer");
    }

    let baseSigmas = sigmas === null
      ? defaultSigmas(numInferenceSteps, T)
      : Float32Array.from(sigmas);

    // 2. Dynamic exponential shift.
    if (use_dynamic_shifting) {
      baseSigmas = exponentialTimeShift(mu!, baseSigmas, 1.0);
    } else if (shift !== 1.0) {
      const out = new Float32Array(numInferenceSteps);
      for (let i = 0; i < numInferenceSteps; ++i) {
        const s = baseSigmas[i];
        out[i] = (shift * s) / (1 + (shift - 1) * s);
      }
      baseSigmas = out;
    }

    // Diffusers stretches the shifted schedule so its last *sampled* sigma
    // reaches shift_terminal. Qwen-Image 2.1 uses 0.02; the appended Euler
    // endpoint below remains zero.
    if (shift_terminal !== null && shift_terminal !== 0 && numInferenceSteps > 1) {
      const scale = (1 - baseSigmas[numInferenceSteps - 1]) / (1 - shift_terminal);
      if (!(scale > 0)) throw new Error("shift_terminal cannot stretch this sigma schedule");
      const stretched = new Float32Array(numInferenceSteps);
      for (let i = 0; i < numInferenceSteps; ++i) stretched[i] = 1 - (1 - baseSigmas[i]) / scale;
      baseSigmas = stretched;
    }

    // 3. timesteps = sigmas · T.
    const timesteps = new Float32Array(numInferenceSteps);
    for (let i = 0; i < numInferenceSteps; ++i) timesteps[i] = baseSigmas[i] * T;

    // 4. Append terminal 0 (not invert_sigmas).
    const sigmasWithEnd = new Float32Array(numInferenceSteps + 1);
    sigmasWithEnd.set(baseSigmas);
    sigmasWithEnd[numInferenceSteps] = 0;

    this.sigmas = sigmasWithEnd;
    this.timesteps = timesteps;
    this.numInferenceSteps = numInferenceSteps;
  }

  // Compute the per-step Δσ = σ_{i+1} − σ_i to use as the Euler integration
  // delta. The model output is `pred = transformer.forward(...)`; the update
  // is `prev = sample + dt · pred`.
  stepDelta(stepIndex: number): number {
    if (this.sigmas === null || this.numInferenceSteps === null) throw new Error("setTimesteps not called");
    if (stepIndex < 0 || stepIndex >= this.numInferenceSteps) {
      throw new Error(`stepIndex ${stepIndex} out of range`);
    }
    return this.sigmas[stepIndex + 1] - this.sigmas[stepIndex];
  }

  /** Apply one Euler update to CPU latents. GPU pipelines use the same delta in their graphs. */
  stepCpu(modelOutput: Float32Array, stepIndex: number, sample: Float32Array): Float32Array {
    const dt = this.stepDelta(stepIndex);
    if (modelOutput.length !== sample.length) {
      throw new Error("modelOutput and sample length mismatch");
    }
    const out = new Float32Array(sample.length);
    for (let i = 0; i < sample.length; ++i) {
      out[i] = sample[i] + dt * modelOutput[i];
    }
    return out;
  }
}

function defaultSigmas(numInferenceSteps: number, numTrainTimesteps: number): Float32Array {
  const sigmaMax = 1.0;
  const sigmaMin = 1.0 / numTrainTimesteps;
  const sigmas = new Float32Array(numInferenceSteps);
  if (numInferenceSteps === 1) {
    sigmas[0] = sigmaMax;
    return sigmas;
  }
  const step = (sigmaMin - sigmaMax) / (numInferenceSteps - 1);
  for (let i = 0; i < numInferenceSteps; ++i) sigmas[i] = sigmaMax + i * step;
  return sigmas;
}
