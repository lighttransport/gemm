// UniPCMultistepScheduler (pure JS, CPU-only): the subset of Diffusers' scheduler that Wan's
// checkpoints configure. Flow sigmas with a constant shift, a flow prediction converted to x0,
// and the bh2 solver at order 1 or 2 with its corrector. Diffusers computes each step's
// coefficients as float32 scalars; so does this, so the latents follow it bit for bit up to libm.
// Reference: diffusers.schedulers.scheduling_unipc_multistep.

export interface UniPCMultistepConfig {
  num_train_timesteps: number;
  solver_order: number;
  prediction_type: string;
  predict_x0: boolean;
  solver_type: string;
  /** Required at order 2 because the final sigma is zero. */
  lower_order_final: boolean;
  disable_corrector: readonly number[];
  use_flow_sigmas: boolean;
  flow_shift: number;
  final_sigmas_type: string;
  thresholding: boolean;
  use_karras_sigmas: boolean;
  use_exponential_sigmas: boolean;
  use_beta_sigmas: boolean;
  /** Absent from configs saved before Diffusers had them. */
  use_dynamic_shifting?: boolean;
  shift_terminal?: number | null;
  solver_p?: unknown;
}

const f = Math.fround;

export class UniPCMultistepScheduler {
  /** The config this scheduler was built from, as Diffusers' `scheduler.config`. */
  readonly config: Readonly<UniPCMultistepConfig>;
  /** `num_inference_steps + 1` sigmas, the last 0. */
  sigmas: Float32Array | null = null;
  /** The integer timesteps the denoiser is given. */
  timesteps: Float32Array | null = null;
  /** x0 predictions of the last `solver_order` steps, newest last. */
  #outputs: Float32Array[] = [];
  #lastSample: Float32Array | null = null;
  #order = 1;
  #next = 0;

  constructor(config: UniPCMultistepConfig) {
    this.config = Object.freeze({ ...config, disable_corrector: [...config.disable_corrector] });
    const c = this.config;
    if (!c.use_flow_sigmas || c.prediction_type !== "flow_prediction" || !c.predict_x0) {
      throw new Error("UniPCMultistepScheduler runs flow sigmas with a flow prediction (use_flow_sigmas, prediction_type flow_prediction, predict_x0)");
    }
    if (c.solver_order !== 1 && c.solver_order !== 2) throw new Error(`Unsupported solver_order: ${c.solver_order}`);
    // Diffusers' bh1 ends in NaN with a final sigma of zero.
    if (c.solver_type !== "bh2") throw new Error(`Unsupported solver_type: ${c.solver_type}`);
    if (c.final_sigmas_type !== "zero") throw new Error(`Unsupported final_sigmas_type: ${c.final_sigmas_type}`);
    if (c.solver_order === 2 && !c.lower_order_final) {
      throw new Error("UniPC needs lower_order_final: true at solver_order 2 for a final sigma of zero");
    }
    if (c.thresholding || c.use_karras_sigmas || c.use_exponential_sigmas || c.use_beta_sigmas || c.use_dynamic_shifting
      || c.shift_terminal || c.solver_p) {
      throw new Error("UniPCMultistepScheduler: thresholding, alternative sigma schedules, dynamic shifting, shift_terminal and solver_p are not implemented");
    }
    if (!(c.flow_shift > 0) || !(c.num_train_timesteps > 0)) throw new Error("flow_shift and num_train_timesteps must be positive");
  }

  /** Diffusers' `UniPCMultistepScheduler.from_config(config, **kwargs)`: `overrides` replace
   *  config entries, e.g. `from_config(pipe.scheduler.config, { flow_shift: 5 })`. */
  static from_config(config: UniPCMultistepConfig, overrides: Partial<UniPCMultistepConfig> = {}): UniPCMultistepScheduler {
    return new UniPCMultistepScheduler({ ...config, ...overrides });
  }

  /** Diffusers' `set_timesteps`: `sigmas` (before the shift) default to `linspace(1, 1 / T, steps + 1)[:-1]`. */
  setTimesteps({ numInferenceSteps, sigmas }: { numInferenceSteps?: number; sigmas?: ArrayLike<number> }): void {
    const steps = sigmas?.length ?? numInferenceSteps;
    if (typeof steps !== "number" || !Number.isInteger(steps) || steps <= 0) throw new Error("num_inference_steps must be a positive integer");
    const { flow_shift: shift, num_train_timesteps: T } = this.config;
    const out = new Float32Array(steps + 1), timesteps = new Float32Array(steps);
    for (let i = 0; i < steps; ++i) {
      const s = sigmas ? sigmas[i]! : i * ((1 / T - 1) / steps) + 1;
      let sigma = shift * s / (1 + (shift - 1) * s);
      // Diffusers: keeps log(1 - sigma) finite in the first updates.
      if (i === 0 && Math.abs(sigma - 1) < 1e-6) sigma -= 1e-6;
      out[i] = sigma;
      timesteps[i] = Math.trunc(sigma * T);
    }
    this.sigmas = out;
    this.timesteps = timesteps;
    this.#outputs = [];
    this.#lastSample = null;
    this.#order = 1;
    this.#next = 0;
  }

  /** Diffusers' `step`: the sample after step `stepIndex` from the model's flow prediction there. Steps run in order. */
  stepCpu(modelOutput: Float32Array, stepIndex: number, sample: Float32Array): Float32Array {
    const sigmas = this.sigmas;
    if (!sigmas) throw new Error("setTimesteps not called");
    const steps = sigmas.length - 1, n = sample.length, c = this.config;
    if (stepIndex !== this.#next || stepIndex >= steps) throw new Error(`UniPC steps run in order: expected step ${this.#next}, got ${stepIndex}`);
    if (modelOutput.length !== n) throw new Error("modelOutput and sample length mismatch");
    const x0 = new Float32Array(n), sigma = sigmas[stepIndex]!;
    for (let j = 0; j < n; ++j) x0[j] = sample[j]! - f(sigma * modelOutput[j]!);
    if (stepIndex > 0 && this.#lastSample && !c.disable_corrector.includes(stepIndex - 1)) {
      sample = this.#update(sigma, sigmas[stepIndex - 1]!, this.#order === 2 ? sigmas[stepIndex - 2]! : undefined, this.#lastSample, x0);
    }
    this.#outputs = [...this.#outputs, x0].slice(-c.solver_order);
    // At zero sigma the second-order difference would divide by zero.
    this.#order = Math.min(steps - stepIndex, this.#outputs.length);
    this.#lastSample = sample;
    this.#next = stepIndex + 1;
    return this.#update(sigmas[stepIndex + 1]!, sigma, this.#order === 2 ? sigmas[stepIndex - 1]! : undefined, sample);
  }

  /**
   * `multistep_uni_p_bh_update`, or with `corrected` (this step's x0, not yet in the history)
   * `multistep_uni_c_bh_update`: from `x` at `sigmaS0`, whose x0 is the newest output, to `sigmaT`.
   * `sigmaS1` (order 2) is the sigma of the output before that.
   */
  #update(sigmaT: number, sigmaS0: number, sigmaS1: number | undefined, x: Float32Array, corrected?: Float32Array): Float32Array {
    const m0 = this.#outputs.at(-1)!, m1 = sigmaS1 === undefined ? undefined : this.#outputs.at(-2)!;
    const lambda = (sigma: number): number => f(f(Math.log(f(1 - sigma))) - f(Math.log(sigma)));
    const alphaT = f(1 - sigmaT), lambdaS0 = lambda(sigmaS0), h = f(lambda(sigmaT) - lambdaS0), hh = f(-h);
    // bh2: B(h) is expm1(-h), which is also h * phi_1(h).
    const Bh = f(Math.expm1(hh)), ratio = f(sigmaT / sigmaS0), a = f(alphaT * Bh);
    const rk = m1 ? f(f(lambda(sigmaS1!) - lambdaS0) / h) : 1;
    // The weights of D1 = (m1 - m0) / rk and, for the corrector, of D1_t = corrected - m0.
    let rho = 0.5, rhoT = 0.5;
    if (corrected && m1) {
      // linalg.solve([[1, 1], [rk, 1]], [b1, b2]) with b_i = h * phi_(i+1)(h) * i! / B(h).
      const phi2 = f(f(Bh / hh) - 1), b1 = f(phi2 / Bh), b2 = f(f(f(f(phi2 / hh) - 0.5) * 2) / Bh);
      rho = f((b1 - b2) / (1 - rk));
      rhoT = f(b1 - rho);
    }
    const out = new Float32Array(x.length);
    for (let j = 0; j < x.length; ++j) {
      const base = f(f(ratio * x[j]!) - f(a * m0[j]!));
      let residual = m1 ? f(rho * f(f(m1[j]! - m0[j]!) / rk)) : 0;
      if (corrected) residual = f(residual + f(rhoT * f(corrected[j]! - m0[j]!)));
      out[j] = m1 || corrected ? base - f(a * residual) : base;
    }
    return out;
  }
}
