import type { KernelGpuTensor } from "@huggingface/kernels";
import { createPipelineDevice, pipelineDevice, getPipelineIo } from "../pipeline-runtime.ts";
import { Callable, type StepEndCallback } from "../callable.ts";
import { resolveSnapshot } from "../../loaders/hub.ts";
import { RawImage } from "../../utils/raw-image.ts";
import { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import type { AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { Flux2Transformer2DModel, Qwen2Tokenizer, Qwen3ForCausalLM, type Flux2Components } from "../../models/flux2/flux2-components.ts";
import type { Flux2DecodedImage } from "./generation-utils.ts";
import { Flux2KleinPipelineGpu, flux2PipelineRuntime } from "./pipeline-gpu.ts";
import { FLUX2_CACHE_NAME, type PipelineLoadGpuOptions } from "../../models/flux2/pipeline-loader-gpu.ts";
import type { Generator } from "../../utils/generator.ts";
import type { PipelineProgressCallback } from "../progress.ts";
import { deviceContext, type StreamedLoadOptions } from "../streamed-pipeline.ts";

const DEFAULT_REPO_ID = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";

/** The keyword arguments of Diffusers' `Flux2KleinPipeline.__call__` that this pipeline takes. */
export interface Flux2KleinPipelineCallOptions {
  /** Required unless `prompt_embeds` is given; cannot pass both. */
  prompt?: string;
  /** Default 1024; rounded down to a multiple of 16 (minimum 16). */
  height?: number;
  width?: number;
  /** Default 4: the Bonsai checkpoints are step-distilled (Diffusers' default is 50). */
  num_inference_steps?: number;
  /** Explicit sigmas instead of `linspace(1, 1 / num_inference_steps, num_inference_steps)`. */
  sigmas?: readonly number[];
  /** Ignored, as in Diffusers: the distilled checkpoints are guidance-free. */
  guidance_scale?: number;
  num_images_per_prompt?: 1;
  /** `new Generator().manual_seed(0)` draws the noise `torch.Generator().manual_seed(0)` draws. */
  generator?: Generator;
  /** `[128, height / 16, width / 16]` channel-major, as Diffusers takes them and the generator draws them;
   *  overrides the generator's noise. */
  latents?: Float32Array;
  /** Text-encoder hidden states from `encode_prompt`, on this pipeline's device. Cannot be combined with `prompt`. */
  prompt_embeds?: KernelGpuTensor;
  /** `"latent"` returns Diffusers' VAE latents: denormalized and unpatchified, `[32, height / 8, width / 8]`. */
  output_type?: "pil" | "latent";
  /** Runs after every denoising step with the packed `[(height / 16) * (width / 16), 128]` latents, as in
   *  Diffusers; returning `{ latents }` replaces them. The latents are read
   *  back (waiting for the step's GPU work) only when `callback_on_step_end_tensor_inputs` names them. */
  callback_on_step_end?: StepEndCallback<Flux2KleinPipeline>;
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  max_sequence_length?: 512;
  /** Not in Diffusers: see PipelineProgressCallback. Bonsai's `detail` lines carry GPU residency. */
  progress_callback?: PipelineProgressCallback;
  /**
   * Not in Diffusers: free the transformer once its last denoise step has run, BEFORE the VAE decode
   * allocates, so the peak is the larger of denoise and decode rather than their sum. The price is
   * that the decode is built after the GPU finishes denoising rather than while it runs.
   *
   * ONE-SHOT ONLY: the transformer is gone afterwards, and generating again on this pipeline throws.
   */
  release_transformer_before_decode?: boolean;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's
   *  reason. A denoising step already on the GPU finishes first. */
  signal?: AbortSignal;
}

export interface Flux2PipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

export interface Flux2GpuPipeline {
  scheduler: FlowMatchEulerDiscreteScheduler;
  readonly components: Flux2LoadedComponents;
  generate(options: Flux2KleinPipelineCallOptions, pipe: Flux2KleinPipeline): Promise<Flux2DecodedImage | Float32Array>;
  encodePrompt(prompt: string, options?: { progress?: PipelineProgressCallback | null }): Promise<Flux2EncodedPrompt>;
  destroy(): unknown;
}

/** The components a load streamed; null where it skipped one. */
export type Flux2LoadedComponents = Pick<Flux2KleinPipeline, "transformer" | "text_encoder" | "tokenizer" | "vae">;

/** A prompt already turned into text-encoder hidden states.
 *
 *  `hiddenStackT` is a GPU tensor on the pipeline's context, allocated OUTSIDE any scope. On a
 *  lent device that context outlives the pipeline, which is the point: the staged flow frees the
 *  text encoder and then hands these states to a second pipeline on the same device. */
export interface Flux2EncodedPrompt {
  hiddenStackT: KernelGpuTensor;
  seq: number;
  stackDim: number;
}

/** How a call's output is typed: latents for `output_type: "latent"`, images otherwise. */
export interface Flux2KleinPipeline {
  (options: Flux2KleinPipelineCallOptions & { output_type: "latent" }): Promise<Flux2PipelineOutput<Float32Array>>;
  (options: Flux2KleinPipelineCallOptions & { output_type?: "pil" }): Promise<Flux2PipelineOutput>;
}

/** Resolve a supported Hub ID or snapshot URL, using the default checkpoint for null. */
function snapshotRoot(modelRootOrId: string | null, options: PipelineLoadOptions, files?: readonly string[]): Promise<string> {
  return resolveSnapshot(modelRootOrId ?? DEFAULT_REPO_ID, { pipeline: "Flux2KleinPipeline", revision: options.revision, files });
}

/** Diffusers' `Flux2KleinPipeline`, for the Bonsai checkpoints. Browser loads use
 *  HTTP range requests for weights. */
export class Flux2KleinPipeline extends Callable<[Flux2KleinPipelineCallOptions], Promise<Flux2PipelineOutput<RawImage[] | Float32Array>>> {
  /**
   * Read weight headers to check each buffer against the device limits. Unsupported
   * checkpoints and devices return `{ ok: false, reason }`. If the headers cannot be read,
   * the check returns `{ ok: true }` and the subsequent load reports any read error.
   */
  static async checkAvailability(modelRootOrId: string, options: Pick<PipelineLoadOptions, "revision" | "fetch"> = {}): Promise<{ ok: boolean; reason?: string }> {
    let modelRoot: string;
    try {
      modelRoot = await snapshotRoot(modelRootOrId, options);
    } catch (error) {
      return { ok: false, reason: error instanceof Error ? error.message : String(error) };
    }
    const gpu = await pipelineDevice();
    if ("reason" in gpu) return { ok: false, reason: gpu.reason };
    try {
      const result = await Flux2KleinPipelineGpu.checkSupport(modelRoot, makePipelineLoadOptions(options), getPipelineIo(), gpu.device);
      return result.ok ? { ok: true } : { ok: false, reason: result.reason ?? "This model can't run on this GPU." };
    } catch {
      // Headers unreadable (offline / CORS / no range support): don't block — the real load surfaces it.
      return { ok: true };
    } finally {
      await gpu.release();
    }
  }

  /**
   * Load a supported Hub repository or snapshot URL. Supplied components replace
   * their counterparts in the snapshot. While weights stream, the loader checks
   * each buffer against the GPU limits. On failure it releases any device it created.
   *
   * The pipeline can resolve while weights are still streaming. A generation call waits
   * for each component as needed and rejects if that component fails to load.
   */
  static async from_pretrained(modelRootOrId: string, options: PipelineLoadOptions = {}): Promise<Flux2KleinPipeline> {
    // Every file this load reads from the snapshot, before any of it is uploaded.
    const encoding = options.text_encoder !== null;
    const modelRoot = await snapshotRoot(modelRootOrId, options, [
      "model_index.json",
      ...(options.scheduler ? [] : ["scheduler/scheduler_config.json"]),
      ...(encoding && !options.tokenizer ? Qwen2Tokenizer.files : []),
      ...(encoding && !options.text_encoder ? [`${Qwen3ForCausalLM.subfolder}/config.json`, `${Qwen3ForCausalLM.subfolder}/`] : []),
      ...(options.transformer === undefined
        ? [`${Flux2Transformer2DModel.subfolder}/config.json`, `${Flux2Transformer2DModel.subfolder}/quantization_config.json`, `${Flux2Transformer2DModel.subfolder}/`]
        : []),
      ...(options.vae === undefined ? ["vae/config.json", "vae/"] : []),
    ]);
    // On the caller's device the pipeline's context is the device's lasting one, so the states
    // `encode_prompt` leaves there outlive this pipeline. Its own device is released with it.
    const own = options.device ? undefined : await createPipelineDevice();
    try {
      const runtime = flux2PipelineRuntime(own?.context ?? await deviceContext(options.device!));
      const pipeline = await Flux2KleinPipelineGpu.load(runtime, modelRoot, makePipelineLoadOptions(options), getPipelineIo());
      return new Flux2KleinPipeline({ runtime: { destroy: async () => own?.release(), queueIdle: runtime.queueIdle }, pipeline, ownsRuntime: !!own });
    } catch (error) {
      await own?.release();
      throw error;
    }
  }

  readonly #runtime: { destroy(): unknown; queueIdle?(): Promise<void> };
  readonly #ownsRuntime: boolean;
  #gpuPipeline: Flux2GpuPipeline | null;
  /** Null when this pipeline was loaded without the component (the staged two-phase load). */
  readonly transformer: Flux2Transformer2DModel | null;
  readonly text_encoder: Qwen3ForCausalLM | null;
  /** Null when loaded without a text encoder and given none: nothing tokenizes then. */
  readonly tokenizer: Qwen2Tokenizer | null;
  readonly vae: AutoencoderKLFlux2 | null;

  private constructor({ runtime, pipeline, ownsRuntime }: {
    runtime: { destroy(): unknown; queueIdle?(): Promise<void> }; pipeline: Flux2GpuPipeline; ownsRuntime: boolean;
  }) {
    super();
    this.#runtime = runtime;
    this.#gpuPipeline = pipeline;
    this.#ownsRuntime = ownsRuntime;
    ({ transformer: this.transformer, text_encoder: this.text_encoder, tokenizer: this.tokenizer, vae: this.vae } = pipeline.components);
  }

  #requireGpuPipeline(): Flux2GpuPipeline {
    if (!this.#gpuPipeline) throw new Error("Flux2KleinPipeline has been disposed");
    return this.#gpuPipeline;
  }

  /** The scheduler; assign `FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, {...})` to change it. */
  get scheduler(): FlowMatchEulerDiscreteScheduler {
    return this.#requireGpuPipeline().scheduler;
  }
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler) {
    this.#requireGpuPipeline().scheduler = scheduler;
  }

  async _call(options: Flux2KleinPipelineCallOptions): Promise<Flux2PipelineOutput<RawImage[] | Float32Array>> {
    const gpuPipeline = this.#requireGpuPipeline();
    const { prompt, prompt_embeds, output_type = "pil" } = options;
    // As Diffusers' check_inputs.
    if (prompt !== undefined && prompt_embeds !== undefined) throw new Error("Cannot forward both `prompt` and `prompt_embeds`: pass one or the other");
    if (prompt === undefined && prompt_embeds === undefined) throw new Error("Provide either `prompt` or `prompt_embeds`");
    if (prompt === "") throw new Error("prompt must be a non-empty string");
    if (output_type === "latent" && options.release_transformer_before_decode) {
      throw new Error('release_transformer_before_decode applies when decoding: output_type must be "pil"');
    }
    const result = await gpuPipeline.generate(options, this);
    return { images: result instanceof Float32Array ? result : [new RawImage(result.rgb, result.width, result.height, 3)] };
  }

  /**
   * Turn a prompt into text-encoder hidden states, without generating: the first half of a
   * two-phase load. The text encoder, the largest component, is finished with once this resolves,
   * so a caller after the smallest peak disposes of this pipeline, reloads with `text_encoder: null`
   * and passes the result as `prompt_embeds`. The states belong to the DEVICE, not the pipeline:
   * keep the device alive across both phases, and `destroy()` them once used.
   */
  async encode_prompt(prompt: string, options: { progress_callback?: PipelineProgressCallback | null } = {}): Promise<{ prompt_embeds: KernelGpuTensor }> {
    const encoded = await this.#requireGpuPipeline().encodePrompt(prompt, { progress: options.progress_callback ?? null });
    return { prompt_embeds: encoded.hiddenStackT };
  }

  async dispose(): Promise<void> {
    if (!this.#gpuPipeline) return;
    this.#gpuPipeline.destroy();
    this.#gpuPipeline = null;
    if (this.#ownsRuntime) {
      await this.#runtime.destroy();
      return;
    }
    // Wait for the encoder to finish so a staged load can reuse its memory for the denoiser.
    await this.#runtime.queueIdle?.();
  }
}

/** The pipeline's load options: Diffusers' `revision` and component overrides. */
export interface PipelineLoadOptions extends StreamedLoadOptions, Flux2Components {
  /** Not in Diffusers: the `fetch` every file of the checkpoint is read with. */
  fetch?: NonNullable<PipelineLoadGpuOptions["fetch"]>;
}

function makePipelineLoadOptions(options: PipelineLoadOptions): PipelineLoadGpuOptions {
  const { transformer, text_encoder, tokenizer, vae, scheduler } = options;
  return {
    onProgress: options.progress_callback,
    fetch: options.fetch,
    cacheName: FLUX2_CACHE_NAME,
    signal: options.signal,
    requireRangeRequests: true,
    // Keep explicit nulls so a staged load can skip components.
    components: { transformer, text_encoder, tokenizer, vae, scheduler },
  };
}
