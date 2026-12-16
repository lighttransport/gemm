// FLUX.3 Klein (step-distilled), with the API of Diffusers' modular pipeline:
//
//   const pipe = await ModularPipeline.from_pretrained("unsloth/flux-3-image-klein-GGUF");
//   await pipe.load_components();
//   const [image] = await pipe({ prompt, generator: new Generator().manual_seed(0), output: "images" });
//
// The blocks run as Flux3DistilledAutoBlocks' text-to-image workflow: the Qwen3-VL prompt
// embedding (no prompt upsampler: the prompt is used as typed), noise drawn in float32, the
// constant-shift schedule over 16 steps, the flow-map denoiser told each step's target, and the
// FLUX.2 VAE decode. Weights stream onto the GPU while a call needs them.
import { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { denoiseEuler, type DenoisingOptions } from "../../pipelines/callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../../pipelines/streamed-pipeline.ts";
import { packTokens, resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage } from "../../utils/raw-image.ts";
import { GGUFQuantizationConfig } from "../../quantizers/quantization.ts";
import { loadComponents, readModularPipelineSnapshot } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../../pipelines/availability.ts";
import { AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { normalizeFlux2ImageSize } from "../../models/flux2/latent-utils.ts";
import { Qwen3VLForConditionalGeneration, Qwen3VLProcessor } from "../../models/text_encoders/qwen3_vl.ts";
import { encodeFlux3Prompt, tokenizeFlux3Prompt, FLUX3_MAX_SEQUENCE_LENGTH } from "../../models/flux3/flux3-text-encoder.ts";
import { createFlux3Transformer, loadFlux3TransformerGguf } from "../../models/flux3/flux3-transformer.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import { Flux3Transformer2DModel } from "../../models/flux3/flux3-components.ts";

/** Flux3SetTimestepsStep's scheduler: a constant shift ("alpha") on default sigmas. */
const FLUX3_SCHEDULER_CONFIG = { shift: 6.93 } as const;
const FLUX3_DISTILLED_STEPS = 16;
const FLUX3_DEFAULT_SIZE = 1024;
/** The VAE downsamples 8x and its latents are packed 2x2: one token per 16x16 pixels. */
const FLUX3_TOKEN_PIXELS = 16;

/** The keyword arguments of the distilled FLUX.3 modular pipeline's text-to-image workflow. */
export interface Flux3DistilledCallOptions extends DenoisingOptions<Flux3DistilledModularPipeline> {
  prompt: string;
  /** Default 1024; rounded down to a multiple of 16 (minimum 16). */
  height?: number;
  width?: number;
  /** Default 16; the checkpoint is trained for 4 to 16 steps. */
  num_inference_steps?: number;
  /** Explicit sigmas, overriding `num_inference_steps`. */
  sigmas?: readonly number[];
  num_images_per_prompt?: 1;
  generator?: Generator;
  /** `[latentHeight * latentWidth, 128]` tokens, overriding the generator's noise. */
  latents?: Float32Array;
  /** Default 8192: prompts longer than this many tokens are truncated. */
  max_sequence_length?: number;
  /** What to return; this release returns the images. */
  output?: "images";
}

type LoadOptions = StreamedLoadOptions & { readonly gguf_file?: string; readonly token?: string };

/** Diffusers' `Flux3DistilledModularPipeline`: the step-distilled FLUX.3 Klein. */
export class Flux3DistilledModularPipeline extends StreamedPipeline<[Flux3DistilledCallOptions], Promise<RawImage[]>, "text_encoder" | "transformer" | "vae"> {
  readonly #root: string;
  readonly #defaultGguf: string | undefined;
  readonly #signal: AbortSignal | undefined;
  readonly #token: string | undefined;
  #transformer: Flux3Transformer2DModel | null = null;
  #text_encoder: Qwen3VLForConditionalGeneration | null = null;
  #tokenizer: Qwen3VLProcessor | null = null;
  #vae: AutoencoderKLFlux2 | null = null;
  #scheduler = FlowMatchEulerDiscreteScheduler.from_config(FLUX3_SCHEDULER_CONFIG);
  readonly #text = this.streamedTextEncoder();
  readonly #residentTransformer = this.component("transformer", (context, reads) => {
    const { source, config } = this.#transformer!;
    return loadFlux3TransformerGguf(context, source.gguf, config, reads);
  });
  // Match Diffusers' BF16 load of the F32 snapshot before conversion to the compute dtype.
  readonly #residentVae = this.component("vae", (context, reads) =>
    AutoencoderKLFlux2Gpu.load(context, this.#vae!, reads, { roundF32: true }), decoder => decoder.destroy());

  private constructor(root: string, defaultGguf: string | undefined, options: LoadOptions) {
    super(options);
    this.#root = root;
    this.#defaultGguf = defaultGguf;
    this.#signal = options.signal;
    this.#token = options.token;
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(pretrained_model_name_or_path, "Flux3DistilledModularPipeline", options);
  }

  /**
   * Create the pipeline from a supported Hub repository or a snapshot of
   * `unsloth/flux-3-image-klein`. Call `load_components` before generation.
   * For a GGUF repository, `gguf_file` selects the denoiser and defaults to the first
   * supported file. Weights stream during generation, when `progress_callback` reports
   * loading progress and `signal` can cancel reads. As in Diffusers, `token` is an access token
   * for a gated repo (`black-forest-labs/flux-3-image-klein`), sent to the Hub only.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<Flux3DistilledModularPipeline> {
    const { root, gguf } = await readModularPipelineSnapshot(pretrained_model_name_or_path, "Flux3DistilledModularPipeline", options);
    return new Flux3DistilledModularPipeline(root, gguf, options);
  }

  /** Diffusers' `load_components`: read the components' configs and tokenizer, except those
   *  `update_components` supplied, the denoiser coming from the repo's GGUF. Weights stream per call. */
  async load_components(): Promise<void> {
    const root = this.#root;
    if (!this.#transformer && !this.#defaultGguf) {
      throw new Error("This snapshot's transformer must be a GGUF: pass one with update_components({ transformer })");
    }
    const token = this.#token;
    const components = await loadComponents({
      transformer: this.#transformer ?? Flux3Transformer2DModel.from_single_file(this.#defaultGguf!, { config: root, quantization_config: new GGUFQuantizationConfig(), token }),
      text_encoder: this.#text_encoder ?? Qwen3VLForConditionalGeneration.from_pretrained(root, { token }),
      tokenizer: this.#tokenizer ?? Qwen3VLProcessor.from_pretrained(root, { subfolder: "text_encoder", token }),
      vae: this.#vae ?? AutoencoderKLFlux2.from_pretrained(root, { token }),
    }, this.#signal);
    this.update_components(components);
    await this.attachContext();
  }

  /** Diffusers' `update_components`: replace any component, or the scheduler; a replaced one's resident weights are freed. */
  update_components(components: { transformer?: Flux3Transformer2DModel; text_encoder?: Qwen3VLForConditionalGeneration;
    tokenizer?: Qwen3VLProcessor; vae?: AutoencoderKLFlux2; scheduler?: FlowMatchEulerDiscreteScheduler }): void {
    const { transformer, text_encoder, tokenizer, vae, scheduler } = components;
    if (text_encoder?.source.gguf_file !== undefined) throw new Error("FLUX.3 streams its text encoder from a snapshot; a gguf_file text encoder is not supported");
    this.#scheduler = scheduler ?? this.#scheduler;
    if (transformer && transformer !== this.#transformer) {
      void this.#residentTransformer.release();
      this.#transformer = transformer;
    }
    if (text_encoder && text_encoder !== this.#text_encoder) {
      this.#text.release();
      this.#text_encoder = text_encoder;
    }
    this.#tokenizer = tokenizer ?? this.#tokenizer;
    if (vae && vae !== this.#vae) {
      void this.#residentVae.release();
      this.#vae = vae;
    }
  }

  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  get transformer(): Flux3Transformer2DModel | null { return this.#transformer; }
  get text_encoder(): Qwen3VLForConditionalGeneration | null { return this.#text_encoder; }
  get tokenizer(): Qwen3VLProcessor | null { return this.#tokenizer; }
  get vae(): AutoencoderKLFlux2 | null { return this.#vae; }
  get scheduler(): FlowMatchEulerDiscreteScheduler { return this.#scheduler; }

  async _call(options: Flux3DistilledCallOptions): Promise<RawImage[]> {
    const transformerComponent = this.#transformer, text_encoder = this.#text_encoder, tokenizer = this.#tokenizer, vae = this.#vae;
    if (!transformerComponent || !text_encoder || !tokenizer || !vae) throw new Error("Call load_components() before generating");
    const { prompt, height = FLUX3_DEFAULT_SIZE, width = FLUX3_DEFAULT_SIZE,
      max_sequence_length = FLUX3_MAX_SEQUENCE_LENGTH } = options;
    const size = normalizeFlux2ImageSize(height, width);
    const latentH = size.height / FLUX3_TOKEN_PIXELS, latentW = size.width / FLUX3_TOKEN_PIXELS, tokens = latentH * latentW;
    const channels = transformerComponent.config.in_channels;
    const steps = options.sigmas?.length ?? options.num_inference_steps ?? FLUX3_DISTILLED_STEPS;
    if (!Number.isInteger(steps) || steps <= 0) throw new Error("num_inference_steps must be a positive integer");
    // As in Diffusers, the call sets its schedule on `pipe.scheduler`, where a step callback reads it.
    const schedule = this.#scheduler;
    schedule.setTimesteps({ sigmas: options.sigmas ?? Array.from({ length: steps }, (_, i) => steps === 1 ? 1 : 1 + i * (1 / steps - 1) / (steps - 1)) });
    const timesteps = schedule.timesteps!;

    // Noise is drawn as (1, channels, h, w) in float32, then packed to tokens (B, h*w, channels).
    if (options.latents && options.latents.length !== tokens * channels) throw new Error(`latents must hold ${tokens} x ${channels} values`);
    const initialLatents = options.latents ? Float32Array.from(options.latents) : packTokens(resolveGenerator(options.generator).randn(channels * tokens), channels, tokens);

    // A call's prompt embedding and latents live on the pipeline's context: each component wraps them on its own.
    await this.attachContext();
    const own = this.context;

    this.stage(options, "text_encoder");
    const tokenized = await tokenizeFlux3Prompt(tokenizer.tokenizer, prompt, max_sequence_length);
    const latents = own.zeros({ dtype: "float32", shape: [tokens, channels] });
    try {
      // Both contexts borrow the prompt buffer until denoising finishes. Only the latents go to the VAE.
      const promptEmbeds = own.zeros({ dtype: "float32", shape: [tokenized.inputIds.length, transformerComponent.config.joint_attention_dim] });
      try {
        await this.#text.run((context, layers, reads) => {
          const output = context.fromGpuBuffer(promptEmbeds.buffer, promptEmbeds);
          return encodeFlux3Prompt(context, { ...text_encoder.source, reads, signal: this.loadSignal },
            text_encoder.config.text_config, tokenized, output, layers);
        });

        this.stage(options, "transformer");
        latents.write(initialLatents);
        await this.#residentTransformer.run(async (weights, context) => {
          const prompt = context.fromGpuBuffer(promptEmbeds.buffer, promptEmbeds);
          const sample = context.fromGpuBuffer(latents.buffer, latents);
          const model = await createFlux3Transformer(context, transformerComponent.config, weights, prompt, latentH, latentW, sample);
          try {
            await denoiseEuler(this, options, schedule, sample, (timestep, sigmas, i) =>
              model.step(timestep, timesteps[i + 1] ?? 0, sigmas));
          } finally {
            model.dispose();
          }
        });
      } finally {
        promptEmbeds.destroy();
      }

      this.stage(options, "vae");
      const decoded = await this.#residentVae.run(decoder => decoder.decodeRgb(latents, latentH * 2, latentW * 2));
      return [new RawImage(decoded.rgb, decoded.width, decoded.height, 3)];
    } finally {
      latents.destroy();
    }
  }
}
