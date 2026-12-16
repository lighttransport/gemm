/** DreamLite-mobile text-to-image, with the API of Diffusers' `DreamLiteMobilePipeline`. */
import type { Tokenizer } from "@huggingface/tokenizers";
import { denoise, type DenoisingOptions } from "../callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import { resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage } from "../../utils/raw-image.ts";
import { loadComponents, readPipelineSnapshot } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { readQwen3TextEmbeddings } from "../../models/text_encoders/qwen3.ts";
import { encodeQwen3VLTextStreamed, Qwen3VLForConditionalGeneration } from "../../models/text_encoders/qwen3_vl.ts";
import { AutoencoderTiny, AutoencoderTinyCoder } from "../../models/autoencoders/autoencoder-tiny.ts";
import { SessionPool } from "../../utils/session-cache.ts";
import {
  createDreamLiteDenoiser,
  denoiserKey,
  loadDreamLiteUNet,
  type DreamLiteDenoiser,
  type DreamLiteDenoiserShape,
} from "../../models/dreamlite/dreamlite-unet.ts";
import { DreamLiteUNetModel } from "../../models/dreamlite/dreamlite-components.ts";

/** Diffusers' text-to-image prompt template, and the tokens of it before the prompt, which the
 *  text states leave out. */
const promptText = (prompt: string) => "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
  + "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
  + `<|im_start|>user\n[Generate]: ${prompt}<|im_end|>\n<|im_start|>assistant\n`;
const PROMPT_TEMPLATE_START = 34;
/** The default output size, in latent pixels. */
const DEFAULT_SAMPLE_SIZE = 128;
/** Text-encoder layers per group when offloading, as Qwen-Image streams them. */
const TEXT_LAYERS_PER_GROUP = 1;

/** The keyword arguments of Diffusers' `DreamLiteMobilePipeline.__call__` that this pipeline takes,
 *  for text-to-image. Not in Diffusers' call: `callback_on_step_end`, as the other pipelines take it. */
export interface DreamLiteMobilePipelineCallOptions extends DenoisingOptions<DreamLiteMobilePipeline> {
  prompt: string;
  /** Default 1024 each; a size that is not a multiple of 8 is rounded down to one. */
  height?: number;
  width?: number;
  /** Default 4. */
  num_inference_steps?: number;
  /** Ignored, as in Diffusers: the checkpoint is guidance-distilled. */
  guidance_scale?: number;
  image_guidance_scale?: number;
  /** The schedule before its shift; default `linspace(1, 1 / num_inference_steps, num_inference_steps)`. */
  sigmas?: readonly number[];
  num_images_per_prompt?: 1;
  /** `new Generator().manual_seed(0)` draws Diffusers' noise for `torch.Generator().manual_seed(0)`. */
  generator?: Generator;
  /** `"pil"` (default) returns images; `"latent"` the final latents `[4, height / 8, width / 8]`. */
  output_type?: "pil" | "latent";
  /** Default 200: the prompt tokens kept after the template's, the rest truncated. */
  max_sequence_length?: number;
}

/** Diffusers' `DreamLitePipelineOutput`. */
export interface DreamLitePipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

/** How a call's output is typed: latents for `output_type: "latent"`, images otherwise. */
export interface DreamLiteMobilePipeline {
  (options: DreamLiteMobilePipelineCallOptions & { output_type: "latent" }): Promise<DreamLitePipelineOutput<Float32Array>>;
  (options: DreamLiteMobilePipelineCallOptions & { output_type?: "pil" }): Promise<DreamLitePipelineOutput>;
}

/** NumPy's `linspace(1, 1 / steps, steps)` as float32. */
function defaultSigmas(steps: number): Float32Array {
  const step = (1 / steps - 1) / (steps - 1);
  return Float32Array.from({ length: steps }, (_, i) => i === steps - 1 ? 1 / steps : i * step + 1);
}

export type DreamLiteMobileComponents = Pick<DreamLiteMobilePipeline, "unet" | "text_encoder" | "vae" | "scheduler">;

/**
 * Diffusers' `DreamLiteMobilePipeline`, for text-to-image:
 *
 *   const pipe = await DreamLiteMobilePipeline.from_pretrained("carlofkl/DreamLite-mobile");
 *   const { images } = await pipe({ prompt: "a corgi astronaut", num_inference_steps: 8, generator: new Generator().manual_seed(0) });
 *   await images[0].save("corgi.png");
 *
 * The text encoder's states are its last layer's output before the final norm, as with
 * transformers 4.57.3, which the checkpoint pins. Each component's weights stream onto the GPU the
 * first time a call needs them and stay there; see `enable_model_cpu_offload`.
 */
export class DreamLiteMobilePipeline extends StreamedPipeline<[DreamLiteMobilePipelineCallOptions], Promise<DreamLitePipelineOutput<RawImage[] | Float32Array>>, "text_encoder" | "unet" | "vae"> {
  readonly unet: DreamLiteUNetModel;
  readonly text_encoder: Qwen3VLForConditionalGeneration;
  readonly tokenizer: Tokenizer;
  #vae: AutoencoderTiny;
  scheduler: FlowMatchEulerDiscreteScheduler;
  readonly #text = this.streamedTextEncoder();
  readonly #unet = this.component("unet", async (context, reads) => ({
    weights: await loadDreamLiteUNet(context, { ...this.unet.source, reads }),
    denoisers: new SessionPool<string, DreamLiteDenoiser>(model => model.dispose(), 1),
  }), ({ denoisers }) => denoisers.close());
  readonly #vaeCoder = this.component("vae", (context, reads) => AutoencoderTinyCoder.load(context, this.vae, reads),
    coder => coder.dispose());

  private constructor(components: DreamLiteMobileComponents & { tokenizer: Tokenizer }, load: StreamedLoadOptions) {
    super(load);
    if (components.text_encoder.source.gguf_file !== undefined) throw new Error("DreamLite streams its text encoder from a snapshot; a gguf_file text encoder is not supported");
    const u = components.unet.config;
    if (u.encoder_hid_dim !== components.text_encoder.config.text_config.hidden_size || u.in_channels !== components.vae.config.z_dim
      || u.out_channels !== components.vae.config.z_dim) {
      throw new Error("DreamLite component configurations do not match");
    }
    this.unet = components.unet;
    this.text_encoder = components.text_encoder;
    this.tokenizer = components.tokenizer;
    this.#vae = components.vae;
    this.scheduler = components.scheduler;
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(pretrained_model_name_or_path, "DreamLiteMobilePipeline", options);
  }

  /**
   * Load a supported Hub repository or snapshot URL. Supplied components replace
   * their counterparts in the snapshot. Weights stream during generation, when
   * `progress_callback` reports loading progress and `signal` can cancel reads.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: StreamedLoadOptions & Partial<DreamLiteMobileComponents> = {}): Promise<DreamLiteMobilePipeline> {
    const { root, readTokenizer, readSchedulerConfig } = await readPipelineSnapshot(pretrained_model_name_or_path, "DreamLiteMobilePipeline", options);
    const components = await loadComponents({
      unet: options.unet ?? DreamLiteUNetModel.from_pretrained(root),
      text_encoder: options.text_encoder ?? Qwen3VLForConditionalGeneration.from_pretrained(root),
      vae: options.vae ?? AutoencoderTiny.from_pretrained(root, { subfolder: "vae" }),
      tokenizer: readTokenizer(),
      scheduler: options.scheduler ?? readSchedulerConfig().then(FlowMatchEulerDiscreteScheduler.from_config),
    }, options.signal);
    return new DreamLiteMobilePipeline(components, options).attach();
  }

  /** The tiny autoencoder. Assigning another frees the current one's weights. */
  get vae(): AutoencoderTiny { return this.#vae; }
  set vae(vae: AutoencoderTiny) {
    if (vae.config.z_dim !== this.unet.config.out_channels) {
      throw new Error(`vae must have ${this.unet.config.out_channels} latent channels`);
    }
    if (vae === this.#vae) return;
    void this.#vaeCoder.release();
    this.#vae = vae;
  }

  /** The VAE's spatial factor, as Diffusers derives it. */
  get vae_scale_factor(): number { return this.#vae.config.scale_factor_spatial; }

  /** Diffusers' `encode_prompt` for text-to-image: the text encoder's states `[tokens, hidden]` for the
   *  prompt's tokens after the template's. */
  async #encodePrompt(prompt: string, maxSequenceLength: number): Promise<Float32Array> {
    const ids = (await this.tokenizer.encode(promptText(prompt))).ids.slice(0, maxSequenceLength + PROMPT_TEMPLATE_START);
    const inputIds = Uint32Array.from(ids), c = this.text_encoder.config.text_config;
    if (inputIds.length <= PROMPT_TEMPLATE_START) throw new Error("The prompt left no tokens after the template's");
    const [embeddings] = await readQwen3TextEmbeddings({ ...this.text_encoder.source, signal: this.loadSignal }, c, [inputIds]);
    return this.#text.run(async (context, layers, reads) => {
      const [states] = await encodeQwen3VLTextStreamed(context, { ...this.text_encoder.source, reads }, c,
        [{ inputIds, dropIndex: PROMPT_TEMPLATE_START, embeddings: embeddings! }], layers ? c.num_hidden_layers : TEXT_LAYERS_PER_GROUP,
        undefined, layers);
      return states!;
    });
  }

  async _call(options: DreamLiteMobilePipelineCallOptions): Promise<DreamLitePipelineOutput<RawImage[] | Float32Array>> {
    const { prompt, num_inference_steps: steps = 4, sigmas, output_type = "pil", max_sequence_length = 200, signal } = options;
    signal?.throwIfAborted();
    if ((options as { image?: unknown }).image != null) throw new Error("image is not supported yet: this release generates from text only");
    if (!Number.isInteger(max_sequence_length) || max_sequence_length <= 0) throw new Error("max_sequence_length must be a positive integer");
    if (sigmas !== undefined && (sigmas.length === 0 || sigmas.some((s) => !Number.isFinite(s)))) throw new Error("sigmas must be a non-empty list of numbers");
    if (sigmas === undefined && (!Number.isInteger(steps) || steps < 1)) throw new Error(`num_inference_steps must be >= 1, got ${steps}`);
    // As in Diffusers, a missing (or zero) size is the default, and the latents are the size floored to the VAE's factor.
    const scale = this.vae_scale_factor, height = options.height || DEFAULT_SAMPLE_SIZE * scale, width = options.width || DEFAULT_SAMPLE_SIZE * scale;
    const latentH = Math.floor(height / scale), latentW = Math.floor(width / scale), channels = this.#vae.config.z_dim;
    if (!Number.isInteger(height) || !Number.isInteger(width) || latentH < 1 || latentW < 1) {
      throw new Error(`height and width must be integers of at least ${scale}`);
    }
    const count = channels * latentH * latentW;
    const noise = resolveGenerator(options.generator).randn(count);
    const s = this.scheduler.config;
    const m = (s.max_shift - s.base_shift) / (s.max_image_seq_len - s.base_image_seq_len);
    const mu = Math.floor(latentH * latentW / 4) * m + (s.base_shift - m * s.base_image_seq_len);
    // As in Diffusers, the call sets its schedule on `pipe.scheduler`, where a step callback reads it.
    const schedule = this.scheduler;
    schedule.setTimesteps({ sigmas: sigmas ? Float32Array.from(sigmas) : defaultSigmas(steps), mu });

    this.stage(options, "text_encoder");
    const promptEmbeds = await this.#encodePrompt(prompt, max_sequence_length);

    this.stage(options, "unet");
    const u = this.unet.config;
    const latents = await this.#unet.run(async ({ weights, denoisers }, context) => {
      // The UNet sees the latents beside the edit image's, zeros for text-to-image, and predicts both halves.
      const shape: DreamLiteDenoiserShape = { height: latentH, width: 2 * latentW, outputWidth: latentW,
        tokens: promptEmbeds.length / u.encoder_hid_dim, timeIds: [width, height] };
      const model = await denoisers.getOrBuild(denoiserKey(shape), () => createDreamLiteDenoiser(context, u, weights, shape), { evictBeforeBuild: true });
      await model.encode(promptEmbeds);
      const input = new Float32Array(2 * count);
      return denoise(this, options, schedule, noise, (latents, timestep) => {
        for (let row = 0; row < channels * latentH; ++row) input.set(latents.subarray(row * latentW, (row + 1) * latentW), 2 * row * latentW);
        return model.forward(input, timestep);
      });
    });
    if (output_type === "latent") return { images: latents };

    this.stage(options, "vae");
    const { scaling_factor, shift_factor } = this.vae.config;
    const rgb = await this.#vaeCoder.run(coder =>
      coder.decodeRgb8(latents.map(x => x / scaling_factor + shift_factor), latentH, latentW));
    return { images: [new RawImage(rgb, latentW * scale, latentH * scale, 3)] };
  }
}
