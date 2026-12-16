/** Wan text-to-video, with the API of Diffusers' `WanPipeline`. */
import type { Tokenizer } from "@huggingface/tokenizers";
import { denoise, type DenoisingOptions } from "../callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import { resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage } from "../../utils/raw-image.ts";
import { loadComponents, readPipelineSnapshot, resolveLora, resolveTextEncoderGguf } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { LoraAdapters } from "../../loaders/lora-adapters.ts";
import type { ComputeDtype } from "../../quantizers/quantization.ts";
import { float32ArrayToFloat16Bits } from "../../utils/dtypes/float.ts";
import { readWanLora, type WanLoraAdapter } from "./wan-lora.ts";
import { readComponentWeights } from "../../loaders/component-weights.ts";
import { destroyGgufWeights, type GgufWeights } from "../../loaders/gguf-weights.ts";
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { UniPCMultistepScheduler, type UniPCMultistepConfig } from "../../schedulers/scheduling_unipc_multistep.ts";
import { encodeUmt5, loadUmt5Gguf, readUmt5Embeddings } from "../../models/wan/umt5-encoder.ts";
import {
  WanTransformer,
  loadWanTransformerWeights,
  wanStepLinear,
  wanTransformerWeightShapes,
  type WanTransformerLora,
} from "../../models/wan/wan-transformer.ts";
import { WanVaeDecoder, wanVaeDecoderWeightShapes } from "../../models/wan/wan-vae.ts";
import { loadVaeKernels } from "../../models/autoencoders/vae-layers.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";
import { WanTransformer3DModel, UMT5EncoderModel, AutoencoderKLWan } from "../../models/wan/wan-components.ts";

/** The keyword arguments of Diffusers' `WanPipeline.__call__` that this pipeline takes. */
export interface WanPipelineCallOptions extends DenoisingOptions<WanPipeline> {
  prompt: string;
  /** What the unconditional pass is conditioned on; default `""`. Ignored when `guidance_scale <= 1`. */
  negative_prompt?: string;
  /** Default 480 x 832; multiples of 16. */
  height?: number;
  width?: number;
  /** Default 81. As in Diffusers, a count `n` that is not one more than a multiple of the VAE's
   *  temporal factor (4) becomes `floor(n / 4) * 4 + 1`. */
  num_frames?: number;
  /** Default 50. */
  num_inference_steps?: number;
  /** Default 5; above 1, each step also runs the unconditional pass. */
  guidance_scale?: number;
  num_videos_per_prompt?: 1;
  generator?: Generator;
  /** `[channels, latent frames, height / 8, width / 8]`, overriding the generator's noise. */
  latents?: Float32Array;
  /** `"pil"` (default) returns each video's frames as images; `"latent"` the final latents. */
  output_type?: "pil" | "latent";
  /** Default 512: the prompt is truncated to it, and the denoiser attends to that many rows. */
  max_sequence_length?: number;
  /** As in Diffusers, `scale` multiplies every active LoRA adapter for this call. */
  attention_kwargs?: { scale?: number };
}

/** Diffusers' `WanPipelineOutput`: `frames[0]` is the video's frames in order. */
export interface WanPipelineOutput<TFrames = RawImage[][]> {
  frames: TFrames;
}

/** How a call's output is typed: latents for `output_type: "latent"`, frames otherwise. */
export interface WanPipeline {
  (options: WanPipelineCallOptions & { output_type: "latent" }): Promise<WanPipelineOutput<Float32Array>>;
  (options: WanPipelineCallOptions & { output_type?: "pil" }): Promise<WanPipelineOutput>;
}

export type WanComponents = Pick<WanPipeline, "transformer" | "text_encoder" | "vae" | "scheduler">;

/**
 * Diffusers' `WanPipeline`:
 *
 *   const pipe = await WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
 *   const { frames } = await pipe({ prompt, generator: new Generator().manual_seed(0) });
 *   await frames[0][0].save("frame-0.png");
 *
 * Each component's weights stream onto the GPU the first time a call needs it and stay there;
 * see `enable_model_cpu_offload`.
 */
export class WanPipeline extends StreamedPipeline<[WanPipelineCallOptions], Promise<WanPipelineOutput<RawImage[][] | Float32Array>>, "text_encoder" | "transformer" | "vae"> {
  readonly transformer: WanTransformer3DModel;
  readonly text_encoder: UMT5EncoderModel;
  readonly vae: AutoencoderKLWan;
  readonly tokenizer: Tokenizer;
  scheduler: UniPCMultistepScheduler;
  readonly #textContext = this.componentContext("text_encoder");
  readonly #residentText = this.residentWeights<GgufWeights<KernelGpuTensor>>("text_encoder", destroyGgufWeights);
  readonly #residentTransformer = this.component("transformer", (context, reads) => {
    const { source, config, dtype } = this.transformer;
    return readComponentWeights({ ...source, reads }, "transformer", files => loadWanTransformerWeights(context, files, config, dtype));
  });
  readonly #residentVae = this.component("vae", (context, reads) =>
    readComponentWeights({ ...this.vae.source, reads }, "vae", files => loadVaeKernels(context, files, wanVaeDecoderWeightShapes(this.vae.config))));
  readonly #lora = new LoraAdapters<WanLoraAdapter>();

  private constructor(components: WanComponents & { tokenizer: Tokenizer }, load: StreamedLoadOptions) {
    super(load);
    this.transformer = components.transformer;
    this.text_encoder = components.text_encoder;
    this.vae = components.vae;
    this.tokenizer = components.tokenizer;
    this.scheduler = components.scheduler;
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(pretrained_model_name_or_path, "WanPipeline", options);
  }

  /**
   * A supported Hub repository loads the pinned `fp16` denoiser and a UMT5 GGUF text encoder.
   * `text_encoder_gguf_file` defaults to the first supported file. For a snapshot URL,
   * select the denoiser with `variant` and supply a `text_encoder`. Supplied components
   * replace their counterparts in the snapshot.
   *
   *   const text_encoder = await UMT5EncoderModel.from_pretrained(snapshot, { gguf_file });
   *   const pipe = await WanPipeline.from_pretrained(snapshot, { text_encoder, variant: "fp16" });
   *
   * Weights stream during generation, when `progress_callback` reports loading progress
   * and `signal` can cancel reads.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: StreamedLoadOptions & Partial<WanComponents> & {
    /** For a repo id: which supported UMT5 GGUF the text encoder reads. Not in Diffusers. */
    text_encoder_gguf_file?: string;
    /** A snapshot's denoiser variant, e.g. `"fp16"`. A Hub repo ID selects its pinned denoiser. */
    variant?: string;
    /** Diffusers' `dtype` (`torch_dtype`): `"float16"` or `"bfloat16"` runs the denoiser's linear
     *  layers and attention in float16 (WebGPU lacks bfloat16 arithmetic), whatever the checkpoint
     *  was saved in. Default `"float32"`. */
    dtype?: ComputeDtype;
  } = {}): Promise<WanPipeline> {
    const { root, repoId, entry, textEncoderGguf, readTokenizer, readSchedulerConfig } = await readPipelineSnapshot<UniPCMultistepConfig>(
      pretrained_model_name_or_path, "WanPipeline", options);
    const gguf_file = options.text_encoder ? undefined : await resolveTextEncoderGguf(textEncoderGguf);
    const components = await loadComponents({
      transformer: options.transformer ?? (entry?.transformer ? WanTransformer3DModel.from_pretrained(repoId!, { ...entry.transformer, dtype: options.dtype })
        : WanTransformer3DModel.from_pretrained(root, { variant: options.variant, dtype: options.dtype })),
      text_encoder: options.text_encoder ?? UMT5EncoderModel.from_pretrained(root, { gguf_file }),
      vae: options.vae ?? AutoencoderKLWan.from_pretrained(root),
      tokenizer: readTokenizer(),
      scheduler: options.scheduler ?? readSchedulerConfig().then(UniPCMultistepScheduler.from_config),
    }, options.signal);
    const pipe = await new WanPipeline(components, options).attach();
    if (components.transformer.dtype === "float16" && !pipe.device.features.has("shader-f16")) {
      await pipe.dispose();
      throw new Error('dtype "float16" needs a device with the shader-f16 feature');
    }
    return pipe;
  }

  /**
   * Pass a supported Hub repo ID, a `.safetensors` URL, or a snapshot URL
   * holding `weight_name`, by default `pytorch_lora_weights.safetensors` (a supported repo id's first
   * adapter file). The adapter is named `adapter_name`, by default `default_<n>`, and becomes the only
   * active adapter, at weight 1. Adapters stay unfused: each adapted linear of the denoiser adds its
   * low-rank update.
   */
  load_lora_weights(path: string, options: { weight_name?: string; adapter_name?: string; revision?: string } = {}): Promise<void> {
    return this.#lora.load(options.adapter_name, async () => {
      const location = await resolveLora(path, "WanPipeline", options);
      return this.stream("lora", (reads) => readWanLora(location, wanTransformerWeightShapes(this.transformer.config), reads));
    });
  }

  /** Diffusers' `set_adapters`: activate these adapters, each at its weight (default 1). */
  set_adapters(adapter_names: string | readonly string[], adapter_weights?: number | readonly number[]): void { this.#lora.set(adapter_names, adapter_weights); }

  /** Diffusers' `unload_lora_weights`: drop every adapter. */
  unload_lora_weights(): void { this.#lora.unload(); }

  /** The active adapters' layers on the device, each in the precision its linear computes in, scaled by `callScale`. */
  #uploadLora(context: KernelContext, callScale: number, tensors: KernelGpuTensor[]): WanTransformerLora {
    const lora: Record<string, WanTransformerLora[string][number][]> = {};
    const upload = (half: boolean, shape: number[], data: Float32Array): KernelGpuTensor => {
      const tensor = context.constant(half ? { shape, dtype: "float16", data: float32ArrayToFloat16Bits(data) } : { shape, data });
      tensors.push(tensor);
      return tensor;
    };
    for (const { adapter, weight: adapterWeight } of this.#lora.active) {
      const weight = adapterWeight * callScale;
      for (const [module, { down, up, rank, scale }] of adapter.layers) {
        const half = this.transformer.dtype === "float16" && wanStepLinear(`${module}.weight`), bias = adapter.biases.get(module);
        (lora[module] ??= []).push({ down: upload(half, [rank, down.length / rank], down), up: upload(half, [up.length / rank, rank], up),
          ...(bias ? { bias: upload(half, [bias.length], bias) } : {}), scale: scale * weight, biasScale: weight });
      }
    }
    return lora;
  }

  /** The prompt's tokens as Wan prepares them: whitespace runs collapsed to one space and trimmed
   *  (Diffusers' `prompt_clean`, without its HTML-entity and `ftfy` repairs), truncated to `maxLength` keeping the end token. */
  async #tokenize(prompt: string, maxLength: number): Promise<Uint32Array> {
    const { ids } = await this.tokenizer.encode(prompt.replace(/\s+/g, " ").trim());
    return Uint32Array.from(ids.length > maxLength ? [...ids.slice(0, maxLength - 1), ids.at(-1)!] : ids);
  }

  /**
   * Diffusers' `encode_prompt`: each prompt's UMT5 states as `[max_sequence_length, d_model]`,
   * the rows after its tokens zero. `negative_prompt` (default `""`) is encoded when
   * `do_classifier_free_guidance` (default true).
   */
  async encode_prompt(prompt: string, negative_prompt?: string, options: { do_classifier_free_guidance?: boolean; max_sequence_length?: number } = {}):
  Promise<{ prompt_embeds: Float32Array; negative_prompt_embeds?: Float32Array }> {
    const { do_classifier_free_guidance = true, max_sequence_length = 512 } = options;
    if (!Number.isInteger(max_sequence_length) || max_sequence_length <= 0) throw new Error("max_sequence_length must be a positive integer");
    const c = this.text_encoder.config, gguf = this.text_encoder.source.gguf_file;
    const prompts = await Promise.all([prompt, ...(do_classifier_free_guidance ? [negative_prompt ?? ""] : [])]
      .map((text) => this.#tokenize(text, max_sequence_length)));
    const encode = async (reads?: ReadCounter): Promise<Float32Array[]> => {
      const rows = await readUmt5Embeddings(gguf, c, prompts, reads);
      const context = await this.#textContext.use();
      const weights = await this.#residentText.use(() => loadUmt5Gguf(context, gguf, c, reads));
      const out: Float32Array[] = [];
      for (const embeddings of rows) {
        const padded = new Float32Array(max_sequence_length * c.d_model);
        padded.set(await encodeUmt5(context, c, weights, embeddings));
        out.push(padded);
      }
      return out;
    };
    try {
      const [prompt_embeds, negative_prompt_embeds] = await (this.#residentText.loaded ? encode() : this.stream("text_encoder", encode));
      return { prompt_embeds: prompt_embeds!, negative_prompt_embeds };
    } finally {
      this.#textContext.done();
      this.#residentText.done();
    }
  }

  async _call(options: WanPipelineCallOptions): Promise<WanPipelineOutput<RawImage[][] | Float32Array>> {
    const { prompt, negative_prompt, height = 480, width = 832, num_inference_steps = 50, guidance_scale = 5, latents: inputLatents,
      output_type = "pil", max_sequence_length = 512, attention_kwargs, signal } = options;
    signal?.throwIfAborted();
    const c = this.transformer.config, vae = this.vae.config;
    if (!Number.isInteger(height) || !Number.isInteger(width) || height <= 0 || width <= 0 || height % 16 || width % 16) {
      throw new Error(`\`height\` and \`width\` have to be divisible by 16 but are ${height} and ${width}.`);
    }
    if (!Number.isFinite(guidance_scale)) throw new Error("guidance_scale must be finite");
    const loraScale = attention_kwargs?.scale ?? 1;
    if (c.in_channels !== vae.z_dim || c.out_channels !== vae.z_dim || vae.latents_mean.length !== vae.z_dim || vae.latents_std.length !== vae.z_dim) {
      throw new Error("Wan transformer/VAE channel configuration mismatch");
    }
    // Wan 2.1's VAE: 8x in space; in time one frame, then 4 per latent frame.
    const temporal = 2 ** vae.temperal_downsample.filter(Boolean).length, spatial = 2 ** vae.temperal_downsample.length;
    const requested = options.num_frames ?? 81;
    if (!Number.isInteger(requested) || requested <= 0) throw new Error("num_frames must be a positive integer");
    const latentFrames = Math.floor((requested % temporal === 1 ? requested - 1 : requested) / temporal) + 1;
    const latentH = height / spatial, latentW = width / spatial;
    const count = c.in_channels * latentFrames * latentH * latentW;
    if (inputLatents && inputLatents.length !== count) throw new Error(`latents must hold ${c.in_channels} x ${latentFrames} x ${latentH} x ${latentW} values`);
    const guided = guidance_scale > 1;

    this.stage(options, "text_encoder");
    const { prompt_embeds, negative_prompt_embeds } = await this.encode_prompt(prompt, negative_prompt,
      { do_classifier_free_guidance: guided, max_sequence_length });

    // As in Diffusers, the call sets its schedule on `pipe.scheduler`, where a step callback reads it.
    const schedule = this.scheduler;
    schedule.setTimesteps({ numInferenceSteps: num_inference_steps });
    const timesteps = schedule.timesteps!;
    const noise = inputLatents ? Float32Array.from(inputLatents) : resolveGenerator(options.generator).randn(count);

    this.stage(options, "transformer");
    const latents = await this.#residentTransformer.run(async (weights, context) => {
      const tensors: KernelGpuTensor[] = [];
      try {
        const lora = this.#uploadLora(context, loraScale, tensors);
        const denoiser = new WanTransformer(context, c, weights, latentFrames, latentH, latentW,
          { threshold: this.transformer._cache_config?.threshold, lora });
        try {
          await denoiser.prepare(negative_prompt_embeds ? [prompt_embeds, negative_prompt_embeds] : [prompt_embeds], timesteps);
          return await denoise(this, options, schedule, noise, async (sample, timestep) => {
            const predicted = await denoiser.forward(sample, timestep, 0);
            if (negative_prompt_embeds) {
              const unconditional = await denoiser.forward(sample, timestep, 1);
              for (let i = 0; i < count; ++i) predicted[i] = unconditional[i]! + Math.fround(guidance_scale * Math.fround(predicted[i]! - unconditional[i]!));
            }
            return predicted;
          });
        } finally {
          denoiser.dispose();
        }
      } finally {
        for (const tensor of tensors) tensor.destroy();
      }
    });
    if (output_type === "latent") return { frames: latents };

    this.stage(options, "vae");
    return this.#residentVae.run(async kernels => {
      const decoder = new WanVaeDecoder(kernels, vae, latentH, latentW);
      try {
        const plane = latentH * latentW, pixels = height * width, frames: RawImage[] = [];
        for (let frame = 0; frame < latentFrames; ++frame) {
          signal?.throwIfAborted();
          // `latents / (1 / latents_std) + latents_mean`, in float32 as Diffusers computes it.
          const latent = new Float32Array(c.in_channels * plane);
          for (let channel = 0; channel < c.in_channels; ++channel) {
            const inverse = Math.fround(1 / vae.latents_std[channel]!), mean = vae.latents_mean[channel]!;
            const from = (channel * latentFrames + frame) * plane;
            for (let i = 0; i < plane; ++i) latent[channel * plane + i] = Math.fround(latents[from + i]! / inverse) + mean;
          }
          const video = await decoder.decodeNext(latent), decoded = video.length / (3 * pixels);
          for (let f = 0; f < decoded; ++f) {
            const rgb = new Uint8ClampedArray(pixels * 3);
            for (let channel = 0; channel < 3; ++channel) {
              const from = (channel * decoded + f) * pixels;
              for (let i = 0; i < pixels; ++i) rgb[i * 3 + channel] = (Math.min(1, Math.max(-1, video[from + i]!)) + 1) * 127.5;
            }
            frames.push(new RawImage(rgb, width, height, 3));
          }
        }
        return { frames: [frames] };
      } finally {
        decoder.dispose();
      }
    });
  }
}
