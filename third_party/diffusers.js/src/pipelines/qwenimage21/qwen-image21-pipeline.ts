/** Qwen-Image 2.1 text-to-image and image editing, with the API of Diffusers' `QwenImage21Pipeline`. */
import { compileGraph, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { roundToBf16 } from "../../utils/math/torch-rng.ts";
import { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { AutoencoderTiny, AutoencoderTinyCoder } from "../../models/autoencoders/autoencoder-tiny.ts";
import { replacedLatents, type DenoisingOptions } from "../callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import { packTokens, resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawImage, type ImageLike } from "../../utils/raw-image.ts";
import { AutoencoderKLQwenImage21, QwenImage21Transformer2DModel } from "../../models/qwenimage21/qwen-image21-components.ts";
import { loadComponents, readPipelineSnapshot, repoFile, resolveRepo, resolveLora, resolveTextEncoderGguf } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { GGUFQuantizationConfig } from "../../quantizers/quantization.ts";
import { LoraAdapters } from "../../loaders/lora-adapters.ts";
import { ResidentLayerGroups } from "../../loaders/resident-weights.ts";
import { readQwen3TextEmbeddings } from "../../models/text_encoders/qwen3.ts";
import {
  encodeQwen3VLTextStreamed, qwen3VLMropePositions, Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLTextEncoder,
  type Qwen3VLTextConfig, type Qwen3VLTextPrompt,
} from "../../models/text_encoders/qwen3_vl.ts";
import { QwenImage21Transformer } from "../../models/qwenimage21/qwen-image21-transformer.ts";
import { PrefixCache } from "../../hooks/prefix_cache.ts";
import { readLora, uploadLora, type LoraAdapter } from "../../loaders/lora-weights.ts";
import { QWEN_IMAGE21_CONDITIONING_WEIGHTS, qwenImage21TransformerWeightShapes } from "../../models/qwenimage21/qwen-image21-transformer-config.ts";
import { QwenImage21VaeDecoder } from "../../models/qwenimage21/qwen-image21-vae.ts";
import { loadVaeKernels, type VaeKernels } from "../../models/autoencoders/vae-layers.ts";
import { QwenImage21VaeEncoder } from "../../models/qwenimage21/qwen-image21-vae-encoder.ts";
import { qwenImage21VaeDecoderWeightShapes, qwenImage21VaeEncoderWeightShapes, type QwenImage21VaeConfig } from "../../models/qwenimage21/qwen-image21-vae-config.ts";
import {
  qwenImage21ConditionSize, qwenImage21VaePixels, qwenImage21VisionPixels, resizeQwenImage21Rgba,
  type QwenImage21ImageInput,
} from "../../models/qwenimage21/qwen-image21-image.ts";
import { prepareQwenImage21ConditionPixels } from "../../models/qwenimage21/qwen-image21-image-kernels.ts";
import {
  loadQwenImage21VisionEncoder, qwenImage21VisionConfig,
  type QwenImage21VisionConfig, type QwenImage21VisionEncoding,
} from "../../models/qwenimage21/qwen-image21-vision.ts";
import { tokenizeQwenImage21Prompt, type QwenImage21TokenizedPrompt } from "./qwen-image21-prompt.ts";
import { makeQwenImage21Schedule } from "./qwen-image21-scheduler.ts";
import { readComponentWeights } from "../../loaders/component-weights.ts";
import { loadQwenKernelGguf, readQwenImage21GgufEmbeddings } from "../../models/qwenimage21/qwen-image21-gguf.ts";
import { destroyGgufWeights, type GgufWeights } from "../../loaders/gguf-weights.ts";
import type { ReadCounter } from "../../utils/io/counted-reads.ts";

/** Text-encoder layers per streamed group; two groups are resident at a time. One
 *  layer keeps the text phase small enough to overlap the denoiser's upload. */
const QWEN_IMAGE21_TEXT_LAYERS_PER_GROUP = 1;

/** The keyword arguments of Diffusers' `QwenImage21Pipeline.__call__` that this pipeline takes. */
export interface QwenImage21PipelineCallOptions extends DenoisingOptions<QwenImage21Pipeline> {
  prompt: string;
  /** Condition image(s) to edit or compose from, referred to as "Picture 1", "Picture 2", ...
   *  in the prompt. A RawImage, ImageData or any 8-bit image with 3 or 4 channels. Not in
   *  Diffusers: a call with the last call's images (and output_resolution and VAE) reuses their
   *  encodings and the text encoder's keys and values for them, which no prompt text changes,
   *  and with the same LoRA state the denoiser's too. */
  image?: ImageLike | readonly ImageLike[];
  negative_prompt?: string;
  true_cfg_scale?: number;
  height?: number;
  width?: number;
  /** Ignored when the checkpoint saves `sample_sigmas` (Turbo); pass `sigmas` to override that schedule. */
  num_inference_steps?: number;
  sigmas?: readonly number[];
  num_images_per_prompt?: 1;
  /** `new Generator().manual_seed(0)` reproduces Diffusers with `torch.Generator().manual_seed(0)`;
   *  `new Generator("mps")` reproduces Diffusers' BF16 pipeline seeded on Apple's MPS backend. */
  generator?: Generator;
  /** Packed [latentHeight * latentWidth, latentChannels], matching Diffusers. */
  latents?: Float32Array;
  output_type?: "pil" | "latent";
  /** As in Diffusers, `scale` multiplies every active LoRA adapter for this call. */
  attention_kwargs?: { scale?: number };
  /** Side length of the square whose area condition images are resized to, and which
   *  sets the output size when `height`/`width` are omitted (default 1024). */
  output_resolution?: number;
}

export interface QwenImagePipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

/** How a call's output is typed: latents for `output_type: "latent"`, images otherwise. */
export interface QwenImage21Pipeline {
  (options: QwenImage21PipelineCallOptions & { output_type: "latent" }): Promise<QwenImagePipelineOutput<Float32Array>>;
  (options: QwenImage21PipelineCallOptions & { output_type?: "pil" }): Promise<QwenImagePipelineOutput>;
}

/** One image's grid in the shared, token-major condition tensor. */
type ConditionGrid = { height: number; width: number };

/** The picture cache and each active edit hold one reference. Replacing the cache can
 * release its reference while another prompt is still consuming the same GPU features. */
class QwenImage21Conditions {
  readonly vision: QwenImage21VisionEncoding<GPUBuffer>[] = [];
  readonly textPrefix = new PrefixCache();
  readonly imagePrefix = new PrefixCache();
  imagePrefixKey = "";
  #text: { prompts: readonly QwenImage21TokenizedPrompt[]; buffer: GPUBuffer } | undefined;
  #references = 1;
  readonly grids: readonly ConditionGrid[];
  readonly packedLatents: KernelGpuTensor;

  constructor(context: KernelContext, grids: readonly ConditionGrid[], channels: number) {
    this.grids = grids;
    const rows = grids.reduce((total, { height, width }) => total + height * width, 0);
    this.packedLatents = context.zeros({ dtype: "float32", shape: [rows, channels] });
  }

  /** The last edit's completed text outputs, one packed snapshot independent of component offload. */
  reuseText(device: GPUDevice, prompts: readonly QwenImage21TokenizedPrompt[], outputs: readonly KernelGpuTensor[]): boolean {
    const saved = this.#text;
    if (!saved || saved.prompts.length !== prompts.length || !prompts.every(({ inputIds, dropIndex }, i) => {
      const previous = saved.prompts[i];
      return previous.dropIndex === dropIndex && previous.inputIds.length === inputIds.length
        && inputIds.every((id, row) => id === previous.inputIds[row]);
    })) return false;
    const encoder = device.createCommandEncoder();
    let offset = 0;
    for (const tensor of outputs) {
      encoder.copyBufferToBuffer(saved.buffer, offset, tensor.buffer, tensor.byteOffset, tensor.byteLength);
      offset += tensor.byteLength;
    }
    device.queue.submit([encoder.finish()]);
    return true;
  }

  rememberText(device: GPUDevice, prompts: readonly QwenImage21TokenizedPrompt[], outputs: readonly KernelGpuTensor[]): void {
    const size = outputs.reduce((total, tensor) => total + tensor.byteLength, 0);
    if (size > device.limits.maxBufferSize) return;
    const buffer = device.createBuffer({ size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    try {
      const encoder = device.createCommandEncoder();
      let offset = 0;
      for (const tensor of outputs) {
        encoder.copyBufferToBuffer(tensor.buffer, tensor.byteOffset, buffer, offset, tensor.byteLength);
        offset += tensor.byteLength;
      }
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      buffer.destroy();
      throw error;
    }
    this.#text?.buffer.destroy();
    this.#text = { prompts, buffer };
  }

  /** The pipeline cache is the sole owner, so a new edit can replace either prefix. */
  get idle(): boolean { return this.#references === 1; }

  retain(): this {
    ++this.#references;
    return this;
  }

  release(): void {
    if (--this.#references) return;
    for (const image of this.vision) {
      image.features.destroy();
      for (const buffer of image.deepstack) buffer.destroy();
    }
    this.#text?.buffer.destroy();
    this.packedLatents.destroy();
    this.textPrefix.release();
    this.imagePrefix.release();
  }
}

/** Qwen-Image's latents are 16x: a tiny autoencoder must be one of the 16x ones. */
function tinyAt16x<T extends AutoencoderKLQwenImage21 | AutoencoderTiny>(vae: T): T {
  if (vae instanceof AutoencoderTiny && vae.config.scale_factor_spatial !== 16) throw new Error("vae must be a 16x AutoencoderTiny such as TAEQI2.1");
  return vae;
}

export type QwenImage21Components = Pick<QwenImage21Pipeline, "transformer" | "text_encoder" | "processor" | "vae" | "scheduler">;

/**
 * Diffusers' `QwenImage21Pipeline`. Load it with `from_pretrained`, then call it:
 *
 *   const pipe = await QwenImage21Pipeline.from_pretrained(snapshot);
 *   const { images } = await pipe({ prompt, generator: new Generator().manual_seed(0) });
 *   await images[0].save("image.png");
 *
 * Each component's weights stream onto the GPU the first time a call needs it (the denoiser
 * uploading while the prompt encodes) and stay there; see `enable_model_cpu_offload`.
 */
export class QwenImage21Pipeline extends StreamedPipeline<[QwenImage21PipelineCallOptions], Promise<QwenImagePipelineOutput<RawImage[] | Float32Array>>, "text_encoder" | "transformer" | "vae"> {
  readonly transformer: QwenImage21Transformer2DModel;
  readonly text_encoder: Qwen3VLForConditionalGeneration;
  #vae: AutoencoderKLQwenImage21 | AutoencoderTiny;
  readonly processor: Qwen3VLProcessor;
  #scheduler: FlowMatchEulerDiscreteScheduler;
  /** The text encoder's vision tower, for condition images. */
  readonly #vision: { config: QwenImage21VisionConfig; imageTokenId: number } | undefined;
  readonly #sampleSigmas: readonly number[] | undefined;
  readonly #lora = new LoraAdapters<LoraAdapter>();
  // The snapshot's denoiser loads as GGUF-shaped weights with no quantized tensors.
  readonly #transformerContext = this.componentContext("transformer");
  readonly #residentTransformer = this.residentWeights<GgufWeights<KernelGpuTensor>>("transformer", destroyGgufWeights);
  readonly #textContext = this.componentContext("text_encoder");
  readonly #residentTextLayers = this.resident("text_encoder", new ResidentLayerGroups<KernelGpuTensor>());
  readonly #residentTextGguf = this.residentWeights<GgufWeights<KernelGpuTensor>>("text_encoder", destroyGgufWeights);
  readonly #residentVae = this.residentWeights<VaeKernels>("vae", vae => vae.context.destroy());
  readonly #residentVaeEncoder = this.residentWeights<VaeKernels>("vae", vae => vae.context.destroy());
  // A tiny autoencoder (as the VAE, or previewing steps) with its compiled graphs, by file.
  readonly #residentTiny = this.residentWeights<AutoencoderTinyCoder>("vae", coder => coder.dispose());
  #tinyFile = "";
  readonly #residentVision = this.component("text_encoder", (context, reads) =>
    readComponentWeights({ ...this.text_encoder.source, reads }, "text_encoder", source =>
      loadQwenImage21VisionEncoder(context, source, this.#vision!.config)), tower => tower.dispose());
  /** Repeated edits reuse the last images' VAE latents, GPU vision features and recorded
   * prefixes. Each active edit keeps its own reference when the cache is replaced. */
  #pictures: { images: QwenImage21ImageInput[]; resolution: number; vae: AutoencoderKLQwenImage21 | AutoencoderTiny;
    conditions: QwenImage21Conditions } | undefined;
  #pictureGeneration = 0;

  private constructor(components: QwenImage21Components & {
    sampleSigmas: readonly number[] | undefined;
    vision: { config: QwenImage21VisionConfig; imageTokenId: number } | undefined;
  }, load: StreamedLoadOptions) {
    super(load);
    this.resident("text_encoder", { release: () => this.#pictures?.conditions.textPrefix.release() });
    this.resident("transformer", { release: () => this.#pictures?.conditions.imagePrefix.release() });
    this.processor = components.processor;
    this.transformer = components.transformer;
    this.text_encoder = components.text_encoder;
    this.#vae = tinyAt16x(components.vae);
    this.#scheduler = components.scheduler;
    this.#sampleSigmas = components.sampleSigmas;
    this.#vision = components.vision;
  }

  /** The image autoencoder. Not in Diffusers for this pipeline: assign a 16x `AutoencoderTiny` (TAEQI2.1)
   *  to decode, and encode condition images, with it instead: much faster, slightly less faithful. */
  get vae(): AutoencoderKLQwenImage21 | AutoencoderTiny { return this.#vae; }
  set vae(vae: AutoencoderKLQwenImage21 | AutoencoderTiny) {
    if (tinyAt16x(vae) === this.#vae) return;
    this.#residentVae.release();
    this.#residentVaeEncoder.release();
    this.#vae = vae;
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string; gguf_file?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(pretrained_model_name_or_path, "QwenImage21Pipeline", options);
  }

  /**
   * Diffusers' `QwenImage21Pipeline.from_pretrained`: a supported repo id, or a Diffusers snapshot
   * by URL. A GGUF repo id loads its denoiser from `gguf_file` (default: the
   * repo's first supported file), its text encoder's language model from a Qwen3-VL-8B GGUF
   * (`text_encoder_gguf_file`, by default the first the registry lists, from unsloth's or Qwen's
   * repo; null reads the base snapshot's own), and every other component from its base snapshot. Components
   * passed in replace the snapshot's, e.g. a GGUF denoiser:
   *
   *   const transformer = await QwenImage21Transformer2DModel.from_single_file(gguf, {
   *     config: snapshot, quantization_config: new GGUFQuantizationConfig() });
   *   const pipe = await QwenImage21Pipeline.from_pretrained(snapshot, { transformer });
   *
   * Weights stream during calls, so `progress_callback` reports there, and `signal` stops
   * the pipeline before each component it would stream next.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: StreamedLoadOptions & Partial<QwenImage21Components> & {
    /** For a GGUF repo id: which supported denoiser file to load. */
    gguf_file?: string;
    /** For a GGUF repo id: which supported Qwen3-VL-8B GGUF the text encoder's language model
     *  reads, or null for the base snapshot's BF16 weights. Not in Diffusers. */
    text_encoder_gguf_file?: string | null;
  } = {}): Promise<QwenImage21Pipeline> {
    const { root, repoRoot, entry, gguf, textEncoderGguf, index, readSchedulerConfig } = await readPipelineSnapshot(
      pretrained_model_name_or_path, "QwenImage21Pipeline", options, { tokenizer: false });
    if (gguf && !options.transformer) {
      options = { ...options, transformer: await QwenImage21Transformer2DModel.from_single_file(await repoFile(repoRoot, gguf),
        { config: root, quantization_config: new GGUFQuantizationConfig() }) };
    }
    const textGgufFile = options.text_encoder ? undefined : await resolveTextEncoderGguf(textEncoderGguf);
    const textEncoderOptions = textGgufFile ? { gguf_file: textGgufFile } : {};
    const componentRoot = async (name: "text_encoder" | "vae" | "processor") =>
      entry?.components?.[name] ? resolveRepo(entry.components[name]) : root;
    const components = await loadComponents({
      transformer: options.transformer ?? QwenImage21Transformer2DModel.from_pretrained(root),
      text_encoder: options.text_encoder ?? componentRoot("text_encoder").then(path => Qwen3VLForConditionalGeneration.from_pretrained(path, textEncoderOptions)),
      vae: options.vae ?? componentRoot("vae").then(path => AutoencoderKLQwenImage21.from_pretrained(path)),
      processor: options.processor ?? componentRoot("processor").then(path => Qwen3VLProcessor.from_pretrained(path)),
      scheduler: options.scheduler ?? readSchedulerConfig().then(FlowMatchEulerDiscreteScheduler.from_config),
    }, options.signal);
    // Distilled checkpoints (Turbo) save the schedule they were trained to sample.
    const sampleSigmas: unknown = index.sample_sigmas;
    if (sampleSigmas !== undefined && (!Array.isArray(sampleSigmas) || sampleSigmas.length === 0
      || !sampleSigmas.every((sigma) => typeof sigma === "number" && sigma > 0 && sigma <= 1))) {
      throw new Error("model_index.json sample_sigmas must be a non-empty list of sigmas in (0, 1]");
    }
    const { scheduler, text_encoder, processor } = components;
    makeQwenImage21Schedule(scheduler.config, 256, 1);
    const textConfig = text_encoder.config;
    const imageProcessor = processor.image_processor;
    const vision = textConfig.vision_config && imageProcessor && Number.isInteger(textConfig.image_token_id)
      ? { config: qwenImage21VisionConfig(textConfig.vision_config, imageProcessor.image_mean, imageProcessor.image_std),
        imageTokenId: textConfig.image_token_id as number }
      : undefined;
    if (vision && imageProcessor && (imageProcessor.patch_size !== vision.config.patchSize || imageProcessor.merge_size !== vision.config.spatialMergeSize)) {
      throw new Error("Qwen-Image processor and vision tower disagree on the patch grid");
    }
    return new QwenImage21Pipeline({ ...components, sampleSigmas, vision }, options).attach();
  }

  /** Assign `FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, {...})` to
   *  change the schedule, e.g. `{ use_dynamic_shifting: false, shift: 1, shift_terminal: null }`
   *  to sample explicit `sigmas` exactly as given. */
  get scheduler(): FlowMatchEulerDiscreteScheduler { return this.#scheduler; }
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler) {
    makeQwenImage21Schedule(scheduler.config, 256, 1);
    this.#scheduler = scheduler;
  }

  get #textConfig(): Qwen3VLTextConfig { return this.text_encoder.config.text_config; }

  /** The denoiser's dense and quantized weights, from the snapshot or its GGUF. */
  #loadTransformer(context: KernelContext): Promise<GgufWeights<KernelGpuTensor>> {
    const c = this.transformer.config, source = this.transformer.source;
    return this.stream("transformer", async (reads) => "gguf" in source
      ? loadQwenKernelGguf(context, source.gguf, "transformer", c, reads)
      : { dense: await readComponentWeights({ ...source, reads }, "transformer",
        (weights) => uploadWeights(context, weights, qwenImage21TransformerWeightShapes(c))), quant: {} });
  }

  /**
   * Pass a supported Hub repo ID, a `.safetensors` URL, or a
   * snapshot URL holding `weight_name`, by default `pytorch_lora_weights.safetensors`. The
   * adapter is named `adapter_name`, by default `default_<n>`, and becomes the only active
   * adapter, at weight 1. Adapters stay unfused: the denoiser adds each adapted projection's
   * low-rank update in f32.
   */
  async load_lora_weights(path: string, options: { weight_name?: string; adapter_name?: string; revision?: string } = {}): Promise<void> {
    await this.#lora.load(options.adapter_name, async () => {
      const location = await resolveLora(path, "QwenImage21Pipeline", options);
      return this.stream("lora", (reads) => readLora(location, qwenImage21TransformerWeightShapes(this.transformer.config), reads));
    });
    // The name may be one deleted before, so the image prefix it adapted no longer applies.
    this.#pictures?.conditions.imagePrefix.release();
  }

  /** Diffusers' `set_adapters`: activate these adapters, each at its weight (default 1). */
  set_adapters(adapterNames: string | readonly string[], adapterWeights?: number | readonly number[]): void {
    this.#lora.set(adapterNames, adapterWeights);
  }

  /** Diffusers' `get_active_adapters`. */
  get_active_adapters(): string[] { return this.#lora.activeEntries.map(({ name }) => name); }

  /** Diffusers' `get_list_adapters`: loaded adapters per component. */
  get_list_adapters(): { transformer: string[] } { return { transformer: this.#lora.allNames }; }

  /** Diffusers' `delete_adapters`. */
  delete_adapters(adapterNames: string | readonly string[]): void { this.#lora.delete(adapterNames); }

  /** Diffusers' `unload_lora_weights`: drop every adapter. */
  unload_lora_weights(): void { this.#lora.unload(); }

  /** Diffusers' `disable_lora` / `enable_lora`: bypass the adapters without unloading them. */
  disable_lora(): void { this.#lora.enabled = false; }
  enable_lora(): void { this.#lora.enabled = true; }

  /** A tiny autoencoder's weights (one small file, both halves) and its graphs, kept for the
   *  next use until another file takes the slot. */
  #useTiny(vae: AutoencoderTiny): Promise<AutoencoderTinyCoder> {
    const file = `${vae.source.root}/${vae.source.file}`;
    if (file !== this.#tinyFile) {
      this.#residentTiny.release();
      this.#tinyFile = file;
    }
    return this.#residentTiny.use(() => this.stream("vae", reads => this.newContext().then(context => AutoencoderTinyCoder.load(context, vae, reads))));
  }

  /** Load F32 or BF16 encoder or decoder weights. For BF16 checkpoints the loader widens
   *  biases and normalization vectors once. The graph widens packed convolution filters on use. */
  #loadVae(vae: AutoencoderKLQwenImage21, part: "encoder" | "decoder"): Promise<VaeKernels> {
    const shapes = part === "encoder" ? qwenImage21VaeEncoderWeightShapes(vae.config) : qwenImage21VaeDecoderWeightShapes(vae.config);
    return this.stream("vae", reads => readComponentWeights({ ...vae.source, reads }, "vae",
      async source => loadVaeKernels(await this.newContext(), source, shapes)));
  }

  /** Resize each condition image for both encoders and reuse the cached encodings when the
   *  images, resolution, and VAE match. */
  async #encodeConditions(images: readonly QwenImage21ImageInput[], resolution: number,
    onProgress: QwenImage21PipelineCallOptions["progress_callback"]): Promise<QwenImage21Conditions> {
    const kept = this.#pictures;
    if (kept?.conditions.idle && kept.resolution === resolution && kept.vae === this.#vae && kept.images.length === images.length
      && images.every((image, i) => sameImage(image, kept.images[i]))) return kept.conditions.retain();
    this.#forgetPictures();
    const generation = this.#pictureGeneration;
    const autoencoder = this.#vae, vae = autoencoder.config, vision = this.#vision!;
    // The caller can edit RGBA data during a progress callback. Key the cache by the pixels we encode.
    const sourceImages = images.map(({ width, height, rgba }) => ({ width, height, rgba: rgba.slice() }));
    const sizes = sourceImages.map((image) => {
      const size = qwenImage21ConditionSize(resolution * resolution, image.width / image.height);
      if (size.width < vae.scale_factor_spatial * 2 || size.height < vae.scale_factor_spatial * 2) {
        throw new Error(`Condition image ${image.width}x${image.height} is too elongated for output_resolution ${resolution}`);
      }
      return size;
    });
    onProgress?.("vae_encoder");
    const grids = sizes.map(({ height, width }) => ({ height: height / vae.scale_factor_spatial, width: width / vae.scale_factor_spatial }));
    const conditions = new QwenImage21Conditions(this.context, grids, vae.z_dim);
    const visionInputs: (QwenImage21ImageInput | KernelGpuTensor)[] = [];
    try {
      const resident = autoencoder instanceof AutoencoderTiny ? this.#residentTiny : this.#residentVaeEncoder;
      try {
        const encoder = autoencoder instanceof AutoencoderTiny ? await this.#useTiny(autoencoder)
          : new QwenImage21VaeEncoder(await this.#residentVaeEncoder.use(() => this.#loadVae(autoencoder, "encoder")), autoencoder.config);
        let elementOffset = 0;
        for (const [i, image] of sourceImages.entries()) {
          const { width, height } = sizes[i];
          const tokens = grids[i].height * grids[i].width;
          const destination = conditions.packedLatents.view({ elementOffset, shape: [tokens, vae.z_dim] });
          const gpu = await prepareQwenImage21ConditionPixels(this.context, image, width, height, vision.config, autoencoder instanceof AutoencoderTiny);
          if (gpu) {
            visionInputs.push(gpu.vision);
            try {
              await encodeConditionLatents(this.context, encoder, gpu.vae, width, height, vae, destination);
            } finally {
              gpu.vae.destroy();
            }
          } else {
            const resized = resizeQwenImage21Rgba(image, width, height);
            visionInputs.push(resized);
            await encodeConditionLatents(this.context, encoder, qwenImage21VaePixels(resized), width, height, vae, destination);
          }
          elementOffset += destination.size;
        }
      } finally {
        resident.done();
      }
      onProgress?.("vision_encoder");
      await this.#residentVision.run(async tower => {
        for (const [i, input] of visionInputs.entries()) {
          const pixels = "rgba" in input ? qwenImage21VisionPixels(input, vision.config.imageMean, vision.config.imageStd) : input;
          conditions.vision.push(await tower.encodeToGpu(pixels, sizes[i].width, sizes[i].height));
        }
      });
      if (generation === this.#pictureGeneration && autoencoder === this.#vae) {
        this.#pictures = { images: sourceImages, resolution, vae: autoencoder, conditions: conditions.retain() };
      }
      return conditions;
    } catch (error) {
      conditions.release();
      throw error;
    } finally {
      for (const input of visionInputs) if (!("rgba" in input)) input.destroy();
    }
  }

  #forgetPictures(): void {
    ++this.#pictureGeneration;
    this.#pictures?.conditions.release();
    this.#pictures = undefined;
  }

  override dispose(): Promise<void> {
    this.#forgetPictures();
    return super.dispose();
  }

  async _call(options: QwenImage21PipelineCallOptions): Promise<QwenImagePipelineOutput<RawImage[] | Float32Array>> {
    const { prompt, negative_prompt, true_cfg_scale = 1, output_resolution = 1024, num_inference_steps = 40, sigmas,
      latents: inputLatents, output_type = "pil", progress_callback: on_progress,
      attention_kwargs, callback_on_step_end, callback_on_step_end_tensor_inputs = [], signal } = options;
    signal?.throwIfAborted();
    const autoencoder = this.#vae, c = this.transformer.config, vae = autoencoder.config;
    const divisor = vae.scale_factor_spatial * 2;
    const images: readonly QwenImage21ImageInput[] = (options.image === undefined ? []
      : Array.isArray(options.image) ? options.image as readonly ImageLike[] : [options.image as ImageLike]).map((input) => {
      const { data, width, height } = RawImage.from(input).rgba();
      return { width, height, rgba: new Uint8Array(data.buffer, data.byteOffset, data.length) };
    });
    if (!Number.isInteger(output_resolution) || output_resolution < divisor) {
      throw new Error(`output_resolution must be an integer of at least ${divisor}`);
    }
    if (images.length && !this.#vision) throw new Error("This snapshot's text encoder has no vision tower for condition images");
    const textGguf = this.text_encoder.source.gguf_file;
    // As in Diffusers, the last condition image's aspect ratio sets the default output size.
    const fitted = images.length
      ? qwenImage21ConditionSize(output_resolution * output_resolution, images.at(-1)!.width / images.at(-1)!.height) : undefined;
    const requestedHeight = options.height ?? fitted?.height ?? output_resolution;
    const requestedWidth = options.width ?? fitted?.width ?? output_resolution;
    if (!Number.isInteger(requestedHeight) || !Number.isInteger(requestedWidth)
      || requestedHeight < divisor || requestedWidth < divisor) {
      throw new Error(`height and width must be integers of at least ${divisor}`);
    }
    const height = Math.floor(requestedHeight / divisor) * divisor;
    const width = Math.floor(requestedWidth / divisor) * divisor;
    if (c.in_channels !== vae.z_dim || c.out_channels !== vae.z_dim || vae.out_channels !== 4) {
      throw new Error("Qwen-Image transformer/VAE channel configuration mismatch");
    }
    if (!Number.isFinite(true_cfg_scale)) throw new Error("true_cfg_scale must be finite");
    const loraScale = attention_kwargs?.scale ?? 1;
    const latentH = height / vae.scale_factor_spatial, latentW = width / vae.scale_factor_spatial;
    const tokens = latentH * latentW, count = tokens * c.in_channels;
    if (inputLatents && inputLatents.length !== count) throw new Error(`latents must hold ${tokens} x ${c.in_channels} values`);
    // As in Diffusers, the call sets its schedule on `pipe.scheduler`, where a step callback reads it.
    const schedule = makeQwenImage21Schedule(this.#scheduler.config, tokens, num_inference_steps, sigmas ?? this.#sampleSigmas, this.#scheduler);
    let latents: Float32Array;
    if (inputLatents) latents = Float32Array.from(inputLatents);
    else {
      // Diffusers draws the noise in the pipeline dtype, so its BF16 pipeline rounds the MPS draw.
      const generator = resolveGenerator(options.generator), noise = generator.randn(count);
      latents = packTokens(generator.device === "mps" ? roundToBf16(noise) : noise, c.in_channels, tokens);
    }

    let conditions: QwenImage21Conditions | undefined;
    let transformerContext: KernelContext;
    let transformerLoad: Promise<GgufWeights<KernelGpuTensor>> | undefined;
    let encoded: QwenImage21TokenizedPrompt, negative: QwenImage21TokenizedPrompt | undefined;
    const promptTensors: KernelGpuTensor[] = [];
    const encodeText = async (reads?: ReadCounter): Promise<void> => {
      const imageSlots = conditions
        ? { imageTokens: conditions.vision.map((vision) => vision.tokens), imageTokenId: this.#vision!.imageTokenId } : undefined;
      encoded = await tokenizeQwenImage21Prompt(this.processor.tokenizer, prompt, imageSlots);
      negative = true_cfg_scale > 1 && negative_prompt !== undefined
        ? await tokenizeQwenImage21Prompt(this.processor.tokenizer, negative_prompt, imageSlots) : undefined;
      const tokenizedPrompts = negative ? [encoded, negative] : [encoded];
      // The denoiser owns these outputs. Both a cached snapshot and the text graph
      // write directly to them before the first step.
      for (const { inputIds, dropIndex } of tokenizedPrompts) {
        promptTensors.push(transformerContext.zeros({ dtype: "float32", shape: [inputIds.length - dropIndex, this.#textConfig.hidden_size] }));
      }
      if (conditions?.reuseText(this.device, tokenizedPrompts, promptTensors)) return;
      const context = await this.#textContext.use();
      const outputs = promptTensors.map(tensor => context.fromGpuBuffer(tensor.buffer, {
        dtype: "float32", shape: tensor.shape, byteOffset: tensor.byteOffset,
      }));
      const files = { ...this.text_encoder.source, reads };
      const inputIds = tokenizedPrompts.map(prompt => prompt.inputIds);
      const [promptRows, negativeRows] = await (textGguf
        ? readQwenImage21GgufEmbeddings(textGguf, this.#textConfig, inputIds, reads)
        : readQwen3TextEmbeddings(files, this.#textConfig, inputIds));
      // Condition images fill their <|image_pad|> rows with vision features, take
      // multimodal positions, and add their deepstack features after the first layers.
      const textPrompt = (tokens: QwenImage21TokenizedPrompt, embeddings: Float32Array): Qwen3VLTextPrompt => {
        if (!conditions) return { inputIds: tokens.inputIds, dropIndex: tokens.dropIndex, embeddings };
        const merge = this.#vision!.config.spatialMergeSize, seq = tokens.inputIds.length;
        const vision = conditions.vision;
        const lastRun = tokens.imageRuns.at(-1)!;
        return {
          inputIds: tokens.inputIds, dropIndex: tokens.dropIndex, embeddings,
          images: tokens.imageRuns.map((run, i) => ({ start: run.start, encoding: vision[i] })),
          prefix: { cache: conditions.textPrefix, rows: lastRun.start + lastRun.tokens },
          positions: qwen3VLMropePositions(seq, tokens.imageRuns.map((run, i) => ({
            start: run.start, gridH: vision[i].grid.gridH / merge, gridW: vision[i].grid.gridW / merge,
          }))),
        };
      };
      const prompts = [textPrompt(encoded, promptRows), ...(negative ? [textPrompt(negative, negativeRows)] : [])];
      if (textGguf) {
        const { dense, quant } = await this.#residentTextGguf.use(() => loadQwenKernelGguf(context, textGguf, "text_encoder", this.#textConfig, reads));
        await new Qwen3VLTextEncoder(context, this.#textConfig, dense, quant)
          .encodeResident(prompts, QWEN_IMAGE21_TEXT_LAYERS_PER_GROUP, { outputs });
      } else {
        // Each layer's weights are read once for every prompt, so layers stream
        // through the device instead of all being resident. That leaves room for
        // the denoiser's weights, which do not depend on the prompt, to upload
        // meanwhile.
        transformerLoad = this.#residentTransformer.use(() => this.#loadTransformer(transformerContext));
        transformerLoad.catch(() => {});
        await encodeQwen3VLTextStreamed(context, files, this.#textConfig, prompts,
          QWEN_IMAGE21_TEXT_LAYERS_PER_GROUP, { outputs }, this.offloads("text_encoder") ? undefined : this.#residentTextLayers);
      }
      conditions?.rememberText(this.device, tokenizedPrompts, promptTensors);
    };
    let transformer: QwenImage21Transformer | undefined, negativeTransformer: QwenImage21Transformer | undefined;
    let decoderSample: KernelGpuTensor;
    let callbackLatents: Float32Array | undefined;
    let sample: KernelGpuTensor | undefined, conditional: KernelGpuTensor | undefined;
    let loraTensors: KernelGpuTensor[] = [];
    try {
      if (images.length) conditions = await this.#encodeConditions(images, output_resolution, on_progress);
      else this.#forgetPictures();
      this.stage(options, "text_encoder");
      const textStreams = this.offloads("text_encoder") || (textGguf ? !this.#residentTextGguf.loaded : this.#residentTextLayers.empty);
      transformerContext = await this.#transformerContext.use();
      try {
        await (textStreams ? this.stream("text_encoder", encodeText) : encodeText());
      } finally {
        if (textGguf) this.#residentTextGguf.done();
      }
      this.stage(options, "transformer");
      const [promptEmbeds, negativeEmbeds] = promptTensors;
      transformerLoad ??= this.#residentTransformer.use(() => this.#loadTransformer(transformerContext));
      const { dense: weights, quant } = await transformerLoad;
      const uploaded = uploadLora(transformerContext, this.#lora.active, loraScale);
      loraTensors = uploaded.tensors;
      // The positive joint graph records this prefix. A new graph shape can select
      // different FP32 reductions even for the same image and LoRA weights.
      if (conditions) {
        const key = JSON.stringify([promptEmbeds.shape[0], latentH, latentW, this.#lora.enabled, loraScale, this.#lora.activeEntries]);
        if (conditions.imagePrefixKey !== key) {
          conditions.imagePrefix.release();
          conditions.imagePrefixKey = key;
        }
      }
      const transformerOptions = { quant, lora: uploaded.lora, imagePrefix: conditions?.imagePrefix };
      // Each condition image's latents replace its slots in the embeddings (after the dropped prefix).
      const conditionImages = (tokens: QwenImage21TokenizedPrompt) => conditions && ({
        packed: conditions.packedLatents,
        placements: conditions.grids.map(({ height, width }, i) => ({ start: tokens.imageRuns[i].start - tokens.dropIndex, height, width })),
      });
      const spec = { dtype: "float32", shape: [tokens, c.in_channels] } as const;
      sample = transformerContext.zeros(spec);
      sample.write(latents);
      if (negativeEmbeds) conditional = transformerContext.zeros(spec);
      const model = transformer = new QwenImage21Transformer(transformerContext, c, weights, promptEmbeds, latentH, latentW, {
        ...transformerOptions,
        images: conditionImages(encoded!),
        sampling: conditional ? { mode: "conditional", sample, prediction: conditional } : { mode: "unguided", sample },
      });
      if (negativeEmbeds && conditional) {
        const scale = new Uint32Array(new Float64Array([true_cfg_scale]).buffer);
        negativeTransformer = new QwenImage21Transformer(transformerContext, c, weights, negativeEmbeds, latentH, latentW, {
          ...transformerOptions,
          images: conditionImages(negative!),
          sampling: { mode: "guided", sample, prediction: conditional, scale },
        });
      }
      const timesteps = schedule.timesteps!, steps = timesteps.length;
      // Conditioning depends on the timestep alone: compute the schedule's once,
      // then, when offloading, free the weights only it reads.
      await transformer.prepareTimesteps(timesteps);
      await negativeTransformer?.prepareTimesteps(timesteps);
      if (this.offloads("transformer") && !("gguf" in this.transformer.source)) {
        for (const name of QWEN_IMAGE21_CONDITIONING_WEIGHTS) {
          weights[name]?.destroy();
          delete weights[name];
        }
      }
      // While a step runs on the GPU, compile what the next needs: the image graph during the joint
      // step (its buffers briefly beside the joint step's, so not when offloading saves memory), a
      // tiny autoencoder's decode during the last.
      const warmImage = steps > 1 && !this.offloads("transformer");
      const warmDecode = output_type !== "latent" && autoencoder instanceof AutoencoderTiny
        ? () => this.#useTiny(autoencoder).then(coder => coder.prepareDecode(latentH, latentW, "decodeRgba8")) : undefined;
      for (let step = 0; step < steps; ++step) {
        signal?.throwIfAborted();
        const timestep = timesteps[step]!, stepSigmas = schedule.sigmas!.subarray(step, step + 2);
        const prepareNext = step === 0 && warmImage;
        const prepareDecode = step === steps - 1 ? warmDecode : undefined;
        await model.step(timestep, stepSigmas, negativeTransformer ? undefined : prepareDecode, prepareNext);
        await negativeTransformer?.step(timestep, stepSigmas, prepareDecode, prepareNext);
        if (callback_on_step_end) {
          const current = callback_on_step_end_tensor_inputs.length ? await sample.read() as Float32Array : undefined;
          const result = await callback_on_step_end(this, step, timestep, current ? { latents: current } : {});
          callbackLatents = replacedLatents(result, count) ?? current;
        }
        on_progress?.("denoise", step + 1, steps);
        if (callbackLatents && step + 1 < steps) sample.write(callbackLatents);
      }
      if (output_type === "latent") return { images: callbackLatents ?? await sample.read() as Float32Array };
      // The decode stage owns the final sample after the transformer has been released.
      decoderSample = sample;
      sample = undefined;
    } finally {
      negativeTransformer?.dispose(); transformer?.dispose();
      conditions?.release();
      conditional?.destroy(); sample?.destroy();
      for (const tensor of promptTensors) tensor.destroy();
      for (const tensor of loraTensors) tensor.destroy();
      if (transformerLoad) this.#residentTransformer.done();
    }
    let planar: KernelGpuTensor | undefined;
    try {
      this.stage(options, "vae");
      if (callbackLatents) decoderSample.write(callbackLatents);
      planar = await unpackResidentLatents(decoderSample, vae);
      return { images: [await this.#decodePlanar(planar, height, width, autoencoder, this.offloads("vae"))] };
    } finally {
      planar?.destroy();
      decoderSample.destroy();
    }
  }

  /**
   * Not in Diffusers (whose older pipelines had a `decode_latents`): packed latents, as
   * `callback_on_step_end` or `output_type: "latent"` gives them, as an image of `height` x
   * `width`. `vae` (default the pipeline's) may be an `AutoencoderTiny` to preview each step while
   * the VAE makes the final image. The decoder stays on the GPU (a tiny one with its graphs
   * compiled, until another is passed) even under offload, so a preview costs only its decode:
   *
   *   const tiny = await AutoencoderTiny.from_pretrained("madebyollin/taeqi2_1");
   *   await pipe({ prompt, height, width, callback_on_step_end_tensor_inputs: ["latents"],
   *     callback_on_step_end: async (pipe, step, t, { latents }) => {
   *       show(await pipe.decode_latents(latents!, { height, width, vae: tiny })); } });
   */
  async decode_latents(latents: Float32Array, { height, width, vae }: {
    height: number; width: number; vae?: AutoencoderTiny;
  }): Promise<RawImage> {
    const decoder = vae ?? this.#vae;
    const c = decoder.config, scale = c.scale_factor_spatial, latentH = height / scale, latentW = width / scale, tokens = latentH * latentW;
    if (!Number.isInteger(latentH) || !Number.isInteger(latentW) || latents.length !== tokens * c.z_dim) {
      throw new Error(`latents must hold (height / ${scale}) x (width / ${scale}) x ${c.z_dim} values`);
    }
    return this.#decodePlanar(unpackAndDenormalize(latents, c, tokens), height, width, decoder, false);
  }

  async #decodePlanar(planar: Float32Array | KernelGpuTensor, height: number, width: number,
    vae: AutoencoderKLQwenImage21 | AutoencoderTiny, offload: boolean): Promise<RawImage> {
    const scale = vae.config.scale_factor_spatial, latentH = height / scale, latentW = width / scale;
    const image = (pixels: Uint8Array) => new RawImage(pixels, width, height, 4);
    if (vae instanceof AutoencoderTiny) {
      try {
        return image(await (await this.#useTiny(vae)).decodeRgba8(planar, latentH, latentW));
      } finally {
        this.#residentTiny.done(offload);
      }
    }
    try {
      const decoder = new QwenImage21VaeDecoder(await this.#residentVae.use(() => this.#loadVae(vae, "decoder")), vae.config, latentH, latentW);
      return image(await decoder.decodeRgba8(planar));
    } finally {
      this.#residentVae.done(offload);
    }
  }
}

/** Normalize the planar posterior mode, then place its token rows in the picture cache. */
async function encodeConditionLatents(context: KernelContext, encoder: QwenImage21VaeEncoder | AutoencoderTinyCoder,
  pixels: Float32Array | KernelGpuTensor, width: number, height: number,
  vae: Pick<QwenImage21VaeConfig, "latents_mean" | "latents_std">, destination: KernelGpuTensor) {
  const [tokens, channels] = destination.shape, shape = [channels, tokens];
  const pack = await pinnedKernel("com.xenova.PackNormalizedLatents");
  const direct = destination.byteOffset % context.device.limits.minStorageBufferOffsetAlignment === 0;
  const graph = await compileGraph({ context, inputs: { mode: { dtype: "float32", shape } } }, (g, { mode }) => {
    const identity = vae.latents_mean.every(v => Object.is(v, 0)) && vae.latents_std.every(v => v === 1);
    const stats = identity ? undefined : {
      shape: [channels, 2], data: Float32Array.from(vae.latents_mean.flatMap((mean, i) => [mean, vae.latents_std[i]])),
    };
    return { packed: g.op(pack, { planarT: mode, statsT: stats }, {
      outputs: direct ? { outT: destination } : undefined,
    }).outT };
  });
  try {
    const consume = (mode: KernelGpuTensor) => {
      const input = context.fromGpuBuffer(mode.buffer, { dtype: "float32", shape, byteOffset: mode.byteOffset });
      graph.run({ mode: input });
      if (!direct) {
        const src = graph.outputs.packed, copy = context.device.createCommandEncoder();
        copy.copyBufferToBuffer(src.buffer, src.byteOffset, destination.buffer, destination.byteOffset, destination.byteLength);
        context.device.queue.submit([copy.finish()]);
      }
    };
    if (pixels instanceof Float32Array) await encoder.withEncodedLatents(pixels, height, width, consume);
    else if (encoder instanceof AutoencoderTinyCoder) await encoder.withEncodedUnitPixels(pixels, height, width, consume);
    else await encoder.withEncodedLatents(pixels, height, width, consume);
  } finally {
    graph.destroy();
  }
}

async function unpackResidentLatents(sample: KernelGpuTensor, c: Pick<QwenImage21VaeConfig, "z_dim" | "latents_mean" | "latents_std">) {
  const { z_dim: channels, latents_mean: means, latents_std: scales } = c;
  if (means.length !== channels || scales.length !== channels) throw new Error("Invalid VAE latent statistics");
  const unpack = await pinnedKernel("com.xenova.UnpackAffineLatents");
  // Preserve checkpoint JSON numbers as binary64, including the low bits of each coefficient.
  if (scales.every(x => x === 1) && means.every(x => Object.is(x, 0))) {
    return (await unpack({ packedT: sample }, { output: "gpu" })).outT;
  }
  const pairs = new Float64Array(2 * channels);
  for (let ch = 0; ch < channels; ++ch) {
    pairs[2 * ch] = scales[ch];
    pairs[2 * ch + 1] = means[ch];
  }
  const affineT = { data: new Uint32Array(pairs.buffer), shape: [channels, 4] };
  return (await unpack({ packedT: sample, affineT }, { output: "gpu" })).outT;
}

function unpackAndDenormalize(values: Float32Array, c: Pick<QwenImage21VaeConfig, "z_dim" | "latents_mean" | "latents_std">, tokens: number): Float32Array {
  if (c.latents_mean.length !== c.z_dim || c.latents_std.length !== c.z_dim) throw new Error("Invalid VAE latent statistics");
  const out = new Float32Array(values.length);
  for (let i = 0; i < tokens; ++i) for (let channel = 0; channel < c.z_dim; ++channel) {
    out[channel * tokens + i] = values[i * c.z_dim + channel] * c.latents_std[channel] + c.latents_mean[channel];
  }
  return out;
}

function sameImage(a: QwenImage21ImageInput, b: QwenImage21ImageInput): boolean {
  if (a.width !== b.width || a.height !== b.height || a.rgba.length !== b.rgba.length) return false;
  for (let i = 0; i < a.rgba.length; ++i) if (a.rgba[i] !== b.rgba[i]) return false;
  return true;
}
