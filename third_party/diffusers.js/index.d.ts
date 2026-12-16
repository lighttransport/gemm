/**
 * Public API of `@huggingface/diffusers`.
 *
 * Image, video and audio generation on WebGPU with the API of Hugging Face Diffusers: load a pipeline
 * with `from_pretrained`, swap its components, and call it with Diffusers' argument names.
 * The supported checkpoints are listed in `SUPPORTED_MODELS`.
 */

// ── random numbers ────────────────────────────────────────────────────────────

export type GeneratorDevice = "cpu" | "mps";

/**
 * `torch.Generator(device)`. A seeded `"cpu"` generator draws exactly PyTorch's CPU stream,
 * so `new Generator().manual_seed(0)` reproduces Diffusers' noise for
 * `torch.Generator().manual_seed(0)`. `"mps"` reproduces the first draw after `manual_seed`
 * on Apple's MPS backend; drawing again before the next `manual_seed` throws.
 */
export declare class Generator {
  constructor(device?: GeneratorDevice);
  readonly device: GeneratorDevice;
  /** Seed the generator (a non-negative safe integer) and restart its stream. Returns the generator. */
  manual_seed(seed: number): this;
  /** Seed from a non-deterministic source and return the seed. */
  seed(): number;
  /** The seed the stream started from. */
  initial_seed(): number;
  /** The next `count` standard-normal values, as `torch.randn(count, generator=...)`. */
  randn(count: number): Float32Array;
}

// ── images ────────────────────────────────────────────────────────────────────

export type ImageChannels = 1 | 3 | 4;

/** 8-bit interleaved pixels: a RawImage, a DOM `ImageData` (4 channels), or a plain object. */
export interface ImageLike {
  readonly data: Uint8Array | Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
  /** Interleaved channels per pixel; 4 when omitted, as in ImageData. */
  readonly channels?: number;
}

/** An 8-bit image, row-major and channel-interleaved, with transformers.js's RawImage fields. */
export declare class RawImage {
  constructor(data: Uint8Array | Uint8ClampedArray, width: number, height: number, channels: ImageChannels);
  readonly data: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
  readonly channels: ImageChannels;
  /** Wrap an ImageLike without copying. */
  static from(image: ImageLike): RawImage;
  /** The same pixels with 4 channels. */
  rgba(): RawImage;
  /** The image as PNG bytes. */
  png(): Uint8Array;
  /** The image as a PNG Blob. */
  toBlob(): Promise<Blob>;
  /** The image drawn on a new canvas. */
  toCanvas(): OffscreenCanvas | HTMLCanvasElement;
  /** Download the image as a PNG named after `path`. */
  save(path: string): Promise<void>;
}

// ── audio ─────────────────────────────────────────────────────────────────────

/** Audio samples in [-1, 1] at `sampling_rate`, with transformers.js's RawAudio fields and methods.
 *  Several channels are interleaved, as RawImage's pixels are; transformers.js's mono audio is `channels: 1`. */
export declare class RawAudio {
  constructor(audio: Float32Array, sampling_rate: number, channels?: number);
  readonly audio: Float32Array;
  readonly sampling_rate: number;
  readonly channels: number;
  /** The samples, as transformers.js's `data`. */
  readonly data: Float32Array;
  /** The audio as a 32-bit float WAV Blob. */
  toBlob(): Blob;
  /** Download the audio as a WAV named after `path`. */
  save(path: string): Promise<void>;
}

/**
 * Diffusers' `export_to_video`: the frames (for example a video pipeline's `frames[0]`) as an
 * H.264 MP4 Blob at `fps` frames a second, default 10 as in Diffusers; Wan 2.1 makes 16 fps
 * video. Every frame must have the first one's size, with an even width and height. Given
 * `output_video_path`, the video also downloads under its file name. Encodes with WebCodecs'
 * `VideoEncoder`, which browsers provide and Node does not.
 */
export declare function export_to_video(video_frames: readonly ImageLike[], output_video_path?: string, fps?: number): Promise<Blob>;

// ── schedulers and quantization ───────────────────────────────────────────────

/** A `FlowMatchEulerDiscreteScheduler` config, as in its `scheduler_config.json`. */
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

/** Diffusers' `FlowMatchEulerDiscreteScheduler`. Missing config entries take Diffusers' defaults
 *  (`num_train_timesteps: 1000`, `shift: 1.0`, `time_shift_type: "exponential"`, all booleans `false`,
 *  `shift_terminal: null`). `stochastic_sampling`, `invert_sigmas` and alternative sigma schedules are refused. */
export declare class FlowMatchEulerDiscreteScheduler {
  constructor(config?: Partial<FlowMatchEulerConfig>);
  readonly config: Readonly<FlowMatchEulerConfig>;
  /** `from_config(config, **kwargs)`: `overrides` replace config entries. */
  static from_config(config?: Partial<FlowMatchEulerConfig>, overrides?: Partial<FlowMatchEulerConfig>): FlowMatchEulerDiscreteScheduler;
  /** As in Diffusers, set by each call: the sigmas it samples, ending with 0. */
  readonly sigmas: Float32Array | null;
  /** The sigmas times `num_train_timesteps`, one per step. */
  readonly timesteps: Float32Array | null;
}

/** A `UniPCMultistepScheduler` config, as in its `scheduler_config.json`. */
export interface UniPCMultistepConfig {
  num_train_timesteps: number;
  solver_order: number;
  prediction_type: string;
  predict_x0: boolean;
  solver_type: string;
  /** Must be true for second-order sampling with a final sigma of zero. */
  lower_order_final: boolean;
  disable_corrector: readonly number[];
  use_flow_sigmas: boolean;
  flow_shift: number;
  final_sigmas_type: string;
  thresholding: boolean;
  use_karras_sigmas: boolean;
  use_exponential_sigmas: boolean;
  use_beta_sigmas: boolean;
  use_dynamic_shifting?: boolean;
  shift_terminal?: number | null;
  solver_p?: unknown;
}

/** Diffusers' `UniPCMultistepScheduler`, as Wan configures it: flow sigmas with a constant
 *  `flow_shift`, a flow prediction, and the `bh2` solver at order 1 or 2. Other configurations are refused. */
export declare class UniPCMultistepScheduler {
  constructor(config: UniPCMultistepConfig);
  readonly config: Readonly<UniPCMultistepConfig>;
  /** `from_config(config, **kwargs)`: `overrides` replace config entries, e.g. `{ flow_shift: 5 }`. */
  static from_config(config: UniPCMultistepConfig, overrides?: Partial<UniPCMultistepConfig>): UniPCMultistepScheduler;
  /** As in Diffusers, set by each call: the sigmas it samples, ending with 0. */
  readonly sigmas: Float32Array | null;
  /** The integer timesteps the denoiser is given, one per step. */
  readonly timesteps: Float32Array | null;
}

/** Diffusers' `dtype` (`torch_dtype`) for pipelines and components that support reduced precision.
 *  WebGPU has no bfloat16 arithmetic, so `"bfloat16"` runs in `"float16"` where supported. */
export type ComputeDtype = "float32" | "float16" | "bfloat16";

/** `FirstBlockCacheConfig(threshold=...)`, for a denoiser's `enable_cache`. Each pass runs the
 *  first block and compares what it added to the tokens with what it added in the last pass that
 *  ran every block (the mean absolute difference, over the mean absolute value of the earlier
 *  one); at or under `threshold` (default 0.05) the other blocks are skipped and what they added
 *  in that pass is added again. A higher threshold skips more and changes the output more. */
export declare class FirstBlockCacheConfig {
  constructor(options?: { threshold?: number });
  readonly threshold: number;
}

/** `GGUFQuantizationConfig(compute_dtype=...)`, for `from_single_file`. Quantized matrix products
 *  accumulate in float32 on WebGPU; other `compute_dtype` values (such as `"bfloat16"`) are accepted
 *  for Diffusers compatibility and ignored. */
export declare class GGUFQuantizationConfig {
  constructor(options?: { compute_dtype?: ComputeDtype });
  readonly quant_method: "gguf";
  readonly compute_dtype: ComputeDtype;
}

// ── progress ──────────────────────────────────────────────────────────────────

/** What the GPU was holding when an event was emitted, when the device counts it. */
export interface GpuResidency {
  readonly liveBytes: number;
  readonly peakBytes: number;
}

/**
 * Not in Diffusers: what `from_pretrained`'s `progress_callback` receives. A component's weights
 * report `"open"` as they start streaming, `"download"` as their bytes arrive, and `"loaded"` once
 * resident; Flux2 Klein also reports `"init"`, tensor counts (`"download"` with `processed`), and
 * the time its setup steps take (`"support-check"` and `"tokenizer"`, with `wallMs`). No pipeline
 * waits for its weights in `from_pretrained`: Flux2 Klein's start streaming there and go on while
 * the first call runs, and every pipeline but Flux2 Klein streams each component's weights during
 * a call, so the callback goes on being called after `from_pretrained` resolves.
 */
export interface LoadProgressEvent {
  phase: "init" | "open" | "download" | "loaded" | "support-check" | "tokenizer";
  /** `text_encoder`, `transformer` or `vae` (and ACE-Step's `condition_encoder`, DreamLite's `unet`); `lora` for `load_lora_weights`. */
  component?: string;
  /** Bytes read so far. */
  loaded?: number;
  /** Total bytes or tensors, when the source knows it. */
  total?: number | null;
  /** Whether those bytes came from a cache rather than the network. */
  fromCache?: boolean;
  /** Tensors materialized so far. */
  processed?: number;
  /** The tensor being materialized. */
  name?: string;
  /** GPU bytes the runtime has allocated, and their high-water mark, when it counts them. */
  gpuLiveBytes?: number;
  gpuPeakBytes?: number;
  /** `"loaded"`: wall time of the component's weight stream; `"support-check"` and
   *  `"tokenizer"`: how long that setup step took. */
  wallMs?: number;
  /** `"loaded"`: of that wall, the time spent unpacking and uploading rather than waiting for bytes. */
  hostMs?: number;
}

export type PipelineStage = "vae_encoder" | "vision_encoder" | "text_encoder" | "condition_encoder" | "transformer" | "unet" | "denoise" | "vae";

/**
 * Not in Diffusers: a call's `progress_callback`, called as each stage starts and after each
 * denoising step as `("denoise", step, total)`. A pipeline may call it again within a stage with
 * `detail`: Flux2 Klein reports each phase, timed when the GPU finishes it, with the GPU residency.
 */
export type PipelineProgressCallback = (stage: PipelineStage, step?: number, total?: number,
  detail?: { readonly message: string; readonly residency?: GpuResidency }) => void;

type StepEndCallback<Pipe> = (pipe: Pipe, step: number, timestep: number,
  callback_kwargs: { latents?: Float32Array }) => { latents?: Float32Array } | void | Promise<{ latents?: Float32Array } | void>;

/**
 * Not in Diffusers, and rarely needed: a `GPUDevice` for a pipeline to run on, as `from_pretrained`'s
 * `device`. Without one, each pipeline creates a device of its own and `dispose()` releases it.
 *
 * A device you pass stays yours: `dispose()` frees what the pipeline put on it and leaves the device
 * alone. Pipelines on one device can hand each other GPU tensors, such as `encode_prompt`'s states.
 * Pass the device of an `@huggingface/kernels` context, such as `(await getSharedContext()).device`.
 * For a device you requested yourself, first call kernels' `createContext({ device, adapter })`, so
 * that kernels can use everything its adapter offers.
 *
 * The type is the `GPUDevice` your project's WebGPU types declare (the DOM lib or `@webgpu/types`).
 */
export type PipelineDevice = typeof globalThis extends { readonly GPUDevice: { readonly prototype: infer Device } }
  ? Device
  : { readonly label: string; destroy(): void };

/**
 * A `fetch` for a load to read files with: called with a URL and a request, it resolves to a
 * response, as the `fetch` your project's types declare (the DOM lib or Node's types) does.
 */
type PipelineFetch = typeof globalThis extends { readonly fetch: (url: string, init?: infer Init) => Promise<infer Res> }
  ? (url: string, init?: Init) => Promise<Res>
  : (url: string, init?: object) => Promise<object>;

/** A tensor that stays on a pipeline's GPU device, such as `encode_prompt`'s hidden states. It
 *  belongs to the device rather than the pipeline, so on a `device` you passed it outlives the
 *  pipeline (release it with `destroy()`); on a pipeline that created its own device, it is
 *  destroyed when the pipeline is disposed. */
export interface DeviceTensor {
  readonly dtype: string;
  readonly shape: readonly number[];
  destroy(): void;
}

// ── supported checkpoints ─────────────────────────────────────────────────────

export type SupportedPipeline = SupportedPipelineOf[keyof SupportedPipelineOf];

export interface SupportedPipelineModel {
  readonly kind: "pipeline";
  readonly pipeline: SupportedPipeline;
  /** The Diffusers snapshot the other components and configs come from; the repo itself when omitted. */
  readonly base?: string;
  /** A single-file denoiser in this repo: the allowed files, the first being the default. */
  readonly gguf?: readonly [string, ...string[]];
  /** Components read from another repo than `base` because their weights are the same there. */
  readonly components?: Readonly<Partial<Record<"text_encoder" | "vae" | "processor", string>>>;
  /** The text encoder's language model from a GGUF instead of the snapshot's weights: the repos
   *  and their allowed files, the first file of the first repo being the default. Its vision tower
   *  still comes from the snapshot. */
  readonly text_encoder_gguf?: readonly [TextEncoderGgufRepo, ...TextEncoderGgufRepo[]];
  /** The denoiser read from a pinned revision of the repo, as its Diffusers `variant`, where the
   *  default branch holds only a larger file. */
  readonly transformer?: { readonly revision: string; readonly variant: string };
}

export interface TextEncoderGgufRepo {
  readonly repo: string;
  readonly files: readonly string[];
}

export interface SupportedLora {
  readonly kind: "lora";
  readonly pipeline: SupportedPipeline;
  /** The adapter files in the repo, the first being `load_lora_weights`' default. */
  readonly weight_names: readonly [string, ...string[]];
  /** The revision `load_lora_weights` reads by default, pinned where the repo's default branch moves. */
  readonly revision?: string;
}

/** A tiny autoencoder (`AutoencoderTiny`) that stands in for a pipeline's VAE. */
export interface SupportedVae {
  readonly kind: "vae";
  readonly pipeline: SupportedPipeline;
  /** The checkpoint files in the repo, the first being `AutoencoderTiny.from_pretrained`'s default. */
  readonly weight_names: readonly [string, ...string[]];
}

export type SupportedModel = SupportedPipelineModel | SupportedLora | SupportedVae;

/** The Hub repos `from_pretrained`, `load_lora_weights` and `AutoencoderTiny.from_pretrained` accept, by repo id. */
export declare const SUPPORTED_MODELS: Readonly<Record<string, SupportedModel>>;

/** The pipeline class inferred from a literal checkpoint ID. */
export interface SupportedPipelineOf {
  "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": "WanPipeline";
  "Qwen/Qwen-Image-2.1-Turbo": "QwenImage21Pipeline";
  "Qwen/Qwen-Image-2.1": "QwenImage21Pipeline";
  "unsloth/Qwen-Image-2.1-Turbo-GGUF": "QwenImage21Pipeline";
  "unsloth/Qwen-Image-2.1-GGUF": "QwenImage21Pipeline";
  "prism-ml/bonsai-image-binary-4B-mlx-1bit": "Flux2KleinPipeline";
  "prism-ml/bonsai-image-ternary-4B-mlx-2bit": "Flux2KleinPipeline";
  "unsloth/flux-3-image-klein-GGUF": "Flux3DistilledModularPipeline";
  "unsloth/flux-3-image-klein": "Flux3DistilledModularPipeline";
  "black-forest-labs/flux-3-image-klein": "Flux3DistilledModularPipeline";
  "kandinskylab/Kandinsky-ImageSR-2.0-Diffusers": "KandinskyImageSRModularPipeline";
  "kandinskylab/Kandinsky-ImageSR-2.0-GGUF": "KandinskyImageSRModularPipeline";
  "ACE-Music/acestep-v15-xl-turbo-diffusers": "AceStepPipeline";
  "carlofkl/DreamLite-mobile": "DreamLiteMobilePipeline";
  "ideogram-ai/Ideogram-4.6-dev-nf4": "Ideogram46Pipeline";
}

// ── Qwen-Image 2.1 ────────────────────────────────────────────────────────────

/** `QwenImage21Transformer2DModel`: the denoiser. */
export declare class QwenImage21Transformer2DModel {
  private constructor();
  /** The parsed `transformer/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "transformer"; revision?: string }): Promise<QwenImage21Transformer2DModel>;
  /** Load the denoiser from one GGUF URL, such as `https://huggingface.co/org/repo/resolve/main/file.gguf?download=true`.
   *  The URL path must end in `.gguf`.
   *  `config` names the Diffusers snapshot whose `transformer/config.json` describes it. */
  static from_single_file(path: string, options: {
    config: string;
    subfolder?: "transformer";
    quantization_config: GGUFQuantizationConfig;
  }): Promise<QwenImage21Transformer2DModel>;
}

/** The Qwen3-VL text encoder and vision tower. Pass a GGUF download URL as `gguf_file` to
 *  load the language model's weights from another file. The vision tower still comes from
 *  the snapshot. FLUX.3 and DreamLite require the snapshot's own text encoder. */
export declare class Qwen3VLForConditionalGeneration {
  private constructor();
  /** The parsed `text_encoder/config.json`. */
  readonly config: object;
  /** `token`: for a gated repo, such as `black-forest-labs/flux-3-image-klein`. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "text_encoder"; revision?: string; gguf_file?: string; token?: string }): Promise<Qwen3VLForConditionalGeneration>;
}

/** transformers' `Qwen3VLProcessor`: the tokenizer and image normalization. `subfolder` is
 *  `"processor"` in Qwen-Image snapshots and `"text_encoder"` in FLUX.3's. */
export declare class Qwen3VLProcessor {
  private constructor();
  /** `token`: for a gated repo, such as `black-forest-labs/flux-3-image-klein`. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: string; revision?: string; token?: string }): Promise<Qwen3VLProcessor>;
}

/** `AutoencoderKLQwenImage21`: the image autoencoder. */
export declare class AutoencoderKLQwenImage21 {
  private constructor();
  /** The parsed `vae/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "vae"; revision?: string }): Promise<AutoencoderKLQwenImage21>;
}

/** Diffusers' `AutoencoderTiny`: the 8x ones in Diffusers' format, such as DreamLite's VAE, and
 *  madebyollin's 16x tiny autoencoders (TAEQI2.1), which Diffusers' `AutoencoderTiny` does not load:
 *  assign a 16x one to a Qwen-Image pipeline's `vae` to decode (and encode condition images) much
 *  faster and slightly less faithfully. */
export declare class AutoencoderTiny {
  private constructor();
  /** The latent API of the VAE it stands in for: `z_dim`, `out_channels`, `scale_factor_spatial` (8 or 16),
   *  `latents_mean`/`latents_std` (0 and 1: its latents are already normalized), and a Diffusers
   *  checkpoint's `scaling_factor` and `shift_factor` (1 and 0 for the 16x files). */
  readonly config: {
    readonly z_dim: number;
    readonly out_channels: number;
    readonly scale_factor_spatial: 8 | 16;
    readonly latents_mean: readonly number[];
    readonly latents_std: readonly number[];
    readonly scaling_factor: number;
    readonly shift_factor: number;
  };
  /** With `subfolder`, the 8x autoencoder in that folder of a supported pipeline's snapshot, as Diffusers
   *  loads it. Otherwise a 16x one: a supported repo id (`weight_name` defaults to its first file), or a
   *  directory URL holding `weight_name`. Reads configs and headers, not weights. Not in Diffusers: `weight_name`. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: string; weight_name?: string; revision?: string }): Promise<AutoencoderTiny>;
}

/** The arguments of Diffusers' `QwenImage21Pipeline.__call__` this pipeline takes. */
export interface QwenImage21PipelineCallOptions {
  prompt: string;
  /** Condition image(s) to edit or compose from, referred to as "Picture 1", "Picture 2", ... in the
   *  prompt. */
  image?: ImageLike | readonly ImageLike[];
  negative_prompt?: string;
  true_cfg_scale?: number;
  /** Rounded down to a multiple of twice the VAE's downsampling (32 for Qwen-Image 2.1). By default the
   *  last condition image's aspect ratio at `output_resolution`'s area, else `output_resolution`. */
  height?: number;
  width?: number;
  /** Default 40; ignored when the checkpoint saves its own schedule (Turbo); pass `sigmas` to override it. */
  num_inference_steps?: number;
  sigmas?: readonly number[];
  num_images_per_prompt?: 1;
  generator?: Generator;
  /** Packed token-major, `[(height / 16) * (width / 16), 64]` for Qwen-Image 2.1 (the VAE's
   *  downsampling and latent channels), matching Diffusers. */
  latents?: Float32Array;
  /** `"latent"` returns the denoised latents in the layout of `latents`. */
  output_type?: "pil" | "latent";
  /** `scale` multiplies every active LoRA adapter for this call. */
  attention_kwargs?: { scale?: number };
  /** Runs after every denoising step; returning `{ latents }` replaces them. */
  callback_on_step_end?: StepEndCallback<QwenImage21Pipeline>;
  /** Unlike Diffusers, whose default is `["latents"]`, the default is `[]`: the latents reach
   *  `callback_on_step_end` only when this names them. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** Side length of the square whose area condition images are resized to, and the output
   *  size when `height`/`width` are omitted (default 1024). */
  output_resolution?: number;
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

/** Diffusers' `QwenImagePipelineOutput`. */
export interface QwenImagePipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

export interface QwenImage21Pipeline {
  (options: QwenImage21PipelineCallOptions & { output_type: "latent" }): Promise<QwenImagePipelineOutput<Float32Array>>;
  (options: QwenImage21PipelineCallOptions & { output_type?: "pil" }): Promise<QwenImagePipelineOutput>;
  (options: QwenImage21PipelineCallOptions): Promise<QwenImagePipelineOutput<RawImage[] | Float32Array>>;
}

/** Diffusers' `QwenImage21Pipeline`: Qwen-Image 2.1 text-to-image and image editing. */
export declare class QwenImage21Pipeline {
  private constructor();
  readonly transformer: QwenImage21Transformer2DModel;
  readonly text_encoder: Qwen3VLForConditionalGeneration;
  /** Not in Diffusers for this pipeline: assign a 16x `AutoencoderTiny` (such as TAEQI2.1) to use it instead of the VAE. */
  get vae(): AutoencoderKLQwenImage21 | AutoencoderTiny;
  set vae(vae: AutoencoderKLQwenImage21 | AutoencoderTiny);
  readonly processor: Qwen3VLProcessor;
  /** Assign `FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, {...})` to change the schedule. */
  get scheduler(): FlowMatchEulerDiscreteScheduler;
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler);
  /** Not in Diffusers: whether this device can try the checkpoint (a supported repo id and a WebGPU
   *  device), without reading weights; output-size limits surface during the call. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string; gguf_file?: string }): Promise<{ ok: boolean; reason?: string }>;
  /** A supported repo id, or a Diffusers snapshot URL. A GGUF repo id loads its denoiser from
   *  `gguf_file`, its text encoder's language model from a Qwen3-VL-8B GGUF
   *  (`text_encoder_gguf_file`), and every other component from its base snapshot. Weights stream
   *  during each call, so `progress_callback` reports there, and `signal` stops the pipeline
   *  before each component it would stream next. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    /** Not in Diffusers: for a GGUF repo id, a file name from its allowed list in `SUPPORTED_MODELS` (default: the first). */
    gguf_file?: string;
    /** Not in Diffusers: for a GGUF repo id, which file of its `text_encoder_gguf` repos to read
     *  (default: the first), or null for the base snapshot's BF16 text encoder. */
    text_encoder_gguf_file?: string | null;
    transformer?: QwenImage21Transformer2DModel;
    text_encoder?: Qwen3VLForConditionalGeneration;
    vae?: AutoencoderKLQwenImage21 | AutoencoderTiny;
    processor?: Qwen3VLProcessor;
    scheduler?: FlowMatchEulerDiscreteScheduler;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers: stays active for the pipeline's lifetime, so aborting it later stops subsequent weight streams (including `load_lora_weights`). */
    signal?: AbortSignal;
  }): Promise<QwenImage21Pipeline>;
  /** Diffusers' `load_lora_weights`: `path` is a supported LoRA repo id (`SUPPORTED_MODELS`, its
   *  first file by default), a `.safetensors` file URL, or a snapshot URL holding `weight_name`
   *  (default `pytorch_lora_weights.safetensors`). The adapter is named `adapter_name` (default
   *  `default_<n>`), becomes the only active adapter at weight 1, and stays unfused. */
  load_lora_weights(path: string, options?: { weight_name?: string; adapter_name?: string; revision?: string }): Promise<void>;
  /** Not in Diffusers: packed latents, as
   *  `callback_on_step_end` or `output_type: "latent"` gives them, as an image of `height` x `width`.
   *  `vae` (default the pipeline's) may be an `AutoencoderTiny` to preview each step from
   *  `callback_on_step_end` while the VAE makes the final image; the decoder stays on the GPU, so a
   *  preview costs only its decode. */
  decode_latents(latents: Float32Array, options: { height: number; width: number; vae?: AutoencoderTiny }): Promise<RawImage>;
  set_adapters(adapter_names: string | readonly string[], adapter_weights?: number | readonly number[]): void;
  get_active_adapters(): string[];
  get_list_adapters(): { transformer: string[] };
  delete_adapters(adapter_names: string | readonly string[]): void;
  unload_lora_weights(): void;
  disable_lora(): void;
  enable_lora(): void;
  /** Diffusers' `enable_model_cpu_offload`: free each component's weights after the stage that uses
   *  them and stream them again on the next call, so about one component is on the GPU at a time.
   *  Without it, components stay on the GPU once loaded. Components named in
   *  `_exclude_from_cpu_offload` stay too. One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  /** Diffusers' `_exclude_from_cpu_offload`: the components (`"text_encoder"`, `"transformer"`,
   *  `"vae"`) `enable_model_cpu_offload` keeps on the GPU, e.g. `["transformer"]` so only the text
   *  encoder and VAE stream each call. */
  _exclude_from_cpu_offload: readonly ("text_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device this pipeline created. */
  dispose(): Promise<void>;
}

// ── Flux2 Klein (Bonsai) ──────────────────────────────────────────────────────

/** `Flux2Transformer2DModel`: the Flux2 Klein denoiser; loads only the Bonsai MLX layout (`transformer-packed-mflux`). */
export declare class Flux2Transformer2DModel {
  private constructor();
  /** The parsed `transformer-packed-mflux/config.json`, with its quantization config. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "transformer-packed-mflux"; revision?: string }): Promise<Flux2Transformer2DModel>;
}

/** transformers' `Qwen3ForCausalLM`: the Flux2 Klein text encoder; loads only the Bonsai 4-bit MLX layout (`text_encoder-mlx-4bit`). */
export declare class Qwen3ForCausalLM {
  private constructor();
  /** The parsed `text_encoder-mlx-4bit/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "text_encoder-mlx-4bit"; revision?: string }): Promise<Qwen3ForCausalLM>;
}

/**
 * transformers' `Qwen2Tokenizer`: the Flux2 Klein text encoder's tokenizer, with its chat template.
 * Building one parses a multi-megabyte file, so a caller that loads a checkpoint again passes the
 * one it has, built here ahead of the load or read from an earlier pipeline's `tokenizer`.
 */
export declare class Qwen2Tokenizer {
  private constructor();
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    subfolder?: "tokenizer";
    revision?: string;
    /** Not in transformers: as `Flux2KleinPipeline.from_pretrained`'s. */
    fetch?: PipelineFetch;
  }): Promise<Qwen2Tokenizer>;
}

/** `AutoencoderKLFlux2`: the image autoencoder of Flux2 Klein, FLUX.3 and Ideogram 4.6. */
export declare class AutoencoderKLFlux2 {
  private constructor();
  /** The parsed `vae/config.json`. */
  readonly config: object;
  /** `token`: for Ideogram 4.6's gated repo, as `Ideogram46Pipeline.from_pretrained`'s. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "vae"; revision?: string; token?: string }): Promise<AutoencoderKLFlux2>;
}

/** The arguments of Diffusers' `Flux2KleinPipeline.__call__` this pipeline takes. */
export interface Flux2KleinPipelineCallOptions {
  /** A non-empty string. Required unless `prompt_embeds` is given; cannot pass both. */
  prompt?: string;
  /** Default 1024; rounded down to a multiple of 16 (minimum 16). */
  height?: number;
  width?: number;
  /** Default 4: the supported checkpoints are step-distilled (Diffusers' default is 50). */
  num_inference_steps?: number;
  /** Explicit sigmas instead of `linspace(1, 1 / num_inference_steps, num_inference_steps)`. */
  sigmas?: readonly number[];
  /** Ignored, as in Diffusers: the distilled checkpoints are guidance-free. */
  guidance_scale?: number;
  num_images_per_prompt?: 1;
  generator?: Generator;
  /** `[128, height / 16, width / 16]` channel-major, as Diffusers takes them and the generator draws them;
   *  overrides the generator's noise. */
  latents?: Float32Array;
  /** Text-encoder states from `encode_prompt`, of this pipeline or another on the same device. Cannot be combined with `prompt`. */
  prompt_embeds?: DeviceTensor;
  /** `"latent"` returns Diffusers' VAE latents: denormalized and unpatchified, `[32, height / 8, width / 8]`. */
  output_type?: "pil" | "latent";
  /** Runs after every denoising step with the packed `[(height / 16) * (width / 16), 128]` latents, as in
   *  Diffusers; returning `{ latents }` replaces them. */
  callback_on_step_end?: StepEndCallback<Flux2KleinPipeline>;
  /** Unlike Diffusers, whose default is `["latents"]`, the default is `[]`: the latents reach
   *  `callback_on_step_end` only when this names them, and are then read back from the GPU after each step. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  max_sequence_length?: 512;
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: free the transformer before the VAE decode, lowering the peak; the
   *  pipeline cannot generate again afterwards. Not with `output_type: "latent"`. */
  release_transformer_before_decode?: boolean;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

/** Diffusers' `Flux2PipelineOutput`. */
export interface Flux2PipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

export interface Flux2KleinPipeline {
  (options: Flux2KleinPipelineCallOptions & { output_type: "latent" }): Promise<Flux2PipelineOutput<Float32Array>>;
  (options: Flux2KleinPipelineCallOptions & { output_type?: "pil" }): Promise<Flux2PipelineOutput>;
  (options: Flux2KleinPipelineCallOptions): Promise<Flux2PipelineOutput<RawImage[] | Float32Array>>;
}

/** Diffusers' `Flux2KleinPipeline`, for the Bonsai image checkpoints (text-to-image only; no LoRA). */
export declare class Flux2KleinPipeline {
  private constructor();
  readonly transformer: Flux2Transformer2DModel | null;
  readonly text_encoder: Qwen3ForCausalLM | null;
  /** Null when loaded with `text_encoder: null` and given no tokenizer. */
  readonly tokenizer: Qwen2Tokenizer | null;
  readonly vae: AutoencoderKLFlux2 | null;
  get scheduler(): FlowMatchEulerDiscreteScheduler;
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler);
  /** Not in Diffusers: whether this device's GPU can run the checkpoint, from its weight headers alone.
   *  If headers cannot be read (e.g. offline or CORS), resolves `{ ok: true }` so `from_pretrained` surfaces it. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    /** As `from_pretrained`'s. */
    fetch?: PipelineFetch;
  }): Promise<{ ok: boolean; reason?: string }>;
  /**
   * Resolves once the checkpoint is known to fit the GPU, with its weights still streaming: a call
   * waits for each component as it reaches it, and a component that fails to load rejects that call.
   *
   * Components passed in replace the snapshot's. As in Diffusers, one passed as `null` is not loaded:
   * `{ transformer: null, vae: null }` loads the text encoder alone, for `encode_prompt`, and
   * `{ text_encoder: null }` loads the rest, for a call given those `prompt_embeds`. Loading the two
   * halves in turn on one `device`, disposing of the first before the second, holds the larger half
   * at most instead of both.
   */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    transformer?: Flux2Transformer2DModel | null;
    text_encoder?: Qwen3ForCausalLM | null;
    tokenizer?: Qwen2Tokenizer;
    vae?: AutoencoderKLFlux2 | null;
    scheduler?: FlowMatchEulerDiscreteScheduler;
    /** Not in Diffusers: the `fetch` every file of the checkpoint is read with, e.g. one that
     *  serves files already on the device. */
    fetch?: PipelineFetch;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers. */
    signal?: AbortSignal;
  }): Promise<Flux2KleinPipeline>;
  /** The prompt's text-encoder states as `{ prompt_embeds }` (Diffusers returns a tuple and takes
   *  additional arguments), to pass back as `prompt_embeds`; does not take a `signal`. On a pipeline
   *  that created its own device, the returned tensor is destroyed by `dispose()`. */
  encode_prompt(prompt: string, options?: { progress_callback?: PipelineProgressCallback }): Promise<{ prompt_embeds: DeviceTensor }>;
  /** Not in Diffusers: release the GPU resources (and the device, when this pipeline created it). */
  dispose(): Promise<void>;
}

// ── FLUX.3 Klein (modular) ────────────────────────────────────────────────────

/** `Flux3Transformer2DModel`: FLUX.3's denoiser, from a GGUF. */
export declare class Flux3Transformer2DModel {
  private constructor();
  /** The parsed `transformer/config.json`. */
  readonly config: object;
  /** Load the denoiser from one GGUF file. The URL path must end in `.gguf`.
   *  `config` names the snapshot whose `transformer/config.json` describes it; `token` reads it
   *  from a gated repo, such as `black-forest-labs/flux-3-image-klein`. */
  static from_single_file(path: string, options: {
    config: string;
    subfolder?: "transformer";
    quantization_config: GGUFQuantizationConfig;
    token?: string;
  }): Promise<Flux3Transformer2DModel>;
}

/** The arguments of the distilled FLUX.3 modular pipeline's text-to-image workflow. */
export interface Flux3DistilledCallOptions {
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
  /** Packed token-major, `[(height / 16) * (width / 16), 128]`, overriding the generator's noise. */
  latents?: Float32Array;
  /** Default 8192: prompts longer than this many tokens are truncated. */
  max_sequence_length?: number;
  output?: "images";
  /** Runs after each denoising step; returning `{ latents }` replaces them. */
  callback_on_step_end?: StepEndCallback<Flux3DistilledModularPipeline>;
  /** Not in Diffusers' modular pipelines (which insert step callbacks separately): the latents reach
   *  `callback_on_step_end` only when this names them; default `[]`. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

export interface Flux3DistilledModularPipeline {
  (options: Flux3DistilledCallOptions): Promise<RawImage[]>;
}

/** Diffusers' `Flux3DistilledModularPipeline`: the step-distilled FLUX.3 Klein (text-to-image only).
 *  The prompt is used as typed (no prompt upsampler). */
export declare class Flux3DistilledModularPipeline {
  private constructor();
  /** Not in Diffusers: whether this device can try the checkpoint (a supported repo id and a WebGPU
   *  device), without reading weights; output-size limits surface during the call. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string; gguf_file?: string }): Promise<{ ok: boolean; reason?: string }>;
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    /** For Black Forest Labs' gated `black-forest-labs/flux-3-image-klein`: a Hugging Face access
     *  token that can read it, sent to the Hub and nowhere else. `unsloth/flux-3-image-klein` holds
     *  the same files ungated. */
    token?: string;
    /** Not in Diffusers: for a GGUF repo id, a file name from its allowed list in `SUPPORTED_MODELS` (default: the first). */
    gguf_file?: string;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers: weights stream during each call, so it reports there. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers: stays active for the pipeline's lifetime, stopping subsequent weight streams when aborted. */
    signal?: AbortSignal;
  }): Promise<Flux3DistilledModularPipeline>;
  /** Read the components `update_components` did not supply; required before the first call unless
   *  every component was supplied via `update_components`. */
  load_components(): Promise<void>;
  /** The text encoder must stream from a snapshot: one loaded with `gguf_file` is refused. */
  update_components(components: { transformer?: Flux3Transformer2DModel; text_encoder?: Qwen3VLForConditionalGeneration;
    tokenizer?: Qwen3VLProcessor; vae?: AutoencoderKLFlux2; scheduler?: FlowMatchEulerDiscreteScheduler }): void;
  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  readonly transformer: Flux3Transformer2DModel | null;
  readonly text_encoder: Qwen3VLForConditionalGeneration | null;
  readonly tokenizer: Qwen3VLProcessor | null;
  readonly vae: AutoencoderKLFlux2 | null;
  readonly scheduler: FlowMatchEulerDiscreteScheduler;
  /** Diffusers' `enable_model_cpu_offload` (its modular pipelines offload through a ComponentsManager):
   *  free each component's weights after the stage that uses them and stream them again on the next
   *  call, so about one component is on the GPU at a time. Without it, components stay on the GPU.
   *  Components named in `_exclude_from_cpu_offload` stay too. One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  /** Diffusers' `_exclude_from_cpu_offload`: the components `enable_model_cpu_offload` keeps on the GPU. */
  _exclude_from_cpu_offload: readonly ("text_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device this pipeline created. */
  dispose(): Promise<void>;
}

// ── Kandinsky ImageSR (super-resolution) ──────────────────────────────────────

/** Diffusers' `KandinskyImageSRTransformer3DModel`: the text-free denoiser, its conditioning stored per supported timestep. */
export declare class KandinskyImageSRTransformer3DModel {
  private constructor();
  /** The parsed `transformer/config.json`. */
  readonly config: { readonly baked_timesteps: readonly number[]; readonly baked_latent_size: number };
  /** From a Diffusers snapshot's `transformer` folder (BF16 safetensors). */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    subfolder?: "transformer"; revision?: string; dtype?: ComputeDtype;
  }): Promise<KandinskyImageSRTransformer3DModel>;
  /** Load one GGUF file. The URL path must end in `.gguf`. `config`
   *  names the snapshot whose `transformer/config.json` describes it. */
  static from_single_file(path: string, options: {
    config: string;
    subfolder?: "transformer";
    quantization_config: GGUFQuantizationConfig;
    dtype?: ComputeDtype;
  }): Promise<KandinskyImageSRTransformer3DModel>;
}

/** Diffusers' `AutoencoderKL`, as FLUX.1's: Kandinsky ImageSR's image autoencoder. */
export declare class AutoencoderKL {
  private constructor();
  /** The parsed `vae/config.json`. */
  readonly config: object;
  readonly dtype: ComputeDtype;
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    subfolder?: "vae"; revision?: string; dtype?: ComputeDtype;
  }): Promise<AutoencoderKL>;
}

/** The inputs of KandinskyImageSRBlocks. */
export interface KandinskyImageSRCallOptions {
  /** The image or images to enhance, taken as sRGB. */
  image: ImageLike | readonly ImageLike[];
  /** 1 enhances an image at its size, 2 and 4 upscale it; default 4. */
  upscale_factor?: number;
  /** The overlap of neighbouring low-resolution tiles as a fraction of a tile, in (0, 1); default 0.25. */
  overlap?: number;
  /** The calibrated strength, 0 to 8 (default 4): lower levels keep fine text and details, higher ones synthesize more texture. */
  creativity?: number;
  /** A flow timestep in place of the `creativity` preset; one of `transformer.config.baked_timesteps`. */
  one_step_t?: number;
  /** This release returns RawImages ("pil"). */
  output_type?: "pil";
  /** What to return; this release returns the images. */
  output?: "images";
  /** Not in Diffusers: called as each stage starts (`vae_encoder`, `transformer`, `vae`) and as `denoise` after each tile's denoiser pass. */
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: stops the call between stages and tiles, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

export interface KandinskyImageSRModularPipeline {
  (options: KandinskyImageSRCallOptions): Promise<RawImage[]>;
}

/** Diffusers' `KandinskyImageSRModularPipeline`, running KandinskyImageSRBlocks: one-step
 *  super-resolution (x2, x4) and same-size enhancement (x1), in overlapping tiles. */
export declare class KandinskyImageSRModularPipeline {
  private constructor();
  /** Not in Diffusers: whether this device can try the checkpoint (a supported repo id and a WebGPU device), without reading weights. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string; gguf_file?: string }): Promise<{ ok: boolean; reason?: string }>;
  /** As in Diffusers, nothing heavy loads until `load_components`. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    /** Not in Diffusers: for a GGUF repo id, a file name from its allowed list in `SUPPORTED_MODELS` (default: the first). */
    gguf_file?: string;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers: weights load during the first call, so it reports there. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers: stays active for the pipeline's lifetime, stopping subsequent weight streams when aborted. */
    signal?: AbortSignal;
  }): Promise<KandinskyImageSRModularPipeline>;
  /** The `names` components (default all) that `update_components` has not supplied; required before
   *  the first call unless every component was supplied via `update_components`. */
  load_components(options?: { names?: readonly ("transformer" | "vae" | "scheduler")[]; dtype?: ComputeDtype }): Promise<void>;
  /** Replace any component; a replaced one's resident weights are freed. */
  update_components(components: { transformer?: KandinskyImageSRTransformer3DModel; vae?: AutoencoderKL; scheduler?: FlowMatchEulerDiscreteScheduler }): void;
  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  readonly transformer: KandinskyImageSRTransformer3DModel | null;
  readonly vae: AutoencoderKL | null;
  readonly scheduler: FlowMatchEulerDiscreteScheduler | null;
  readonly vae_scale_factor: number;
  /** The output tile side in pixels. */
  readonly tile_size: number;
  /** Not in Diffusers' modular pipelines (which offload through a ComponentsManager): free each
   *  component's weights after its stage and stream them again on the next call, except those in
   *  `_exclude_from_cpu_offload`. One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  /** Not in Diffusers' modular pipelines: components `enable_model_cpu_offload` keeps on the GPU. */
  _exclude_from_cpu_offload: readonly ("transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device this pipeline created. */
  dispose(): Promise<void>;
}

// ── Wan (video) ───────────────────────────────────────────────────────────────

/** `WanTransformer3DModel`: the denoiser. */
export declare class WanTransformer3DModel {
  private constructor();
  /** The parsed `transformer/config.json`. */
  readonly config: object;
  /** The precision the denoising steps' linear layers and attention compute in (`"bfloat16"` runs as `"float16"`). */
  readonly dtype: "float32" | "float16";
  readonly is_cache_enabled: boolean;
  /** Diffusers' `enable_cache`, for a `FirstBlockCacheConfig`: calls from then on skip the blocks
   *  after the first in passes that change little, the prompt and the negative prompt each
   *  against its own earlier passes. It changes the output. Throws while a cache is enabled. */
  enable_cache(config: FirstBlockCacheConfig): void;
  disable_cache(): void;
  /** `variant`, as in Diffusers, loads `diffusion_pytorch_model.<variant>.safetensors`, e.g. the half-size `"fp16"`;
   *  `dtype`, as in Diffusers, is the precision to compute in whatever the file holds (default `"float32"`; `"bfloat16"` runs as `"float16"`). */
  static from_pretrained(pretrained_model_name_or_path: string,
    options?: { subfolder?: "transformer"; revision?: string; variant?: string; dtype?: ComputeDtype }): Promise<WanTransformer3DModel>;
}

/** The UMT5 text encoder. Set `gguf_file` to a GGUF download URL such as
 *  `https://huggingface.co/org/repo/resolve/main/file.gguf` in llama.cpp's `t5encoder` layout.
 *  The config comes from the snapshot's `text_encoder/` folder. */
export declare class UMT5EncoderModel {
  private constructor();
  /** The parsed `text_encoder/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options: { subfolder?: "text_encoder"; revision?: string; gguf_file: string }): Promise<UMT5EncoderModel>;
}

/** `AutoencoderKLWan`: Wan 2.1's video autoencoder. */
export declare class AutoencoderKLWan {
  private constructor();
  /** The parsed `vae/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "vae"; revision?: string }): Promise<AutoencoderKLWan>;
}

/** The arguments of Diffusers' `WanPipeline.__call__` this pipeline takes. */
export interface WanPipelineCallOptions {
  /** Whitespace runs are collapsed and the ends trimmed, as Diffusers' `prompt_clean` does; its
   *  HTML-entity and `ftfy` repairs are left to the caller. */
  prompt: string;
  /** What the unconditional pass is conditioned on (default `""`); ignored when `guidance_scale <= 1`. */
  negative_prompt?: string;
  /** Default 480 x 832; multiples of 16. */
  height?: number;
  width?: number;
  /** Default 81; as in Diffusers, a count `n` that is not one more than a multiple of 4 becomes `floor(n / 4) * 4 + 1`. */
  num_frames?: number;
  /** Default 50. */
  num_inference_steps?: number;
  /** Default 5; above 1, each step also runs the unconditional pass. */
  guidance_scale?: number;
  num_videos_per_prompt?: 1;
  generator?: Generator;
  /** `[16, (num_frames - 1) / 4 + 1, height / 8, width / 8]` for Wan 2.1, matching Diffusers. */
  latents?: Float32Array;
  /** `"pil"` (default; Diffusers' default is `"np"`) returns each video's frames as images; `"latent"` returns the denoised latents in the layout of `latents`. */
  output_type?: "pil" | "latent";
  /** Default 512: the prompt is truncated to it, and the denoiser attends to that many rows. */
  max_sequence_length?: number;
  /** `scale` multiplies every active LoRA adapter for this call. */
  attention_kwargs?: { scale?: number };
  /** Runs after every denoising step; returning `{ latents }` replaces them. */
  callback_on_step_end?: StepEndCallback<WanPipeline>;
  /** Unlike Diffusers, whose default is `["latents"]`, the default is `[]`: the latents reach
   *  `callback_on_step_end` only when this names them. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

/** Diffusers' `WanPipelineOutput`: `frames[0]` is the video's frames in order. */
export interface WanPipelineOutput<TFrames = RawImage[][]> {
  frames: TFrames;
}

export interface WanPipeline {
  (options: WanPipelineCallOptions & { output_type: "latent" }): Promise<WanPipelineOutput<Float32Array>>;
  (options: WanPipelineCallOptions & { output_type?: "pil" }): Promise<WanPipelineOutput>;
  (options: WanPipelineCallOptions): Promise<WanPipelineOutput<RawImage[][] | Float32Array>>;
}

/** Diffusers' `WanPipeline`: Wan 2.1 text-to-video. The call returns the frames; encode `frames[0]`
 *  as an MP4 with `export_to_video(frames[0], path, 16)`. */
export declare class WanPipeline {
  private constructor();
  readonly transformer: WanTransformer3DModel;
  readonly text_encoder: UMT5EncoderModel;
  readonly vae: AutoencoderKLWan;
  /** The `@huggingface/tokenizers` tokenizer of the snapshot's `tokenizer/`. */
  readonly tokenizer: object;
  /** Assign `UniPCMultistepScheduler.from_config(pipe.scheduler.config, { flow_shift: 5 })` to change the schedule. */
  get scheduler(): UniPCMultistepScheduler;
  set scheduler(scheduler: UniPCMultistepScheduler);
  /** Not in Diffusers: whether this device can try the checkpoint (a supported repo id and a WebGPU
   *  device), without reading weights; output-size limits surface during the call. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string }): Promise<{ ok: boolean; reason?: string }>;
  /** A supported repo id, or a Diffusers snapshot URL. A repo id loads the denoiser pinned in
   *  `SUPPORTED_MODELS` (`transformer.revision`, its half-size `fp16` variant) and the text encoder
   *  from a UMT5 GGUF (`text_encoder_gguf_file`); a snapshot URL loads its own denoiser (`variant`
   *  selecting the file) and needs `text_encoder` passed in. Weights stream during each call, so
   *  `progress_callback` reports there, and `signal` stops the pipeline before each component it
   *  would stream next. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    /** For a repo id, covers the snapshot's configs, tokenizer and VAE (the denoiser uses its
     *  pinned revision in `SUPPORTED_MODELS`, and the UMT5 GGUF reads `main`). */
    revision?: string;
    /** Not in Diffusers: for a repo id, which file of its `text_encoder_gguf` repos to read (default: the first). */
    text_encoder_gguf_file?: string;
    /** For a snapshot URL only: the denoiser file's Diffusers variant, e.g. `"fp16"`; a repo id loads its pinned denoiser. */
    variant?: string;
    /** Diffusers' `dtype` (`torch_dtype`): `"float16"` or `"bfloat16"` runs the denoiser's linear
     *  layers and attention in float16 (WebGPU lacks bfloat16 arithmetic), whatever the checkpoint
     *  was saved in, and needs the `shader-f16` feature. Default `"float32"`. The text encoder and the VAE compute in float32. */
    dtype?: ComputeDtype;
    transformer?: WanTransformer3DModel;
    text_encoder?: UMT5EncoderModel;
    vae?: AutoencoderKLWan;
    scheduler?: UniPCMultistepScheduler;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers: stays active for the pipeline's lifetime, so aborting it later stops subsequent weight streams (including `load_lora_weights`). */
    signal?: AbortSignal;
  }): Promise<WanPipeline>;
  /** Diffusers' `load_lora_weights`: `path` is a supported LoRA repo id (`SUPPORTED_MODELS`, read at
   *  its pinned revision, its first file by default), a `.safetensors` file URL, or a snapshot URL
   *  holding `weight_name` (default `pytorch_lora_weights.safetensors`), in PEFT or Kohya key layout
   *  under Diffusers' or the original Wan module names. The adapter becomes the only active one, at
   *  weight 1, and stays unfused. As in Diffusers, a file's differences of norm weights and of the
   *  patch embedding's bias are not applied. */
  load_lora_weights(path: string, options?: { weight_name?: string; adapter_name?: string; revision?: string }): Promise<void>;
  set_adapters(adapter_names: string | readonly string[], adapter_weights?: number | readonly number[]): void;
  unload_lora_weights(): void;
  /** Diffusers' `enable_model_cpu_offload`: free each component's weights after the stage that uses
   *  them and stream them again on the next call, so about one component is on the GPU at a time.
   *  Without it, components stay on the GPU. Components named in `_exclude_from_cpu_offload` stay too.
   *  One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  /** Diffusers' `_exclude_from_cpu_offload`: the components `enable_model_cpu_offload` keeps on the GPU. */
  _exclude_from_cpu_offload: readonly ("text_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device this pipeline created. */
  dispose(): Promise<void>;
}

// ── ACE-Step (music) ──────────────────────────────────────────────────────────

/** `AceStepTransformer1DModel`: the denoiser. */
export declare class AceStepTransformer1DModel {
  private constructor();
  /** The parsed `transformer/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "transformer"; revision?: string }): Promise<AceStepTransformer1DModel>;
}

/** `AceStepConditionEncoder`: encodes the prompt's text-encoder states, the lyrics and the timbre into
 *  what the denoiser attends to. */
export declare class AceStepConditionEncoder {
  private constructor();
  /** The parsed `condition_encoder/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "condition_encoder"; revision?: string }): Promise<AceStepConditionEncoder>;
}

/** transformers' `Qwen3Model`: the text encoder. */
export declare class Qwen3Model {
  private constructor();
  /** The parsed `text_encoder/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "text_encoder"; revision?: string }): Promise<Qwen3Model>;
}

/** `AutoencoderOobleck`: the audio autoencoder; this release decodes only. */
export declare class AutoencoderOobleck {
  private constructor();
  /** The parsed `vae/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "vae"; revision?: string }): Promise<AutoencoderOobleck>;
}

/** The arguments of Diffusers' `AceStepPipeline.__call__` this pipeline takes: text-to-music. */
export interface AceStepPipelineCallOptions {
  /** What the music sounds like: style, genre, instruments. */
  prompt: string;
  /** Default `""`; section tags such as `[Verse]` and `[Chorus]` structure it. */
  lyrics?: string;
  /** Seconds of audio; default 60, as is any duration that is not positive. */
  audio_duration?: number;
  /** The lyrics' language code; default `"en"`. */
  vocal_language?: string;
  /** Default 8. */
  num_inference_steps?: number;
  /** Default 7; must not be negative. Ignored, as in Diffusers: the turbo checkpoints are guidance-distilled. */
  guidance_scale?: number;
  /** The schedule's shift; default 3. */
  shift?: number;
  generator?: Generator;
  /** `[latent frames, 64]` noise, 25 latent frames a second, overriding the generator's. */
  latents?: Float32Array;
  /** `"pt"` (default) returns audio; `"latent"` the denoised latents in the layout of `latents`. */
  output_type?: "pt" | "latent";
  /** The prompt's instruction; default text-to-music's. A colon is appended when it lacks one. */
  instruction?: string;
  /** Default 256 and 2048: the prompt's and the lyrics' tokens are truncated to them. */
  max_text_length?: number;
  max_lyric_length?: number;
  /** The metadata the prompt states; `"N/A"` when left out. */
  bpm?: number;
  keyscale?: string;
  timesignature?: string;
  /** Only `"text2music"` in this release; source and reference audio are not taken yet. */
  task_type?: "text2music";
  /** A schedule in [0, 1] to use instead of the one `num_inference_steps` and `shift` make. */
  timesteps?: readonly number[];
  /** Runs after every denoising step; returning `{ latents }` replaces them. */
  callback_on_step_end?: StepEndCallback<AceStepPipeline>;
  /** Unlike Diffusers, whose default is `["latents"]`, the default is `[]`: the latents reach
   *  `callback_on_step_end` only when this names them. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

/** Diffusers' `AudioPipelineOutput`: `audios[0]` is the generated audio. */
export interface AudioPipelineOutput<TAudios = RawAudio[]> {
  audios: TAudios;
}

export interface AceStepPipeline {
  (options: AceStepPipelineCallOptions & { output_type: "latent" }): Promise<AudioPipelineOutput<Float32Array>>;
  (options: AceStepPipelineCallOptions & { output_type?: "pt" }): Promise<AudioPipelineOutput>;
  (options: AceStepPipelineCallOptions): Promise<AudioPipelineOutput<RawAudio[] | Float32Array>>;
}

/** Diffusers' `AceStepPipeline`: ACE-Step 1.5 text-to-music, 48 kHz stereo, from its guidance-distilled
 *  (turbo) checkpoints. */
export declare class AceStepPipeline {
  private constructor();
  readonly transformer: AceStepTransformer1DModel;
  readonly condition_encoder: AceStepConditionEncoder;
  readonly text_encoder: Qwen3Model;
  readonly vae: AutoencoderOobleck;
  /** The `@huggingface/tokenizers` tokenizer of the snapshot's `tokenizer/`. */
  readonly tokenizer: object;
  /** The output's sampling rate, from the VAE's config. */
  readonly sample_rate: number;
  /** Latent frames per second of audio. */
  readonly latents_per_second: number;
  /** As in Diffusers, each call gives this scheduler its schedule. */
  get scheduler(): FlowMatchEulerDiscreteScheduler;
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler);
  /** Not in Diffusers: whether this device can try the checkpoint (a supported repo id and a WebGPU
   *  device), without reading weights. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string }): Promise<{ ok: boolean; reason?: string }>;
  /** A supported repo id, or a Diffusers snapshot URL of one. Weights stream during each call, so
   *  `progress_callback` reports there, and `signal` stops the pipeline before each component it
   *  would stream next. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    transformer?: AceStepTransformer1DModel;
    condition_encoder?: AceStepConditionEncoder;
    text_encoder?: Qwen3Model;
    vae?: AutoencoderOobleck;
    scheduler?: FlowMatchEulerDiscreteScheduler;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers: stays active for the pipeline's lifetime, stopping subsequent weight streams when aborted. */
    signal?: AbortSignal;
  }): Promise<AceStepPipeline>;
  /** Diffusers' `enable_model_cpu_offload`: free each component's weights after the stage that uses
   *  them and stream them again on the next call, so about one component is on the GPU at a time.
   *  Without it, components stay on the GPU. Components named in `_exclude_from_cpu_offload` stay too.
   *  One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  /** Diffusers' `_exclude_from_cpu_offload`: the components `enable_model_cpu_offload` keeps on the GPU. */
  _exclude_from_cpu_offload: readonly ("text_encoder" | "condition_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device this pipeline created. */
  dispose(): Promise<void>;
}

// ── DreamLite ─────────────────────────────────────────────────────────────────

/** `DreamLiteUNetModel`: DreamLite's denoiser. */
export declare class DreamLiteUNetModel {
  private constructor();
  /** The parsed `unet/config.json`. */
  readonly config: object;
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "unet"; revision?: string }): Promise<DreamLiteUNetModel>;
}

/** The arguments of Diffusers' `DreamLiteMobilePipeline.__call__` this pipeline takes, for text-to-image. */
export interface DreamLiteMobilePipelineCallOptions {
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
  generator?: Generator;
  /** `"latent"` returns the final latents, `[4, height / 8, width / 8]`. */
  output_type?: "pil" | "latent";
  /** Default 200: the prompt tokens kept, the rest truncated. */
  max_sequence_length?: number;
  /** Not in Diffusers' DreamLite call: runs after every denoising step; returning `{ latents }` replaces them. */
  callback_on_step_end?: StepEndCallback<DreamLiteMobilePipeline>;
  /** The latents reach `callback_on_step_end` only when this names them. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

/** Diffusers' `DreamLitePipelineOutput`. */
export interface DreamLitePipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

export interface DreamLiteMobilePipeline {
  (options: DreamLiteMobilePipelineCallOptions & { output_type: "latent" }): Promise<DreamLitePipelineOutput<Float32Array>>;
  (options: DreamLiteMobilePipelineCallOptions & { output_type?: "pil" }): Promise<DreamLitePipelineOutput>;
  (options: DreamLiteMobilePipelineCallOptions): Promise<DreamLitePipelineOutput<RawImage[] | Float32Array>>;
}

/** Diffusers' `DreamLiteMobilePipeline`, for text-to-image (editing an `image` is not supported yet). */
export declare class DreamLiteMobilePipeline {
  private constructor();
  readonly unet: DreamLiteUNetModel;
  readonly text_encoder: Qwen3VLForConditionalGeneration;
  /** The `@huggingface/tokenizers` tokenizer of the snapshot's `tokenizer/`. */
  readonly tokenizer: object;
  /** The snapshot's 8x `AutoencoderTiny`. Assigning another frees the current one's weights. */
  get vae(): AutoencoderTiny;
  set vae(vae: AutoencoderTiny);
  /** As in Diffusers, each call gives this scheduler its schedule. */
  get scheduler(): FlowMatchEulerDiscreteScheduler;
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler);
  /** The VAE's spatial factor. */
  readonly vae_scale_factor: number;
  /** Not in Diffusers: whether this device can try the checkpoint (a supported repo id and a WebGPU
   *  device), without reading weights. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string }): Promise<{ ok: boolean; reason?: string }>;
  /** A supported repo id, or a Diffusers snapshot URL of one. Weights stream during each call, so
   *  `progress_callback` reports there, and `signal` stops the pipeline before each component it
   *  would stream next. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    unet?: DreamLiteUNetModel;
    /** Must stream from a snapshot: a `text_encoder` loaded with `gguf_file` is refused. */
    text_encoder?: Qwen3VLForConditionalGeneration;
    vae?: AutoencoderTiny;
    scheduler?: FlowMatchEulerDiscreteScheduler;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers: stays active for the pipeline's lifetime, stopping subsequent weight streams when aborted. */
    signal?: AbortSignal;
  }): Promise<DreamLiteMobilePipeline>;
  /** Diffusers' `enable_model_cpu_offload`: free each component's weights after the stage that uses
   *  them and stream them again on the next call, so about one component is on the GPU at a time.
   *  Without it, components stay on the GPU. Components named in `_exclude_from_cpu_offload` stay too.
   *  One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  /** Diffusers' `_exclude_from_cpu_offload`: the components `enable_model_cpu_offload` keeps on the GPU. */
  _exclude_from_cpu_offload: readonly ("text_encoder" | "unet" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device this pipeline created. */
  dispose(): Promise<void>;
}

// ── Ideogram 4.6 ──────────────────────────────────────────────────────────────

/** `Ideogram46Transformer2DModel`: the denoiser, from the bitsandbytes NF4 checkpoint. */
export declare class Ideogram46Transformer2DModel {
  private constructor();
  /** The parsed `transformer/config.json`. */
  readonly config: object;
  /** `token`: as `Ideogram46Pipeline.from_pretrained`'s. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "transformer"; revision?: string; token?: string }): Promise<Ideogram46Transformer2DModel>;
}

/** transformers' `Qwen3VLModel`: Ideogram 4.6's text encoder, whose language model runs from bitsandbytes NF4 weights. */
export declare class Qwen3VLModel {
  private constructor();
  /** The parsed `text_encoder/config.json`. */
  readonly config: object;
  /** `token`: as `Ideogram46Pipeline.from_pretrained`'s. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: { subfolder?: "text_encoder"; revision?: string; token?: string }): Promise<Qwen3VLModel>;
}

/** The arguments of Diffusers' `Ideogram46Pipeline.__call__` this pipeline takes, for text-to-image. */
export interface Ideogram46PipelineCallOptions {
  prompt: string;
  /** Default 2048 each; pass both or neither. Multiples of 16, each side 256 to 8192, at most 4096x4096
   *  pixels, and an aspect ratio of at most 6:1. */
  height?: number;
  width?: number;
  /** Default 12. */
  num_inference_steps?: number;
  num_images_per_prompt?: 1;
  generator?: Generator;
  /** `[height / 16 * width / 16, 128]` noise, overriding the generator's. */
  latents?: Float32Array;
  /** Default 1: one pass per step. Only 1 in this release. */
  guidance_scale?: number;
  /** The guidance's second prompt; unused at `guidance_scale` 1. */
  negative_prompt?: string;
  /** `"latent"` returns the final latents, `[height / 16 * width / 16, 128]`. */
  output_type?: "pil" | "latent";
  /** Default true. Restores unedited pixels from a reference image, so it does nothing for text-to-image. */
  snapback?: boolean;
  /** Not supported yet: this release generates from text only. */
  reference_images?: undefined;
  /** `scale` multiplies every active LoRA adapter for this call. */
  attention_kwargs?: { scale?: number };
  /** Runs after every denoising step; returning `{ latents }` replaces them. */
  callback_on_step_end?: StepEndCallback<Ideogram46Pipeline>;
  /** Unlike Diffusers, whose default is `["latents"]`, the default is `[]`: the latents reach
   *  `callback_on_step_end` only when this names them. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  progress_callback?: PipelineProgressCallback;
  /** Not in Diffusers: stops the call between stages and denoising steps, rejecting with the signal's reason. */
  signal?: AbortSignal;
}

/** Diffusers' `Ideogram46PipelineOutput`. */
export interface Ideogram46PipelineOutput<TImages = RawImage[]> {
  images: TImages;
}

export interface Ideogram46Pipeline {
  (options: Ideogram46PipelineCallOptions & { output_type: "latent" }): Promise<Ideogram46PipelineOutput<Float32Array>>;
  (options: Ideogram46PipelineCallOptions & { output_type?: "pil" }): Promise<Ideogram46PipelineOutput>;
  (options: Ideogram46PipelineCallOptions): Promise<Ideogram46PipelineOutput<RawImage[] | Float32Array>>;
}

/** Diffusers' `Ideogram46Pipeline`, for text-to-image from the NF4 checkpoint (reference images are not
 *  supported yet). The prompt is encoded as written: Diffusers' pipeline has no prompt upsampler. */
export declare class Ideogram46Pipeline {
  private constructor();
  readonly transformer: Ideogram46Transformer2DModel;
  readonly text_encoder: Qwen3VLModel;
  readonly vae: AutoencoderKLFlux2;
  /** The `@huggingface/tokenizers` tokenizer of the snapshot's `tokenizer/`. */
  readonly tokenizer: object;
  /** The pipeline's `register_to_config` values: `min_image_side`, the schedule's `mu`, `std` and `alpha`,
   *  and `max_sequence_length`. */
  readonly config: { readonly min_image_side: number; readonly mu: number; readonly std: number; readonly alpha: number; readonly max_sequence_length: number };
  /** As in Diffusers, each call gives this scheduler its schedule. */
  get scheduler(): FlowMatchEulerDiscreteScheduler;
  set scheduler(scheduler: FlowMatchEulerDiscreteScheduler);
  /** The VAE's spatial factor. */
  readonly vae_scale_factor: number;
  /** Not in Diffusers: whether this device can try the checkpoint (a supported repo id and a WebGPU
   *  device), without reading weights. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string }): Promise<{ ok: boolean; reason?: string }>;
  /** A supported repo id, or a Diffusers snapshot URL of one. Weights stream during each call, so
   *  `progress_callback` reports there, and `signal` stops the pipeline before each component it
   *  would stream next. The config values replace the snapshot's. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: {
    revision?: string;
    /** The repo is gated: a Hugging Face access token that can read it, sent to the Hub and nowhere else. */
    token?: string;
    transformer?: Ideogram46Transformer2DModel;
    text_encoder?: Qwen3VLModel;
    vae?: AutoencoderKLFlux2;
    scheduler?: FlowMatchEulerDiscreteScheduler;
    min_image_side?: number;
    mu?: number;
    /** Positive, finite standard deviation of the logit-normal schedule. */
    std?: number;
    alpha?: number;
    max_sequence_length?: number;
    /** Not in Diffusers, and rarely needed: the device to run on instead of one made for this pipeline. See `PipelineDevice`. */
    device?: PipelineDevice;
    /** Not in Diffusers. */
    progress_callback?: (event: LoadProgressEvent) => void;
    /** Not in Diffusers: stays active for the pipeline's lifetime, stopping subsequent weight streams when aborted. */
    signal?: AbortSignal;
  }): Promise<Ideogram46Pipeline>;
  /** Diffusers' `load_lora_weights`: `path` is a supported LoRA repo id (`SUPPORTED_MODELS`, its
   *  first file by default), a `.safetensors` file URL, or a snapshot URL holding `weight_name`
   *  (default `pytorch_lora_weights.safetensors`), in PEFT or Kohya key layout under Diffusers' module
   *  names. The adapter is named `adapter_name` (default `default_<n>`), becomes the only active
   *  adapter at weight 1, and stays unfused. */
  load_lora_weights(path: string, options?: { weight_name?: string; adapter_name?: string; revision?: string }): Promise<void>;
  set_adapters(adapter_names: string | readonly string[], adapter_weights?: number | readonly number[]): void;
  get_active_adapters(): string[];
  get_list_adapters(): { transformer: string[] };
  delete_adapters(adapter_names: string | readonly string[]): void;
  unload_lora_weights(): void;
  disable_lora(): void;
  enable_lora(): void;
  /** Diffusers' `enable_model_cpu_offload`: free each component's weights after the stage that uses
   *  them and stream them again on the next call, so about one component is on the GPU at a time.
   *  Without it, components stay on the GPU. Components named in `_exclude_from_cpu_offload` stay too.
   *  One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  /** Diffusers' `_exclude_from_cpu_offload`: the components `enable_model_cpu_offload` keeps on the GPU. */
  _exclude_from_cpu_offload: readonly ("text_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device this pipeline created. */
  dispose(): Promise<void>;
}

// ── modular pipelines of the standard checkpoints ────────────────────────────

/** Diffusers' `ClassifierFreeGuidance`, the guider of the modular Qwen-Image 2.1 and Wan pipelines: each
 *  step also predicts without the prompt (on `negative_prompt`, default `""`) and takes
 *  `uncond + guidance_scale * (cond - uncond)`. Default `guidance_scale` is 7.5; guidance is off at 1,
 *  and a scale below 1 is refused. */
export declare class ClassifierFreeGuidance {
  constructor(options?: { guidance_scale?: number });
  guidance_scale: number;
}

/** The inputs of QwenImage21AutoBlocks: text to image, or editing `image`. */
export interface QwenImage21ModularCallOptions extends Omit<QwenImage21PipelineCallOptions,
  "true_cfg_scale" | "output_type" | "callback_on_step_end" | "callback_on_step_end_tensor_inputs"> {
  callback_on_step_end?: StepEndCallback<QwenImage21ModularPipeline>;
  /** Not in Diffusers' modular pipelines (which insert step callbacks separately): the latents reach
   *  `callback_on_step_end` only when this names them; default `[]`. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** What to return; this release returns the images. */
  output?: "images";
}

export interface QwenImage21ModularPipeline {
  (options: QwenImage21ModularCallOptions): Promise<RawImage[]>;
}

/** Diffusers' `QwenImage21ModularPipeline`, which `QwenImage21Pipeline` runs: the guider's scale is its
 *  `true_cfg_scale`. As in Diffusers, a checkpoint whose `model_index.json` saves `sample_sigmas` (Turbo)
 *  loads as `QwenImage21TurboModularPipeline`. */
export declare class QwenImage21ModularPipeline {
  protected constructor();
  static checkAvailability: typeof QwenImage21Pipeline.checkAvailability;
  /** Weights stream on first use. The options are `QwenImage21Pipeline.from_pretrained`'s
   *  but the components, which `update_components` supplies. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: Omit<NonNullable<Parameters<typeof QwenImage21Pipeline.from_pretrained>[1]>,
    "transformer" | "text_encoder" | "vae" | "processor" | "scheduler">): Promise<QwenImage21ModularPipeline>;
  /** Read the components `update_components` did not supply; required before the first call, as in
   *  Diffusers. Weights stream during calls. */
  load_components(): Promise<void>;
  /** Once the components are loaded, only the vae, scheduler and guider can be replaced. Turbo has no guider. */
  update_components(components: { transformer?: QwenImage21Transformer2DModel; text_encoder?: Qwen3VLForConditionalGeneration;
    processor?: Qwen3VLProcessor; vae?: AutoencoderKLQwenImage21 | AutoencoderTiny; scheduler?: FlowMatchEulerDiscreteScheduler;
    guider?: ClassifierFreeGuidance }): void;
  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  readonly transformer: QwenImage21Transformer2DModel | null;
  readonly text_encoder: Qwen3VLForConditionalGeneration | null;
  readonly processor: Qwen3VLProcessor | null;
  readonly vae: AutoencoderKLQwenImage21 | AutoencoderTiny | null;
  readonly scheduler: FlowMatchEulerDiscreteScheduler | null;
  /** Guidance scale 1 (off) until replaced; null for Turbo. */
  readonly guider: ClassifierFreeGuidance | null;
  /** `QwenImage21Pipeline`'s LoRA methods, once the components are loaded. */
  load_lora_weights: QwenImage21Pipeline["load_lora_weights"];
  set_adapters: QwenImage21Pipeline["set_adapters"];
  get_active_adapters: QwenImage21Pipeline["get_active_adapters"];
  get_list_adapters: QwenImage21Pipeline["get_list_adapters"];
  delete_adapters: QwenImage21Pipeline["delete_adapters"];
  unload_lora_weights: QwenImage21Pipeline["unload_lora_weights"];
  disable_lora: QwenImage21Pipeline["disable_lora"];
  enable_lora: QwenImage21Pipeline["enable_lora"];
  /** As `QwenImage21Pipeline`'s, also before `load_components`. One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  _exclude_from_cpu_offload: readonly ("text_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device; `load_components` loads again. */
  dispose(): Promise<void>;
}

/** Diffusers' `QwenImage21TurboModularPipeline`: it samples the `sample_sigmas` the checkpoint saves
 *  (`sigmas` replaces them) and has no guider, so `negative_prompt` is unused. */
export declare class QwenImage21TurboModularPipeline extends QwenImage21ModularPipeline {}

/** The inputs of Flux2KleinAutoBlocks' text-to-image workflow. */
export interface Flux2KleinModularCallOptions extends Omit<Flux2KleinPipelineCallOptions,
  "prompt" | "guidance_scale" | "output_type" | "prompt_embeds" | "release_transformer_before_decode" | "callback_on_step_end" | "callback_on_step_end_tensor_inputs"> {
  /** A non-empty string. */
  prompt: string;
  callback_on_step_end?: StepEndCallback<Flux2KleinModularPipeline>;
  /** Not in Diffusers' modular pipelines (which insert step callbacks separately): the latents reach
   *  `callback_on_step_end` only when this names them; default `[]`. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** What to return; this release returns the images. */
  output?: "images";
}

export interface Flux2KleinModularPipeline {
  (options: Flux2KleinModularCallOptions): Promise<RawImage[]>;
}

/** Diffusers' `Flux2KleinModularPipeline`, the step-distilled and guidance-free Flux2 Klein, for the Bonsai
 *  checkpoints, which `Flux2KleinPipeline` runs. Their `model_index.json` does not say `is_distilled`,
 *  which Diffusers reads as the base model's guided `Flux2KleinBaseModularPipeline`; they are distilled. */
export declare class Flux2KleinModularPipeline {
  private constructor();
  static checkAvailability: typeof Flux2KleinPipeline.checkAvailability;
  /** Reads no weights until `load_components`. The options are `Flux2KleinPipeline.from_pretrained`'s
   *  but the components, which `update_components` supplies. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: Omit<NonNullable<Parameters<typeof Flux2KleinPipeline.from_pretrained>[1]>,
    "transformer" | "text_encoder" | "tokenizer" | "vae" | "scheduler">): Promise<Flux2KleinModularPipeline>;
  /** Stream the components `update_components` did not supply onto the GPU; required before the first call. */
  load_components(): Promise<void>;
  /** Once the components are loaded, only the scheduler can be replaced. */
  update_components(components: { transformer?: Flux2Transformer2DModel; text_encoder?: Qwen3ForCausalLM; tokenizer?: Qwen2Tokenizer;
    vae?: AutoencoderKLFlux2; scheduler?: FlowMatchEulerDiscreteScheduler }): void;
  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  readonly transformer: Flux2Transformer2DModel | null;
  readonly text_encoder: Qwen3ForCausalLM | null;
  readonly tokenizer: Qwen2Tokenizer | null;
  readonly vae: AutoencoderKLFlux2 | null;
  readonly scheduler: FlowMatchEulerDiscreteScheduler | null;
  /** Not in Diffusers: release the GPU resources; `load_components` loads again. */
  dispose(): Promise<void>;
}

/** The inputs of WanBlocks. */
export interface WanModularCallOptions extends Omit<WanPipelineCallOptions,
  "guidance_scale" | "output_type" | "callback_on_step_end" | "callback_on_step_end_tensor_inputs"> {
  callback_on_step_end?: StepEndCallback<WanModularPipeline>;
  /** Not in Diffusers' modular pipelines (which insert step callbacks separately): the latents reach
   *  `callback_on_step_end` only when this names them; default `[]`. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** What to return; this release returns the videos, each as its frames. */
  output?: "videos";
}

export interface WanModularPipeline {
  (options: WanModularCallOptions): Promise<RawImage[][]>;
}

/** Diffusers' `WanModularPipeline`, which `WanPipeline` runs: the guider's scale is its `guidance_scale`. */
export declare class WanModularPipeline {
  private constructor();
  static checkAvailability: typeof WanPipeline.checkAvailability;
  /** Weights stream on first use. The options are `WanPipeline.from_pretrained`'s but the
   *  components, which `update_components` supplies, and `dtype`, which `load_components` takes. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: Omit<NonNullable<Parameters<typeof WanPipeline.from_pretrained>[1]>,
    "transformer" | "text_encoder" | "vae" | "scheduler" | "dtype">): Promise<WanModularPipeline>;
  /** Read the components `update_components` did not supply; required before the first call. `dtype` is
   *  `WanPipeline.from_pretrained`'s. Weights stream during calls. */
  load_components(options?: { dtype?: ComputeDtype }): Promise<void>;
  /** Once the components are loaded, only the scheduler and guider can be replaced. */
  update_components(components: { transformer?: WanTransformer3DModel; text_encoder?: UMT5EncoderModel; vae?: AutoencoderKLWan;
    scheduler?: UniPCMultistepScheduler; guider?: ClassifierFreeGuidance }): void;
  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  readonly transformer: WanTransformer3DModel | null;
  readonly text_encoder: UMT5EncoderModel | null;
  /** The `@huggingface/tokenizers` tokenizer of the snapshot's `tokenizer/`, once loaded. */
  readonly tokenizer: object | null;
  readonly vae: AutoencoderKLWan | null;
  readonly scheduler: UniPCMultistepScheduler | null;
  /** Guidance scale 5 until replaced. */
  readonly guider: ClassifierFreeGuidance;
  /** `WanPipeline`'s LoRA methods, once the components are loaded. */
  load_lora_weights: WanPipeline["load_lora_weights"];
  set_adapters: WanPipeline["set_adapters"];
  unload_lora_weights: WanPipeline["unload_lora_weights"];
  /** As `WanPipeline`'s, also before `load_components`. One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  _exclude_from_cpu_offload: readonly ("text_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device; `load_components` loads again. */
  dispose(): Promise<void>;
}

/** The inputs of DreamLite's blocks. The checkpoint is guidance-distilled, so there is no guider. */
export interface DreamLiteMobileModularCallOptions extends Omit<DreamLiteMobilePipelineCallOptions,
  "guidance_scale" | "image_guidance_scale" | "output_type" | "callback_on_step_end" | "callback_on_step_end_tensor_inputs"> {
  callback_on_step_end?: StepEndCallback<DreamLiteMobileModularPipeline>;
  /** Not in Diffusers' modular pipelines (which insert step callbacks separately): the latents reach
   *  `callback_on_step_end` only when this names them; default `[]`. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** What to return; this release returns the images. */
  output?: "images";
}

export interface DreamLiteMobileModularPipeline {
  (options: DreamLiteMobileModularCallOptions): Promise<RawImage[]>;
}

/** A modular pipeline for `DreamLiteMobilePipeline` checkpoints, which Diffusers does not define;
 *  `DreamLiteMobilePipeline` runs it. */
export declare class DreamLiteMobileModularPipeline {
  private constructor();
  static checkAvailability: typeof DreamLiteMobilePipeline.checkAvailability;
  /** Weights stream on first use. The options are `DreamLiteMobilePipeline.from_pretrained`'s
   *  but the components, which `update_components` supplies. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: Omit<NonNullable<Parameters<typeof DreamLiteMobilePipeline.from_pretrained>[1]>,
    "unet" | "text_encoder" | "vae" | "scheduler">): Promise<DreamLiteMobileModularPipeline>;
  /** Read the components `update_components` did not supply; required before the first call. Weights stream during calls. */
  load_components(): Promise<void>;
  /** Once the components are loaded, only the VAE and scheduler can be replaced. */
  update_components(components: { unet?: DreamLiteUNetModel; text_encoder?: Qwen3VLForConditionalGeneration; vae?: AutoencoderTiny;
    scheduler?: FlowMatchEulerDiscreteScheduler }): void;
  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  readonly unet: DreamLiteUNetModel | null;
  readonly text_encoder: Qwen3VLForConditionalGeneration | null;
  /** The `@huggingface/tokenizers` tokenizer of the snapshot's `tokenizer/`, once loaded. */
  readonly tokenizer: object | null;
  readonly vae: AutoencoderTiny | null;
  readonly scheduler: FlowMatchEulerDiscreteScheduler | null;
  /** As `DreamLiteMobilePipeline`'s, also before `load_components`. One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  _exclude_from_cpu_offload: readonly ("text_encoder" | "unet" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device; `load_components` loads again. */
  dispose(): Promise<void>;
}

/** The inputs of Ideogram46AutoBlocks for text to image. The blocks run one pass per step: there is no guider. */
export interface Ideogram46ModularCallOptions extends Omit<Ideogram46PipelineCallOptions,
  "guidance_scale" | "negative_prompt" | "snapback" | "output_type" | "callback_on_step_end" | "callback_on_step_end_tensor_inputs"> {
  callback_on_step_end?: StepEndCallback<Ideogram46ModularPipeline>;
  /** Not in Diffusers' modular pipelines (which insert step callbacks separately): the latents reach
   *  `callback_on_step_end` only when this names them; default `[]`. */
  callback_on_step_end_tensor_inputs?: readonly ["latents"] | readonly [];
  /** What to return; this release returns the images. */
  output?: "images";
}

export interface Ideogram46ModularPipeline {
  (options: Ideogram46ModularCallOptions): Promise<RawImage[]>;
}

/** Diffusers' `Ideogram46ModularPipeline`, which `Ideogram46Pipeline` runs. */
export declare class Ideogram46ModularPipeline {
  private constructor();
  static checkAvailability: typeof Ideogram46Pipeline.checkAvailability;
  /** Weights stream on first use. The options are `Ideogram46Pipeline.from_pretrained`'s
   *  but the components, which `update_components` supplies. */
  static from_pretrained(pretrained_model_name_or_path: string, options?: Omit<NonNullable<Parameters<typeof Ideogram46Pipeline.from_pretrained>[1]>,
    "transformer" | "text_encoder" | "vae" | "scheduler">): Promise<Ideogram46ModularPipeline>;
  /** Read the components `update_components` did not supply; required before the first call. Weights stream during calls. */
  load_components(): Promise<void>;
  /** Once the components are loaded, only the scheduler can be replaced. */
  update_components(components: { transformer?: Ideogram46Transformer2DModel; text_encoder?: Qwen3VLModel; vae?: AutoencoderKLFlux2;
    scheduler?: FlowMatchEulerDiscreteScheduler }): void;
  /** Each component is null (Diffusers' None) until `load_components` or `update_components` supplies it. */
  readonly transformer: Ideogram46Transformer2DModel | null;
  readonly text_encoder: Qwen3VLModel | null;
  /** The `@huggingface/tokenizers` tokenizer of the snapshot's `tokenizer/`, once loaded. */
  readonly tokenizer: object | null;
  readonly vae: AutoencoderKLFlux2 | null;
  readonly scheduler: FlowMatchEulerDiscreteScheduler | null;
  /** As in Diffusers: 8 without a VAE, and the transformer's 2x2 patches. */
  readonly vae_scale_factor: number;
  readonly patch_size: number;
  /** 2048. */
  readonly default_height: number;
  readonly default_width: number;
  /** `Ideogram46Pipeline`'s LoRA methods, once the components are loaded. */
  load_lora_weights: Ideogram46Pipeline["load_lora_weights"];
  set_adapters: Ideogram46Pipeline["set_adapters"];
  get_active_adapters: Ideogram46Pipeline["get_active_adapters"];
  get_list_adapters: Ideogram46Pipeline["get_list_adapters"];
  delete_adapters: Ideogram46Pipeline["delete_adapters"];
  unload_lora_weights: Ideogram46Pipeline["unload_lora_weights"];
  disable_lora: Ideogram46Pipeline["disable_lora"];
  enable_lora: Ideogram46Pipeline["enable_lora"];
  /** As `Ideogram46Pipeline`'s, also before `load_components`. One-way: cannot be disabled once enabled. */
  enable_model_cpu_offload(): void;
  _exclude_from_cpu_offload: readonly ("text_encoder" | "transformer" | "vae")[];
  /** Not in Diffusers: free the resident weights and release the GPU device; `load_components` loads again. */
  dispose(): Promise<void>;
}

// ── any pipeline ──────────────────────────────────────────────────────────────

/** Any pipeline `DiffusionPipeline.from_pretrained` loads; tell them apart with `instanceof`. */
export type AnyDiffusionPipeline = PipelineClasses[keyof PipelineClasses];

interface PipelineConstructors {
  QwenImage21Pipeline: typeof QwenImage21Pipeline;
  Flux2KleinPipeline: typeof Flux2KleinPipeline;
  WanPipeline: typeof WanPipeline;
  AceStepPipeline: typeof AceStepPipeline;
  DreamLiteMobilePipeline: typeof DreamLiteMobilePipeline;
  Ideogram46Pipeline: typeof Ideogram46Pipeline;
}
type PipelineClasses = { [K in keyof PipelineConstructors]: PipelineConstructors[K]["prototype"] };
type PipelineOptions = { [K in keyof PipelineConstructors]: NonNullable<Parameters<PipelineConstructors[K]["from_pretrained"]>[1]> };

/** What `DiffusionPipeline.from_pretrained` resolves to: for a supported repo id written as a
 *  literal, that checkpoint's pipeline (never, for a modular one); for any other string, a
 *  pipeline to tell apart with `instanceof`. */
export type PipelineOf<Id extends string> = Id extends keyof SupportedPipelineOf
  ? SupportedPipelineOf[Id] extends keyof PipelineClasses ? PipelineClasses[SupportedPipelineOf[Id]] : never
  : AnyDiffusionPipeline;

/** `DiffusionPipeline.from_pretrained`'s options, components to replace the checkpoint's among
 *  them: for a supported repo id written as a literal, those of that checkpoint's pipeline's
 *  `from_pretrained`; for any other string, those of any of the pipelines. */
export type PipelineOptionsOf<Id extends string> = Id extends keyof SupportedPipelineOf
  ? SupportedPipelineOf[Id] extends keyof PipelineOptions ? PipelineOptions[SupportedPipelineOf[Id]] : never
  : PipelineOptions[keyof PipelineOptions];

/** Diffusers' `DiffusionPipeline`: `from_pretrained` loads whichever pipeline the checkpoint is. */
export declare class DiffusionPipeline {
  private constructor();
  /** Not in Diffusers: `checkAvailability` of the pipeline the checkpoint is. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string; gguf_file?: string }): Promise<{ ok: boolean; reason?: string }>;
  static from_pretrained<Id extends string>(pretrained_model_name_or_path: Id, options?: PipelineOptionsOf<Id>): Promise<PipelineOf<Id>>;
  /** True for a standard pipeline instance. */
  static [Symbol.hasInstance](value: unknown): boolean;
}

interface ModularConstructors {
  QwenImage21Pipeline: typeof QwenImage21ModularPipeline;
  Flux2KleinPipeline: typeof Flux2KleinModularPipeline;
  WanPipeline: typeof WanModularPipeline;
  DreamLiteMobilePipeline: typeof DreamLiteMobileModularPipeline;
  Ideogram46Pipeline: typeof Ideogram46ModularPipeline;
  Flux3DistilledModularPipeline: typeof Flux3DistilledModularPipeline;
  KandinskyImageSRModularPipeline: typeof KandinskyImageSRModularPipeline;
}
type ModularClasses = { [K in keyof ModularConstructors]: ModularConstructors[K]["prototype"] };
type ModularOptions = { [K in keyof ModularConstructors]: NonNullable<Parameters<ModularConstructors[K]["from_pretrained"]>[1]> };

/** Any pipeline `ModularPipeline.from_pretrained` loads; `instanceof` tells them apart. */
export type AnyModularPipeline = ModularClasses[keyof ModularClasses];

/** What `ModularPipeline.from_pretrained` resolves to: for a supported repo id written as a literal,
 *  that checkpoint's modular pipeline; for any other string, one to tell apart with `instanceof`. */
export type ModularPipelineOf<Id extends string> = Id extends keyof SupportedPipelineOf
  ? SupportedPipelineOf[Id] extends keyof ModularClasses ? ModularClasses[SupportedPipelineOf[Id]] : never
  : AnyModularPipeline;

/** `ModularPipeline.from_pretrained`'s options: for a supported repo id written as a literal, those of
 *  that checkpoint's modular pipeline; for any other string, those of any of them. */
export type ModularPipelineOptionsOf<Id extends string> = Id extends keyof SupportedPipelineOf
  ? SupportedPipelineOf[Id] extends keyof ModularOptions ? ModularOptions[SupportedPipelineOf[Id]] : never
  : ModularOptions[keyof ModularOptions];

/** Diffusers' `ModularPipeline.from_pretrained`: the modular pipeline a checkpoint is. A repo's
 *  `modular_model_index.json` names it; a standard snapshot's `model_index.json` pipeline maps to one. */
export declare class ModularPipeline {
  private constructor();
  /** Not in Diffusers: `checkAvailability` of the pipeline the checkpoint is. Never throws. */
  static checkAvailability(pretrained_model_name_or_path: string, options?: { revision?: string; gguf_file?: string }): Promise<{ ok: boolean; reason?: string }>;
  static from_pretrained<Id extends string>(pretrained_model_name_or_path: Id, options?: ModularPipelineOptionsOf<Id>): Promise<ModularPipelineOf<Id>>;
  static [Symbol.hasInstance](value: unknown): boolean;
}

// Declarations above without `export` are helpers of the exported ones, not public names.
export {};
