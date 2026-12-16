import { ComponentBase, readComponentConfig, resolveSingleFile, type FromPretrainedOptions } from "../../loaders/hub.ts";
import type { FirstBlockCacheConfig } from "../../hooks/cache.ts";
import type { ComputeDtype } from "../../quantizers/quantization.ts";
import { readComponentFiles, readComponentWeightMap, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import type { UMT5Config } from "./umt5-encoder.ts";
import type { WanTransformerConfig } from "./wan-transformer.ts";
import type { WanVaeConfig } from "./wan-vae.ts";

/** `WanTransformer3DModel`: the denoiser. */
export class WanTransformer3DModel extends ComponentBase<WanTransformerConfig, ComponentWeightFiles> {
  /** The precision the denoising steps' linear layers and attention compute in. */
  readonly dtype: "float32" | "float16";
  /** Diffusers' `_cache_config`: what `enable_cache` was given. */
  _cache_config: FirstBlockCacheConfig | null = null;

  private constructor(config: WanTransformerConfig, source: ComponentWeightFiles, dtype: "float32" | "float16") {
    super(config, source);
    this.dtype = dtype;
  }

  /** From a Hub repo ID or Diffusers snapshot URL. `variant`, as in Diffusers, loads
   *  `diffusion_pytorch_model.<variant>.safetensors`, e.g. the half-size `"fp16"`; `dtype`, as in
   *  Diffusers, is the precision to compute in whatever the file holds (default `"float32"`;
   *  `"bfloat16"` runs in `"float16"` since WebGPU lacks bfloat16 arithmetic). */
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "transformer", revision, variant, dtype = "float32" }: FromPretrainedOptions & { variant?: string; dtype?: ComputeDtype } = {}): Promise<WanTransformer3DModel> {
    const { config, root } = await readComponentConfig<WanTransformerConfig>("WanTransformer3DModel", pretrained_model_name_or_path, subfolder, "transformer", {
      pipeline: "WanPipeline", revision,
      files: ["transformer/config.json", variant ? `transformer/diffusion_pytorch_model.${variant}.safetensors` : "transformer/"],
    });
    return new WanTransformer3DModel(config,
      { root, weight_map: variant ? null : await readComponentWeightMap(root, "transformer"), variant },
      dtype === "bfloat16" ? "float16" : dtype);
  }

  get is_cache_enabled(): boolean { return this._cache_config !== null; }

  /** Diffusers' `enable_cache`, for a `FirstBlockCacheConfig`: calls from then on skip the blocks
   *  after the first in passes that change little, the prompt and the negative prompt each
   *  against its own earlier passes. It changes the output. */
  enable_cache(config: FirstBlockCacheConfig): void {
    if (this._cache_config) throw new Error("Caching has already been enabled: call disable_cache() before enabling another");
    this._cache_config = config;
  }

  disable_cache(): void { this._cache_config = null; }
}

/** transformers' `UMT5EncoderModel`: the text encoder, its weights a GGUF in llama.cpp's `t5encoder` layout. */
export class UMT5EncoderModel extends ComponentBase<UMT5Config, { readonly gguf_file: string }> {
  /** Read the config from the snapshot's `text_encoder/` and the weights from `gguf_file`. */
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "text_encoder", revision, gguf_file }: FromPretrainedOptions & { gguf_file?: string } = {}): Promise<UMT5EncoderModel> {
    if (gguf_file === undefined) throw new Error("UMT5EncoderModel needs gguf_file: the text encoder's weights load from a GGUF");
    const { config } = await readComponentConfig<UMT5Config>("UMT5EncoderModel", pretrained_model_name_or_path, subfolder, "text_encoder",
      { pipeline: "WanPipeline", revision, files: ["text_encoder/config.json"] });
    return new UMT5EncoderModel(config, { gguf_file: await resolveSingleFile(gguf_file) });
  }
}

/** `AutoencoderKLWan`: the video autoencoder. */
export class AutoencoderKLWan extends ComponentBase<WanVaeConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string, { subfolder = "vae", revision }: FromPretrainedOptions = {}): Promise<AutoencoderKLWan> {
    const { config, source } = await readComponentFiles<WanVaeConfig>("WanPipeline", "AutoencoderKLWan", pretrained_model_name_or_path, subfolder, "vae", revision);
    return new AutoencoderKLWan(config, source);
  }
}
