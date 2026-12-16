import type { ResourceRoot } from "../../utils/model-io/resource-root-io.ts";
import { readComponentFiles } from "../../loaders/component-weights.ts";
import type { GGUFQuantizationConfig, ComputeDtype } from "../../quantizers/quantization.ts";
import { ComponentBase, loadSingleFileGgufConfig, readComponentConfig, type FromPretrainedOptions } from "../../loaders/hub.ts";
import type { KandinskyImageSRTransformerConfig, KandinskyImageSRWeightSource } from "./kandinsky-image-sr-transformer.ts";

/** `vae/config.json`. */
interface AutoencoderKLConfig {
  latent_channels: number;
  block_out_channels: number[];
  layers_per_block: number;
  scaling_factor: number;
  norm_num_groups: number;
  mid_block_add_attention: boolean;
  use_quant_conv: boolean;
  use_post_quant_conv: boolean;
}

/** Diffusers' `KandinskyImageSRTransformer3DModel`: the text-free denoiser, its conditioning stored per supported timestep. */
export class KandinskyImageSRTransformer3DModel extends ComponentBase<KandinskyImageSRTransformerConfig, KandinskyImageSRWeightSource> {
  /** From a Diffusers snapshot's `transformer` folder (BF16 safetensors). Its activations stay float32 whatever `dtype` is. */
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "transformer", revision }: FromPretrainedOptions & { dtype?: ComputeDtype } = {}): Promise<KandinskyImageSRTransformer3DModel> {
    const { config, source } = await readComponentFiles<KandinskyImageSRTransformerConfig>(
      "KandinskyImageSRModularPipeline", "KandinskyImageSRTransformer3DModel", pretrained_model_name_or_path, subfolder, "transformer", revision);
    return new KandinskyImageSRTransformer3DModel(config, source);
  }

  /** `from_single_file(path, config=..., subfolder="transformer", quantization_config=GGUFQuantizationConfig(...))`:
   *  a GGUF, configured by the `transformer/config.json` of the snapshot `config` names. The quantized
   *  products accumulate in float32 whatever `compute_dtype` is. */
  static async from_single_file(path: string, options: {
    config: string;
    subfolder?: string;
    quantization_config: GGUFQuantizationConfig;
    dtype?: ComputeDtype;
  }): Promise<KandinskyImageSRTransformer3DModel> {
    const { config, source } = await loadSingleFileGgufConfig<KandinskyImageSRTransformerConfig>("KandinskyImageSRTransformer3DModel", path, options);
    return new KandinskyImageSRTransformer3DModel(config, source);
  }
}

/** Diffusers' `AutoencoderKL`, as FLUX.1's: no quant convolutions, BF16 weights. */
export class AutoencoderKL extends ComponentBase<AutoencoderKLConfig, { readonly root: ResourceRoot }> {
  readonly dtype: ComputeDtype;

  private constructor(config: AutoencoderKLConfig, source: { readonly root: ResourceRoot }, dtype: ComputeDtype) {
    super(config, source);
    this.dtype = dtype;
  }

  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = "vae", revision, dtype = "float32" }: FromPretrainedOptions & { dtype?: ComputeDtype } = {}): Promise<AutoencoderKL> {
    const { config, root } = await readComponentConfig<AutoencoderKLConfig>("AutoencoderKL", pretrained_model_name_or_path, subfolder, "vae",
      { pipeline: "KandinskyImageSRModularPipeline", revision });
    if (config.use_quant_conv || config.use_post_quant_conv || config.norm_num_groups !== 32 || !config.mid_block_add_attention) {
      throw new Error("AutoencoderKL: only FLUX.1's layout is supported (no quant convolutions, 32 groups, mid-block attention)");
    }
    return new AutoencoderKL(config, { root }, dtype);
  }
}
