// Components hold their config and weight locations. Weights stream to the GPU during generation.
import type { GGUFQuantizationConfig } from "../../quantizers/quantization.ts";
import { ComponentBase, loadSingleFileGgufConfig, type FromPretrainedOptions } from "../../loaders/hub.ts";
import { readComponentFiles, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import type { QwenImage21TransformerConfig } from "./qwen-image21-transformer-config.ts";
import type { QwenImage21VaeConfig } from "./qwen-image21-vae-config.ts";

/** `QwenImage21Transformer2DModel`: the denoiser. */
export class QwenImage21Transformer2DModel extends ComponentBase<QwenImage21TransformerConfig, ComponentWeightFiles | { readonly gguf: string }> {
  /** From a Hub repo ID or Diffusers snapshot URL; `subfolder` is fixed to `"transformer"`. */
  static async from_pretrained(pretrained_model_name_or_path: string, { subfolder = "transformer", revision }: FromPretrainedOptions = {}): Promise<QwenImage21Transformer2DModel> {
    const { config, source } = await readComponentFiles<QwenImage21TransformerConfig>(
      "QwenImage21Pipeline", "QwenImage21Transformer2DModel", pretrained_model_name_or_path, subfolder, "transformer", revision);
    return new QwenImage21Transformer2DModel(config, source);
  }

  /**
   * From one GGUF file, as Diffusers' `from_single_file(path, config=..., subfolder="transformer",
   * quantization_config=GGUFQuantizationConfig(...))`. `config` is the Diffusers snapshot whose
   * `transformer/config.json` describes the architecture (Diffusers defaults it to the base
   * repo; pass it explicitly here).
   */
  static async from_single_file(path: string, options: {
    config: string;
    subfolder?: string;
    quantization_config: GGUFQuantizationConfig;
  }): Promise<QwenImage21Transformer2DModel> {
    const { config, source } = await loadSingleFileGgufConfig<QwenImage21TransformerConfig>("QwenImage21Transformer2DModel", path, options);
    return new QwenImage21Transformer2DModel(config, source);
  }
}

/** `AutoencoderKLQwenImage21`: the image autoencoder. */
export class AutoencoderKLQwenImage21 extends ComponentBase<QwenImage21VaeConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string, { subfolder = "vae", revision }: FromPretrainedOptions = {}): Promise<AutoencoderKLQwenImage21> {
    const { config, source } = await readComponentFiles<QwenImage21VaeConfig>(
      "QwenImage21Pipeline", "AutoencoderKLQwenImage21", pretrained_model_name_or_path, subfolder, "vae", revision);
    return new AutoencoderKLQwenImage21(config, source);
  }
}
