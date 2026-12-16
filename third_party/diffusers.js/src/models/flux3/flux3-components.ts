import type { GGUFQuantizationConfig } from "../../quantizers/quantization.ts";
import { ComponentBase, loadSingleFileGgufConfig } from "../../loaders/hub.ts";
import type { Flux3TransformerConfig } from "./flux3-transformer.ts";

/** `Flux3Transformer2DModel`: the denoiser, loaded from a GGUF in Black Forest Labs' layout. */
export class Flux3Transformer2DModel extends ComponentBase<Flux3TransformerConfig, { readonly gguf: string }> {
  /**
   * Diffusers' `from_single_file(path, config=..., subfolder="transformer", quantization_config=
   * GGUFQuantizationConfig(...))`: `config` names the snapshot whose `transformer/config.json`
   * describes the model (`flow_map: true` for the step-distilled checkpoint), and `token` reads it
   * from a gated repo.
   */
  static async from_single_file(path: string, options: {
    config: string;
    subfolder?: string;
    quantization_config: GGUFQuantizationConfig;
    token?: string;
  }): Promise<Flux3Transformer2DModel> {
    const { config, source } = await loadSingleFileGgufConfig<Flux3TransformerConfig>("Flux3Transformer2DModel", path, options);
    return new Flux3Transformer2DModel(config, source);
  }
}
