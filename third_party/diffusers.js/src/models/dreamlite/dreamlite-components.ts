import { ComponentBase, type FromPretrainedOptions } from "../../loaders/hub.ts";
import { readComponentFiles, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import { checkDreamLiteUNetConfig, type DreamLiteUNetConfig } from "./dreamlite-unet.ts";

/** Diffusers' `DreamLiteUNetModel`: the denoiser. */
export class DreamLiteUNetModel extends ComponentBase<DreamLiteUNetConfig, ComponentWeightFiles> {
  static async from_pretrained(pretrained_model_name_or_path: string, { subfolder = "unet", revision }: FromPretrainedOptions = {}): Promise<DreamLiteUNetModel> {
    const { config, source } = await readComponentFiles<DreamLiteUNetConfig>("DreamLiteMobilePipeline", "DreamLiteUNetModel",
      pretrained_model_name_or_path, subfolder, "unet", revision);
    checkDreamLiteUNetConfig(config);
    return new DreamLiteUNetModel(config, source);
  }
}
