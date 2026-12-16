// DreamLite-mobile text to image with the API of Diffusers' modular pipelines:
//
//   const pipe = await ModularPipeline.from_pretrained("carlofkl/DreamLite-mobile");
//   await pipe.load_components();
//   const [image] = await pipe({ prompt, generator: new Generator().manual_seed(0), output: "images" });
//
// DreamLiteMobilePipeline runs the steps.
import type { DenoisingOptions } from "../../pipelines/callable.ts";
import type { RawImage } from "../../utils/raw-image.ts";
import { readPipelineIndex, StreamedModularPipeline } from "../standard-modular-pipeline.ts";
import { DreamLiteMobilePipeline, type DreamLiteMobileComponents as Components, type DreamLiteMobilePipelineCallOptions } from "../../pipelines/dreamlite/dreamlite-mobile-pipeline.ts";

type LoadOptions = Omit<NonNullable<Parameters<typeof DreamLiteMobilePipeline.from_pretrained>[1]>, keyof Components>;

/** The inputs of the pipeline's blocks. The checkpoint is guidance-distilled, so there is no guider. */
export interface DreamLiteMobileModularCallOptions extends Omit<DreamLiteMobilePipelineCallOptions,
  "guidance_scale" | "image_guidance_scale" | "output_type" | keyof DenoisingOptions<unknown>>, DenoisingOptions<DreamLiteMobileModularPipeline> {
  /** What to return; this release returns the images. */
  output?: "images";
}

/** A modular pipeline for DreamLiteMobilePipeline checkpoints, which Diffusers does not define. */
export class DreamLiteMobileModularPipeline extends StreamedModularPipeline<
  Components, LoadOptions, DreamLiteMobilePipeline, [DreamLiteMobileModularCallOptions], Promise<RawImage[]>, "text_encoder" | "unet" | "vae"
> {
  private constructor(path: string, options: LoadOptions) {
    super(DreamLiteMobilePipeline, path, options, ["vae", "scheduler"]);
  }

  static checkAvailability(...args: Parameters<typeof DreamLiteMobilePipeline.checkAvailability>) {
    return DreamLiteMobilePipeline.checkAvailability(...args);
  }

  /** Resolve the checkpoint. Each component streams its weights on first use. */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<DreamLiteMobileModularPipeline> {
    await readPipelineIndex(pretrained_model_name_or_path, "DreamLiteMobilePipeline", options);
    return new DreamLiteMobileModularPipeline(pretrained_model_name_or_path, options);
  }

  get unet() { return this.component("unet"); }
  get text_encoder() { return this.component("text_encoder"); }
  get tokenizer() { return this.loaded?.tokenizer ?? null; }
  get vae() { return this.component("vae"); }
  get scheduler() { return this.component("scheduler"); }

  _call(options: DreamLiteMobileModularCallOptions): Promise<RawImage[]> {
    return this.run(options);
  }
}
