// Wan 2.1 text to video with the API of Diffusers' modular pipelines:
//
//   const pipe = await ModularPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
//   await pipe.load_components({ dtype: "float16" });
//   const [frames] = await pipe({ prompt, negative_prompt, generator: new Generator().manual_seed(0), output: "videos" });
//
// WanPipeline runs the steps.
import type { DenoisingOptions } from "../../pipelines/callable.ts";
import { ClassifierFreeGuidance, guidanceScale } from "../../guiders/guiders.ts";
import type { RawImage } from "../../utils/raw-image.ts";
import type { ComputeDtype } from "../../quantizers/quantization.ts";
import { readPipelineIndex, StreamedModularPipeline } from "../standard-modular-pipeline.ts";
import { WanPipeline, type WanComponents as Components, type WanPipelineCallOptions } from "../../pipelines/wan/wan-pipeline.ts";

type LoadOptions = Omit<NonNullable<Parameters<typeof WanPipeline.from_pretrained>[1]>, keyof Components | "dtype">;

/** The inputs of WanBlocks. */
export interface WanModularCallOptions
  extends Omit<WanPipelineCallOptions, "guidance_scale" | "output_type" | keyof DenoisingOptions<unknown>>, DenoisingOptions<WanModularPipeline> {
  /** What to return; this release returns the videos, each as its frames. */
  output?: "videos";
}

/** Diffusers' `WanModularPipeline`. */
export class WanModularPipeline extends StreamedModularPipeline<
  Components, LoadOptions, WanPipeline, [WanModularCallOptions], Promise<RawImage[][]>, "text_encoder" | "transformer" | "vae"
> {
  #guider = new ClassifierFreeGuidance({ guidance_scale: 5 });

  private constructor(path: string, options: LoadOptions) {
    super(WanPipeline, path, options, ["scheduler"]);
  }

  static checkAvailability(...args: Parameters<typeof WanPipeline.checkAvailability>) {
    return WanPipeline.checkAvailability(...args);
  }

  /** Resolve the WanPipeline checkpoint. Each component streams its weights on first use.
   *  Supply replacements with `update_components` and pass `dtype` to `load_components`. */
  static async from_pretrained(pretrained_model_name_or_path: string, options: LoadOptions = {}): Promise<WanModularPipeline> {
    await readPipelineIndex(pretrained_model_name_or_path, "WanPipeline", options);
    return new WanModularPipeline(pretrained_model_name_or_path, options);
  }

  /** Diffusers' `load_components`: those `update_components` did not supply. `dtype` is WanPipeline's;
   *  weights stream per call. */
  override load_components({ dtype }: { dtype?: ComputeDtype } = {}): Promise<void> {
    return this.load({ dtype });
  }

  /** Diffusers' `update_components`. Once loaded, only the scheduler and guider can be replaced. */
  override update_components(components: Partial<Components> & { guider?: ClassifierFreeGuidance }): void {
    const { guider, ...rest } = components;
    if (guider) this.#guider = guider;
    super.update_components(rest);
  }

  get transformer() { return this.component("transformer"); }
  get text_encoder() { return this.component("text_encoder"); }
  get tokenizer() { return this.loaded?.tokenizer ?? null; }
  get vae() { return this.component("vae"); }
  get scheduler() { return this.component("scheduler"); }
  /** Guidance scale 5 until replaced. */
  get guider(): ClassifierFreeGuidance { return this.#guider; }

  /** Diffusers' LoRA methods, once the components are loaded: see WanPipeline. */
  load_lora_weights(...args: Parameters<WanPipeline["load_lora_weights"]>): Promise<void> { return this.pipe.load_lora_weights(...args); }
  set_adapters(...args: Parameters<WanPipeline["set_adapters"]>): void { this.pipe.set_adapters(...args); }
  unload_lora_weights(): void { this.pipe.unload_lora_weights(); }

  _call(options: WanModularCallOptions): Promise<RawImage[][]> {
    return this.run(options, { guidance_scale: guidanceScale(this.#guider) }, "frames");
  }
}
