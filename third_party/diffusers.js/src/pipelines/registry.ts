// Keep constructors out of the checkpoint metadata. Separate static maps let bundlers
// drop the modular wrappers when an application imports only DiffusionPipeline.
import type { ModularOnly, StandardPipeline } from "../loaders/registry.ts";
import { QwenImage21Pipeline } from "./qwenimage21/qwen-image21-pipeline.ts";
import { Flux2KleinPipeline } from "./flux2/flux2-klein-pipeline.ts";
import { WanPipeline } from "./wan/wan-pipeline.ts";
import { AceStepPipeline } from "./ace_step/ace-step-pipeline.ts";
import { DreamLiteMobilePipeline } from "./dreamlite/dreamlite-mobile-pipeline.ts";
import { Ideogram46Pipeline } from "./ideogram4_6/pipeline_ideogram4_6.ts";

import { Flux2KleinModularPipeline } from "../modular_pipelines/flux2/modular_pipeline.ts";
import { Flux3DistilledModularPipeline } from "../modular_pipelines/flux3/modular_pipeline.ts";
import { KandinskyImageSRModularPipeline } from "../modular_pipelines/kandinsky_imagesr/modular_pipeline.ts";
import { QwenImage21ModularPipeline } from "../modular_pipelines/qwenimage21/modular_pipeline.ts";
import { WanModularPipeline } from "../modular_pipelines/wan/modular_pipeline.ts";
import { DreamLiteMobileModularPipeline } from "../modular_pipelines/dreamlite/modular_pipeline.ts";
import { Ideogram46ModularPipeline } from "../modular_pipelines/ideogram4_6/modular_pipeline.ts";

/** Keys match the class names in model_index.json, even in a minified bundle. */
export const PIPELINES = {
  QwenImage21Pipeline,
  Flux2KleinPipeline,
  WanPipeline,
  AceStepPipeline,
  DreamLiteMobilePipeline,
  Ideogram46Pipeline,
} satisfies Record<StandardPipeline, unknown>;

/** A modular checkpoint names its own class. Standard checkpoints use the matching wrapper. */
export const MODULAR = {
  QwenImage21Pipeline: QwenImage21ModularPipeline,
  Flux2KleinPipeline: Flux2KleinModularPipeline,
  WanPipeline: WanModularPipeline,
  DreamLiteMobilePipeline: DreamLiteMobileModularPipeline,
  Ideogram46Pipeline: Ideogram46ModularPipeline,
  Flux3DistilledModularPipeline,
  KandinskyImageSRModularPipeline,
} satisfies Record<ModularOnly, unknown> & Partial<Record<StandardPipeline, unknown>>;
