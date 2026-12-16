// The Flux2 Klein (Bonsai) pipeline's components, named as in Diffusers' `Flux2KleinPipeline`.
// Each holds its config and the snapshot its weights live in, read from the checkpoint's own
// subfolders (the MLX-packed transformer and 4-bit text encoder). `Flux2KleinPipeline.from_pretrained`
// takes them as overrides and exposes them as `pipe.transformer`, `pipe.text_encoder`, `pipe.vae`
// and `pipe.tokenizer`.
import { Template } from "@huggingface/jinja";
import { Tokenizer } from "@huggingface/tokenizers";
import { getPipelineIo } from "../../pipelines/pipeline-runtime.ts";
import { FLUX2_CACHE_NAME, pipelineIoOptions } from "./pipeline-loader-gpu.ts";
import { ComponentBase, readJson, resolveComponentSnapshot, type FromPretrainedOptions } from "../../loaders/hub.ts";
import type { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import type { ResourceReadOptions, ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import type { Qwen3TextEncoderConfig } from "./components/qwen3-text-encoder-gpu.ts";
import type { AutoencoderKLFlux2 } from "../autoencoders/autoencoder_kl_flux2.ts";
import type { FromMlxSafeTensorsOptions } from "./flux2-transformer-gpu.ts";

/** Reads a JSON file of a snapshot; the pipeline's loader passes its own IO. */
export type ReadJson = <T>(root: ResourceRoot, rel: string) => Promise<T>;

/** `tokenizer_config.json`; an older snapshot carries the chat template in it. */
interface Qwen2TokenizerConfig extends Record<string, unknown> {
  chat_template?: string;
}

/**
 * transformers' `Qwen2Tokenizer`: the text encoder's tokenizer, and the chat template a prompt is
 * formatted with. Building one parses a multi-megabyte `tokenizer.json` and constructs its BPE,
 * on a phone most of the time before a load's first weight byte, so a caller that loads the same
 * checkpoint again hands over the one it has.
 */
export class Qwen2Tokenizer {
  private static readonly subfolder = "tokenizer";
  /** What a snapshot must hold for `read`. */
  static readonly files = ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/chat_template.jinja"] as const;

  readonly tokenizer: Tokenizer;
  readonly config: Qwen2TokenizerConfig;
  readonly chat_template: Template;

  private constructor(tokenizer: Tokenizer, config: Qwen2TokenizerConfig, chat_template: Template) {
    this.tokenizer = tokenizer;
    this.config = config;
    this.chat_template = chat_template;
  }

  /** `fetch` is not in transformers: the reader the pipeline's own `from_pretrained` takes. */
  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = Qwen2Tokenizer.subfolder, revision, fetch }: FromPretrainedOptions & Pick<ResourceReadOptions, "fetch"> = {}): Promise<Qwen2Tokenizer> {
    const root = await resolveComponentSnapshot("Qwen2Tokenizer", pretrained_model_name_or_path, subfolder,
      Qwen2Tokenizer.subfolder, { revision, pipeline: "Flux2KleinPipeline", files: Qwen2Tokenizer.files });
    return Qwen2Tokenizer.read(root, getPipelineIo(), pipelineIoOptions({ fetch, cacheName: FLUX2_CACHE_NAME }));
  }

  static async read(root: ResourceRoot, io: ResourceRootIo, options: ResourceReadOptions): Promise<Qwen2Tokenizer> {
    const [json, config] = await Promise.all([
      io.readJsonResource<object>(root, "tokenizer/tokenizer.json", options),
      io.readJsonResource<Qwen2TokenizerConfig>(root, "tokenizer/tokenizer_config.json", options),
    ]);
    const tokenizer = new Tokenizer(json, config);
    const template = config.chat_template ?? await io.readTextResourceOptional(root, "tokenizer/chat_template.jinja", options);
    if (!template) throw new Error("The tokenizer has no chat template: neither tokenizer_config.json nor tokenizer/chat_template.jinja holds one");
    return new Qwen2Tokenizer(tokenizer, config, new Template(template));
  }
}

/** `Flux2Transformer2DModel`: the denoiser, MLX-packed. */
export class Flux2Transformer2DModel extends ComponentBase<FromMlxSafeTensorsOptions["config"], { readonly root: ResourceRoot }> {
  static readonly subfolder = "transformer-packed-mflux";

  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = Flux2Transformer2DModel.subfolder, revision }: FromPretrainedOptions = {}): Promise<Flux2Transformer2DModel> {
    return Flux2Transformer2DModel.read(await resolveComponentSnapshot("Flux2Transformer2DModel", pretrained_model_name_or_path, subfolder,
      Flux2Transformer2DModel.subfolder, { revision, pipeline: "Flux2KleinPipeline" }), readJson);
  }

  static async read(root: ResourceRoot, read: ReadJson): Promise<Flux2Transformer2DModel> {
    const [config, quantization_config] = await Promise.all([
      read<FromMlxSafeTensorsOptions["config"]>(root, `${Flux2Transformer2DModel.subfolder}/config.json`),
      read<FromMlxSafeTensorsOptions["config"]["quantization_config"]>(root, `${Flux2Transformer2DModel.subfolder}/quantization_config.json`),
    ]);
    return new Flux2Transformer2DModel({ ...config, quantization_config }, { root });
  }
}

/** transformers' `Qwen3ForCausalLM`: the text encoder, 4-bit MLX-quantized. */
export class Qwen3ForCausalLM extends ComponentBase<Qwen3TextEncoderConfig, { readonly root: ResourceRoot }> {
  static readonly subfolder = "text_encoder-mlx-4bit";

  static async from_pretrained(pretrained_model_name_or_path: string,
    { subfolder = Qwen3ForCausalLM.subfolder, revision }: FromPretrainedOptions = {}): Promise<Qwen3ForCausalLM> {
    return Qwen3ForCausalLM.read(await resolveComponentSnapshot("Qwen3ForCausalLM", pretrained_model_name_or_path, subfolder,
      Qwen3ForCausalLM.subfolder, { revision, pipeline: "Flux2KleinPipeline" }), readJson);
  }

  static async read(root: ResourceRoot, read: ReadJson): Promise<Qwen3ForCausalLM> {
    return new Qwen3ForCausalLM(await read(root, `${Qwen3ForCausalLM.subfolder}/config.json`), { root });
  }
}

/** Components `Flux2KleinPipeline.from_pretrained` loads from elsewhere than the snapshot, or,
 *  given as null, does not load. */
export interface Flux2Components {
  readonly transformer?: Flux2Transformer2DModel | null;
  readonly text_encoder?: Qwen3ForCausalLM | null;
  readonly tokenizer?: Qwen2Tokenizer;
  readonly vae?: AutoencoderKLFlux2 | null;
  readonly scheduler?: FlowMatchEulerDiscreteScheduler;
}
