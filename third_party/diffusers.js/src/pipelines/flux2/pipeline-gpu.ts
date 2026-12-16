// Full GPU pipeline for Flux2-Klein (Bonsai 4B).
// All heavy compute (text encoder, transformer, VAE) runs on WebGPU.

import { createContext, type KernelContext, type KernelGpuTensor } from "@huggingface/kernels";
import { createGpuResourceScope, type GpuResourceScope } from "../../utils/gpu-resources.ts";
import { pipelineIoOptions, type PipelineLoadGpuOptions } from "../../models/flux2/pipeline-loader-gpu.ts";
import { Qwen3TextEncoderGpu } from "../../models/flux2/components/qwen3-text-encoder-gpu.ts";
import { AutoencoderKLFlux2Gpu } from "../../models/autoencoders/autoencoder_kl_flux2_gpu.ts";
import type { WeightOptions } from "../../loaders/weight-plan.ts";
import { Flux2Transformer2DModelGpu } from "../../models/flux2/flux2-transformer-gpu.ts";
import { AutoencoderKLFlux2 } from "../../models/autoencoders/autoencoder_kl_flux2.ts";
import { Flux2Transformer2DModel, Qwen2Tokenizer, Qwen3ForCausalLM, type ReadJson } from "../../models/flux2/flux2-components.ts";
import { replacedLatents } from "../callable.ts";
import { resolveGenerator } from "../../utils/generator.ts";
import { flux2CheckSupport, type Flux2SupportResult } from "./flux2-support.ts";
import {
  decodeFlux2PackedLatentsToRgb,
  makeFlux2DenoisingScheduler,
  runFlux2DenoisingSteps,
  type Flux2DecodedImage,
  type Flux2PhaseLog,
} from "./generation-utils.ts";
import { makeGpuPhaseFences } from "./gpu-phase-fences.ts";
import { makeFlux2PackedLatents, normalizeFlux2ImageSize } from "../../models/flux2/latent-utils.ts";
import { formatFlux2TokenSummary, prepareFlux2PromptInputIds, type Flux2TokenizerConfig } from "./prompt-utils.ts";
import { makeImageIds, makeTextIds } from "./rope-4d.ts";
import type { Flux2Runtime } from "../../models/flux2/flux2-runtime-policy.ts";
import type { ResourceRoot, ResourceRootIo } from "../../utils/model-io/resource-root-io.ts";
import { FlowMatchEulerDiscreteScheduler, type FlowMatchEulerConfig } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import type {
  Flux2EncodedPrompt, Flux2GpuPipeline, Flux2KleinPipeline, Flux2KleinPipelineCallOptions, Flux2LoadedComponents,
} from "./flux2-klein-pipeline.ts";
import type { LoadProgressEvent, PipelineProgressCallback } from "../progress.ts";

/** What the pipeline runs on: its own context, that context's device, and the device's queue. */
export interface Flux2PipelineRuntime extends Flux2Runtime {
  /** Resolves when all work submitted so far has completed. */
  queueIdle(): Promise<void>;
}

/** What a pipeline runs on, given the context that is to be its own. */
export function flux2PipelineRuntime(context: KernelContext): Flux2PipelineRuntime {
  const { device } = context;
  return { device, context, queueIdle: async () => { await device.queue.onSubmittedWorkDone(); } };
}

/** The device each tensor `encodePrompt` handed out lives on. */
const promptStates = new WeakMap<object, GPUDevice>();

export class Flux2KleinPipelineGpu implements Flux2GpuPipeline {
  readonly rt: Flux2PipelineRuntime;
  readonly components: Flux2LoadedComponents;
  scheduler: FlowMatchEulerDiscreteScheduler;
  textEncoder: Qwen3TextEncoderGpu | null = null;
  transformer: Flux2Transformer2DModelGpu | null = null;
  vae: AutoencoderKLFlux2Gpu | null = null;
  readonly #textEncoderP: Promise<Qwen3TextEncoderGpu | null>;
  readonly #transformerP: Promise<Flux2Transformer2DModelGpu | null>;
  readonly #stopLoading: () => void;
  #loadVae: (() => Promise<AutoencoderKLFlux2Gpu>) | null;
  #vaeP?: Promise<AutoencoderKLFlux2Gpu | null>;
  #pendingComponents = 0;
  #destroyed = false;

  private constructor({ rt, components, scheduler, textEncoder, transformer, loadVae, stopLoading }: {
    rt: Flux2PipelineRuntime;
    components: Flux2LoadedComponents;
    scheduler: FlowMatchEulerDiscreteScheduler;
    textEncoder: Promise<Qwen3TextEncoderGpu | null>;
    transformer: Promise<Flux2Transformer2DModelGpu | null>;
    loadVae: (() => Promise<AutoencoderKLFlux2Gpu>) | null;
    stopLoading: () => void;
  }) {
    this.rt = rt;
    this.components = components;
    this.scheduler = scheduler;
    this.#stopLoading = stopLoading;
    this.#textEncoderP = this.#track(textEncoder.then(value => this.textEncoder = value));
    this.#transformerP = this.#track(transformer.then(value => this.transformer = value));
    this.#loadVae = loadVae;
  }

  get tokenizer() { return this.components.tokenizer?.tokenizer ?? null; }
  get tokenizerConfig(): (Flux2TokenizerConfig & Record<string, unknown>) | null { return this.components.tokenizer?.config ?? null; }
  get chatTemplate() { return this.components.tokenizer?.chat_template ?? null; }

  // Observe rejections until the first use and allow synchronous disposal once all loads settle.
  #track<T>(p: Promise<T>): Promise<T> {
    this.#pendingComponents += 1;
    const settled = () => { this.#pendingComponents--; };
    p.then(settled, settled);
    return p;
  }

  // Defer VAE unpacking until decode so it cannot delay denoising.
  #startVae(): Promise<AutoencoderKLFlux2Gpu | null> {
    if (this.#vaeP) return this.#vaeP;
    if (this.#destroyed) throw new Error("Pipeline has been destroyed");
    const load = this.#loadVae;
    this.#loadVae = null;
    return this.#vaeP = load ? this.#track(load().then(value => this.vae = value)) : Promise.resolve(null);
  }

  get ready(): Promise<void> {
    const p = Promise.all([this.#textEncoderP, this.#transformerP, this.#startVae()]).then(() => undefined);
    void p.catch(() => {});
    return p;
  }

  async #ensureVae(): Promise<AutoencoderKLFlux2Gpu> {
    const vae = await this.#startVae();
    if (vae) return vae;
    throw new Error("This pipeline was loaded without a VAE");
  }

  /** Generate an image, returned as 8-bit RGB, or with `output_type: "latent"` the denoised VAE latents. */
  async generate(options: Flux2KleinPipelineCallOptions, pipe: Flux2KleinPipeline): Promise<Flux2DecodedImage | Float32Array> {
    const scope = createGpuResourceScope();
    try {
      return await this.#generate(options, pipe, scope);
    } finally {
      scope.destroy();
    }
  }

  async #generate({
    prompt, height = 1024, width = 1024, num_inference_steps = 4, sigmas, generator, latents: inputLatents,
    output_type, progress_callback: progress, callback_on_step_end, callback_on_step_end_tensor_inputs = [],
    prompt_embeds: encoderHiddenStatesT, release_transformer_before_decode, signal,
  }: Flux2KleinPipelineCallOptions, pipe: Flux2KleinPipeline, scope: GpuResourceScope): Promise<Flux2DecodedImage | Float32Array> {
    // Even latent output uses the VAE's normalization statistics.
    if (!this.components.vae) throw new Error("This pipeline was loaded without a VAE");
    const { height: h, width: w } = normalizeFlux2ImageSize(height, width);
    const scheduler = makeFlux2DenoisingScheduler(this.scheduler.config, { height: h, width: w, numInferenceSteps: num_inference_steps, sigmas }, this.scheduler);
    const steps = scheduler.numInferenceSteps!;
    // Diffusers samples random latents DIRECTLY in patched shape, [B, latent_C * 4, h/16, w/16]
    // (no normalization), packed to tokens; given latents take the same shape.
    const latents = makeFlux2PackedLatents({
      generator: resolveGenerator(generator),
      height: h,
      width: w,
      latentChannels: this.components.vae.config.latent_channels,
      latents: inputLatents,
    });
    signal?.throwIfAborted();
    const rt = this.rt;

    const log = phaseLog(rt, progress);
    // Await each component only at first use, overlapping transformer loading with text encoding.
    let hiddenStackT: KernelGpuTensor;
    let textSeq: number;
    let stackDim: number;
    if (encoderHiddenStatesT) {
      const device = promptStates.get(encoderHiddenStatesT);
      if (!device) throw new Error("prompt_embeds must be a GPU tensor from encode_prompt");
      hiddenStackT = encoderHiddenStatesT;
      if (device !== rt.context.device) throw new Error("prompt_embeds belong to a different device");
      if (hiddenStackT.shape.length !== 2) throw new Error("prompt_embeds must have shape [sequence, joint_attention_dim]");
      [textSeq, stackDim] = hiddenStackT.shape;
      log?.("text_encoder", "text encode cache");
    } else {
      ({ hiddenStackT, seq: textSeq, stackDim } = await this.encodePrompt(prompt!, { progress, scope }));
    }

    signal?.throwIfAborted();
    const transformer = await this.#requireTransformer();
    const jointDim = transformer.config.joint_attention_dim;
    if (stackDim !== jointDim) throw new Error(`prompt_embeds has width ${stackDim}; expected joint_attention_dim ${jointDim}`);

    log?.("transformer", "scheduler");
    const hsPackedT = scope.track(rt.context.zeros({ dtype: "float32", shape: latents.shape }));
    hsPackedT.write(latents.values);

    await runFlux2DenoisingSteps({
      rt,
      transformer,
      scheduler,
      hsPackedT,
      encoderHiddenStatesT: hiddenStackT,
      imgIds: makeImageIds(latents.patchH, latents.patchW),
      txtIds: makeTextIds(textSeq),
      latents,
      signal,
      logStep: (step, t) => log?.("transformer", `step ${step + 1}/${steps} submitted (t=${t.toFixed(4)})`),
      // Fence-backed truth: fires when the step's GPU work actually completes, with the wall
      // time the queue spent on it — the submission logs above say nothing about duration.
      onStepDone: log ? (step, stepMs) => log("denoise", `step ${step + 1}/${steps} done — ${stepMs.toFixed(0)}ms`, step + 1, steps) : null,
      // Reading the latents waits for the step's GPU work; a callback that does not ask for
      // them leaves the steps submitted back to back.
      onStepEnd: callback_on_step_end ? async (step, timestep, { latents: sample }) => {
        const kwargs = callback_on_step_end_tensor_inputs.length ? { latents: await sample.read() as Float32Array } : {};
        // Diffusers passes the pipeline itself to the callback, not the GPU pipeline beneath it.
        const replaced = replacedLatents(await callback_on_step_end(pipe, step, timestep, kwargs), latents.values.length);
        if (replaced) sample.write(replaced);
      } : null,
    });

    if (signal) {
      await rt.queueIdle();
      signal.throwIfAborted();
    }
    if (output_type === "latent") {
      // Diffusers' "latent" output: denormalized with the VAE's BatchNorm statistics and unpatchified.
      return (await this.#ensureVae()).unpackLatents(hsPackedT, latents.latentH, latents.latentW);
    }
    // The VAE's stream starts here either way, so it overlaps the GPU's denoising.
    const vaeReady = this.#ensureVae();
    if (release_transformer_before_decode === true) {
      vaeReady.catch(() => {}); // awaited below; a rejection must not surface unhandled meanwhile
      // The transformer's buffers are in use until the last step's GPU work completes.
      await rt.queueIdle();
      this.#releaseTransformer();
      log?.("vae", "transformer released");
    }
    return decodeFlux2PackedLatentsToRgb({ rt, vae: await vaeReady, hsPackedT, latents, log });
  }

  // Set once release_transformer_before_decode has run: the pipeline can no longer denoise.
  #transformerReleased = false;

  #releaseTransformer(): void {
    this.transformer?.destroy();
    this.transformer = null;
    this.#transformerReleased = true;
  }

  destroy() {
    if (this.#destroyed) return;
    this.#destroyed = true;
    if (this.#pendingComponents === 0) {
      this.#destroyComponents();
      return;
    }
    // Components are still streaming: stop them, then release what materialized.
    // A never-started lazy VAE is deliberately NOT started here — there is nothing to free.
    this.#stopLoading();
    void Promise.allSettled([this.#textEncoderP, this.#transformerP, this.#vaeP ?? Promise.resolve(null)]).then(() => {
      try {
        this.#destroyComponents();
      } catch {
        // The owner may have torn the runtime down while a component was still streaming.
      }
    });
  }

  #destroyComponents(): void {
    this.textEncoder?.destroy();
    this.transformer?.destroy();
    this.vae?.destroy();
    this.#loadVae = null;
    this.textEncoder = null;
    this.transformer = null;
    this.vae = null;
  }

  async encodePrompt(
    prompt: string,
    { progress = null, scope = null }: { progress?: PipelineProgressCallback | null; scope?: GpuResourceScope | null } = {},
  ): Promise<Flux2EncodedPrompt> {
    // Wrapped here as well: the staged two-phase load calls encodePrompt directly, and that phase
    // holds the text encoder, the largest component, so its lines need the residency too.
    const log = phaseLog(this.rt, progress);
    if (!this.tokenizer || !this.chatTemplate || !this.tokenizerConfig) {
      throw new Error("This pipeline was loaded without a text encoder: pass prompt_embeds");
    }
    log?.("text_encoder", "tokenize");
    const promptIds = await prepareFlux2PromptInputIds(this.tokenizer, prompt, {
      chatTemplate: this.chatTemplate,
      tokenizerConfig: this.tokenizerConfig,
    });
    log?.("text_encoder", `tokens: ${formatFlux2TokenSummary(promptIds)}`);

    const textEncoder = await this.#textEncoderP;
    if (!textEncoder) throw new Error("This pipeline was loaded without a text encoder: pass prompt_embeds");
    // Completion fences bracket the encode enqueue: the leading no-op mark absorbs whatever is
    // still draining (the text encoder's own upload copies), so the second mark's delta is the
    // encode itself — reported when the GPU actually finishes, not at submission.
    const fences = log ? makeGpuPhaseFences(this.rt) : null;
    fences?.mark(() => {});
    log?.("text_encoder", "text encode submitted");
    const encoded = await textEncoder.encode(promptIds.inputIds, {
      scope,
      validTokenCount: promptIds.tokenCount,
    });
    fences?.mark((phaseMs) => log?.("text_encoder", `text encode done — ${phaseMs.toFixed(0)}ms`));
    promptStates.set(encoded.hiddenStackT, this.rt.context.device);
    return encoded;
  }

  async #requireTransformer(): Promise<Flux2Transformer2DModelGpu> {
    if (this.#destroyed) throw new Error("Flux2KleinPipeline has been destroyed");
    if (this.#transformerReleased) throw new Error("The transformer was freed by release_transformer_before_decode");
    const transformer = await this.#transformerP;
    if (!transformer) throw new Error("This pipeline was loaded without a transformer");
    return transformer;
  }

  static async fromSnapshot(
    rt: Flux2PipelineRuntime,
    snapshotDir: ResourceRoot,
    options: PipelineLoadGpuOptions = {},
    io: ResourceRootIo,
  ): Promise<Flux2KleinPipelineGpu> {
    const { onProgress = null, components = null } = options;
    // A stream stops when either the caller aborts or the pipeline is disposed.
    const streams = new AbortController();
    const signal = options.signal ? AbortSignal.any([options.signal, streams.signal]) : streams.signal;
    const ioOptions = pipelineIoOptions({ ...options, signal });
    const report = (event: LoadProgressEvent): void => {
      if (!onProgress) return;
      const memory = rt.context.memory;
      onProgress({ ...event, gpuLiveBytes: memory.liveBytes, gpuPeakBytes: memory.peakBytes });
    };
    const stream = async <T extends { destroy(): void }>(
      component: string, root: ResourceRoot, rel: string, load: (options: WeightOptions) => Promise<T>,
    ) => {
      signal.throwIfAborted();
      report({ component, phase: "open" });
      const safeTensors = await io.openSafeTensorsResource(root, rel, ioOptions);
      let loaded: T;
      try {
        loaded = await load({ safeTensors, signal, onProgress(event) {
          if (event.phase === "loaded") report({ phase: "loaded", component, wallMs: event.wallMs, hostMs: event.hostMs });
          else if (event.phase === "tensor") report({ phase: "download", component, processed: event.processed, total: event.total, name: event.name });
          else report({ phase: "download", component, loaded: event.loaded, total: event.total, fromCache: event.fromCache });
        } });
      } catch (error) {
        try { await safeTensors.close(); } catch { /* Preserve the load error. */ }
        throw error;
      }
      try {
        await safeTensors.close();
        return loaded;
      } catch (error) {
        loaded.destroy();
        throw error;
      }
    };

    report({ phase: "init" });
    // Only omitted components use the snapshot defaults. An explicit null skips even the config.
    const read: ReadJson = (root, rel) => io.readJsonResource(root, rel, ioOptions);
    const [scheduler, vae, textEncoder, transformer] = await Promise.all([
      components?.scheduler ?? io.readJsonResource<FlowMatchEulerConfig>(snapshotDir, "scheduler/scheduler_config.json", ioOptions)
        .then((config) => FlowMatchEulerDiscreteScheduler.from_config(config)),
      components?.vae === undefined ? AutoencoderKLFlux2.read(snapshotDir, read) : components.vae,
      components?.text_encoder === undefined ? Qwen3ForCausalLM.read(snapshotDir, read) : components.text_encoder,
      components?.transformer === undefined ? Flux2Transformer2DModel.read(snapshotDir, read) : components.transformer,
    ]);
    const loadTokenizer = async (): Promise<Qwen2Tokenizer> => {
      const started = performance.now();
      const tokenizer = components?.tokenizer ?? await Qwen2Tokenizer.read(snapshotDir, io, ioOptions);
      report({ phase: "tokenizer", wallMs: performance.now() - started, ...(components?.tokenizer ? { fromCache: true } : {}) });
      return tokenizer;
    };
    const tokenizerP = textEncoder ? loadTokenizer() : Promise.resolve(components?.tokenizer ?? null);

    // Give the text encoder the full download bandwidth, then load the transformer
    // while encoding the prompt. The VAE can wait until the denoising steps are queued.
    const textEncoderP = !textEncoder ? Promise.resolve(null)
      : stream("text_encoder", textEncoder.source.root, `${Qwen3ForCausalLM.subfolder}/model.safetensors`,
        weights => Qwen3TextEncoderGpu.fromMlxSafeTensors({ rt, config: textEncoder.config, ...weights }));
    const transformerP = !transformer ? Promise.resolve(null)
      : textEncoderP.catch(() => null).then(() => stream("transformer", transformer.source.root,
        `${Flux2Transformer2DModel.subfolder}/diffusion_pytorch_model.safetensors`,
        weights => Flux2Transformer2DModelGpu.fromMlxSafeTensors({ rt, config: transformer.config, ...weights })));
    const loadVae = !vae ? null : () => stream("vae", vae.source.root, "vae/diffusion_pytorch_model.safetensors", async weights =>
      AutoencoderKLFlux2Gpu.fromBf16SafeTensors({ rt, context: await createContext({ device: rt.context.device }),
        config: vae.config, ...weights }));

    // A stream can reject before the tokenizer finishes and the pipeline starts tracking it.
    const loading = Promise.allSettled([textEncoderP, transformerP]);
    let tokenizer: Qwen2Tokenizer | null;
    try {
      tokenizer = await tokenizerP;
    } catch (error) {
      streams.abort(error);
      for (const r of await loading) {
        if (r.status === "fulfilled" && r.value) r.value.destroy();
      }
      throw error;
    }
    return new Flux2KleinPipelineGpu({
      rt, scheduler, components: { transformer, text_encoder: textEncoder, tokenizer, vae },
      textEncoder: textEncoderP, transformer: transformerP, loadVae,
      stopLoading: () => streams.abort(new Error("Flux2KleinPipeline has been disposed")),
    });
  }

  /**
   * Can `device` hold this load? Plans every buffer the load allocates from the safetensors headers
   * alone (device-dependent: the loaders pick f16/conv variants from device.features), with no
   * weight body and no host crunch.
   */
  static checkSupport(
    snapshotDir: ResourceRoot,
    options: PipelineLoadGpuOptions,
    io: ResourceRootIo,
    device: object,
  ): Promise<Flux2SupportResult> {
    // Timed and reported: it reads and plans every component's headers, so its cost lands 1:1 on
    // the time to the first weight byte.
    const started = performance.now();
    const result = flux2CheckSupport(snapshotDir, io, device, options);
    void result.then(() => options.onProgress?.({ phase: "support-check", wallMs: performance.now() - started }), () => {});
    return result;
  }

  /**
   * `fromSnapshot`, gated on `checkSupport` for the runtime's device. The weights stream while the
   * check runs; a negative verdict wins, reports its reason, and frees what the load built.
   */
  static async load(
    rt: Flux2PipelineRuntime,
    snapshotDir: ResourceRoot,
    options: PipelineLoadGpuOptions,
    io: ResourceRootIo,
  ): Promise<Flux2KleinPipelineGpu> {
    let pipeline: Flux2KleinPipelineGpu | undefined;
    try {
      options.signal?.throwIfAborted();
      const loaded = Flux2KleinPipelineGpu.fromSnapshot(rt, snapshotDir, options, io);
      const checked = Flux2KleinPipelineGpu.checkSupport(snapshotDir, options, io, rt.device);
      const [check, load] = await Promise.allSettled([checked, loaded]);
      if (load.status === "fulfilled") pipeline = load.value;
      if (check.status === "fulfilled" && check.value.reason) throw new Error(check.value.reason);
      if (load.status === "rejected") throw load.reason;
      if (check.status === "rejected") throw check.reason;
      options.signal?.throwIfAborted();
      return load.value;
    } catch (error) {
      pipeline?.destroy();
      throw error;
    }
  }
}

/**
 * The progress callback as phase lines, each with the bytes held on the device at that moment.
 * An out-of-memory generation on a phone kills the process without
 * throwing, so the last line painted is the only reading anyone gets, and the activations that
 * decide whether a checkpoint fits are allocated after the loader's last event.
 */
function phaseLog(rt: Flux2PipelineRuntime, progress: PipelineProgressCallback | null | undefined): Flux2PhaseLog | null {
  if (!progress) return null;
  return (stage, message, step, total) => progress(stage, step, total, { message, residency: { ...rt.context.memory } });
}
