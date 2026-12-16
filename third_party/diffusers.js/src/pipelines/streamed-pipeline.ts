// Pipelines load each component on first use and can offload it between stages.
import { createPipelineDevice } from "./pipeline-runtime.ts";
import { Callable } from "./callable.ts";
import { createContext, type KernelContext } from "@huggingface/kernels";
import { readProgress, type ReadCounter } from "../utils/io/counted-reads.ts";
import type { LoadProgressEvent, PipelineProgressCallback, PipelineStage } from "./progress.ts";
import { ResidentLayerGroups, ResidentWeights, waitForReleases } from "../loaders/resident-weights.ts";

/** `from_pretrained`'s options shared by these pipelines. */
export interface StreamedLoadOptions {
  readonly revision?: string;
  /** Not in Diffusers: a WebGPU device to run on, which stays the caller's. Without one, the
   *  pipeline creates its own. */
  readonly device?: GPUDevice;
  /** Not in Diffusers: weight-loading progress. */
  readonly progress_callback?: (event: LoadProgressEvent) => void;
  /** Not in Diffusers: stops loading. */
  readonly signal?: AbortSignal;
}

// One context for each supplied device, for what outlives a pipeline on it: `encode_prompt`'s
// states pass from the pipeline that made them to the next one. It lasts as long as the device.
const deviceContexts = new WeakMap<GPUDevice, Promise<KernelContext>>();

/** The lasting context of a device a caller supplies. A device made outside kernels is passed
 *  here first with its adapter, which kernels then remembers for every context on it. */
export function deviceContext(device: GPUDevice, source: { readonly adapter?: GPUAdapter; readonly gpu?: GPU } = {}): Promise<KernelContext> {
  let context = deviceContexts.get(device);
  if (!context) {
    deviceContexts.set(device, context = createContext({ device, adapter: source.adapter, gpu: source.gpu }));
    context.catch(() => deviceContexts.delete(device));
  }
  return context;
}

/** The components whose weights these pipelines stream, as Diffusers names them. */
export type StreamedComponent = "text_encoder" | "condition_encoder" | "transformer" | "unet" | "vae";

type PipelineContext = Awaited<ReturnType<typeof createPipelineDevice>>;

export abstract class StreamedPipeline<Args extends unknown[], Result, Component extends StreamedComponent = StreamedComponent> extends Callable<Args, Result> {
  readonly #load: StreamedLoadOptions;
  readonly #resident: { component: StreamedComponent; weights: { release(): void | Promise<void> } }[] = [];
  #context?: KernelContext;
  readonly #owner = new ResidentWeights<PipelineContext>(owner => owner.release());
  #disposal?: Promise<void>;
  #offload = false;
  /** The signals of the calls running: each stops what its call streams. */
  readonly #calls: AbortSignal[] = [];
  /** Diffusers' `_exclude_from_cpu_offload`: components `enable_model_cpu_offload` keeps on the
   *  device, e.g. `["transformer"]` to stream only the text encoder and VAE. */
  _exclude_from_cpu_offload: readonly Component[] = [];

  constructor(load: StreamedLoadOptions) {
    super();
    this.#load = load;
  }

  /** A supplied device stays with its caller. Otherwise the pipeline owns the device too. */
  protected async createPipelineContext(): Promise<PipelineContext> {
    const { device } = this.#load;
    if (!device) return createPipelineDevice();
    const context = await createContext({ device });
    return { context, release: () => context.destroy() };
  }

  /** Concurrent component loads share context creation. Disposal waits for it to finish. */
  protected async attachContext(): Promise<void> {
    if (this.#disposal) throw new Error("The pipeline has been disposed");
    if (this.#context) return;
    const { context } = await this.#owner.use(() => this.createPipelineContext());
    if (this.#disposal) throw new Error("The pipeline has been disposed");
    this.#context = context;
  }

  /** Attach the device context and return this pipeline. */
  protected async attach(): Promise<this> {
    await this.attachContext();
    return this;
  }

  /** The pipeline's own context, for what outlives a component: a call's latents, say, which
   *  pass from one component to the next while offloading destroys the first one's context. */
  protected get context(): KernelContext {
    if (this.#disposal) throw new Error("The pipeline has been disposed");
    if (!this.#context) throw new Error("Call load_components() before generating");
    return this.#context;
  }

  protected get device(): GPUDevice { return this.context.device; }

  /** A context for one component. Destroying it frees everything the component put on the device. */
  protected newContext(): Promise<KernelContext> {
    return createContext({ device: this.device });
  }

  /** Check for cancellation and report that a pipeline stage is starting. */
  protected stage(options: { signal?: AbortSignal; progress_callback?: PipelineProgressCallback }, name: PipelineStage): void {
    options.signal?.throwIfAborted();
    if (options.progress_callback) {
      options.progress_callback(name);
      // A callback can cancel even when the next stage has no weights left to load.
      options.signal?.throwIfAborted();
    }
  }

  /** Registers a component's resident weights, which offloading and `dispose` free. */
  protected resident<T extends { release(): void | Promise<void> }>(component: StreamedComponent, weights: T): T {
    this.#resident.push({ component, weights });
    return weights;
  }

  /** A component's resident weights, which `free` frees; `done()` frees them when the pipeline offloads it. */
  protected residentWeights<T>(component: StreamedComponent, free: (weights: T) => void | Promise<void>): ResidentWeights<T> {
    return this.resident(component, new ResidentWeights<T>(free, () => this.offloads(component)));
  }

  /** A component's own context, made on first use and destroyed when the pipeline offloads it. */
  protected componentContext(component: StreamedComponent): { use(): Promise<KernelContext>; done(): void } {
    const weights = this.residentWeights<KernelContext>(component, (context) => context.destroy());
    return { use: () => weights.use(() => this.newContext()), done: () => weights.done() };
  }

  /** Text encoders that load a group of layers at a time can keep each group between calls.
   *  When offloading, the encoder frees each group as it goes, then we release its context. */
  protected streamedTextEncoder() {
    const contexts = this.componentContext("text_encoder");
    const layers = this.resident("text_encoder", new ResidentLayerGroups());
    return {
      run: async <R>(encode: (context: KernelContext, layers?: ResidentLayerGroups, reads?: ReadCounter) => Promise<R>) => {
        const context = await contexts.use();
        const resident = this.offloads("text_encoder") ? undefined : layers;
        const loading = !resident || resident.empty;
        try {
          if (!loading) return await encode(context, resident);
          return await this.stream("text_encoder", reads => encode(context, resident, reads));
        } catch (error) {
          // A partial cache would skip progress and cancellation on the next load.
          if (loading) resident?.release();
          throw error;
        } finally {
          contexts.done();
        }
      },
      release: () => layers.release(),
    };
  }

  /** Whether a component's weights leave the device after the stage that uses them. Each
   *  component's weights otherwise stay once loaded. */
  protected offloads(component: StreamedComponent): boolean {
    return this.#offload && !(this._exclude_from_cpu_offload as readonly StreamedComponent[]).includes(component);
  }

  /** A call's `signal`, in its options, stops what it streams for as long as it runs. */
  protected override _invoke(args: Args): Result {
    const signal = (args[0] as { signal?: AbortSignal } | undefined)?.signal;
    if (!signal) return super._invoke(args);
    this.#calls.push(signal);
    const done = (): void => { this.#calls.splice(this.#calls.indexOf(signal), 1); };
    const result = super._invoke(args) as Promise<unknown>;
    result.then(done, done);
    return result as Result;
  }

  /** Applies to both resident weight loads and per-prompt reads from a checkpoint. */
  protected get loadSignal(): AbortSignal | undefined {
    const signals = [...(this.#load.signal ? [this.#load.signal] : []), ...this.#calls];
    return signals.length > 1 ? AbortSignal.any(signals) : signals[0];
  }

  /** Load a component's weights between its `"open"` and `"loaded"` events, with `"download"`
   *  events as `load` reads its files through `reads`. The load's signal and those of the calls
   *  running stop it: before it starts, and in the reads made through `reads`, so a component that
   *  streams again after an offload stops with its call. A LoRA reports as the component `"lora"`. */
  protected async stream<T>(component: StreamedComponent | "lora", load: (reads: ReadCounter) => Promise<T>): Promise<T> {
    const signal = this.loadSignal;
    signal?.throwIfAborted();
    const callback = this.#load.progress_callback;
    // Each event carries what the device holds at that moment.
    const report = callback && ((event: LoadProgressEvent): void => {
      const memory = this.#context?.memory;
      callback(memory ? { ...event, gpuLiveBytes: memory.liveBytes, gpuPeakBytes: memory.peakBytes } : event);
    });
    report?.({ phase: "open", component });
    // Opening a component can trigger cancellation before its first read.
    signal?.throwIfAborted();
    const loaded = await load(readProgress((progress) => report?.({ phase: "download", component, ...progress }), signal));
    report?.({ phase: "loaded", component });
    return loaded;
  }

  /** Register a lazy component with its own context. Only pipeline-owned tensors may
   *  outlive run(): offloading can destroy this context as soon as the stage finishes. */
  protected component<T>(name: Component, load: (context: KernelContext, reads: ReadCounter) => Promise<T>,
    dispose?: (value: T) => void | Promise<void>) {
    type Loaded = { context: KernelContext; value: T };
    const release = async ({ context, value }: Loaded) => {
      try {
        await dispose?.(value);
      } finally {
        await context.destroy();
      }
    };
    const resident = this.residentWeights(name, release);
    const open = async (): Promise<Loaded> => {
      let context: KernelContext | undefined;
      let loaded: Loaded | undefined;
      try {
        return await this.stream(name, async (reads) => {
          context = await this.newContext();
          loaded = { context, value: await load(context, reads) };
          return loaded;
        });
      } catch (error) {
        // A progress callback can throw even after the loader has succeeded.
        if (loaded) await release(loaded);
        else await context?.destroy();
        throw error;
      }
    };
    return {
      run: async <R>(use: (value: T, context: KernelContext) => Promise<R>): Promise<R> => {
        const { context, value } = await resident.use(open);
        try {
          this.loadSignal?.throwIfAborted();
          return await use(value, context);
        } finally {
          resident.done();
        }
      },
      release: () => resident.release(),
    };
  }

  /**
   * Diffusers' `enable_model_cpu_offload`: each component's weights are freed after the stage that
   * uses them and streamed again on the next call, so about one component is on the device at a
   * time. Without it, every component stays on the device once loaded, which keeps later calls
   * from streaming but needs room for all of them. Components in `_exclude_from_cpu_offload` stay.
   */
  enable_model_cpu_offload(): void {
    this.#offload = true;
    for (const { component, weights } of this.#resident) if (this.offloads(component)) weights.release();
  }

  /** Release resident weights, then destroy the context and the device this pipeline created. */
  dispose(): Promise<void> {
    return this.#disposal ??= waitForReleases(this.#resident.map(async ({ weights }) => weights.release()))
      .finally(() => this.#owner.release());
  }
}
