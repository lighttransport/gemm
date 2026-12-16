// A pipeline component's GPU weights between calls. As in Diffusers, a component stays on the device
// once loaded; `enable_model_cpu_offload()` instead frees it after the stage that used it, so the next
// call streams it again and only one component is resident at a time.
import type { KernelGpuTensor } from "@huggingface/kernels";

/** Finish every release before reporting an error, so the caller can safely destroy the device. */
export async function waitForReleases(releases: readonly Promise<void>[]): Promise<void> {
  const results = await Promise.allSettled(releases);
  const failure = results.find(result => result.status === "rejected");
  if (failure) throw failure.reason;
}

export class ResidentWeights<T> {
  readonly #free: (weights: T) => void | Promise<void>;
  readonly #offloads: () => boolean;
  #weights: Promise<T> | undefined;
  #released: Promise<void> = Promise.resolve();

  /** `offloads`: whether `done()` frees the weights, by default never. */
  constructor(free: (weights: T) => void | Promise<void>, offloads: () => boolean = () => false) {
    this.#free = free;
    this.#offloads = offloads;
  }

  /** Whether the weights are resident (or loading). */
  get loaded(): boolean { return this.#weights !== undefined; }

  /** The weights, loading them when they are not resident; a failed load is not kept. */
  use(load: () => Promise<T>): Promise<T> {
    if (!this.#weights) {
      const loading = load();
      this.#weights = loading;
      loading.catch(() => { if (this.#weights === loading) this.#weights = undefined; });
    }
    return this.#weights;
  }

  /** After the stage that used them: free the weights when the pipeline offloads. */
  done(offload = this.#offloads()): void {
    if (offload) this.release();
  }

  /** Forget these weights immediately. Disposal also waits for releases started by offload. */
  release(): Promise<void> {
    const weights = this.#weights;
    if (weights) {
      this.#weights = undefined;
      const release = weights.then(this.#free, () => {});
      this.#released = waitForReleases([this.#released, release]);
      // Offload and component replacement start releases synchronously. A later dispose
      // observes any failure, including one from a component that was already replaced.
      void this.#released.catch(() => {});
    }
    return this.#released;
  }
}

type LayerWeights<T> = Record<string, T>;

/** A text encoder that streams its layers a group at a time, keeping each group for the next call. */
export class ResidentLayerGroups<T extends { destroy(): void } = KernelGpuTensor> {
  readonly #groups = new Map<string, Promise<LayerWeights<T>>>();

  /** Whether no group is resident, so a call streams the component. */
  get empty(): boolean { return this.#groups.size === 0; }

  /** A streamed encode's `loadLayers` and `releaseLayers` that keep each group as it streams in. */
  stream(load: (first: number, end: number) => Promise<LayerWeights<T>>): {
    loadLayers: (first: number, end: number) => Promise<LayerWeights<T>>; releaseLayers: () => void;
  } {
    const loadLayers = (first: number, end: number): Promise<LayerWeights<T>> => {
      const key = `${first}:${end}`;
      const resident = this.#groups.get(key);
      if (resident) return resident;
      const loading = load(first, end);
      this.#groups.set(key, loading);
      loading.catch(() => { if (this.#groups.get(key) === loading) this.#groups.delete(key); });
      return loading;
    };
    return { loadLayers, releaseLayers: () => {} };
  }

  /** Free every resident group. */
  release(): void {
    for (const group of this.#groups.values()) void group.then((weights) => { for (const tensor of Object.values(weights)) tensor.destroy(); }, () => {});
    this.#groups.clear();
  }
}
