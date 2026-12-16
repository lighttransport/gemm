// The progress the pipelines report, the same for every pipeline. Neither callback is in
// Diffusers: `from_pretrained`'s `progress_callback` (named as in transformers.js) receives
// LoadProgressEvents, and a call's `progress_callback` receives stages.

/** What the GPU was holding when an event was emitted, when the device counts it. */
export interface GpuResidency {
  readonly liveBytes: number;
  readonly peakBytes: number;
}

/**
 * A weight-loading event. A component's weights report `"open"` as they start streaming,
 * `"download"` as their bytes arrive, and `"loaded"` once resident; Bonsai, which loads in
 * `from_pretrained`, also reports `"init"`, tensor counts (`"download"` with `processed`), and
 * its setup steps (`"support-check"`, `"tokenizer"`). Every pipeline but Bonsai streams each
 * component's weights during a call, so they report there: `loaded` counts each byte of the
 * component's files once, whether it came from the network or the browser's cache, and `total`
 * is the size of the files opened so far, which a component may not read in full (Qwen-Image's
 * text encoder leaves its embedding table in the file).
 */
export interface LoadProgressEvent {
  phase: "init" | "open" | "download" | "loaded" | "support-check" | "tokenizer";
  /** `text_encoder`, `transformer` or `vae` (and ACE-Step's `condition_encoder`, DreamLite's `unet`); `lora` for `load_lora_weights`. */
  component?: string;
  /** Bytes read so far. */
  loaded?: number;
  /** Total bytes or tensors, when the source knows it. */
  total?: number | null;
  /** Whether those bytes came from a cache rather than the network. */
  fromCache?: boolean;
  /** Tensors materialized so far. */
  processed?: number;
  /** The tensor being materialized. */
  name?: string;
  /** GPU bytes the runtime has allocated, and their high-water mark, when it counts them. */
  gpuLiveBytes?: number;
  gpuPeakBytes?: number;
  /** `"loaded"`: wall time of the component's weight stream; `"support-check"` and
   *  `"tokenizer"`: how long that setup step took. */
  wallMs?: number;
  /** `"loaded"`: of that wall, the time spent unpacking and uploading rather than waiting for bytes. */
  hostMs?: number;
}

export type PipelineStage = "vae_encoder" | "vision_encoder" | "text_encoder" | "condition_encoder" | "transformer" | "unet" | "denoise" | "vae";

/**
 * A call's `progress_callback`: called as each stage starts, and after each denoising step as
 * `("denoise", step, total)`. A pipeline may call it again within a stage with `detail`: Bonsai
 * reports each phase, timed when the GPU finishes it, with what the GPU was holding.
 */
export type PipelineProgressCallback = (stage: PipelineStage, step?: number, total?: number,
  detail?: { readonly message: string; readonly residency?: GpuResidency }) => void;
