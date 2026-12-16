// Diffusers' cache configs, for a denoiser's `enable_cache(config)`.

/**
 * `FirstBlockCacheConfig(threshold=...)`. Each denoiser pass runs its first block and compares
 * what that block added to the tokens with what it added in the last pass that ran every block:
 * the mean absolute difference of the two, over the mean absolute value of the earlier one. At or
 * under `threshold` the other blocks are skipped and what they added in that pass is added again.
 * A higher threshold skips more passes and moves the output further from the uncached one.
 */
export class FirstBlockCacheConfig {
  readonly threshold: number;

  constructor({ threshold = 0.05 }: { threshold?: number } = {}) {
    if (!(threshold >= 0)) throw new Error(`threshold must be a number of at least 0, not ${String(threshold)}`);
    this.threshold = threshold;
  }
}
