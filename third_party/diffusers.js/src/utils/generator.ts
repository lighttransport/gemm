// `torch.Generator`, for the pipelines' `generator` argument: the same seed draws the same
// initial noise as Diffusers with that generator.
import { TorchCpuRandn, randnTorchMps } from "./math/torch-rng.ts";

/** PyTorch's seed for a generator nobody has seeded (`default_rng_seed_val`). */
const TORCH_DEFAULT_SEED = 67280421310721;

export type GeneratorDevice = "cpu" | "mps";

/**
 * `torch.Generator(device)`. `"cpu"` reproduces PyTorch's CPU stream: successive draws continue
 * it, as successive pipeline calls with one generator do in Python. `"mps"` reproduces the first
 * draw after `manual_seed` on Apple's MPS backend; draw again only after seeding again.
 */
export class Generator {
  readonly device: GeneratorDevice;
  #seed = TORCH_DEFAULT_SEED;
  #cpu: TorchCpuRandn | null = null;
  #mpsDrawn = false;

  constructor(device: GeneratorDevice = "cpu") {
    this.device = device;
  }

  /** Seed the generator and restart its stream. Returns the generator, as in PyTorch. */
  manual_seed(seed: number): this {
    if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("Generator seed must be a non-negative safe integer");
    this.#seed = seed;
    this.#cpu = null;
    this.#mpsDrawn = false;
    return this;
  }

  /** Seed from a non-deterministic source and return the seed, as `torch.Generator.seed()`. */
  seed(): number {
    const seed = Math.floor(Math.random() * 2 ** 32) * 2 ** 21 + Math.floor(Math.random() * 2 ** 21);
    this.manual_seed(seed);
    return seed;
  }

  /** The seed the stream started from. */
  initial_seed(): number { return this.#seed; }

  /** The next `count` standard-normal values of the stream, as `torch.randn(count, generator=...)`. */
  randn(count: number): Float32Array {
    if (!Number.isSafeInteger(count) || count < 0) throw new Error("randn count must be a non-negative integer");
    if (this.device === "mps") {
      if (this.#mpsDrawn) throw new Error('Generator("mps") reproduces only the first draw after manual_seed; seed it again before the next call');
      this.#mpsDrawn = true;
      return randnTorchMps(this.#seed, count);
    }
    this.#cpu ??= new TorchCpuRandn(this.#seed);
    return this.#cpu.randn(count);
  }
}

/** The generator a call draws from: the caller's, else a freshly seeded one, as Diffusers falls
 *  back to PyTorch's global, non-deterministic stream. */
export function resolveGenerator(generator: Generator | undefined): Generator {
  if (generator === undefined) {
    const fresh = new Generator();
    fresh.seed();
    return fresh;
  }
  return generator;
}

/** Channel-major `[channels, tokens]` values packed token-major, `[tokens, channels]`: how the
 *  pipelines lay out the noise a generator draws, as Diffusers' `_pack_latents` does. */
export function packTokens(x: Float32Array, channels: number, tokens: number): Float32Array {
  const out = new Float32Array(tokens * channels);
  for (let c = 0; c < channels; ++c) for (let i = 0; i < tokens; ++i) out[i * channels + c] = x[c * tokens + i];
  return out;
}
