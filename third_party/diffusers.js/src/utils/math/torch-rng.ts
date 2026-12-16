import { f32ToBf16Bits } from "../dtypes/float.ts";

/**
 * A `torch.Generator("cpu")` after `manual_seed(seed)`: successive `randn` calls continue one
 * MT19937 stream exactly as successive `torch.randn` calls do, including the cached second
 * Box-Muller sample the small-tensor path leaves behind.
 */
export class TorchCpuRandn {
  readonly #generator: TorchMt19937;

  constructor(seed: number) { this.#generator = new TorchMt19937(seed); }

  randn(count: number): Float32Array {
    const generator = this.#generator;
    if (count < 16) return randnTorchCpuSmall(generator, count);
    const data = new Float32Array(count);
    for (let i = 0; i < count; ++i) data[i] = generator.uniformFloat();
    for (let i = 0; i < count - 15; i += 16) normalFill16(data, i);
    if (count % 16 !== 0) {
      const offset = count - 16;
      for (let i = 0; i < 16; ++i) data[offset + i] = generator.uniformFloat();
      normalFill16(data, offset);
    }
    return data;
  }
}

function randnTorchCpuSmall(generator: TorchMt19937, count: number): Float32Array {
  const out = new Float32Array(count);
  for (let i = 0; i < count; ++i) {
    if (generator.nextDoubleNormalSample != null) {
      out[i] = Math.fround(generator.nextDoubleNormalSample);
      generator.nextDoubleNormalSample = null;
      continue;
    }
    const u1 = generator.uniformDouble();
    const u2 = generator.uniformDouble();
    const r = Math.sqrt(-2 * Math.log1p(-u2));
    const theta = 2 * Math.PI * u1;
    out[i] = Math.fround(r * Math.cos(theta));
    generator.nextDoubleNormalSample = r * Math.sin(theta);
  }
  return out;
}

function normalFill16(data: Float32Array, offset: number): void {
  for (let j = 0; j < 8; ++j) {
    const u1 = Math.fround(1 - data[offset + j]);
    const u2 = data[offset + j + 8];
    const radius = Math.fround(Math.sqrt(Math.fround(Math.fround(-2) * Math.fround(Math.log(u1)))));
    const theta = Math.fround(2 * Math.PI * u2);
    data[offset + j] = Math.fround(Math.fround(radius) * Math.fround(Math.cos(theta)));
    data[offset + j + 8] = Math.fround(Math.fround(radius) * Math.fround(Math.sin(theta)));
  }
}

class TorchMt19937 {
  state: Uint32Array;
  left: number;
  next: number;
  nextDoubleNormalSample: number | null;

  constructor(seed: number) {
    this.state = new Uint32Array(624);
    this.left = 1;
    this.next = 0;
    this.nextDoubleNormalSample = null;
    this.init(seed);
  }

  init(seed: number): void {
    this.state[0] = seed >>> 0;
    for (let j = 1; j < 624; ++j) {
      this.state[j] = (Math.imul(1812433253, this.state[j - 1] ^ (this.state[j - 1] >>> 30)) + j) >>> 0;
    }
  }

  random(): number {
    if (--this.left === 0) this.nextState();
    let y = this.state[this.next++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  random64(): bigint {
    return (BigInt(this.random()) << 32n) | BigInt(this.random());
  }

  uniformFloat(): number {
    return (this.random() & 0x00ffffff) / 16777216;
  }

  uniformDouble(): number {
    return Number(this.random64() & ((1n << 53n) - 1n)) / 9007199254740992;
  }

  nextState(): void {
    this.left = 624;
    this.next = 0;
    for (let i = 0; i <= 226; ++i) {
      this.state[i] = (this.state[i + 397] ^ this.twist(this.state[i], this.state[i + 1])) >>> 0;
    }
    for (let i = 227; i <= 622; ++i) {
      this.state[i] = (this.state[i - 227] ^ this.twist(this.state[i], this.state[i + 1])) >>> 0;
    }
    this.state[623] = (this.state[396] ^ this.twist(this.state[623], this.state[0])) >>> 0;
  }

  twist(u: number, v: number): number {
    return ((((u & 0x80000000) | (v & 0x7fffffff)) >>> 1) ^ ((v & 1) ? 0x9908b0df : 0)) >>> 0;
  }
}

/**
 * PyTorch's `torch.randn(count, generator=torch.Generator("mps").manual_seed(seed))`, the
 * generator's first draw. PyTorch keys a host Philox4x32-10 with the seed and takes the op's
 * starting counter from its first block. MPSGraph then produces four values per counter, the
 * starting counter plus the block index, keeps the low 23 bits of each word as a uniform in
 * [0, 1), and samples the normal by inverse CDF. The quantile is evaluated in f64 and rounded to
 * f32; MPSGraph evaluates it in f32, so a value can differ from PyTorch's in its last bits.
 */
export function randnTorchMps(seed: number, count: number): Float32Array {
  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("MPS seed must be a non-negative safe integer");
  const key: readonly [number, number] = [seed >>> 0, Math.floor(seed / 2 ** 32) >>> 0];
  const start = philox4x32([0, 0, 0, 0], key);
  const out = new Float32Array(count);
  for (let block = 0; block * 4 < count; ++block) {
    const words = philox4x32(addToCounter(start, block), key);
    for (let j = 0; j < 4 && block * 4 + j < count; ++j) {
      out[block * 4 + j] = normalQuantile((words[j] & 0x7fffff) / 2 ** 23);
    }
  }
  return out;
}

/** Round each value to the nearest BF16, ties to even, and widen it back. */
export function roundToBf16(values: Float32Array): Float32Array {
  const out = new Float32Array(values.length);
  const bits = new Uint32Array(out.buffer);
  for (let i = 0; i < values.length; ++i) {
    bits[i] = f32ToBf16Bits(values[i]) << 16;
  }
  return out;
}

function philox4x32(counter: readonly number[], key: readonly [number, number]): number[] {
  let [c0, c1, c2, c3] = counter;
  let [k0, k1] = key;
  for (let round = 0; round < 10; ++round) {
    const [hi0, lo0] = mulHiLo32(0xd2511f53, c0);
    const [hi1, lo1] = mulHiLo32(0xcd9e8d57, c2);
    [c0, c1, c2, c3] = [(hi1 ^ c1 ^ k0) >>> 0, lo1, (hi0 ^ c3 ^ k1) >>> 0, lo0];
    k0 = (k0 + 0x9e3779b9) >>> 0;
    k1 = (k1 + 0xbb67ae85) >>> 0;
  }
  return [c0, c1, c2, c3];
}

/** The 64-bit product of two u32 values as [high, low] words. */
function mulHiLo32(a: number, b: number): [number, number] {
  const aLo = a & 0xffff, aHi = a >>> 16, bLo = b & 0xffff, bHi = b >>> 16;
  const lowLow = aLo * bLo, lowHigh = aLo * bHi, highLow = aHi * bLo;
  const middle = (lowLow >>> 16) + (lowHigh & 0xffff) + (highLow & 0xffff);
  const high = aHi * bHi + (lowHigh >>> 16) + (highLow >>> 16) + Math.floor(middle / 0x10000);
  return [high >>> 0, (((middle & 0xffff) << 16) | (lowLow & 0xffff)) >>> 0];
}

/** A 128-bit little-endian word counter plus a non-negative offset below 2^32. */
function addToCounter(counter: readonly number[], offset: number): number[] {
  const out = [...counter];
  let carry = offset;
  for (let i = 0; i < 4 && carry; ++i) {
    const sum = out[i] + carry;
    out[i] = sum >>> 0;
    carry = Math.floor(sum / 2 ** 32);
  }
  return out;
}

// Wichura's AS241 (PPND16): the standard normal quantile to about 1e-16 relative error.
const QUANTILE_CENTRAL = [
  [3.3871328727963666080, 133.14166789178437745, 1971.5909503065514427, 13731.693765509461125,
    45921.953931549871457, 67265.770927008700853, 33430.575583588128105, 2509.0809287301226727],
  [1, 42.313330701600911252, 687.18700749205790830, 5394.1960214247511077,
    21213.794301586595867, 39307.895800092710610, 28729.085735721942674, 5226.4952788528545610],
] as const;
const QUANTILE_TAIL = [
  [1.42343711074968357734, 4.63033784615654529590, 5.76949722146069140550, 3.64784832476320460504,
    1.27045825245236838258, 0.241780725177450611770, 0.0227238449892691845833, 7.74545014278341407640e-4],
  [1, 2.05319162663775882187, 1.67638483018380384940, 0.689767334985100004550,
    0.148103976427480074590, 0.0151986665636164571966, 5.47593808499534494600e-4, 1.05075007164441684324e-9],
] as const;
const QUANTILE_FAR_TAIL = [
  [6.65790464350110377720, 5.46378491116411436990, 1.78482653991729133580, 0.296560571828504891230,
    0.0265321895265761230930, 0.00124266094738807843860, 2.71155556874348757815e-5, 2.01033439929228813265e-7],
  [1, 0.599832206555887937690, 0.136929880922735805310, 0.0148753612908506148525,
    7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7, 2.04426310338993978564e-15],
] as const;

function rational([numerator, denominator]: readonly [readonly number[], readonly number[]], x: number): number {
  let n = 0, d = 0;
  for (let i = numerator.length - 1; i >= 0; --i) {
    n = n * x + numerator[i];
    d = d * x + denominator[i];
  }
  return n / d;
}

/** Inverse standard normal CDF, used for both MPS noise and logit-normal schedules. */
export function normalQuantile(p: number): number {
  if (!(p >= 0 && p <= 1)) return NaN;
  const q = p - 0.5;
  if (Math.abs(q) <= 0.425) return q * rational(QUANTILE_CENTRAL, 0.180625 - q * q);
  const tail = q < 0 ? p : 1 - p;
  if (tail <= 0) return q < 0 ? -Infinity : Infinity;
  const r = Math.sqrt(-Math.log(tail));
  const value = r <= 5 ? rational(QUANTILE_TAIL, r - 1.6) : rational(QUANTILE_FAR_TAIL, r - 5);
  return q < 0 ? -value : value;
}
