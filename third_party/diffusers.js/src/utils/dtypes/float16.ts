export function float16BitsToFloat32(bits: number): number {
  const sign = (bits & 0x8000) ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

export function float16BitsArrayToFloat32(values: Uint16Array): Float32Array {
  const out = new Float32Array(values.length);
  const lut = float16ToFloat32Lut();
  let i = 0;
  const limit = values.length & ~3;
  for (; i < limit; i += 4) {
    out[i] = lut[values[i]];
    out[i + 1] = lut[values[i + 1]];
    out[i + 2] = lut[values[i + 2]];
    out[i + 3] = lut[values[i + 3]];
  }
  for (; i < values.length; ++i) out[i] = lut[values[i]];
  return out;
}

let f16ToF32Lut: Float32Array | null = null;

/** Exhaustive f16->f32 lookup table (every 16-bit pattern -> its exact f32 value). Built once on first
 *  use from the canonical bit converter, so results are byte-identical — it just replaces per-element
 *  bit manipulation with one array gather. Shared by float16BitsArrayToFloat32 and float.ts's
 *  float16BytesToFloat32 (large dense-F16 widens). */
export function float16ToFloat32Lut(): Float32Array {
  if (!f16ToF32Lut) {
    const lut = new Float32Array(65536);
    for (let i = 0; i < lut.length; ++i) lut[i] = float16BitsToFloat32(i);
    f16ToF32Lut = lut;
  }
  return f16ToF32Lut;
}

export function float32ArrayToFloat16Bits(values: Float32Array | readonly number[]): Uint16Array {
  const out = new Uint16Array(values.length);
  if (values instanceof Float32Array) {
    // Read the float32 bits directly to avoid a scratch copy for each weight.
    const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
    for (let i = 0; i < values.length; ++i) {
      const x = bits[i];
      let exp16 = ((x >>> 23) & 0xff) - 112;
      // Handle normal values inline. The scalar converter covers subnormals, overflow and non-finite values.
      if (exp16 > 0 && exp16 < 0x1f) {
        const mant32 = x & 0x7fffff;
        const lower = mant32 & 0x1fff;
        let mant16 = mant32 >>> 13;
        if (lower > 0x1000 || (lower === 0x1000 && (mant16 & 1) === 1)) {
          mant16 += 1;
          if (mant16 === 0x400) { mant16 = 0; exp16 += 1; }
        }
        out[i] = exp16 >= 0x1f
          ? ((x >>> 16) & 0x8000) | 0x7bff
          : ((x >>> 16) & 0x8000) | (exp16 << 10) | mant16;
      } else {
        out[i] = float32BitsToFloat16Bits(x);
      }
    }
  } else {
    for (let i = 0; i < values.length; ++i) out[i] = float32ToFloat16Bits(values[i]);
  }
  return out;
}

// Scratch views to read the IEEE-754 bit pattern of a float32 without allocating per call.
const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

// Convert a JS number to float16 bits using IEEE-754 round-to-nearest-**even** (the same rule
// PyTorch/NumPy use for the float32->float16 cast). Operating on the f32 bit pattern with
// explicit guard/round/sticky handling makes this bit-exact for normals, subnormals, and ties.
//
// OVERFLOW POLICY: this is the weight-pipeline rounder (`bf16ToFloat16Bits` reuses it). A finite
// value above the f16 range saturates to the max finite magnitude `0x7bff`, not `+/-Inf`, since
// an Inf weight would propagate and destroy downstream activations. This differs on purpose from
// IEEE/GPU f32->f16 store semantics, which overflow to `Inf`; the two agree on every finite
// in-range value.
export function float32ToFloat16Bits(value: number): number {
  if (Number.isNaN(value)) return 0x7e00;
  f32Scratch[0] = value;
  return float32BitsToFloat16Bits(u32Scratch[0]);
}

function float32BitsToFloat16Bits(x: number): number {

  const sign = (x >>> 16) & 0x8000;
  const exp32 = (x >>> 23) & 0xff;        // biased float32 exponent
  const mant32 = x & 0x7fffff;            // 23-bit float32 mantissa

  // Inf / NaN: float32 exponent all ones. Actual infinities map to f16 infinity.
  if (exp32 === 0xff) {
    if (mant32 !== 0) return 0x7e00;         // NaN (canonical positive quiet)
    return sign | 0x7c00;                    // +/-Inf
  }

  // Unbiased exponent of the value, then rebias to float16 (bias 15).
  const e = exp32 - 127 + 15;

  if (e >= 0x1f) {
    // Finite value too large for f16: saturate to the max finite magnitude (0x7bff), matching
    // `bf16ToFloat16Bits` and the GGUF/MLX upload paths. Saturation is safer than emitting Inf
    // for inference, where an Inf would propagate and destroy downstream activations. (This is
    // the overflow policy; the mantissa rounding below is full IEEE round-to-nearest-even.)
    return sign | 0x7bff;
  }

  if (e <= 0) {
    // Subnormal float16 (or underflow to zero). Build the would-be 24-bit significand
    // (implicit leading 1 + 23 mantissa bits) and shift right to the subnormal position,
    // applying round-to-nearest-even via guard/round/sticky on the shifted-out bits.
    if (e < -10) return sign;  // too small even for the smallest subnormal -> +/-0
    const significand = mant32 | 0x800000;       // 1.mant, 24 bits
    const shift = 14 - e;                         // bits to discard (>= 14)
    const halfBit = 1 << (shift - 1);
    const lower = significand & ((1 << shift) - 1);
    let frac = significand >>> shift;
    // round-half-to-even: round up on > half, or on == half when result is odd
    if (lower > halfBit || (lower === halfBit && (frac & 1) === 1)) frac += 1;
    return sign | frac;  // frac may carry into the exponent field, which is the correct result
  }

  // Normal float16. Round the 23-bit mantissa down to 10 bits, RNE on the low 13 bits.
  const halfBit = 1 << 12;                         // 13 discarded bits -> half is bit 12
  const lower = mant32 & 0x1fff;                   // low 13 bits
  let mant16 = mant32 >>> 13;                      // top 10 bits
  let exp16 = e;
  if (lower > halfBit || (lower === halfBit && (mant16 & 1) === 1)) {
    mant16 += 1;
    if (mant16 === 0x400) { mant16 = 0; exp16 += 1; }  // mantissa overflow -> bump exponent
  }
  if (exp16 >= 0x1f) return sign | 0x7bff;         // rounding pushed into overflow -> saturate
  return sign | (exp16 << 10) | mant16;
}
