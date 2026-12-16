import {
  float16BitsArrayToFloat32,
  float16BitsToFloat32,
  float16ToFloat32Lut,
  float32ArrayToFloat16Bits,
  float32ToFloat16Bits,
} from "./float16.ts";

export type SourceDtype = "F32" | "BF16" | "F16";
export type TargetDtype = "float32" | "float16";
export type ConvertedBytes = Float32Array | Uint16Array;

type TypedArrayConstructor<T extends ConvertedBytes> = {
  new(length: number): T;
};

type ByteConverter = (bytes: Uint8Array) => ConvertedBytes;

const SOURCE_DTYPES = new Set<SourceDtype>(["F32", "BF16", "F16"]);
const TARGET_DTYPES = new Set<TargetDtype>(["float32", "float16"]);
export const HOST_IS_LITTLE_ENDIAN = (() => {
  const word = new Uint16Array([0x0102]);
  return new Uint8Array(word.buffer)[0] === 0x02;
})();

export {
  float16BitsArrayToFloat32,
  float16BitsToFloat32,
  float16ToFloat32Lut,
  float32ArrayToFloat16Bits,
  float32ToFloat16Bits,
};

export function convertBytes(
  sourceDtype: SourceDtype,
  targetDtype: TargetDtype,
  sourceBytes: Uint8Array,
): ConvertedBytes {
  validateSourceTargetDtypes(sourceDtype, targetDtype);
  const sourceElementBytes = sourceElementByteSize(sourceDtype);
  if (sourceBytes.byteLength % sourceElementBytes !== 0) {
    throw new Error(`source byte length ${sourceBytes.byteLength} not divisible by ${sourceElementBytes}`);
  }
  if (sourceDtype === "F32" && targetDtype === "float32") {
    return copyBytesToTypedArray(sourceBytes, Float32Array, 4);
  }
  if (sourceDtype === "F16" && targetDtype === "float16") {
    return copyBytesToTypedArray(sourceBytes, Uint16Array, 2);
  }
  return pickConverter(sourceDtype, targetDtype)(sourceBytes);
}

function isSourceDtype(dtype: unknown): dtype is SourceDtype {
  return typeof dtype === "string" && SOURCE_DTYPES.has(dtype as SourceDtype);
}

function isTargetDtype(dtype: unknown): dtype is TargetDtype {
  return typeof dtype === "string" && TARGET_DTYPES.has(dtype as TargetDtype);
}

export function assertSourceDtype(dtype: unknown): asserts dtype is SourceDtype {
  if (!isSourceDtype(dtype)) throw new Error(`Unsupported source dtype: ${dtype}`);
}

function assertTargetDtype(dtype: unknown): asserts dtype is TargetDtype {
  if (!isTargetDtype(dtype)) throw new Error(`Unsupported target dtype: ${dtype}`);
}

export function sourceBytesToFloat32(sourceDtype: SourceDtype, sourceBytes: Uint8Array): Float32Array {
  if (sourceDtype === "F32") return float32BytesToFloat32(sourceBytes);
  if (sourceDtype === "BF16") return bf16BytesToFloat32(sourceBytes);
  if (sourceDtype === "F16") return float16BytesToFloat32(sourceBytes);
  throw new Error(`Unsupported source dtype for float32 copy: ${sourceDtype}`);
}

export function validateSourceTargetDtypes(
  sourceDtype: unknown,
  targetDtype: unknown,
): asserts sourceDtype is SourceDtype {
  assertSourceDtype(sourceDtype);
  if (targetDtype === "bfloat16") {
    if (sourceDtype !== "BF16") throw new Error(`bfloat16 storage holds BF16 sources only, not ${sourceDtype}`);
    return;
  }
  assertTargetDtype(targetDtype);
}

export function sourceElementByteSize(sourceDtype: SourceDtype): number {
  if (sourceDtype === "F32") return 4;
  if (sourceDtype === "BF16" || sourceDtype === "F16") return 2;
  throw new Error(`Unsupported source dtype: ${sourceDtype}`);
}

function float32BytesToFloat32(bytes: Uint8Array): Float32Array {
  const count = bytes.byteLength / 4;
  if (bytes.byteOffset % 4 === 0) {
    return new Float32Array(bytes.buffer, bytes.byteOffset, count);
  }
  return copyBytesToTypedArray(bytes, Float32Array, 4);
}

export function pickConverter(sourceDtype: SourceDtype, targetDtype: TargetDtype): ByteConverter {
  if (sourceDtype === "BF16" && targetDtype === "float32") return bf16BytesToFloat32;
  if (sourceDtype === "BF16" && targetDtype === "float16") return bf16BytesToFloat16Bits;
  if (sourceDtype === "F16" && targetDtype === "float32") return float16BytesToFloat32;
  if (sourceDtype === "F32" && targetDtype === "float16") return float32BytesToFloat16Bits;
  throw new Error(`No converter for ${sourceDtype} -> ${targetDtype}`);
}

function copyBytesToTypedArray<T extends ConvertedBytes>(
  bytes: Uint8Array,
  Ctor: TypedArrayConstructor<T>,
  elementBytes: number,
): T {
  const out = new Ctor(bytes.byteLength / elementBytes);
  new Uint8Array(out.buffer).set(bytes);
  return out;
}

export function bf16BytesToFloat32(bytes: Uint8Array): Float32Array {
  const count = halfElementCount(bytes, "BF16");
  const out = new Float32Array(count);
  return bf16BytesToFloat32Into(bytes, out);
}

/**
 * Widen BF16 values into an existing FP32 destination.
 *
 * The conversion is bit-exact: BF16 is the high half of IEEE FP32, so values
 * are written through the destination's uint32 representation without
 * floating-point arithmetic.
 */
export function bf16BytesToFloat32Into(
  bytes: Uint8Array,
  out: Float32Array,
  dstOffset = 0,
): Float32Array {
  const count = halfElementCount(bytes, "BF16");
  validateDestinationRange(out.length, dstOffset, count, "BF16 -> F32");
  const outU32 = new Uint32Array(out.buffer, out.byteOffset, out.length);
  if (HOST_IS_LITTLE_ENDIAN && bytes.byteOffset % 2 === 0) {
    const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, count);
    for (let i = 0; i < count; ++i) outU32[dstOffset + i] = u16[i] << 16;
  } else {
    for (let i = 0; i < count; ++i) {
      const lo = bytes[i * 2];
      const hi = bytes[i * 2 + 1];
      outU32[dstOffset + i] = ((hi << 8) | lo) << 16;
    }
  }
  return out;
}

function halfElementCount(bytes: Uint8Array, dtype: "BF16" | "F16"): number {
  if (bytes.byteLength % 2 !== 0) {
    throw new Error(`${dtype} byte length ${bytes.byteLength} is not divisible by 2`);
  }
  return bytes.byteLength / 2;
}

export function validateDestinationRange(
  destinationLength: number,
  dstOffset: number,
  count: number,
  operation: string,
): void {
  if (!Number.isSafeInteger(dstOffset) || dstOffset < 0) {
    throw new Error(`${operation} destination offset must be a non-negative safe integer, got ${dstOffset}`);
  }
  if (dstOffset > destinationLength || count > destinationLength - dstOffset) {
    throw new Error(
      `${operation} destination range [${dstOffset}, ${dstOffset + count}) exceeds length ${destinationLength}`,
    );
  }
}

export function bf16BytesToFloat16Bits(bytes: Uint8Array): Uint16Array {
  const count = bytes.byteLength / 2;
  const out = new Uint16Array(count);
  bf16BytesToFloat16BitsStrided(bytes, out);
  return out;
}

export function bf16BytesToFloat16BitsStrided(
  bytes: Uint8Array,
  out: Uint16Array,
  dstOffset = 0,
  dstStride = 1,
): Uint16Array {
  const count = bytes.byteLength / 2;
  const lut = bf16ToFloat16Lut();
  if (bytes.byteOffset % 2 === 0) {
    const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, count);
    for (let i = 0, dst = dstOffset; i < count; ++i, dst += dstStride) out[dst] = lut[u16[i]];
  } else {
    for (let i = 0, dst = dstOffset; i < count; ++i, dst += dstStride) {
      const lo = bytes[i * 2];
      const hi = bytes[i * 2 + 1];
      out[dst] = lut[(hi << 8) | lo];
    }
  }
  return out;
}

export function bf16BytesToFloat16BitsTransposed2d(
  bytes: Uint8Array,
  rows: number,
  cols: number,
): Uint16Array {
  const count = rows * cols;
  if (bytes.byteLength !== count * 2) {
    throw new Error(`BF16 byte length ${bytes.byteLength} does not match ${rows}x${cols}`);
  }
  const out = new Uint16Array(count);
  const lut = bf16ToFloat16Lut();
  if (bytes.byteOffset % 2 === 0) {
    const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, count);
    for (let c = 0; c < cols; ++c) {
      const dstBase = c * rows;
      for (let r = 0; r < rows; ++r) out[dstBase + r] = lut[u16[r * cols + c]];
    }
  } else {
    for (let c = 0; c < cols; ++c) {
      const dstBase = c * rows;
      for (let r = 0; r < rows; ++r) {
        const byteIdx = (r * cols + c) * 2;
        out[dstBase + r] = lut[(bytes[byteIdx + 1] << 8) | bytes[byteIdx]];
      }
    }
  }
  return out;
}

function float32BytesToFloat16Bits(bytes: Uint8Array): Uint16Array {
  return float32ArrayToFloat16Bits(float32BytesToFloat32(bytes));
}

export function float16BytesToFloat32(bytes: Uint8Array): Float32Array {
  const count = halfElementCount(bytes, "F16");
  if (HOST_IS_LITTLE_ENDIAN && bytes.byteOffset % 2 === 0) {
    return float16BitsArrayToFloat32(new Uint16Array(bytes.buffer, bytes.byteOffset, count));
  }
  const out = new Float32Array(count);
  const lut = float16ToFloat32Lut();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < count; ++i) out[i] = lut[view.getUint16(i * 2, true)];
  return out;
}

// Scratch views to turn a bf16 bit pattern into its (exact) float32 value without allocating.
const bf16ToF32Scratch = new Uint32Array(1);
const bf16ToF32View = new Float32Array(bf16ToF32Scratch.buffer);

/** Round a float32 value to BF16 bits (u16), nearest with ties to even, preserving NaN. */
export function f32ToBf16Bits(value: number): number {
  bf16ToF32View[0] = value;
  const bits = bf16ToF32Scratch[0];
  if ((bits & 0x7f800000) === 0x7f800000 && (bits & 0x7fffff) !== 0) {
    return ((bits >>> 16) | 0x0040) & 0xffff;
  }
  return ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16) & 0xffff;
}

// BF16 -> F16. BF16 is exactly the high 16 bits of a float32, so widening to f32 is lossless
// (shift left 16); we then reuse the single canonical float32->float16 converter so BF16->F16
// uses the same IEEE round-to-nearest-even rounding and saturation policy as the F32 route.
function bf16ToFloat16Bits(bits: number): number {
  bf16ToF32Scratch[0] = (bits << 16) >>> 0;
  return float32ToFloat16Bits(bf16ToF32View[0]);
}

let BF16_TO_FLOAT16_LUT: Uint16Array | null = null;

// Exported for load-time GPU transcodes: uploading this table lets a shader reproduce the CPU
// bf16->f16 conversion bit-for-bit by lookup, independent of any device's f32->f16 rounding.
export function bf16ToFloat16Lut(): Uint16Array {
  if (BF16_TO_FLOAT16_LUT) return BF16_TO_FLOAT16_LUT;
  const lut = new Uint16Array(65536);
  for (let bits = 0; bits < 65536; ++bits) lut[bits] = bf16ToFloat16Bits(bits);
  BF16_TO_FLOAT16_LUT = lut;
  return lut;
}
