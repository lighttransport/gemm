// Tensor data types, storage layouts and size calculations. Keep this module dependency-free.

export const DataType = Object.freeze({
  float16: "float16",
  float32: "float32",
  int8: "int8",
  int16: "int16",
  int32: "int32",
  int64: "int64",
  uint8: "uint8",
  uint32: "uint32",
  // ONNX bool is a 1-byte type with no native WebGPU storage equivalent; like
  // uint8 it is carried as u32 elements (0/1) end-to-end (upload, kernels that
  // only move elements, readback).
  bool: "bool",
});

export type DataTypeName = typeof DataType[keyof typeof DataType];

// By default a small integer occupies one u32. A packed tensor stores four
// uint8 values per u32, in the little-endian order returned by unpack4xU8.
export type TensorStorageLayout = "packed";

interface DataTypeDescriptor {
  // GPU storage element size. Sub-32-bit ints and bool are widened to u32 (4 bytes) end-to-end.
  readonly storageByteSize: number;
  // True element size for data-movement / bandwidth accounting. Differs from storageByteSize for the
  // widened types (e.g. int16: 4 stored vs 2 on disk) — naming both stops the two being confused.
  readonly onDiskByteSize: number;
  readonly wgslScalar: "f32" | "f16" | "u32" | "i32" | "vec2<u32>";
  // Host TypedArray that carries this dtype on upload/readback (raw bits for f16).
  readonly arrayCtor: Float32ArrayConstructor | Uint16ArrayConstructor | Int32ArrayConstructor | Uint32ArrayConstructor | BigInt64ArrayConstructor;
}

// Each dtype has a GPU storage width and a serialized width. Small integers can differ.
export const DATATYPE_DESCRIPTORS: Record<DataTypeName, DataTypeDescriptor> = Object.freeze({
  float16: { storageByteSize: 2, onDiskByteSize: 2, wgslScalar: "f16", arrayCtor: Uint16Array },
  float32: { storageByteSize: 4, onDiskByteSize: 4, wgslScalar: "f32", arrayCtor: Float32Array },
  int8: { storageByteSize: 4, onDiskByteSize: 1, wgslScalar: "i32", arrayCtor: Int32Array },
  int16: { storageByteSize: 4, onDiskByteSize: 2, wgslScalar: "i32", arrayCtor: Int32Array },
  int32: { storageByteSize: 4, onDiskByteSize: 4, wgslScalar: "i32", arrayCtor: Int32Array },
  int64: { storageByteSize: 8, onDiskByteSize: 8, wgslScalar: "vec2<u32>", arrayCtor: BigInt64Array },
  uint8: { storageByteSize: 4, onDiskByteSize: 1, wgslScalar: "u32", arrayCtor: Uint32Array },
  uint32: { storageByteSize: 4, onDiskByteSize: 4, wgslScalar: "u32", arrayCtor: Uint32Array },
  bool: { storageByteSize: 4, onDiskByteSize: 1, wgslScalar: "u32", arrayCtor: Uint32Array },
});

/** Validate a dtype read from a model configuration or file header. */
export function asDataTypeName(value: string): DataTypeName {
  if (Object.hasOwn(DATATYPE_DESCRIPTORS, value)) return value as DataTypeName;
  throw new Error(`Unsupported dtype: ${value}`);
}

export function sizeOfDataType(dtype: DataTypeName): number {
  return DATATYPE_DESCRIPTORS[dtype].storageByteSize;
}

// The dtypes a packed layout is defined for. Only uint8 today: it is the dtype
// the block-quantized weight formats (MatMulNBits and its fusions) carry, and
// the one whose packed order WGSL can unpack with a single builtin.
export function packedLayoutSupportsDtype(dtype: DataTypeName): boolean {
  return dtype === "uint8";
}

export function assertPackedLayoutDtype(dtype: DataTypeName, label: string): void {
  if (!packedLayoutSupportsDtype(dtype)) {
    throw new Error(`${label}: the packed storage layout is defined for uint8 tensors, not ${dtype}`);
  }
}

/** GPU bytes a tensor of `count` elements occupies in the given layout. */
export function tensorStorageByteLength(
  dtype: DataTypeName,
  count: number,
  layout?: TensorStorageLayout,
): number {
  if (!Number.isSafeInteger(count) || count < 0) {
    throw new Error(`tensorStorageByteLength: element count must be a nonnegative safe integer, got ${count}`);
  }
  let byteLength: number;
  if (layout === "packed") {
    assertPackedLayoutDtype(dtype, "tensorStorageByteLength");
    byteLength = alignUp(count, 4);
  } else {
    byteLength = count * sizeOfDataType(dtype);
  }
  if (!Number.isSafeInteger(byteLength)) throw new Error("tensorStorageByteLength: byte length exceeds safe integer storage");
  return byteLength;
}

export function elementCount(shape: readonly number[]): number {
  if (!Array.isArray(shape)) {
    throw new Error("shape must be an array");
  }

  let total = 1;
  for (const dim of shape) {
    if (!Number.isInteger(dim) || dim < 0) {
      throw new Error(`invalid shape dimension: ${dim}`);
    }
    total *= dim;
  }
  return total;
}

export function alignUp(value: number, align: number): number {
  return Math.ceil(value / align) * align;
}

// Round up to a four-byte binding with room for at least one word.
export function alignTo4(byteLength: number): number {
  return Math.max(4, alignUp(byteLength, 4));
}

// Element-wise shape equality over two already-typed dimension arrays. Callers
// holding an untyped candidate shape guard with Array.isArray first.
export function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((dim, index) => dim === b[index]);
}
