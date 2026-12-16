import { sourceBytesToFloat32, type SourceDtype } from "../dtypes/float.ts";
import { GGML_TYPE, GGML_TYPE_NAMES } from "./ggml-types.ts";
import { GGUFError } from "./gguf-error.ts";
import type { DirectByteDestinationFactory } from "../io/direct-byte-destination.ts";
import { DEQUANTIZERS, DEQUANTIZABLE_TYPE_IDS } from "./cpu-dequant-table.ts";
import { ggmlTensorByteLength } from "./block-layout.ts";
import { alignUp } from "../tensor.ts";

export { GGML_TYPE };

const GGUF_MAGIC = 0x46554747; // "GGUF" as a little-endian u32.
const DEFAULT_ALIGNMENT = 32;
const TEXT_DECODER = new TextDecoder("utf-8", { fatal: true });

export const GGUF_METADATA_TYPE = Object.freeze({
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
});

export type GGUFMetadataValue = number | boolean | string | GGUFMetadataValue[];
export type GGUFMetadata = Record<string, GGUFMetadataValue>;

export interface GGUFTensorInfo {
  name: string;
  dims: number[];
  shape: number[];
  type: number;
  typeName: string;
  offset: number;
  elementCount: number;
  byteLength: number;
  dataOffsets: [number, number];
}

export interface StreamTensorRangeOptions {
  /** Abort the range operation. */
  signal?: AbortSignal;
  /** Optional exact destination for this range. The consumer owns commit and
   * post-commit rollback; the source performs best-effort abort cleanup when
   * reading or consuming the range fails. */
  directDestination?: DirectByteDestinationFactory;
}

/** Header information available before reading any tensor data. */
export interface GGUFTensorIndex {
  readonly metadata: GGUFMetadata;
  names(): string[];
  has(name: string): boolean;
  info(name: string): GGUFTensorInfo;
}

/** Byte width of each fixed-size metadata value type. */
const METADATA_VALUE_BYTES: Readonly<Record<number, number>> = {
  [GGUF_METADATA_TYPE.UINT8]: 1, [GGUF_METADATA_TYPE.INT8]: 1, [GGUF_METADATA_TYPE.BOOL]: 1,
  [GGUF_METADATA_TYPE.UINT16]: 2, [GGUF_METADATA_TYPE.INT16]: 2,
  [GGUF_METADATA_TYPE.UINT32]: 4, [GGUF_METADATA_TYPE.INT32]: 4, [GGUF_METADATA_TYPE.FLOAT32]: 4,
  [GGUF_METADATA_TYPE.UINT64]: 8, [GGUF_METADATA_TYPE.INT64]: 8, [GGUF_METADATA_TYPE.FLOAT64]: 8,
};

/**
 * Where a GGUF header prefix ends, without decoding it: `{ end }` when `bytes` holds the whole header
 * (metadata and tensor infos, before the alignment padding), else `{ need }`, an estimate of the prefix
 * length that would. The walk reads only lengths and type codes, so it costs a few milliseconds where a
 * parse of a 250k-token vocabulary costs about a hundred, and a ranged reader can grow its prefix by
 * exactly the missing bytes instead of re-reading and re-parsing it. The estimate extrapolates the array
 * the prefix stops in (average item size so far) and adds room for the tensor infos; anything after that
 * array is unknown, so a reader may need one more step. A structure it cannot walk reports `{ end }` at
 * that point, leaving the real error to the parse.
 */
export function ggufHeaderExtent(bytes: Uint8Array): { readonly end: number } | { readonly need: number } {
  const TAIL = 256 * 1024;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const size = bytes.byteLength;
  let at = 0;
  const has = (length: number): boolean => at + length <= size;
  const u64 = (): number => {
    const value = view.getUint32(at + 4, true) * 2 ** 32 + view.getUint32(at, true);
    at += 8;
    return value;
  };
  if (!has(24)) return { need: 24 + TAIL };
  if (view.getUint32(0, true) !== GGUF_MAGIC) return { end: 0 };
  at = 8;
  const tensorCount = u64();
  const metadataCount = u64();
  const string = (): boolean => {
    if (!has(8)) return false;
    const length = u64();
    if (!has(length)) return false;
    at += length;
    return true;
  };
  for (let i = 0; i < metadataCount; i++) {
    if (!string() || !has(4)) return { need: at + 64 + TAIL };
    const type = view.getUint32(at, true);
    at += 4;
    if (type === GGUF_METADATA_TYPE.STRING) {
      if (!string()) return { need: at + 64 + TAIL };
    } else if (type === GGUF_METADATA_TYPE.ARRAY) {
      if (!has(12)) return { need: at + 12 + TAIL };
      const itemType = view.getUint32(at, true);
      at += 4;
      const length = u64();
      const width = METADATA_VALUE_BYTES[itemType];
      if (width !== undefined) {
        if (!has(length * width)) return { need: at + length * width + TAIL };
        at += length * width;
      } else if (itemType === GGUF_METADATA_TYPE.STRING) {
        const start = at;
        for (let item = 0; item < length; item++) {
          if (!string()) {
            const average = item > 0 ? (at - start) / item : 16;
            return { need: Math.ceil(at + (length - item) * average * 1.25) + TAIL };
          }
        }
      } else {
        return { end: at };
      }
    } else {
      const width = METADATA_VALUE_BYTES[type];
      if (width === undefined) return { end: at };
      if (!has(width)) return { need: at + width + TAIL };
      at += width;
    }
  }
  for (let i = 0; i < tensorCount; i++) {
    if (!string() || !has(4)) return { need: at + (tensorCount - i) * 96 + TAIL };
    const dims = view.getUint32(at, true);
    at += 4;
    if (!has(dims * 8 + 12)) return { need: at + (tensorCount - i) * 96 + TAIL };
    at += dims * 8 + 12;
  }
  return { end: at };
}

export class GGUFHeader implements GGUFTensorIndex {
  readonly #tensors: Map<string, GGUFTensorInfo>;

  version: number;
  tensorCount: number;
  metadataCount: number;
  metadata: GGUFMetadata;
  alignment: number;
  dataStart: number;

  constructor(bytes: Uint8Array) {
    const reader = new BinaryReader(bytes);
    const magic = reader.u32();
    if (magic !== GGUF_MAGIC) {
      throw new GGUFError("Invalid GGUF magic");
    }

    this.version = reader.u32();
    this.tensorCount = reader.length("tensor count");
    this.metadataCount = reader.length("metadata count");
    this.metadata = {};

    for (let i = 0; i < this.metadataCount; ++i) {
      const key = reader.string();
      this.metadata[key] = reader.metadataValue();
    }

    const tensors = new Map<string, GGUFTensorInfo>();
    for (let i = 0; i < this.tensorCount; ++i) {
      const name = reader.string();
      const dims = Array.from({ length: reader.u32() }, () => reader.length(`${name} dimension`));
      const type = reader.u32();
      const offset = reader.length(`${name} offset`);
      const elementCount = dims.reduce((product, dim) => product * dim, 1);
      tensors.set(name, {
        name,
        dims,
        shape: [...dims].reverse(),
        type,
        typeName: GGML_TYPE_NAMES[type] ?? `UNKNOWN_${type}`,
        offset,
        elementCount,
        byteLength: ggmlTensorByteLength(type, elementCount),
        dataOffsets: [0, 0],
      });
    }

    const alignment = this.metadata["general.alignment"] ?? DEFAULT_ALIGNMENT;
    if (typeof alignment !== "number" || !Number.isInteger(alignment) || alignment <= 0) {
      throw new GGUFError(`Invalid general.alignment: ${alignment}`);
    }
    this.alignment = alignment;
    this.dataStart = alignUp(reader.offset, alignment);
    this.#tensors = tensors;
  }

  names(): string[] {
    return [...this.#tensors.keys()];
  }

  has(name: string): boolean {
    return this.#tensors.has(name);
  }

  info(name: string): GGUFTensorInfo {
    return cloneInfo(this.requireInfo(name));
  }

  protected requireInfo(name: string): GGUFTensorInfo {
    const info = this.#tensors.get(name);
    if (!info) throw new GGUFError(`Unknown tensor: ${name}`);
    return info;
  }
}

/**
 * Convert a GGUF tensor's bytes to F32 when it is block-quantized or a non-floating scalar tensor.
 * Returns null for the native floating scalar passthrough types F32/F16/BF16.
 * If the decoder for a known quantized format is unavailable, throw before reading
 * the data as a dense tensor.
 */
export function dequantizeGGUFTensor(type: number, bytes: Uint8Array): Float32Array | null {
  const dequantize = DEQUANTIZERS[type];
  if (dequantize) return dequantize(bytes);
  if (DEQUANTIZABLE_TYPE_IDS.has(type)) {
    throw new GGUFError(`This build does not load ${GGML_TYPE_NAMES[type] ?? type} weights: `
      + "it carries only the weight formats of the models it was built for");
  }
  if (isNonFloatingGGUFScalar(type)) return nonFloatingGGUFScalarToFloat32(type, bytes);
  return null;
}

export function isNonFloatingGGUFScalar(type: number): boolean {
  return type === GGML_TYPE.I8 || type === GGML_TYPE.I16 || type === GGML_TYPE.I32
    || type === GGML_TYPE.I64 || type === GGML_TYPE.F64;
}

function nonFloatingGGUFScalarToFloat32(type: number, bytes: Uint8Array): Float32Array {
  const elementBytes = type === GGML_TYPE.I8 ? 1
    : type === GGML_TYPE.I16 ? 2
      : type === GGML_TYPE.I32 ? 4 : 8;
  if (bytes.byteLength % elementBytes !== 0) {
    throw new GGUFError(`${GGML_TYPE_NAMES[type]} byte length ${bytes.byteLength} is not divisible by ${elementBytes}`);
  }
  const out = new Float32Array(bytes.byteLength / elementBytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < out.length; ++i) {
    const offset = i * elementBytes;
    if (type === GGML_TYPE.I8) out[i] = view.getInt8(offset);
    else if (type === GGML_TYPE.I16) out[i] = view.getInt16(offset, true);
    else if (type === GGML_TYPE.I32) out[i] = view.getInt32(offset, true);
    else if (type === GGML_TYPE.I64) out[i] = Number(view.getBigInt64(offset, true));
    else out[i] = view.getFloat64(offset, true);
  }
  return out;
}

/** Recognize quantized types even when this build omits the decoder. */
export function isDequantizableType(type: number): boolean {
  return DEQUANTIZABLE_TYPE_IDS.has(type);
}

/** True if a tensor of this type can be turned into F32 via dequantizeOrWidenGGUF (block-quant or scalar). */
export function canWidenToF32(type: number): boolean {
  return isDequantizableType(type)
    || type === GGML_TYPE.F32 || type === GGML_TYPE.F16 || type === GGML_TYPE.BF16
    || isNonFloatingGGUFScalar(type);
}

/** GGUF scalar type → its source dtype tag (for the f32-widen path). Throws for quantized types. */
export function ggufScalarDtype(type: number): SourceDtype {
  if (type === GGML_TYPE.F32) return "F32";
  if (type === GGML_TYPE.F16) return "F16";
  if (type === GGML_TYPE.BF16) return "BF16";
  throw new GGUFError(`Unsupported GGUF scalar type ${GGML_TYPE_NAMES[type] ?? type}; quantized types dequantize separately`);
}

/** Bytes of one GGUF tensor (quantized or scalar) → F32: dequantize a block-quant, or widen F16/BF16/F32. */
export function dequantizeOrWidenGGUF(type: number, bytes: Uint8Array): Float32Array {
  return dequantizeGGUFTensor(type, bytes) ?? sourceBytesToFloat32(ggufScalarDtype(type), bytes);
}

function cloneInfo(info: GGUFTensorInfo): GGUFTensorInfo {
  return {
    name: info.name,
    dims: [...info.dims],
    shape: [...info.shape],
    type: info.type,
    typeName: info.typeName,
    offset: info.offset,
    elementCount: info.elementCount,
    byteLength: info.byteLength,
    dataOffsets: [...info.dataOffsets],
  };
}

/** Reject a tensor-relative byte range that is not a sane sub-range of the tensor. */
export function validateRelativeTensorRange(
  info: Pick<GGUFTensorInfo, "name" | "byteLength">,
  relBegin: number,
  relEnd: number,
): void {
  if (
    !Number.isSafeInteger(relBegin)
    || !Number.isSafeInteger(relEnd)
    || relBegin < 0
    || relEnd < relBegin
  ) {
    throw new RangeError(`Invalid byte range [${relBegin}, ${relEnd}) for tensor ${info.name}`);
  }
  if (relEnd > info.byteLength) {
    throw new RangeError(
      `Byte range [${relBegin}, ${relEnd}) exceeds tensor ${info.name} size ${info.byteLength}`,
    );
  }
}

class BinaryReader {
  bytes: Uint8Array;
  view: DataView;
  offset: number;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.offset = 0;
  }

  #take(length: number): number {
    const offset = this.offset;
    if (offset + length > this.bytes.byteLength) throw new GGUFError("Unexpected end of GGUF file");
    this.offset += length;
    return offset;
  }

  u32(): number {
    return this.view.getUint32(this.#take(4), true);
  }

  /** Avoid allocating a BigInt for every string length in a large header. */
  length(label: string): number {
    const offset = this.#take(8);
    const high = this.view.getUint32(offset + 4, true);
    if (high > 0x1fffff) throw new GGUFError(`${label} ${this.view.getBigUint64(offset, true)} exceeds JavaScript safe integer range`);
    return high * 2 ** 32 + this.view.getUint32(offset, true);
  }

  string(): string {
    const offset = this.#take(this.length("string length"));
    return TEXT_DECODER.decode(this.bytes.subarray(offset, this.offset));
  }

  metadataValue(type = this.u32()): GGUFMetadataValue {
    switch (type) {
      case GGUF_METADATA_TYPE.UINT8: return this.view.getUint8(this.#take(1));
      case GGUF_METADATA_TYPE.INT8: return this.view.getInt8(this.#take(1));
      case GGUF_METADATA_TYPE.UINT16: return this.view.getUint16(this.#take(2), true);
      case GGUF_METADATA_TYPE.INT16: return this.view.getInt16(this.#take(2), true);
      case GGUF_METADATA_TYPE.UINT32: return this.u32();
      case GGUF_METADATA_TYPE.INT32: return this.view.getInt32(this.#take(4), true);
      case GGUF_METADATA_TYPE.FLOAT32: return this.view.getFloat32(this.#take(4), true);
      case GGUF_METADATA_TYPE.BOOL: return Boolean(this.view.getUint8(this.#take(1)));
      case GGUF_METADATA_TYPE.STRING: return this.string();
      case GGUF_METADATA_TYPE.UINT64: return this.length("metadata uint64");
      case GGUF_METADATA_TYPE.INT64: return numberFromI64(this.view.getBigInt64(this.#take(8), true), "metadata int64");
      case GGUF_METADATA_TYPE.FLOAT64: return this.view.getFloat64(this.#take(8), true);
      case GGUF_METADATA_TYPE.ARRAY: {
        const itemType = this.u32();
        if (itemType === GGUF_METADATA_TYPE.ARRAY) {
          throw new GGUFError("Nested metadata arrays are not supported");
        }
        const length = this.length("metadata array length");
        const values: GGUFMetadataValue[] = new Array(length);
        for (let i = 0; i < length; i++) values[i] = this.metadataValue(itemType);
        return values;
      }
      default:
        throw new GGUFError(`Unsupported GGUF metadata type ${type}`);
    }
  }
}

function numberFromI64(value: bigint, label: string): number {
  if (value > BigInt(Number.MAX_SAFE_INTEGER) || value < BigInt(Number.MIN_SAFE_INTEGER)) {
    throw new GGUFError(`${label} ${value} exceeds JavaScript safe integer range`);
  }
  return Number(value);
}
