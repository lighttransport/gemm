export const HEADER_LEN_BYTES = 8;
export const MAX_HEADER_SIZE = 100_000_000;

const MAX_HEADER_SIZE_BIG = BigInt(MAX_HEADER_SIZE);
const HEADER_DECODER = new TextDecoder("utf-8", { fatal: true });

const DTYPE_BITS = /* @__PURE__ */ Object.freeze({
  BOOL: 8,
  F4: 4,
  F6_E2M3: 6,
  F6_E3M2: 6,
  U8: 8,
  I8: 8,
  F8_E5M2: 8,
  F8_E4M3: 8,
  F8_E8M0: 8,
  F8_E4M3FNUZ: 8,
  F8_E5M2FNUZ: 8,
  I16: 16,
  U16: 16,
  F16: 16,
  BF16: 16,
  I32: 32,
  U32: 32,
  F32: 32,
  F64: 64,
  I64: 64,
  U64: 64,
  C64: 64,
});

type SafeTensorDType = keyof typeof DTYPE_BITS;

export interface TensorInfo {
  dtype: SafeTensorDType;
  shape: number[];
  dataOffsets: [number, number];
  elementCount: number;
}

export type SafeTensorsMetadata = Record<string, string> | null;
export type SafeTensorsHeader = Record<string, unknown>;

interface ParsedSafeTensorsHeader {
  headerByteLength: number;
  dataStart: number;
  header: SafeTensorsHeader;
}

interface TensorIndex {
  metadata: SafeTensorsMetadata;
  tensors: Map<string, TensorInfo>;
}

/** Exact on-disk bit width for a safetensors dtype tag. */
export function safeTensorDtypeBitSize(dtype: string): number {
  const bits = (DTYPE_BITS as Record<string, number | undefined>)[dtype];
  if (!bits) throw new SafeTensorsError(`Unknown dtype: ${dtype}`);
  return bits;
}

export class SafeTensorsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SafeTensorsError";
  }
}

export function parseHeader(bytes: Uint8Array): ParsedSafeTensorsHeader {
  if (bytes.byteLength < HEADER_LEN_BYTES) {
    throw new SafeTensorsError(`File too small: ${bytes.byteLength} bytes < ${HEADER_LEN_BYTES} byte header prefix`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLengthBig = view.getBigUint64(0, true);
  if (headerLengthBig > MAX_HEADER_SIZE_BIG) {
    throw new SafeTensorsError(`Header length ${headerLengthBig} exceeds maximum ${MAX_HEADER_SIZE}`);
  }
  const headerByteLength = Number(headerLengthBig);
  const dataStart = HEADER_LEN_BYTES + headerByteLength;
  if (dataStart > bytes.byteLength) {
    throw new SafeTensorsError(`Header length ${headerByteLength} exceeds buffer size`);
  }
  const headerBytes = bytes.subarray(HEADER_LEN_BYTES, dataStart);
  let headerText: string;
  try {
    headerText = HEADER_DECODER.decode(headerBytes);
  } catch {
    throw new SafeTensorsError("Header is not valid UTF-8");
  }
  let header: unknown;
  try {
    header = JSON.parse(headerText);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new SafeTensorsError(`Header is not valid JSON: ${message}`);
  }
  if (header === null || typeof header !== "object" || Array.isArray(header)) {
    throw new SafeTensorsError("Header must be a JSON object");
  }
  return { headerByteLength, dataStart, header: header as SafeTensorsHeader };
}

// Validates the parsed header object against the data section size and returns
// `{ metadata, tensors }`. `tensors` is a Map keyed by name with entries sorted
// by data offset.
export function buildTensorIndex(header: SafeTensorsHeader, dataLength: number | null): TensorIndex {
  const rawMetadata = header.__metadata__;
  if (rawMetadata !== undefined && !isStringMap(rawMetadata)) {
    throw new SafeTensorsError("__metadata__ must be a {string: string} map");
  }

  const infos: [string, TensorInfo][] = [];
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    infos.push([name, validateTensorInfo(name, info)]);
  }
  infos.sort((a, b) => a[1].dataOffsets[0] - b[1].dataOffsets[0]);

  let cursor = 0;
  for (const [name, info] of infos) {
    const [begin, end] = info.dataOffsets;
    if (begin !== cursor) {
      throw new SafeTensorsError(`Invalid offset for tensor ${name}: expected ${cursor}, got ${begin}`);
    }
    const nbits = info.elementCount * safeTensorDtypeBitSize(info.dtype);
    if (nbits % 8 !== 0) {
      throw new SafeTensorsError(`Tensor ${name} has subbyte size ${nbits} bits not divisible by 8`);
    }
    if (end - begin !== nbits / 8) {
      throw new SafeTensorsError(`Tensor ${name} byte length ${end - begin} does not match shape*dtype ${nbits / 8}`);
    }
    cursor = end;
  }
  if (dataLength !== null && cursor !== dataLength) {
    throw new SafeTensorsError(`Data length mismatch: header expects ${cursor} bytes, got ${dataLength}`);
  }

  return { metadata: rawMetadata ?? null, tensors: new Map(infos) };
}

function validateTensorInfo(name: string, info: unknown): TensorInfo {
  if (info === null || typeof info !== "object" || Array.isArray(info)) {
    throw new SafeTensorsError(`Tensor ${name}: info must be an object`);
  }
  const { dtype, shape, data_offsets: dataOffsets } = info as Record<string, unknown>;
  if (typeof dtype !== "string" || !(dtype in DTYPE_BITS)) {
    throw new SafeTensorsError(`Tensor ${name}: unknown dtype ${dtype}`);
  }
  if (!Array.isArray(shape) || !shape.every((d) => Number.isInteger(d) && d >= 0)) {
    throw new SafeTensorsError(`Tensor ${name}: shape must be an array of nonnegative integers`);
  }
  if (!Array.isArray(dataOffsets) || dataOffsets.length !== 2
    || !dataOffsets.every((v) => Number.isInteger(v) && v >= 0)) {
    throw new SafeTensorsError(`Tensor ${name}: data_offsets must be a 2-element array of nonnegative integers`);
  }
  const [begin, end] = dataOffsets as [number, number];
  if (end < begin) {
    throw new SafeTensorsError(`Tensor ${name}: data_offsets end < begin`);
  }
  let elementCount = 1;
  for (const d of shape as number[]) {
    elementCount *= d;
    if (!Number.isSafeInteger(elementCount)) {
      throw new SafeTensorsError(`Tensor ${name}: shape product exceeds Number.MAX_SAFE_INTEGER`);
    }
  }
  return {
    dtype: dtype as SafeTensorDType,
    shape: [...shape] as number[],
    dataOffsets: [begin, end],
    elementCount,
  };
}

function isStringMap(value: unknown): value is Record<string, string> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  for (const item of Object.values(value)) {
    if (typeof item !== "string") return false;
  }
  return true;
}
