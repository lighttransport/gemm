import {
  HEADER_LEN_BYTES,
  MAX_HEADER_SIZE,
  SafeTensorsError,
  parseHeader,
} from "./metadata.ts";
import type { ByteSource } from "../io/byte-source.ts";
import { concatBytes } from "../io/bytes.ts";

export async function readSafetensorsHeader(source: ByteSource, headerProbeBytes: number) {
  const probeSize = source.size == null ? headerProbeBytes : Math.min(headerProbeBytes, source.size);
  const probe = await source.readRange(0, probeSize);
  if (probe.byteLength < HEADER_LEN_BYTES) {
    throw new SafeTensorsError(`Probe returned ${probe.byteLength} bytes; need at least ${HEADER_LEN_BYTES}`);
  }

  const headerLengthBig = new DataView(probe.buffer, probe.byteOffset, probe.byteLength).getBigUint64(0, true);
  if (headerLengthBig > BigInt(MAX_HEADER_SIZE)) {
    throw new SafeTensorsError(`Header length ${headerLengthBig} exceeds maximum ${MAX_HEADER_SIZE}`);
  }

  const dataStart = HEADER_LEN_BYTES + Number(headerLengthBig);
  if (probe.byteLength >= dataStart) return parseHeader(probe);
  const remainder = await source.readRange(probe.byteLength, dataStart);
  return parseHeader(concatBytes([probe, remainder], probe.byteLength + remainder.byteLength));
}
