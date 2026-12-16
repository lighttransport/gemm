import { concatBytes } from "../io/bytes.ts";
import type { ByteSource } from "../io/byte-source.ts";
import { ggufHeaderExtent } from "./reader.ts";

/** Read just enough of a byte source to parse and cache its header. Leave the source open. */
export async function readGGUFHeaderBytes(source: ByteSource, signal?: AbortSignal): Promise<Uint8Array> {
  if (!source.acceptsRanges || !source.readRange) {
    if (!source.readAll) throw new Error(`GGUF source ${source.url} supports neither ranges nor readAll()`);
    return source.readAll({ signal });
  }
  const MAX_HEADER_BYTES = 64 * 1024 * 1024; // safety ceiling; real GGUF headers are a few MB
  // Both range-capable sources THROW (not short-return) when a range runs past EOF, so every request is
  // clamped to the known file size, and reaching it is the whole-file case: a parse failure there is the
  // definitive error, not "header didn't fit, grow more".
  //
  // A 250k-token vocabulary puts the header near 10.5 MB. The prefix starts at 4 MB (a small-vocabulary
  // header then reads no tensor data) and grows by exactly the bytes `ggufHeaderExtent` says are missing,
  // appending a range rather than re-reading from zero. The walk reads only lengths, so the one full parse
  // happens once the header is known to fit: before, each undersized attempt re-read the prefix and
  // re-parsed it (~100 ms apiece), 28 MB and three parses for a 10.5 MB header.
  const size = source.size;
  const ceiling = size != null ? Math.min(size, MAX_HEADER_BYTES) : MAX_HEADER_BYTES;
  let bytes = await source.readRange(0, Math.min(4 * 1024 * 1024, ceiling), { signal });
  for (;;) {
    const extent = ggufHeaderExtent(bytes);
    if ("end" in extent || bytes.byteLength >= ceiling) break;
    const next = Math.min(ceiling, Math.max(extent.need, Math.ceil(bytes.byteLength * 1.25), bytes.byteLength + 1024 * 1024));
    const tail = await source.readRange(bytes.byteLength, next, { signal });
    if (tail.byteLength === 0) break;
    bytes = concatBytes([bytes, tail], bytes.byteLength + tail.byteLength);
  }
  return bytes;
}
