// Minimal PNG encoder for 8-bit RGB images.
// Spec: http://www.libpng.org/pub/png/spec/1.2/PNG-Chunks.html
// Compression: zlib-wrapped "stored" deflate blocks, implemented in pure JS so
// the encoder needs no platform-specific compression library.
// Filter: 0 (None) for every scanline.

const PNG_SIGNATURE = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

let CRC_TABLE: Uint32Array | null = null;
function buildCrcTable(): Uint32Array {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; ++n) {
    let c = n;
    for (let k = 0; k < 8; ++k) {
      c = (c & 1) ? ((0xedb88320 ^ (c >>> 1)) >>> 0) : (c >>> 1);
    }
    t[n] = c >>> 0;
  }
  return t;
}

function crc32(bytes: Uint8Array): number {
  if (!CRC_TABLE) CRC_TABLE = buildCrcTable();
  let crc = 0xffffffff >>> 0;
  for (let i = 0; i < bytes.byteLength; ++i) {
    crc = (CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8)) >>> 0;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function makeChunk(type: string, payload: Uint8Array): Uint8Array {
  const typeBytes = new TextEncoder().encode(type);
  if (typeBytes.length !== 4) throw new Error(`chunk type must be 4 bytes: ${type}`);
  const out = new Uint8Array(8 + payload.byteLength + 4);
  const view = new DataView(out.buffer);
  view.setUint32(0, payload.byteLength, false);
  out.set(typeBytes, 4);
  out.set(payload, 8);
  // CRC covers type + payload, not length.
  const crcBytes = new Uint8Array(4 + payload.byteLength);
  crcBytes.set(typeBytes, 0);
  crcBytes.set(payload, 4);
  view.setUint32(8 + payload.byteLength, crc32(crcBytes), false);
  return out;
}

function makeIhdr(width: number, height: number, channels: 3 | 4): Uint8Array {
  const buf = new Uint8Array(13);
  const view = new DataView(buf.buffer);
  view.setUint32(0, width, false);
  view.setUint32(4, height, false);
  buf[8] = 8;  // bit depth
  buf[9] = channels === 4 ? 6 : 2;  // PNG color type RGBA or RGB
  buf[10] = 0; // compression
  buf[11] = 0; // filter
  buf[12] = 0; // interlace
  return buf;
}

// Encode 8-bit RGB pixels (Uint8Array of length width*height*3, packed
// row-major as R,G,B per pixel, scanline-major) to PNG bytes.
export function encodePngRgb8(width: number, height: number, rgb: Uint8Array): Uint8Array {
  return encodePng8(width, height, rgb, 3);
}

export function encodePngRgba8(width: number, height: number, rgba: Uint8Array): Uint8Array {
  return encodePng8(width, height, rgba, 4);
}

function encodePng8(width: number, height: number, rgb: Uint8Array, channels: 3 | 4): Uint8Array {
  if (!Number.isInteger(width) || width <= 0) throw new Error("width must be positive integer");
  if (!Number.isInteger(height) || height <= 0) throw new Error("height must be positive integer");
  if (!(rgb instanceof Uint8Array)) throw new Error("rgb must be Uint8Array");
  if (rgb.byteLength !== width * height * channels) {
    throw new Error(`pixel length ${rgb.byteLength} != width*height*channels = ${width * height * channels}`);
  }

  // Build filtered scanlines: prepend filter byte 0 to each row.
  const rowBytes = width * channels;
  const filtered = new Uint8Array(height * (1 + rowBytes));
  for (let y = 0; y < height; ++y) {
    filtered[y * (1 + rowBytes)] = 0;
    filtered.set(rgb.subarray(y * rowBytes, (y + 1) * rowBytes), y * (1 + rowBytes) + 1);
  }
  const idat = zlibStore(filtered);

  const chunks = [
    PNG_SIGNATURE,
    makeChunk("IHDR", makeIhdr(width, height, channels)),
    makeChunk("IDAT", idat),
    makeChunk("IEND", new Uint8Array(0))
  ];
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.byteLength; }
  return out;
}

function zlibStore(bytes: Uint8Array): Uint8Array {
  const maxBlock = 0xffff;
  const blocks = Math.ceil(bytes.byteLength / maxBlock);
  const out = new Uint8Array(2 + blocks * 5 + bytes.byteLength + 4);
  let o = 0;
  // CMF/FLG for deflate, 32K window, fastest algorithm. 0x7801 is divisible
  // by 31 as required by the zlib wrapper.
  out[o++] = 0x78;
  out[o++] = 0x01;
  let cursor = 0;
  while (cursor < bytes.byteLength) {
    const len = Math.min(maxBlock, bytes.byteLength - cursor);
    const final = cursor + len === bytes.byteLength;
    out[o++] = final ? 0x01 : 0x00; // BFINAL + stored block type, byte-aligned.
    out[o++] = len & 0xff;
    out[o++] = len >>> 8;
    const nlen = (~len) & 0xffff;
    out[o++] = nlen & 0xff;
    out[o++] = nlen >>> 8;
    out.set(bytes.subarray(cursor, cursor + len), o);
    o += len;
    cursor += len;
  }
  const adler = adler32(bytes);
  out[o++] = (adler >>> 24) & 0xff;
  out[o++] = (adler >>> 16) & 0xff;
  out[o++] = (adler >>> 8) & 0xff;
  out[o++] = adler & 0xff;
  return out;
}

function adler32(bytes: Uint8Array): number {
  const MOD = 65521;
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.byteLength; ++i) {
    a += bytes[i];
    b += a;
    if ((i & 0xfff) === 0xfff) {
      a %= MOD;
      b %= MOD;
    }
  }
  a %= MOD;
  b %= MOD;
  return ((b << 16) | a) >>> 0;
}
