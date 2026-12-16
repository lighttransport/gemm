// GGML block decoders, based on llama.cpp (see LICENSE.ggml).
import { float16BitsToFloat32 } from "../dtypes/float.ts";
import {
  KMASK_IQ2XS, KSIGNS_IQ2XS,
  IQ1S_GRID, IQ2XXS_GRID, IQ2XS_GRID, IQ2S_GRID, IQ3XXS_GRID, IQ3S_GRID,
} from "./iq-grids.ts";
import { GGUFError } from "./gguf-error.ts";
import { ggmlBlockLayout, Q8_0_BLOCK_ELEMENTS } from "./block-layout.ts";
import { GGML_TYPE } from "./ggml-types.ts";

export { ggmlTensorByteLength, Q4_0_BLOCK_ELEMENTS } from "./block-layout.ts";

/** Decoders and the header reader must agree on the size and stride of a block. */
function decodeBuffer(bytes: Uint8Array, format: keyof typeof GGML_TYPE) {
  const [elements, stride] = ggmlBlockLayout(GGML_TYPE[format]);
  if (bytes.length % stride) throw new GGUFError(`${format} byte length ${bytes.length} is not a multiple of ${stride}`);
  const blocks = bytes.length / stride;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  return { blocks, stride, elements, view, out: new Float32Array(blocks * elements) };
}

// Q4 and Q5 store two groups of 16 values in the low and high nibbles.
// Q5 adds a 32-bit high plane. The _1 variants store a minimum instead of a fixed zero point.
function decodeNibbles(bytes: Uint8Array, format: "Q4_0" | "Q4_1" | "Q5_0" | "Q5_1") {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, format);
  const five = format === "Q5_0" || format === "Q5_1";
  const affine = format === "Q4_1" || format === "Q5_1";
  const zero = five ? 16 : 8;
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const m = affine ? float16BitsToFloat32(view.getUint16(base + 2, true)) : 0;
    const low = base + stride - 16;
    const high = five ? view.getUint32(low - 4, true) : 0;
    for (let j = 0; j < 16; ++j) {
      const byte = bytes[low + j];
      const x = (byte & 15) | (((high >>> j) & 1) << 4);
      const y = (byte >>> 4) | ((high >>> (j + 12)) & 16);
      const i = b * elements + j;
      out[i] = affine ? x * d + m : (x - zero) * d;
      out[i + 16] = affine ? y * d + m : (y - zero) * d;
    }
  }
  return out;
}

export function dequantizeQ4_0Blocks(bytes: Uint8Array) { return decodeNibbles(bytes, "Q4_0"); }
export function dequantizeQ4_1Blocks(bytes: Uint8Array) { return decodeNibbles(bytes, "Q4_1"); }
export function dequantizeQ5_0Blocks(bytes: Uint8Array) { return decodeNibbles(bytes, "Q5_0"); }
export function dequantizeQ5_1Blocks(bytes: Uint8Array) { return decodeNibbles(bytes, "Q5_1"); }

// Q8_0: 32-element block = f16 scale `d` + 32 signed int8 quants. dequant = d * q.
export function dequantizeQ8_0Blocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "Q8_0");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const outBase = b * elements;
    for (let j = 0; j < 32; ++j) {
      out[outBase + j] = view.getInt8(base + 2 + j) * d;
    }
  }
  return out;
}

// Re-quantize dequantized weights to Q8_0 row-blocks (32 elements → 8 u32 of signed int8 + one f32
// scale = amax/127). Byte order matches WGSL `unpack4xI8`: element j of the block lands in u32 word
// j/4, byte j%4, so a kernel reads 2 vec4<u32> per block and dots them straight against 8 activation
// vec4s. Mirrors llama.cpp `quantize_row_q8_0` (round-to-nearest, symmetric).
export function quantizeToQ8_0Blocks(values: Float32Array): { bits: Uint32Array; scales: Float32Array } {
  const blocks = values.length / Q8_0_BLOCK_ELEMENTS;
  const bits = new Uint32Array(blocks * 8);
  const scales = new Float32Array(blocks);
  for (let b = 0; b < blocks; ++b) {
    const base = b * Q8_0_BLOCK_ELEMENTS;
    let amax = 0;
    for (let i = 0; i < Q8_0_BLOCK_ELEMENTS; ++i) {
      const a = Math.abs(values[base + i]);
      if (a > amax) amax = a;
    }
    const scale = amax / 127;
    const inv = scale > 0 ? 1 / scale : 0;
    scales[b] = scale;
    for (let w = 0; w < 8; ++w) {
      let word = 0;
      for (let k = 0; k < 4; ++k) {
        let q = Math.round(values[base + w * 4 + k] * inv);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        word |= (q & 0xff) << (k * 8);
      }
      bits[b * 8 + w] = word >>> 0;
    }
  }
  return { bits, scales };
}

// Q6_K: 256-element super-block. Layout = 128 ql (low 4 bits) + 64 qh (high 2 bits) +
// 16 int8 per-16 scales + f16 super-block scale `d`. dequant = d * scale[is] * (q - 32),
// where q packs 6 bits from ql|qh. Ported byte-for-byte from llama.cpp `dequantize_row_q6_K`.
export function dequantizeQ6_KBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "Q6_K");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base + 208, true));
    const outBlock = b * elements;
    for (let n = 0; n < 2; ++n) {
      const ql = base + n * 64;          // 64 ql bytes for this 128-half
      const qh = base + 128 + n * 32;    // 32 qh bytes
      const sc = base + 192 + n * 8;     // 8 int8 scales
      const yb = outBlock + n * 128;
      for (let l = 0; l < 32; ++l) {
        const is = l >> 4; // l/16
        const qhByte = bytes[qh + l];
        const q1 = ((bytes[ql + l] & 0x0f) | (((qhByte >> 0) & 3) << 4)) - 32;
        const q2 = ((bytes[ql + l + 32] & 0x0f) | (((qhByte >> 2) & 3) << 4)) - 32;
        const q3 = ((bytes[ql + l] >> 4) | (((qhByte >> 4) & 3) << 4)) - 32;
        const q4 = ((bytes[ql + l + 32] >> 4) | (((qhByte >> 6) & 3) << 4)) - 32;
        out[yb + l] = d * view.getInt8(sc + is + 0) * q1;
        out[yb + l + 32] = d * view.getInt8(sc + is + 2) * q2;
        out[yb + l + 64] = d * view.getInt8(sc + is + 4) * q3;
        out[yb + l + 96] = d * view.getInt8(sc + is + 6) * q4;
      }
    }
  }
  return out;
}

// Decode one (scale, min) 6-bit pair from a Q4_K/Q5_K super-block's 12 packed scale bytes at
// `scalesBase`. Ported byte-for-byte from llama.cpp `get_scale_min_k4`: the first four pairs are
// the low 6 bits of bytes 0..3 (scales) and 4..7 (mins); the last two pairs straddle bytes 8..11
// using the top 2 bits of the earlier bytes as the high nibble.
export function getScaleMinK4(j: number, bytes: Uint8Array, scalesBase: number): [number, number] {
  if (j < 4) {
    return [bytes[scalesBase + j] & 63, bytes[scalesBase + j + 4] & 63];
  }
  const d = (bytes[scalesBase + j + 4] & 0x0f) | ((bytes[scalesBase + j - 4] >> 6) << 4);
  const m = (bytes[scalesBase + j + 4] >> 4) | ((bytes[scalesBase + j] >> 6) << 4);
  return [d, m];
}

// Each of the eight groups shares one scale and minimum. Q5_K adds a 32-byte
// bit plane between the scale table and the packed low nibbles.
function decodeKQuants(bytes: Uint8Array, format: "Q4_K" | "Q5_K") {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, format);
  const five = format === "Q5_K";
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const dmin = float16BitsToFloat32(view.getUint16(base + 2, true));
    const high = base + 16;
    let pos = b * elements;
    for (let group = 0; group < 8; ++group) {
      const [sc, min] = getScaleMinK4(group, bytes, base + 4);
      const scale = d * sc, offset = dmin * min;
      const low = high + (five ? 32 : 0) + (group >> 1) * 32;
      const shift = (group & 1) * 4;
      for (let i = 0; i < 32; ++i) {
        const nibble = (bytes[low + i] >> shift) & 15;
        const extra = five && (bytes[high + i] & (1 << group)) ? 16 : 0;
        out[pos++] = scale * (nibble + extra) - offset;
      }
    }
  }
  return out;
}

export function dequantizeQ4_KBlocks(bytes: Uint8Array) { return decodeKQuants(bytes, "Q4_K"); }
export function dequantizeQ5_KBlocks(bytes: Uint8Array) { return decodeKQuants(bytes, "Q5_K"); }

// Q2_K: 256-element super-block. Layout = 16 packed per-16 (scale,min) bytes (4-bit scale | 4-bit min)
// + 64 x 2-bit quants + f16 super-scale `d` + f16 super-min `dmin`. dequant = d*scale*q - dmin*min.
// Ported byte-for-byte from llama.cpp `dequantize_row_q2_K`.
export function dequantizeQ2_KBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "Q2_K");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base + 80, true));
    const dmin = float16BitsToFloat32(view.getUint16(base + 82, true));
    let y = b * elements;
    let qOff = base + 16; // 64 quant bytes
    let is = 0;
    for (let n = 0; n < 256; n += 128) {
      let shift = 0;
      for (let j = 0; j < 4; ++j) {
        let sc = bytes[base + is]; is += 1;
        let dl = d * (sc & 0xf), ml = dmin * (sc >> 4);
        for (let l = 0; l < 16; ++l) out[y++] = dl * ((bytes[qOff + l] >> shift) & 3) - ml;
        sc = bytes[base + is]; is += 1;
        dl = d * (sc & 0xf); ml = dmin * (sc >> 4);
        for (let l = 0; l < 16; ++l) out[y++] = dl * ((bytes[qOff + l + 16] >> shift) & 3) - ml;
        shift += 2;
      }
      qOff += 32;
    }
  }
  return out;
}

// Q3_K: 256-element super-block. Layout = 32 hmask bytes (the 3rd bit of each quant) + 64 x 2-bit
// quants + 12 packed 6-bit scales + f16 super-scale `d`. The 6-bit scales unpack via the kmask
// shuffle into 16 signed (scale-32) values; the 3rd bit is "set => +0, clear => -4". dequant =
// d*scale*(q3 - 4*!hbit). Ported byte-for-byte from llama.cpp `dequantize_row_q3_K`.
export function dequantizeQ3_KBlocks(bytes: Uint8Array): Float32Array {
  const kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "Q3_K");
  const scales = new Int32Array(16);
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const hmOff = base;          // 32 hmask bytes
    const qOffBase = base + 32;  // 64 quant bytes
    const dAll = float16BitsToFloat32(view.getUint16(base + 108, true));
    // Unpack the 12 scale bytes (base+96) into 16 signed 6-bit scales (then -32).
    const a0 = view.getUint32(base + 96, true) >>> 0;
    const a1 = view.getUint32(base + 100, true) >>> 0;
    const tmp = view.getUint32(base + 104, true) >>> 0;
    const aux = [
      ((a0 & kmask2) | (((tmp >>> 0) & kmask1) << 4)) >>> 0,
      ((a1 & kmask2) | (((tmp >>> 2) & kmask1) << 4)) >>> 0,
      (((a0 >>> 4) & kmask2) | (((tmp >>> 4) & kmask1) << 4)) >>> 0,
      (((a1 >>> 4) & kmask2) | (((tmp >>> 6) & kmask1) << 4)) >>> 0,
    ];
    for (let w = 0; w < 4; ++w) {
      for (let byteIdx = 0; byteIdx < 4; ++byteIdx) {
        let sb = (aux[w] >>> (byteIdx * 8)) & 0xff;
        if (sb > 127) sb -= 256; // int8
        scales[w * 4 + byteIdx] = sb - 32;
      }
    }
    let y = b * elements;
    let qOff = qOffBase;
    let m = 1;
    let is = 0;
    for (let n = 0; n < 256; n += 128) {
      let shift = 0;
      for (let j = 0; j < 4; ++j) {
        let dl = dAll * scales[is++];
        for (let l = 0; l < 16; ++l) {
          const hbit = (bytes[hmOff + l] & m) ? 0 : 4;
          out[y++] = dl * (((bytes[qOff + l] >> shift) & 3) - hbit);
        }
        dl = dAll * scales[is++];
        for (let l = 0; l < 16; ++l) {
          const hbit = (bytes[hmOff + l + 16] & m) ? 0 : 4;
          out[y++] = dl * (((bytes[qOff + l + 16] >> shift) & 3) - hbit);
        }
        shift += 2;
        m <<= 1;
      }
      qOff += 32;
    }
  }
  return out;
}

// The 16-entry non-linear codebook shared by IQ4_NL and IQ4_XS (llama.cpp `kvalues_iq4nl`).
export const KVALUES_IQ4NL = Int8Array.from([
  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
]);

// IQ4_NL: 32-element block = f16 `d` + 16 nibble bytes, each nibble indexing the kvalues_iq4nl
// codebook. dequant = d * kvalues[nibble]. Ported from llama.cpp `dequantize_row_iq4_nl`.
export function dequantizeIQ4_NLBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ4_NL");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const outBase = b * elements;
    for (let j = 0; j < 16; ++j) {
      const q = bytes[base + 2 + j];
      out[outBase + j] = d * KVALUES_IQ4NL[q & 0xf];
      out[outBase + j + 16] = d * KVALUES_IQ4NL[q >> 4];
    }
  }
  return out;
}

// IQ4_XS: 256-element super-block over the kvalues_iq4nl codebook. Layout = f16 `d` + uint16 scales_h
// + 4 scales_l bytes + 128 nibble bytes. Each 32-element sub-block has a 6-bit scale ls = (scales_l
// nibble) | (scales_h 2 bits << 4); dl = d*(ls-32). Ported from llama.cpp `dequantize_row_iq4_xs`.
export function dequantizeIQ4_XSBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ4_XS");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const scalesH = view.getUint16(base + 2, true);
    const scalesLBase = base + 4; // 4 bytes
    let qOff = base + 8;          // 128 nibble bytes
    let y = b * elements;
    for (let ib = 0; ib < 8; ++ib) {
      const ls = ((bytes[scalesLBase + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((scalesH >> (2 * ib)) & 3) << 4);
      const dl = d * (ls - 32);
      for (let j = 0; j < 16; ++j) {
        out[y + j] = dl * KVALUES_IQ4NL[bytes[qOff + j] & 0xf];
        out[y + j + 16] = dl * KVALUES_IQ4NL[bytes[qOff + j] >> 4];
      }
      y += 32;
      qOff += 16;
    }
  }
  return out;
}

// The 16-entry MXFP4 value table (llama.cpp `kvalues_mxfp4`): the FP4 e2m1 alphabet ×2, indexed
// directly by the source nibble (bit 3 = sign). The ×2 is compensated by the E8M0-HALF scale.
export const KVALUES_MXFP4 = Int8Array.from([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]);

const E8M0_HALF_VIEW = new DataView(new ArrayBuffer(4));

// E8M0 (power-of-two exponent byte) → f32, at HALF value: 2^(e-128). Ported bit-for-bit from
// llama.cpp `ggml_e8m0_to_fp32_half` (e < 2 lands on f32 denormals via the shifted bit pattern).
export function e8m0ToFp32Half(e: number): number {
  const bits = e < 2 ? (0x00200000 << e) : ((e - 1) << 23);
  E8M0_HALF_VIEW.setUint32(0, bits >>> 0, true);
  return E8M0_HALF_VIEW.getFloat32(0, true);
}

// MXFP4: 32-element block = u8 E8M0 shared scale + 16 nibble bytes in Q4_0 order (byte j low
// nibble = element j, high = element j+16), each nibble indexing kvalues_mxfp4. dequant =
// e8m0_half(e) * kvalues[nibble]. Ported from llama.cpp `dequantize_row_mxfp4`.
export function dequantizeMXFP4Blocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, out } = decodeBuffer(bytes, "MXFP4");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = e8m0ToFp32Half(bytes[base]);
    const outBase = b * elements;
    for (let j = 0; j < 16; ++j) {
      const q = bytes[base + 1 + j];
      out[outBase + j] = d * KVALUES_MXFP4[q & 0xf];
      out[outBase + j + 16] = d * KVALUES_MXFP4[q >> 4];
    }
  }
  return out;
}

// Unsigned E4M3 scale used by NVFP4. Values 0 and 0x7f are reserved as zero; normal and subnormal
// conversion follows llama.cpp `ggml_ue4m3_to_fp32`, including its final 0.5 factor because the
// shared FP4 alphabet is stored at twice the E2M1 value.
export function ue4m3ToFloat32(value: number): number {
  const x = value & 0xff;
  if (x === 0 || x === 0x7f) return 0;
  const exponent = (x >> 3) & 0xf;
  const mantissa = x & 7;
  const raw = exponent === 0
    ? mantissa * (2 ** -9)
    : (1 + mantissa / 8) * (2 ** (exponent - 7));
  return raw * 0.5;
}

// NVFP4: 64 elements split into four 16-value groups. Each group has one UE4M3 scale and eight
// packed E2M1 nibbles using the same alphabet as MXFP4.
export function dequantizeNVFP4Blocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, out } = decodeBuffer(bytes, "NVFP4");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const outBase = b * elements;
    for (let s = 0; s < 4; ++s) {
      const d = ue4m3ToFloat32(bytes[base + s]);
      const qBase = base + 4 + s * 8;
      const yBase = outBase + s * 16;
      for (let j = 0; j < 8; ++j) {
        const q = bytes[qBase + j];
        out[yBase + j] = d * KVALUES_MXFP4[q & 0xf];
        out[yBase + j + 8] = d * KVALUES_MXFP4[q >> 4];
      }
    }
  }
  return out;
}

const IQ1_DELTA = 0.125;

// IQ1_S: 256-element super-block = f16 d + 32 qs (grid index low 8 bits) + 8 u16 qh. Per 32-element
// group ib: dl = d*(2*((qh>>12)&7)+1), delta = ±0.125 by qh bit 15, and four 8-element rows from the
// 2048-entry iq1s_grid (index = qs | 3-bit qh field << 8). dequant = dl * (grid + delta). Ported from
// llama.cpp `dequantize_row_iq1_s`.
export function dequantizeIQ1_SBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ1_S");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const qsBase = base + 2;   // 32 bytes
    const qhBase = base + 34;  // 8 u16
    let y = b * elements;
    for (let ib = 0; ib < 8; ++ib) {
      const qh = view.getUint16(qhBase + 2 * ib, true);
      const dl = d * (2 * ((qh >> 12) & 7) + 1);
      const delta = (qh & 0x8000) ? -IQ1_DELTA : IQ1_DELTA;
      for (let l = 0; l < 4; ++l) {
        const g = (bytes[qsBase + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)) * 8;
        for (let j = 0; j < 8; ++j) out[y++] = dl * (IQ1S_GRID[g + j] + delta);
      }
    }
  }
  return out;
}

// IQ1_M: 256-element super-block = 32 qs + 16 qh + 8 scale bytes (read as 4 u16; the f16 super-scale
// d is packed into their top nibbles). Per 32-element group ib: dl1 (elements 0-15) / dl2 (16-31)
// from 3-bit scales, per-8-row delta = ±0.125 from qh bits, grid index = qs | qh-nibble bits << 8.
// dequant = dl * (grid + delta). Ported from llama.cpp `dequantize_row_iq1_m`.
export function dequantizeIQ1_MBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ1_M");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const scBase = base + 48; // 8 scale bytes = 4 u16
    const sc = [
      view.getUint16(scBase, true), view.getUint16(scBase + 2, true),
      view.getUint16(scBase + 4, true), view.getUint16(scBase + 6, true),
    ];
    const d = float16BitsToFloat32(((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)) & 0xffff);
    let y = b * elements;
    for (let ib = 0; ib < 8; ++ib) {
      const dl1 = d * (2 * ((sc[ib >> 1] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
      const dl2 = d * (2 * ((sc[ib >> 1] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
      const qs = base + 4 * ib;       // 4 qs bytes per group
      const qh = base + 32 + 2 * ib;  // 2 qh bytes per group
      const idx = [
        bytes[qs] | ((bytes[qh] << 8) & 0x700),
        bytes[qs + 1] | ((bytes[qh] << 4) & 0x700),
        bytes[qs + 2] | ((bytes[qh + 1] << 8) & 0x700),
        bytes[qs + 3] | ((bytes[qh + 1] << 4) & 0x700),
      ];
      const delta = [
        (bytes[qh] & 0x08) ? -IQ1_DELTA : IQ1_DELTA,
        (bytes[qh] & 0x80) ? -IQ1_DELTA : IQ1_DELTA,
        (bytes[qh + 1] & 0x08) ? -IQ1_DELTA : IQ1_DELTA,
        (bytes[qh + 1] & 0x80) ? -IQ1_DELTA : IQ1_DELTA,
      ];
      for (let l = 0; l < 4; ++l) {
        const dl = l < 2 ? dl1 : dl2;
        const g = idx[l] * 8;
        for (let j = 0; j < 8; ++j) out[y++] = dl * (IQ1S_GRID[g + j] + delta[l]);
      }
    }
  }
  return out;
}

// === IQ (importance-quant) lattice formats. Each uses a fixed grid codebook (iq-grids.ts) of
// 8-byte (uint64) or 4-byte (uint32) entries read as unsigned bytes, an 8-bit sign pattern from
// ksigns_iq2xs, and a per-32 scale. Ported byte-for-byte from llama.cpp `dequantize_row_iq*`.

// IQ2_XXS: 256-element super-block. Per 32-element group: 2 u32 (aux32) — aux32[0]'s 4 bytes index
// the 256-entry grid, aux32[1] packs 4x 7-bit sign indices + a 4-bit scale in its top nibble.
export function dequantizeIQ2_XXSBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ2_XXS");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    let y = b * elements;
    for (let ib = 0; ib < 8; ++ib) {
      const a0 = view.getUint32(base + 2 + 8 * ib, true) >>> 0;
      const a1 = view.getUint32(base + 2 + 8 * ib + 4, true) >>> 0;
      const db = d * (0.5 + (a1 >>> 28)) * 0.25;
      for (let l = 0; l < 4; ++l) {
        const g = ((a0 >>> (8 * l)) & 0xff) * 8;
        const signs = KSIGNS_IQ2XS[(a1 >>> (7 * l)) & 127];
        for (let j = 0; j < 8; ++j) out[y++] = db * IQ2XXS_GRID[g + j] * ((signs & KMASK_IQ2XS[j]) ? -1 : 1);
      }
    }
  }
  return out;
}

// IQ2_XS: 256-element super-block. Per 32-element group: four 16-bit qs (9-bit grid index into the
// 512-entry grid + 7-bit sign index) and a packed (lo,hi) 4-bit scale pair.
export function dequantizeIQ2_XSBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ2_XS");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const qsBase = base + 2;       // 32 uint16
    const scalesBase = base + 66;  // 8 bytes
    let y = b * elements;
    for (let ib = 0; ib < 8; ++ib) {
      const sc = bytes[scalesBase + ib];
      const db = [d * (0.5 + (sc & 0xf)) * 0.25, d * (0.5 + (sc >> 4)) * 0.25];
      for (let l = 0; l < 4; ++l) {
        const q = view.getUint16(qsBase + 2 * (4 * ib + l), true);
        const g = (q & 511) * 8;
        const signs = KSIGNS_IQ2XS[q >> 9];
        const dl = db[l >> 1];
        for (let j = 0; j < 8; ++j) out[y++] = dl * IQ2XS_GRID[g + j] * ((signs & KMASK_IQ2XS[j]) ? -1 : 1);
      }
    }
  }
  return out;
}

// IQ2_S: 256-element super-block. Layout = d + qs[32] (grid low byte) + signs[32] + qh[8] + scales[8].
// The grid index is qs[l] | (2 high bits from qh); signs are explicit bytes (not a ksigns lookup).
export function dequantizeIQ2_SBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ2_S");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const qsBase = base + 2;        // 32 grid-index bytes
    const signsBase = base + 2 + 32; // 32 sign bytes
    const qhBase = base + 66;        // 8 bytes
    const scalesBase = base + 74;    // 8 bytes
    let y = b * elements;
    for (let ib = 0; ib < 8; ++ib) {
      const sc = bytes[scalesBase + ib];
      const db = [d * (0.5 + (sc & 0xf)) * 0.25, d * (0.5 + (sc >> 4)) * 0.25];
      const qh = bytes[qhBase + ib];
      for (let l = 0; l < 4; ++l) {
        const g = (bytes[qsBase + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8;
        const signs = bytes[signsBase + 4 * ib + l];
        const dl = db[l >> 1];
        for (let j = 0; j < 8; ++j) out[y++] = dl * IQ2S_GRID[g + j] * ((signs & KMASK_IQ2XS[j]) ? -1 : 1);
      }
    }
  }
  return out;
}

// IQ3_XXS: 256-element super-block. Per 32-element group: 8 qs bytes (each indexes the 256-entry
// uint32 grid = 4 quants) + a u32 packing 4x 7-bit sign indices + a 4-bit scale in its top nibble.
export function dequantizeIQ3_XXSBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ3_XXS");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const qsBase = base + 2;             // 64 bytes
    const scalesSignsBase = base + 2 + 64; // 32 bytes
    let y = b * elements;
    for (let ib = 0; ib < 8; ++ib) {
      const aux = view.getUint32(scalesSignsBase + 4 * ib, true) >>> 0;
      const db = d * (0.5 + (aux >>> 28)) * 0.5;
      for (let l = 0; l < 4; ++l) {
        const signs = KSIGNS_IQ2XS[(aux >>> (7 * l)) & 127];
        const g1 = bytes[qsBase + 8 * ib + 2 * l] * 4;
        const g2 = bytes[qsBase + 8 * ib + 2 * l + 1] * 4;
        for (let j = 0; j < 4; ++j) {
          out[y + j] = db * IQ3XXS_GRID[g1 + j] * ((signs & KMASK_IQ2XS[j]) ? -1 : 1);
          out[y + j + 4] = db * IQ3XXS_GRID[g2 + j] * ((signs & KMASK_IQ2XS[j + 4]) ? -1 : 1);
        }
        y += 8;
      }
    }
  }
  return out;
}

// IQ3_S: 256-element super-block. Layout = d + qs[64] + qh[8] + signs[32] + scales[4]. The grid index
// is qs | (1 high bit from qh); signs are explicit bytes; scale = 1 + 2*nibble (per pair of groups).
export function dequantizeIQ3_SBlocks(bytes: Uint8Array): Float32Array {
  const { blocks, stride, elements, view, out } = decodeBuffer(bytes, "IQ3_S");
  for (let b = 0; b < blocks; ++b) {
    const base = b * stride;
    const d = float16BitsToFloat32(view.getUint16(base, true));
    const qsBase = base + 2;       // 64 bytes
    const qhBase = base + 66;      // 8 bytes
    const signsBase = base + 74;   // 32 bytes
    const scalesBase = base + 106; // 4 bytes
    let y = b * elements;
    for (let pair = 0; pair < 4; ++pair) {
      const sc = bytes[scalesBase + pair];
      const db1 = d * (1 + 2 * (sc & 0xf));
      const db2 = d * (1 + 2 * (sc >> 4));
      // Each "pair" covers two 32-element groups; qs advances 8 bytes per group, qh by 2 per pair.
      for (let half = 0; half < 2; ++half) {
        const qsg = qsBase + (2 * pair + half) * 8;
        const sg = signsBase + (2 * pair + half) * 4;
        const qh = bytes[qhBase + 2 * pair + half];
        const db = half === 0 ? db1 : db2;
        for (let l = 0; l < 4; ++l) {
          const g1 = (bytes[qsg + 2 * l] | ((qh << (8 - 2 * l)) & 256)) * 4;
          const g2 = (bytes[qsg + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256)) * 4;
          const signs = bytes[sg + l];
          for (let j = 0; j < 4; ++j) {
            out[y + j] = db * IQ3S_GRID[g1 + j] * ((signs & KMASK_IQ2XS[j]) ? -1 : 1);
            out[y + j + 4] = db * IQ3S_GRID[g2 + j] * ((signs & KMASK_IQ2XS[j + 4]) ? -1 : 1);
          }
          y += 8;
        }
      }
    }
  }
  return out;
}
