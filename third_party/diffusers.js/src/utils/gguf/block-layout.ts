// GGML layouts are needed to locate tensors even when a decoder is unavailable.
import { GGML_TYPE, GGML_TYPE_NAMES } from "./ggml-types.ts";
import { GGUFError } from "./gguf-error.ts";

export const QK_K = 256;
export const Q1_0_BLOCK_ELEMENTS = 128;
export const Q1_0_BLOCK_BYTES = 18;
export const Q2_0_BLOCK_ELEMENTS = 64;
export const Q2_0_BLOCK_BYTES = 18;
export const Q4_0_BLOCK_ELEMENTS = 32;
export const Q4_0_BLOCK_BYTES = 18;
export const Q4_1_BLOCK_ELEMENTS = 32;
export const Q4_1_BLOCK_BYTES = 20;
export const Q5_0_BLOCK_ELEMENTS = 32;
export const Q5_0_BLOCK_BYTES = 22;
export const Q5_1_BLOCK_ELEMENTS = 32;
export const Q5_1_BLOCK_BYTES = 24;
export const Q8_0_BLOCK_ELEMENTS = 32;
export const Q8_0_BLOCK_BYTES = 34;
export const Q8_1_BLOCK_ELEMENTS = 32;
export const Q8_1_BLOCK_BYTES = 36;
export const Q8_K_BLOCK_BYTES = 292;
export const Q6_K_BLOCK_ELEMENTS = QK_K;
export const Q6_K_BLOCK_BYTES = 210;
export const Q4_K_BLOCK_ELEMENTS = QK_K;
export const Q4_K_BLOCK_BYTES = 144;
export const Q5_K_BLOCK_ELEMENTS = QK_K;
export const Q5_K_BLOCK_BYTES = 176;
export const TQ2_0_BLOCK_ELEMENTS = QK_K;
export const TQ2_0_BLOCK_BYTES = 66;
export const TQ1_0_BLOCK_BYTES = 54;
export const MXFP4_BLOCK_ELEMENTS = 32;
export const MXFP4_BLOCK_BYTES = 17;
export const NVFP4_BLOCK_ELEMENTS = 64;
export const NVFP4_BLOCK_BYTES = 36;
export const IQ1_S_BLOCK_BYTES = 50;
export const IQ1_M_BLOCK_BYTES = 56;

/** `[blockElements, blockBytes]` per GGML type (unquantized scalar types use `blockElements = 1`). */
const GGML_TYPE_BLOCK_LAYOUT = new Map<number, readonly [number, number]>([
  [GGML_TYPE.F32, [1, 4]],
  [GGML_TYPE.F16, [1, 2]],
  [GGML_TYPE.BF16, [1, 2]],
  [GGML_TYPE.I8, [1, 1]],
  [GGML_TYPE.I16, [1, 2]],
  [GGML_TYPE.I32, [1, 4]],
  [GGML_TYPE.I64, [1, 8]],
  [GGML_TYPE.F64, [1, 8]],
  [GGML_TYPE.Q1_0, [Q1_0_BLOCK_ELEMENTS, Q1_0_BLOCK_BYTES]],
  [GGML_TYPE.Q2_0, [Q2_0_BLOCK_ELEMENTS, Q2_0_BLOCK_BYTES]],         // f16 d + 64x2-bit
  [GGML_TYPE.Q4_0, [Q4_0_BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES]],         // f16 d + 32x4-bit
  [GGML_TYPE.Q4_1, [Q4_1_BLOCK_ELEMENTS, Q4_1_BLOCK_BYTES]],         // f16 d + f16 m + 32x4-bit
  [GGML_TYPE.Q5_0, [Q5_0_BLOCK_ELEMENTS, Q5_0_BLOCK_BYTES]],         // f16 d + 4 qh + 32x4-bit
  [GGML_TYPE.Q5_1, [Q5_1_BLOCK_ELEMENTS, Q5_1_BLOCK_BYTES]],         // f16 d + f16 m + 4 qh + 32x4-bit
  [GGML_TYPE.Q8_0, [Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES]],         // f16 d + 32x int8
  [GGML_TYPE.Q8_1, [Q8_1_BLOCK_ELEMENTS, Q8_1_BLOCK_BYTES]],         // f16 d + f16 sum + 32x int8
  [GGML_TYPE.Q2_K, [QK_K, 84]],                                      // 16 scales + 64 x 2-bit + f16 d + f16 dmin
  [GGML_TYPE.Q3_K, [QK_K, 110]],                                     // 32 hmask + 64 x 2-bit + 12 scales + f16 d
  [GGML_TYPE.Q4_K, [Q4_K_BLOCK_ELEMENTS, Q4_K_BLOCK_BYTES]],         // f16 d + f16 dmin + 12 scales + 128 x 4-bit
  [GGML_TYPE.Q5_K, [Q5_K_BLOCK_ELEMENTS, Q5_K_BLOCK_BYTES]],         // f16 d + f16 dmin + 12 scales + 32 qh + 128 x 4-bit
  [GGML_TYPE.Q6_K, [Q6_K_BLOCK_ELEMENTS, Q6_K_BLOCK_BYTES]],         // 128 ql + 64 qh + 16 scales + f16 d
  [GGML_TYPE.Q8_K, [QK_K, Q8_K_BLOCK_BYTES]],                        // f32 d + 256 int8 + 16 int16 sums
  [GGML_TYPE.IQ4_NL, [32, 18]],                                      // f16 d + 32 x 4-bit (codebook)
  [GGML_TYPE.IQ4_XS, [QK_K, 136]],                                   // f16 d + 2 scales_h + 8 scales_l + 128 x 4-bit
  [GGML_TYPE.IQ2_XXS, [QK_K, 66]],                                   // f16 d + 64 x 2-bit (grid + signs)
  [GGML_TYPE.IQ2_XS, [QK_K, 74]],                                    // f16 d + 64 x 2-bit + 8 scales
  [GGML_TYPE.IQ2_S, [QK_K, 82]],                                     // f16 d + qs + qh + signs + scales
  [GGML_TYPE.IQ3_XXS, [QK_K, 98]],                                   // f16 d + 64 qs + 32 signs/scales
  [GGML_TYPE.IQ3_S, [QK_K, 110]],                                    // f16 d + qs + qh + signs + scales
  [GGML_TYPE.TQ2_0, [TQ2_0_BLOCK_ELEMENTS, TQ2_0_BLOCK_BYTES]],      // 64 x 2-bit + f16 d
  [GGML_TYPE.TQ1_0, [QK_K, TQ1_0_BLOCK_BYTES]],                      // 48 base-3 bytes + 4 tail bytes + f16 d
  [GGML_TYPE.MXFP4, [MXFP4_BLOCK_ELEMENTS, MXFP4_BLOCK_BYTES]],      // u8 E8M0 scale + 32 x 4-bit
  [GGML_TYPE.NVFP4, [NVFP4_BLOCK_ELEMENTS, NVFP4_BLOCK_BYTES]],      // 4 UE4M3 scales + 64 x E2M1
  [GGML_TYPE.IQ1_S, [QK_K, IQ1_S_BLOCK_BYTES]],                      // f16 d + 32 qs + 8 u16 qh
  [GGML_TYPE.IQ1_M, [QK_K, IQ1_M_BLOCK_BYTES]],                      // 32 qs + 16 qh + 8 scale bytes (d packed in scales)
  // The Prism fork assigns its own format IDs.
  [GGML_TYPE.PRISM_PQ2_0, [128, 34]],
  [GGML_TYPE.PRISM_PTQ1_0, [128, 28]],
]);

export function ggmlTensorByteLength(type: number, elements: number): number {
  if (!Number.isInteger(elements) || elements < 0) {
    throw new GGUFError(`Invalid tensor element count: ${elements}`);
  }
  const [blockElements, blockBytes] = ggmlBlockLayout(type);
  if (elements % blockElements !== 0) {
    throw new GGUFError(`${GGML_TYPE_NAMES[type] ?? type} tensor element count ${elements} must be divisible by ${blockElements}`);
  }
  return (elements / blockElements) * blockBytes;
}

export function ggmlBlockLayout(type: number): readonly [number, number] {
  const layout = GGML_TYPE_BLOCK_LAYOUT.get(type);
  if (!layout) throw new GGUFError(`Unsupported GGML tensor type ${GGML_TYPE_NAMES[type] ?? type}`);
  return layout;
}
