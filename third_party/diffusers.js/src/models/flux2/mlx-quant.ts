// MLX `packed-affine` quantization utilities.
//
// Wire format (verified against mlx.core.dequantize for bits ∈ {1, 2, 4} and
// the Bonsai-4B checkpoints):
//   weight : uint32  shape [out_features, in_features * bits / 32]   LSB-first packing
//            (32 values/word at 1-bit, 16 values/word at 2-bit, 8 values/word at 4-bit)
//   scales : bf16    shape [out_features, in_features / group_size]
//   biases : bf16    shape [out_features, in_features / group_size]
// Dequantization: value = scales[g] * q + biases[g], where q ∈ {0..2^bits-1}.
// For ternary weights the transformer derives biases[g] = -scales[g].
// The 4-bit text encoder uses the stored scale and bias pairs.

import {
  bf16BytesToFloat16BitsStrided,
  bf16BytesToFloat32
} from "../../utils/dtypes/float.ts";

type ScaleBiasDtype = "f32" | "f16";
type ScaleBiasArray = Float32Array | Uint16Array;

interface ScaleBiasOptions {
  scalesBytes: Uint8Array;
  biasesBytes: Uint8Array;
  outFeatures: number;
  inFeatures: number;
  groupSize: number;
  dtype?: ScaleBiasDtype;
}

interface WriteScaleBiasOptions extends ScaleBiasOptions {
  out: ScaleBiasArray;
  dstElementOffset?: number;
}

export function valuesPerWord(bits: number): number {
  return Math.floor(32 / bits);
}

export function groupsPerRow(inFeatures: number, groupSize: number): number {
  if (inFeatures % groupSize !== 0) {
    throw new Error(`inFeatures (${inFeatures}) must be divisible by groupSize (${groupSize})`);
  }
  return Math.floor(inFeatures / groupSize);
}

/** Interleave scale and bias as [out_features, num_groups, 2] in the requested dtype. */
export function interleaveScalesBiases({
  scalesBytes,
  biasesBytes,
  outFeatures,
  inFeatures,
  groupSize,
  dtype = "f32",
}: ScaleBiasOptions): ScaleBiasArray {
  const numGroups = groupsPerRow(inFeatures, groupSize);
  const out = dtype === "f16"
    ? new Uint16Array(outFeatures * numGroups * 2)
    : new Float32Array(outFeatures * numGroups * 2);
  writeInterleavedScalesBiases({
    scalesBytes, biasesBytes, out,
    outFeatures, inFeatures, groupSize, dtype,
  });
  return out;
}

export function writeInterleavedScalesBiases({
  scalesBytes,
  biasesBytes,
  out,
  outFeatures,
  inFeatures,
  groupSize,
  dtype = "f32",
  dstElementOffset = 0,
}: WriteScaleBiasOptions): ScaleBiasArray {
  const numGroups = groupsPerRow(inFeatures, groupSize);
  const count = outFeatures * numGroups;
  if (dtype === "f16") {
    if (!(out instanceof Uint16Array)) {
      throw new Error("f16 scale/bias output must be a Uint16Array");
    }
    if (scalesBytes.byteLength !== count * 2 || biasesBytes.byteLength !== count * 2) {
      throw new Error(`scale/bias length mismatch (expected ${count})`);
    }
    bf16BytesToFloat16BitsStrided(scalesBytes, out, dstElementOffset, 2);
    bf16BytesToFloat16BitsStrided(biasesBytes, out, dstElementOffset + 1, 2);
    return out;
  }
  const scales = bf16BytesToFloat32(scalesBytes);
  const biases = bf16BytesToFloat32(biasesBytes);
  if (scales.length !== count || biases.length !== count) {
    throw new Error(`scale/bias length mismatch (expected ${count})`);
  }
  for (let i = 0; i < outFeatures * numGroups; ++i) {
    const dstIdx = dstElementOffset + i * 2;
    out[dstIdx] = scales[i];
    out[dstIdx + 1] = biases[i];
  }
  return out;
}
