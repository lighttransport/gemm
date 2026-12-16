interface Flux2QuantizationConfig {
  bits: number | string;
  group_size: number | string;
  solver?: unknown;
}

interface Flux2RawTransformerConfig {
  quantization_config?: Flux2QuantizationConfig;
}

interface TensorInfoReader {
  info(name: string): { shape: readonly number[] };
}

export function resolveTransformerQuantization(
  rawConfig: Flux2RawTransformerConfig,
  safeTensors: TensorInfoReader,
  inner: number,
): { bits: number; groupSize: number; quantSolver: string | undefined } {
  const q = rawConfig.quantization_config;
  if (!q) throw new Error("Flux2 transformer config is missing quantization_config");
  const inferredBits = inferQuantBitsFromWeight(safeTensors, "transformer_blocks.0.attn.to_q.weight", inner);
  const bits = Number(q.bits);
  const groupSize = Number(q.group_size);
  if (![1, 2].includes(bits)) {
    throw new Error(`Flux2 transformer MLX weights require 1-bit or 2-bit quantization, got bits=${bits}`);
  }
  if (groupSize !== 128) {
    throw new Error(`Flux2 transformer MLX weights require group_size=128, got ${groupSize}`);
  }
  if (inferredBits !== bits) {
    throw new Error(`Flux2 transformer weight shape implies ${inferredBits}-bit packing, but quantization_config says ${bits}-bit`);
  }
  return { bits, groupSize, quantSolver: typeof q.solver === "string" ? q.solver : undefined };
}

export function bf16BiasIsNegHalfScale(scalesBytes: Uint8Array, biasesBytes: Uint8Array): boolean {
  if (scalesBytes.byteLength !== biasesBytes.byteLength) return false;
  // Scan BF16 pairs as 16-bit words on aligned views. Slices of a shared buffer can
  // start at an odd byte offset, so keep the byte-wise fallback below.
  if (scalesBytes.byteOffset % 2 === 0 && biasesBytes.byteOffset % 2 === 0 && scalesBytes.byteLength % 2 === 0) {
    const scales = new Uint16Array(scalesBytes.buffer, scalesBytes.byteOffset, scalesBytes.byteLength / 2);
    const biases = new Uint16Array(biasesBytes.buffer, biasesBytes.byteOffset, biasesBytes.byteLength / 2);
    for (let i = 0; i < scales.length; ++i) {
      const scale = scales[i];
      const exponent = scale & 0x7f80;
      if (exponent === 0 || exponent === 0x7f80) return false;
      if (biases[i] !== ((((scale & 0x7fff) - 0x0080) | 0x8000) & 0xffff)) return false;
    }
    return true;
  }
  for (let i = 0; i < scalesBytes.byteLength; i += 2) {
    const scale = scalesBytes[i] | (scalesBytes[i + 1] << 8);
    const exponent = scale & 0x7f80;
    if (exponent === 0 || exponent === 0x7f80) return false;
    const expected = (((scale & 0x7fff) - 0x0080) | 0x8000) & 0xffff;
    const bias = biasesBytes[i] | (biasesBytes[i + 1] << 8);
    if (bias !== expected) return false;
  }
  return true;
}

export function sinusoidalTimestepEmbedding(timestep: number, dim: number, maxPeriod = 10000): Float32Array {
  const half = dim / 2;
  const out = new Float32Array(dim);
  for (let k = 0; k < half; ++k) {
    const freq = Math.exp(-Math.log(maxPeriod) * k / half);
    const ang = timestep * freq;
    out[k] = Math.cos(ang);
    out[half + k] = Math.sin(ang);
  }
  return out;
}

// Key the RoPE tables by length and two rolling hashes with different multipliers.
// A collision would reuse another sequence's angles.
export function hashIds(ids: ArrayLike<number>): string {
  let h1 = 2166136261 >>> 0;
  let h2 = 0x811c9dc5 >>> 0;
  for (let i = 0; i < ids.length; ++i) {
    const v = (Math.trunc(ids[i]) + 0x9e3779b9 + (i << 6) + (i >>> 2)) >>> 0;
    h1 = (Math.imul(h1 ^ v, 16777619) >>> 0);
    h2 = (Math.imul(h2 ^ v, 2246822519) >>> 0);
  }
  return `${ids.length.toString(16)}_${h1.toString(16)}_${h2.toString(16)}`;
}

function inferQuantBitsFromWeight(safeTensors: TensorInfoReader, name: string, inFeatures: number): number {
  const shape = safeTensors.info(name).shape;
  if (shape.length !== 2) throw new Error(`${name} must be a rank-2 tensor`);
  const wordsPerRow = shape[1];
  const packedBitsPerRow = wordsPerRow * 32;
  if (packedBitsPerRow % inFeatures !== 0) {
    throw new Error(`${name} packed width ${wordsPerRow} is not compatible with inFeatures=${inFeatures}`);
  }
  return packedBitsPerRow / inFeatures;
}
