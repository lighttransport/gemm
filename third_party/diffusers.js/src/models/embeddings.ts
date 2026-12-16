/** Rotary embeddings for a token grid with one coordinate per axis.
 * Concatenate the axes and repeat each frequency twice, matching Diffusers'
 * get_1d_rotary_pos_embed with repeat_interleave_real enabled.
 */
interface RopeTablesOptions {
  ids: Float32Array | Int32Array;
  seqLen: number;
  axesDim: readonly number[];
  theta?: number;
}

interface RopeTables {
  cos: Float32Array;
  sin: Float32Array;
  headDim: number;
}

export function buildRopeTables({
  ids,            // Float32Array | Int32Array, length S * A (row-major)
  seqLen,         // S
  axesDim,        // number[] length A, all even
  theta = 2000
}: RopeTablesOptions): RopeTables {
  const A = axesDim.length;
  if (ids.length !== seqLen * A) {
    throw new Error(`ids length ${ids.length} != seqLen*A = ${seqLen * A}`);
  }
  let headDim = 0;
  for (const d of axesDim) {
    if (!Number.isInteger(d) || d % 2 !== 0 || d <= 0) {
      throw new Error(`axes_dim entries must be positive even integers; got ${d}`);
    }
    headDim += d;
  }

  const cos = new Float32Array(seqLen * headDim);
  const sin = new Float32Array(seqLen * headDim);

  // Precompute inv_freq tables for each axis.
  const invFreqs = axesDim.map((dimI) => {
    const half = dimI / 2;
    const inv = new Float64Array(half);
    for (let k = 0; k < half; ++k) {
      inv[k] = 1.0 / Math.pow(theta, (2 * k) / dimI);
    }
    return inv;
  });

  // Fill the cos/sin tables. We compute in f64 because diffusers does so on
  // non-mps devices (freqs_dtype=torch.float64), then casts to f32. This keeps
  // numerical agreement against the Python reference.
  for (let s = 0; s < seqLen; ++s) {
    const tokenOffset = s * headDim;
    let chOffset = 0;
    for (let i = 0; i < A; ++i) {
      const pos = ids[s * A + i];
      const inv = invFreqs[i];
      const dimI = axesDim[i];
      const half = dimI / 2;
      for (let k = 0; k < half; ++k) {
        const ang = pos * inv[k];
        const c = Math.fround(Math.cos(ang));
        const sv = Math.fround(Math.sin(ang));
        // repeat_interleave(2): write the same value twice.
        cos[tokenOffset + chOffset + 2 * k] = c;
        cos[tokenOffset + chOffset + 2 * k + 1] = c;
        sin[tokenOffset + chOffset + 2 * k] = sv;
        sin[tokenOffset + chOffset + 2 * k + 1] = sv;
      }
      chOffset += dimI;
    }
  }

  return { cos, sin, headDim };
}
