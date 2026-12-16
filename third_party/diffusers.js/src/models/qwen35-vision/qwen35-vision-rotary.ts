/**
 * CPU tables the Qwen3.5 vision graph binds per patch grid: the merge-window patch order, the
 * axial 2-D rotary cos/sin, and the bilinearly resampled learned position embeddings.
 *
 * PATCH ORDER. transformers' processor emits patches merge-window-major — block row, block column,
 * then the `m x m` patches inside the window, row-major — so the merger can view `m^2` consecutive
 * rows as one token. Index `i` of that order is patch
 *   (row, col) = (blockRow*m + inRow, blockCol*m + inCol)
 * with `inCol = i % m`, `inRow = (i / m) % m`, `blockCol = (i / m^2) % (gridW / m)`,
 * `blockRow = i / (m^2 * gridW / m)` (`get_vision_position_ids` / the interpolation helper's decode).
 *
 * ROTARY. `Qwen3_5VisionRotaryEmbedding` with `rope_type = "axial"`: inv_freq =
 * `1 / theta^(arange(0, hd/2, 2) / (hd/2))` — hd/4 frequencies — angles `row * inv_freq` and
 * `col * inv_freq` concatenated to hd/2, then repeated twice and applied with `rotate_half` over the
 * WHOLE head. A half-layout RopeApply with one cos/sin entry per lane pair `(k, k + hd/2)` is exactly
 * that, so the table is `[patches, hd/2]` = [row angles | col angles].
 *
 * Round the exponent, power, reciprocal and angle to float32 in the same order as PyTorch.
 * Vectorized sine and cosine implementations may differ by one unit in the last place.
 *
 * POSITION EMBEDDINGS. `get_vision_interpolation_indices_and_weights(mode="bilinear",
 * align_corners=True)`: per axis `src = index * (side - 1) / (size - 1)` in f32, taps `floor(src)`
 * and `floor(src) + 1` clamped to the table, weights `1 - frac` and `frac`; the 2-D weight is the f32
 * product of the two axis weights, and the embedding is `sum_t table[tap_t] * weight_t` over the four
 * taps in (h0w0, h0w1, h1w0, h1w1) order — products rounded to f32, summed left to right, which is
 * torch's reduction order for this `[patches, 4, hidden]` sum. Bit-identical to transformers for the
 * same f32 table.
 */

import type { Qwen35VisionConfig, Qwen35VisionGrid } from "./qwen35-vision-geometry.ts";

const f32 = Math.fround;

/** Row and column of each patch, in merge-window order. */
export function qwen35VisionPatchPositions(grid: Qwen35VisionGrid, mergeSize: number): { rows: Int32Array; cols: Int32Array } {
  const { gridH, gridW } = grid;
  const m = mergeSize;
  if (gridH % m !== 0 || gridW % m !== 0) throw new Error(`patch grid ${gridH}x${gridW} is not a whole number of ${m}x${m} merge windows`);
  const blocksW = gridW / m;
  const count = gridH * gridW;
  const rows = new Int32Array(count);
  const cols = new Int32Array(count);
  for (let i = 0; i < count; ++i) {
    const inCol = i % m;
    const inRow = Math.floor(i / m) % m;
    const blockCol = Math.floor(i / (m * m)) % blocksW;
    const blockRow = Math.floor(i / (m * m * blocksW));
    rows[i] = blockRow * m + inRow;
    cols[i] = blockCol * m + inCol;
  }
  return { rows, cols };
}

/** `1 / theta^(arange(0, hd/2, 2) / (hd/2))` with torch's f32 rounding at each step (hd/4 values). */
export function qwen35VisionInvFreq(headDim: number, theta: number): Float32Array {
  if (headDim % 4 !== 0) throw new Error(`vision rotary head dim ${headDim} must be a multiple of 4`);
  const spatial = headDim / 2;
  const out = new Float32Array(spatial / 2);
  for (let k = 0; k < out.length; ++k) {
    const exponent = f32((2 * k) / spatial);
    out[k] = f32(1 / f32(Math.pow(theta, exponent)));
  }
  return out;
}

/** Half-layout rotary tables `[patches, headDim / 2]`: row angles then column angles per patch (Qwen2-VL's
 *  axial rotary, which other towers on this patch grid inherit). */
export function qwen35VisionRotaryTables(config: Pick<Qwen35VisionConfig, "headDim" | "ropeTheta" | "spatialMergeSize">, grid: Qwen35VisionGrid): { cos: Float32Array; sin: Float32Array } {
  const invFreq = qwen35VisionInvFreq(config.headDim, config.ropeTheta);
  const { rows, cols } = qwen35VisionPatchPositions(grid, config.spatialMergeSize);
  const quarter = invFreq.length;
  const half = 2 * quarter;
  const cos = new Float32Array(rows.length * half);
  const sin = new Float32Array(rows.length * half);
  for (let i = 0; i < rows.length; ++i) {
    for (let k = 0; k < quarter; ++k) {
      const rowAngle = f32(rows[i] * invFreq[k]);
      const colAngle = f32(cols[i] * invFreq[k]);
      cos[i * half + k] = Math.cos(rowAngle);
      sin[i * half + k] = Math.sin(rowAngle);
      cos[i * half + quarter + k] = Math.cos(colAngle);
      sin[i * half + quarter + k] = Math.sin(colAngle);
    }
  }
  return { cos, sin };
}

/** One axis of the align_corners bilinear resample: lower tap index and its two weights. */
function axisTaps(index: number, size: number, side: number): { lo: number; hi: number; wLo: number; wHi: number } {
  const src = f32(f32(index * (side - 1)) / Math.max(size - 1, 1));
  const floor = Math.floor(src);
  const frac = f32(src - floor);
  return {
    lo: Math.min(Math.max(floor, 0), side - 1),
    hi: Math.min(Math.max(floor + 1, 0), side - 1),
    wLo: Math.max(f32(1 - frac), 0),
    wHi: Math.max(f32(1 - f32(1 - frac)), 0),
  };
}

/**
 * The learned position table resampled to `grid`, `[patches, hidden]` in merge-window order — the
 * `pos_embeds` transformers adds to the patch embeddings. `table` is `pos_embed.weight` row-major
 * `[side * side, hidden]`.
 */
export function qwen35VisionPositionEmbeddings(config: Qwen35VisionConfig, table: Float32Array, grid: Qwen35VisionGrid): Float32Array {
  const hidden = config.hiddenSize;
  const side = config.positionGridSide;
  if (table.length !== side * side * hidden) {
    throw new Error(`position table has ${table.length} values, expected ${side * side}x${hidden}`);
  }
  const { rows, cols } = qwen35VisionPatchPositions(grid, config.spatialMergeSize);
  const out = new Float32Array(rows.length * hidden);
  for (let i = 0; i < rows.length; ++i) {
    const h = axisTaps(rows[i], grid.gridH, side);
    const w = axisTaps(cols[i], grid.gridW, side);
    const t0 = (h.lo * side + w.lo) * hidden;
    const t1 = (h.lo * side + w.hi) * hidden;
    const t2 = (h.hi * side + w.lo) * hidden;
    const t3 = (h.hi * side + w.hi) * hidden;
    const w0 = f32(h.wLo * w.wLo);
    const w1 = f32(h.wLo * w.wHi);
    const w2 = f32(h.wHi * w.wLo);
    const w3 = f32(h.wHi * w.wHi);
    const base = i * hidden;
    for (let c = 0; c < hidden; ++c) {
      let acc = f32(table[t0 + c] * w0);
      acc = f32(acc + f32(table[t1 + c] * w1));
      acc = f32(acc + f32(table[t2 + c] * w2));
      out[base + c] = f32(acc + f32(table[t3 + c] * w3));
    }
  }
  return out;
}
