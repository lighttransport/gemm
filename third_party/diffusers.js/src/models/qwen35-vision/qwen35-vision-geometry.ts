/** One RGB triple, [0,1] scale, in processor order. */
export type Qwen35VisionTriple = readonly [number, number, number];

export interface Qwen35VisionConfig {
  /** Number of ViT blocks. */
  readonly depth: number;
  readonly hiddenSize: number;
  readonly numHeads: number;
  /** hiddenSize / numHeads. The rotary rotates all of it. */
  readonly headDim: number;
  readonly intermediateSize: number;
  /** Spatial patch side in pixels. */
  readonly patchSize: number;
  /** Frames per Conv3d patch; a still image repeats its one frame this many times. */
  readonly temporalPatchSize: number;
  /** Patches merged per axis into one language-model token. */
  readonly spatialMergeSize: number;
  /** Merger output width, the language model's hidden size. */
  readonly outHiddenSize: number;
  /** Rows of the learned position table: a square `positionGridSide^2` grid. */
  readonly numPositionEmbeddings: number;
  readonly positionGridSide: number;
  /** LayerNorm epsilon of the block and merger norms. */
  readonly layerNormEps: number;
  readonly ropeTheta: number;
  readonly inChannels: number;
  readonly imageMean: Qwen35VisionTriple;
  readonly imageStd: Qwen35VisionTriple;
}

/** Reject geometry the emit does not implement, before any weight byte moves. */
export function validateQwen35VisionConfig(config: Qwen35VisionConfig): void {
  const positive = ["depth", "hiddenSize", "numHeads", "intermediateSize", "patchSize", "spatialMergeSize",
    "outHiddenSize", "numPositionEmbeddings", "inChannels"] as const;
  for (const key of positive) {
    const value = config[key];
    if (!Number.isInteger(value) || value <= 0) throw new Error(`Qwen3.5 vision config: ${key} must be a positive integer (got ${value})`);
  }
  if (config.hiddenSize % config.numHeads !== 0 || config.headDim !== config.hiddenSize / config.numHeads) {
    throw new Error(`Qwen3.5 vision config: hidden ${config.hiddenSize} is not divisible by ${config.numHeads} heads`);
  }
  // The axial rotary splits half the head between rows and columns, one frequency per lane pair.
  if (config.headDim % 4 !== 0) {
    throw new Error(`Qwen3.5 vision config: head dim ${config.headDim} must be a multiple of 4 for the 2-D rotary`);
  }
  // Q/K/V are zero-copy views of one [3, patches, hidden] buffer; a multiple of 16 keeps every
  // view on a 256-byte storage-binding boundary for any whole number of merge windows.
  if (config.hiddenSize % 16 !== 0) {
    throw new Error(`Qwen3.5 vision config: hidden ${config.hiddenSize} must be a multiple of 16`);
  }
  if (config.temporalPatchSize !== 2) {
    throw new Error(`Qwen3.5 vision config: temporal patch size ${config.temporalPatchSize} is not supported (expected 2)`);
  }
  if (config.positionGridSide * config.positionGridSide !== config.numPositionEmbeddings || config.positionGridSide < 2) {
    throw new Error(`Qwen3.5 vision config: ${config.numPositionEmbeddings} position embeddings are not a square grid`);
  }
  if (!(config.layerNormEps > 0) || !(config.ropeTheta > 0)) {
    throw new Error("Qwen3.5 vision config: layer-norm epsilon and rope theta must be positive");
  }
  if (config.imageStd.some((value) => value === 0)) throw new Error("Qwen3.5 vision config: image_std has a zero channel");
}

/** Patch-grid geometry of one image: `gridH x gridW` patches, both whole numbers of merge windows. */
export interface Qwen35VisionGrid {
  readonly gridH: number;
  readonly gridW: number;
}

/** The geometry a patch grid depends on: every tower on this processor's patch grid reads only these. */
export type VisionGridGeometry = Pick<Qwen35VisionConfig, "patchSize" | "spatialMergeSize">;

/** Patches, merged tokens and pixel size of a grid — validated against the config's merge size. */
export function qwen35VisionGridShape(config: VisionGridGeometry, grid: Qwen35VisionGrid): {
  readonly patches: number;
  readonly tokens: number;
  readonly height: number;
  readonly width: number;
} {
  const { gridH, gridW } = grid;
  const m = config.spatialMergeSize;
  if (!Number.isInteger(gridH) || !Number.isInteger(gridW) || gridH < m || gridW < m || gridH % m !== 0 || gridW % m !== 0) {
    throw new Error(`Qwen3.5 vision: patch grid ${gridH}x${gridW} must be positive multiples of the merge size ${m}`);
  }
  const patches = gridH * gridW;
  return { patches, tokens: patches / (m * m), height: gridH * config.patchSize, width: gridW * config.patchSize };
}

/** The grid of an image already resized to whole merge windows (`smart_resize` output). */
export function qwen35VisionGridForSize(config: VisionGridGeometry, resized: { readonly height: number; readonly width: number }): Qwen35VisionGrid {
  const p = config.patchSize;
  if (!Number.isInteger(resized.height) || !Number.isInteger(resized.width) || resized.height % p !== 0 || resized.width % p !== 0) {
    throw new Error(`Qwen3.5 vision: resized size ${resized.height}x${resized.width} is not a whole number of ${p}px patches`);
  }
  const grid = { gridH: resized.height / p, gridW: resized.width / p };
  qwen35VisionGridShape(config, grid);
  return grid;
}

/**
 * The graph's `pixel_values` from a normalized planar image `[C, gridH*p, gridW*p]`: one row of
 * `C*p*p` values per patch, (c, y, x) within a row, patches in merge-window order — transformers'
 * `patchify` with the two identical temporal frames folded (the GPU preprocessor writes this layout
 * directly; this is the host twin for callers that normalize on the CPU).
 */
export function qwen35VisionPatchRows(config: Qwen35VisionConfig, grid: Qwen35VisionGrid, pixels: Float32Array): Float32Array {
  const { height, width } = qwen35VisionGridShape(config, grid);
  const C = config.inChannels;
  const p = config.patchSize;
  const m = config.spatialMergeSize;
  if (pixels.length !== C * height * width) {
    throw new Error(`Qwen3.5 vision pixel_values has ${pixels.length} values, expected ${C * height * width} for grid ${grid.gridH}x${grid.gridW}`);
  }
  const rows = new Float32Array(pixels.length);
  const windowsPerRow = grid.gridW / m;
  let out = 0;
  for (let window = 0; window < (grid.gridH / m) * windowsPerRow; ++window) {
    for (let inRow = 0; inRow < m; ++inRow) {
      for (let inCol = 0; inCol < m; ++inCol) {
        const y0 = (Math.floor(window / windowsPerRow) * m + inRow) * p;
        const x0 = ((window % windowsPerRow) * m + inCol) * p;
        for (let c = 0; c < C; ++c) {
          for (let y = 0; y < p; ++y) {
            const at = (c * height + y0 + y) * width + x0;
            rows.set(pixels.subarray(at, at + p), out);
            out += p;
          }
        }
      }
    }
  }
  return rows;
}
