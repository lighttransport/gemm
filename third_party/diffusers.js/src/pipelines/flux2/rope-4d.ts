// Build the text-side position IDs: [S, 4] with (0, 0, 0, pos) per token.
export function makeTextIds(seqLen: number): Float32Array {
  const ids = new Float32Array(seqLen * 4);
  for (let p = 0; p < seqLen; ++p) {
    ids[p * 4 + 3] = p;
  }
  return ids;
}

// Build the image-side position IDs for an HxW grid of patches.
// Layout: row-major (h_idx outer, w_idx inner). Output shape [H*W, 4].
// Components: (0, h_idx, w_idx, 0).
export function makeImageIds(heightPatches: number, widthPatches: number): Float32Array {
  const ids = new Float32Array(heightPatches * widthPatches * 4);
  for (let h = 0; h < heightPatches; ++h) {
    for (let w = 0; w < widthPatches; ++w) {
      const base = (h * widthPatches + w) * 4;
      ids[base + 1] = h;
      ids[base + 2] = w;
    }
  }
  return ids;
}
