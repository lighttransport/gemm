// Tile dimensions for packed float16 matrix products, grouped by output row count.
const TILES = {
  matmul: {
    big: { mTile: 88, nTile: 16, rowPerThread: 11, kTile: 32 },
    small: { mTile: 32, nTile: 16, rowPerThread: 4, kTile: 64 },
  },
  dual: {
    big: { mTile: 96, nTile: 16, rowPerThread: 8, kTile: 32 },
    small: { mTile: 32, nTile: 16, rowPerThread: 4, kTile: 32 },
  },
  swiglu: {
    big: { mTile: 64, nTile: 24, rowPerThread: 8, kTile: 32 },
    small: { mTile: 32, nTile: 16, rowPerThread: 4, kTile: 32 },
  },
} as const;

export function denseF16PackedTiles(kind: keyof typeof TILES, rows: number) {
  return { ...TILES[kind][rows >= 128 ? "big" : "small"], accumDtype: "float32" as const };
}
