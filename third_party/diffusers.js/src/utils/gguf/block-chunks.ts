import { Q4_0_BLOCK_ELEMENTS, ggmlTensorByteLength } from "./block-dequant.ts";

export const TRANSCODE_BATCH_MAX_SOURCE_BYTES = 64 * 1024 * 1024;

export interface BlockQuantSourceChunk {
  /** Byte offsets relative to the start of this GGUF tensor. */
  readonly relBegin: number;
  readonly relEnd: number;
  /** Offset/count in the transcode kernels' 32-element output-block units. */
  readonly outputBlockBegin: number;
  readonly outputBlockCount: number;
  /** Both endpoints are suitable for a caller-owned u32-mapped destination. */
  readonly directMappable: boolean;
}

interface BlockQuantSourceGeometry {
  readonly elementsPerSourceBlock: number;
  readonly bytesPerSourceBlock: number;
  readonly outputBlocksPerSourceBlock: number;
}

function gcd(a: number, b: number): number {
  while (b !== 0) [a, b] = [b, a % b];
  return a;
}

/**
 * Recover a GGML type's indivisible source-block geometry from the core's authoritative byte-length
 * validator. Every block-quant route emits 32-element output blocks, while its source block is one
 * of 32/64/128/256 elements. Trying those sizes in ascending order finds the smallest legal unit and
 * avoids copying a second, loader-local table of format constants.
 */
function blockQuantSourceGeometry(type: number): BlockQuantSourceGeometry {
  for (let outputBlocks = 1; outputBlocks <= 8; ++outputBlocks) {
    const elements = outputBlocks * Q4_0_BLOCK_ELEMENTS;
    try {
      const bytes = ggmlTensorByteLength(type, elements);
      return {
        elementsPerSourceBlock: elements,
        bytesPerSourceBlock: bytes,
        outputBlocksPerSourceBlock: outputBlocks,
      };
    } catch {
      // This candidate split a larger GGML source block; keep probing up to the 256-element maximum.
    }
  }
  throw new Error(`Cannot determine GGML source-block geometry for type ${type}`);
}

/**
 * Partition one block-quant tensor into sequential, whole-source-block ranges. Non-final boundaries
 * are aligned to four bytes so every eligible range can be filled directly into a u32 GPU upload;
 * an intrinsically unaligned tensor tail remains a valid buffered chunk. `maxSourceBytes` can
 * lower the 64 MiB limit for a single read.
 */
export function planBlockQuantSourceChunks(
  type: number,
  elementCount: number,
  byteLength: number,
  maxSourceBytes = TRANSCODE_BATCH_MAX_SOURCE_BYTES,
): BlockQuantSourceChunk[] {
  if (!Number.isSafeInteger(elementCount) || elementCount <= 0) {
    throw new Error(`Invalid block-quant element count ${elementCount}`);
  }
  if (!Number.isSafeInteger(byteLength) || byteLength <= 0) {
    throw new Error(`Invalid block-quant byte length ${byteLength}`);
  }
  if (!Number.isSafeInteger(maxSourceBytes) || maxSourceBytes <= 0) {
    throw new Error(`Invalid block-quant chunk byte cap ${maxSourceBytes}`);
  }
  const cap = Math.min(maxSourceBytes, TRANSCODE_BATCH_MAX_SOURCE_BYTES);
  const geometry = blockQuantSourceGeometry(type);
  if (elementCount % geometry.elementsPerSourceBlock !== 0) {
    throw new Error(
      `GGML type ${type} element count ${elementCount} is not divisible by source block ${geometry.elementsPerSourceBlock}`,
    );
  }
  const sourceBlocks = elementCount / geometry.elementsPerSourceBlock;
  const expectedBytes = sourceBlocks * geometry.bytesPerSourceBlock;
  if (expectedBytes !== byteLength) {
    throw new Error(`GGML type ${type} byte length ${byteLength} does not match expected ${expectedBytes}`);
  }

  // A group of this many whole source blocks has a 4-byte size, hence leaves the next range aligned.
  const alignmentBlocks = 4 / gcd(geometry.bytesPerSourceBlock, 4);
  const blocksWithinCap = Math.floor(cap / geometry.bytesPerSourceBlock);
  const alignedBlocksWithinCap = blocksWithinCap - (blocksWithinCap % alignmentBlocks);
  if (alignedBlocksWithinCap <= 0 && sourceBlocks > blocksWithinCap) {
    throw new Error(
      `GGML type ${type} source block cannot form a 4-byte-aligned chunk within ${cap} bytes`,
    );
  }

  const chunks: BlockQuantSourceChunk[] = [];
  let sourceBlockBegin = 0;
  while (sourceBlockBegin < sourceBlocks) {
    const remaining = sourceBlocks - sourceBlockBegin;
    const sourceBlockCount = remaining <= blocksWithinCap ? remaining : alignedBlocksWithinCap;
    const relBegin = sourceBlockBegin * geometry.bytesPerSourceBlock;
    const relEnd = relBegin + sourceBlockCount * geometry.bytesPerSourceBlock;
    chunks.push({
      relBegin,
      relEnd,
      outputBlockBegin: sourceBlockBegin * geometry.outputBlocksPerSourceBlock,
      outputBlockCount: sourceBlockCount * geometry.outputBlocksPerSourceBlock,
      directMappable: relBegin % 4 === 0 && relEnd % 4 === 0,
    });
    sourceBlockBegin += sourceBlockCount;
  }
  return chunks;
}
