import { packTokens } from "../../utils/generator.ts";

interface Flux2PackedLatentsOptions {
  /** The noise source: a `Generator`, whose stream Diffusers' `torch.randn` call draws from. */
  generator: { randn(count: number): Float32Array };
  height: number;
  width: number;
  latentChannels?: number;
  /** Channel-major `[latentChannels * 4, height / 16, width / 16]` latents to use instead of drawing noise. */
  latents?: Float32Array | null;
}

export interface Flux2PackedLatents {
  values: Float32Array;
  shape: [number, number];
  imageSeq: number;
  patchH: number;
  patchW: number;
  patchedC: number;
  latentH: number;
  latentW: number;
  latentC: number;
}

export function makeFlux2PackedLatents({
  generator,
  height,
  width,
  latentChannels = 32,
  latents = null,
}: Flux2PackedLatentsOptions): Flux2PackedLatents {
  const size = normalizeFlux2ImageSize(height, width);
  assertPositiveInteger("latentChannels", latentChannels);
  const latentH = size.height / 8;
  const latentW = size.width / 8;
  const patchH = size.height / 16;
  const patchW = size.width / 16;
  const imageSeq = patchH * patchW;
  const patchedC = latentChannels * 4;
  if (latents && latents.length !== imageSeq * patchedC) throw new Error(`latents must hold ${patchedC} x ${patchH} x ${patchW} values`);
  return {
    values: packTokens(latents ?? generator.randn(patchedC * imageSeq), patchedC, imageSeq),
    shape: [imageSeq, patchedC],
    imageSeq,
    patchH,
    patchW,
    patchedC,
    latentH,
    latentW,
    latentC: latentChannels,
  };
}

/** Validate and floor `height` and `width` down to multiples of 16 (matching Diffusers' Flux2 Klein). */
export function normalizeFlux2ImageSize(height: number, width: number): { height: number; width: number } {
  if (!Number.isInteger(height) || !Number.isInteger(width) || height < 16 || width < 16) {
    throw new Error("height and width must be integers of at least 16");
  }
  return { height: Math.floor(height / 16) * 16, width: Math.floor(width / 16) * 16 };
}

function assertPositiveInteger(name: string, value: number): void {
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive integer`);
  }
}
