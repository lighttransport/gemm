/** Condition-image preprocessing for Qwen-Image 2.1 editing, reproducing the
 *  Diffusers pipeline's PIL path byte for byte.
 *
 * Diffusers converts every condition image to RGBA and resizes it once with PIL's
 * Lanczos filter (`VaeImageProcessor.resize`) to the size `calculate_dimensions`
 * picks. The VAE reads that RGBA copy scaled to [-1, 1]; the vision encoder reads it
 * composited over white (`Image.paste` with the alpha as mask) and normalized by the
 * processor's mean and std.
 */

/** An 8-bit RGBA image, row-major: the pipeline converts each condition image to this. */
export interface QwenImage21ImageInput {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
}

/** Python's `round`: halves go to the even neighbour. */
export function roundHalfEven(x: number): number {
  const floor = Math.floor(x), diff = x - floor;
  if (diff !== 0.5) return Math.round(x);
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Diffusers' `calculate_dimensions(target_area, ratio)`: the multiple-of-32 size of
 *  about `targetArea` pixels with aspect `ratio` (width / height). */
export function qwenImage21ConditionSize(targetArea: number, ratio: number): { width: number; height: number } {
  const width = Math.sqrt(targetArea * ratio);
  const height = width / ratio;
  return { width: roundHalfEven(width / 32) * 32, height: roundHalfEven(height / 32) * 32 };
}

function validateQwenImage21Image(image: QwenImage21ImageInput): void {
  const { width, height, rgba } = image;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || rgba.length !== width * height * 4) {
    throw new Error("A condition image must be { width, height, rgba } with width * height * 4 RGBA bytes");
  }
}

// ---- PIL's 8-bit two-pass resampling (libImaging/Resample.c) ---------------------------------

export const QWEN_IMAGE21_LANCZOS_SHIFT = 32 - 8 - 2;

function lanczos(x: number): number {
  const sinc = (v: number): number => (v === 0 ? 1 : Math.sin(v * Math.PI) / (v * Math.PI));
  return x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0;
}

/** `precompute_coeffs` + `normalize_coeffs_8bpc` for one axis. */
export function qwenImage21LanczosCoefficients(inSize: number, outSize: number): { bounds: Int32Array; kernel: Int32Array; size: number } {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = 3 * filterScale;
  const size = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kernel = new Int32Array(outSize * size);
  const weights = new Float64Array(size);
  for (let xx = 0; xx < outSize; ++xx) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(0, Math.trunc(center - support + 0.5));
    const xmax = Math.min(inSize, Math.trunc(center + support + 0.5)) - xmin;
    let total = 0;
    for (let x = 0; x < xmax; ++x) {
      weights[x] = lanczos((x + xmin - center + 0.5) / filterScale);
      total += weights[x];
    }
    for (let x = 0; x < xmax; ++x) {
      const w = total !== 0 ? weights[x] / total : weights[x];
      kernel[xx * size + x] = Math.trunc(w < 0 ? -0.5 + w * (1 << QWEN_IMAGE21_LANCZOS_SHIFT) : 0.5 + w * (1 << QWEN_IMAGE21_LANCZOS_SHIFT));
    }
    bounds[2 * xx] = xmin;
    bounds[2 * xx + 1] = xmax;
  }
  return { bounds, kernel, size };
}

function clip8(sum: number): number {
  const value = sum >> QWEN_IMAGE21_LANCZOS_SHIFT;
  return value < 0 ? 0 : value > 255 ? 255 : value;
}

/** PIL `Image.resize(size, Resampling.LANCZOS)` on an RGBA image: premultiply
 *  (`RGBA -> RGBa`), resample horizontally then vertically in 8 bits, unpremultiply. */
export function resizeQwenImage21Rgba(image: QwenImage21ImageInput, width: number, height: number): QwenImage21ImageInput {
  validateQwenImage21Image(image);
  if (image.width === width && image.height === height) return { width, height, rgba: image.rgba.slice() };
  const { width: inW, height: inH } = image;
  const src = new Uint8Array(image.rgba.length);
  for (let i = 0; i < src.length; i += 4) {
    const alpha = image.rgba[i + 3];
    for (let c = 0; c < 3; ++c) {
      const tmp = image.rgba[i + c] * alpha + 128;
      src[i + c] = ((tmp >> 8) + tmp) >> 8;
    }
    src[i + 3] = alpha;
  }
  const horizontal = qwenImage21LanczosCoefficients(inW, width);
  const vertical = qwenImage21LanczosCoefficients(inH, height);
  const needHorizontal = width !== inW, needVertical = height !== inH;
  const first = vertical.bounds[0];
  const last = vertical.bounds[2 * height - 2] + vertical.bounds[2 * height - 1];
  let temp = src, tempW = inW, rowOffset = 0;
  if (needHorizontal) {
    const rows = needVertical ? last - first : inH;
    rowOffset = needVertical ? first : 0;
    temp = new Uint8Array(width * rows * 4);
    tempW = width;
    const { bounds, kernel, size } = horizontal;
    for (let y = 0; y < rows; ++y) {
      const inRow = (y + rowOffset) * inW * 4;
      for (let xx = 0; xx < width; ++xx) {
        const xmin = bounds[2 * xx], xmax = bounds[2 * xx + 1], k = xx * size;
        for (let c = 0; c < 4; ++c) {
          let sum = 1 << (QWEN_IMAGE21_LANCZOS_SHIFT - 1);
          for (let x = 0; x < xmax; ++x) sum += src[inRow + (x + xmin) * 4 + c] * kernel[k + x];
          temp[(y * width + xx) * 4 + c] = clip8(sum);
        }
      }
    }
  }
  let out = temp;
  if (needVertical) {
    out = new Uint8Array(width * height * 4);
    const { bounds, kernel, size } = vertical;
    const shift = needHorizontal ? first : 0;
    for (let yy = 0; yy < height; ++yy) {
      const ymin = bounds[2 * yy] - shift, ymax = bounds[2 * yy + 1], k = yy * size;
      for (let x = 0; x < tempW; ++x) {
        for (let c = 0; c < 4; ++c) {
          let sum = 1 << (QWEN_IMAGE21_LANCZOS_SHIFT - 1);
          for (let y = 0; y < ymax; ++y) sum += temp[((y + ymin) * tempW + x) * 4 + c] * kernel[k + y];
          out[(yy * width + x) * 4 + c] = clip8(sum);
        }
      }
    }
  }
  for (let i = 0; i < out.length; i += 4) {
    const alpha = out[i + 3];
    if (alpha === 0 || alpha === 255) continue;
    for (let c = 0; c < 3; ++c) out[i + c] = Math.min(255, Math.floor((255 * out[i + c]) / alpha));
  }
  return { width, height, rgba: out };
}

/** The vision encoder's view of a condition image: composited over white exactly as
 *  `Image.paste(img, mask=alpha)` blends, then normalized on the 0-255 levels as the fast
 *  processor fuses rescale and normalize, `(x - 255 * mean) / (255 * std)` in f32,
 *  planar `[3, height, width]`. */
export function qwenImage21VisionPixels(image: QwenImage21ImageInput, mean: readonly number[], std: readonly number[]): Float32Array {
  const { width, height, rgba } = image;
  const plane = width * height, out = new Float32Array(3 * plane);
  const shift = mean.map((m) => Math.fround(m * 255)), scale = std.map((s) => Math.fround(s * 255));
  for (let i = 0; i < plane; ++i) {
    const alpha = rgba[4 * i + 3];
    for (let c = 0; c < 3; ++c) {
      const tmp = 255 * (255 - alpha) + rgba[4 * i + c] * alpha + 128;
      const level = ((tmp >> 8) + tmp) >> 8;
      out[c * plane + i] = Math.fround((level - shift[c]) / scale[c]);
    }
  }
  return out;
}

export function qwenImage21VaeLevel(byte: number): number {
  return Math.fround(Math.fround(2 * Math.fround(byte / 255)) - 1);
}

/** The VAE's view: all four RGBA channels as `2 * (x / 255) - 1` in f32 (NumPy's
 *  `/ 255.0`, then `VaeImageProcessor.normalize`), planar `[4, height, width]`. */
export function qwenImage21VaePixels(image: QwenImage21ImageInput): Float32Array {
  const { width, height, rgba } = image;
  const plane = width * height, out = new Float32Array(4 * plane);
  for (let i = 0; i < plane; ++i) {
    for (let c = 0; c < 4; ++c) out[c * plane + i] = qwenImage21VaeLevel(rgba[4 * i + c]);
  }
  return out;
}
