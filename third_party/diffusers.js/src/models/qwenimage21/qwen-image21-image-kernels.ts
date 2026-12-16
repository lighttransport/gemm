import type { KernelContext } from "@huggingface/kernels";
import { uint32Words } from "../../utils/io/bytes.ts";
import { pinnedKernel } from "../../kernels/pinned-kernel.ts";
import { qwen35VisionGridForSize } from "../qwen35-vision/qwen35-vision-geometry.ts";
import {
  QWEN_IMAGE21_LANCZOS_SHIFT, qwenImage21LanczosCoefficients, qwenImage21VaeLevel, type QwenImage21ImageInput,
} from "./qwen-image21-image.ts";
import type { QwenImage21VisionConfig } from "./qwen-image21-vision.ts";

function qwenImage21PixelLevels({ imageMean, imageStd }: QwenImage21VisionConfig, unitRange: boolean): Float32Array {
  const levels = new Float32Array(4 * 256);
  for (let c = 0; c < 3; ++c) {
    const shift = Math.fround(255 * imageMean[c]), scale = Math.fround(255 * imageStd[c]);
    for (let byte = 0; byte < 256; ++byte) levels[c * 256 + byte] = (byte - shift) / scale;
  }
  for (let byte = 0; byte < 256; ++byte) {
    const signed = qwenImage21VaeLevel(byte);
    levels[768 + byte] = unitRange ? signed * 0.5 + 0.5 : signed;
  }
  return levels;
}

function axis(inSize: number, outSize: number) {
  if (inSize === outSize) return {
    bounds: Int32Array.from({ length: 2 * outSize }, (_, i) => i % 2 === 0 ? i / 2 : 1),
    weights: new Float32Array(outSize).fill(1 << QWEN_IMAGE21_LANCZOS_SHIFT),
    size: 1,
  };
  const { bounds, kernel, size } = qwenImage21LanczosCoefficients(inSize, outSize);
  return { bounds, weights: Float32Array.from(kernel), size };
}

/** Upload one packed RGBA image and produce the VAE planes and patch-ordered vision input. */
export async function prepareQwenImage21ConditionPixels(context: KernelContext, image: QwenImage21ImageInput,
  width: number, height: number, config: QwenImage21VisionConfig, unitRange: boolean) {
  qwen35VisionGridForSize(config, { width, height });
  const { limits } = context.device;
  const capacity = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
  // The CPU path still supports a large source whose packed upload or horizontal scratch does not fit.
  if (4 * Math.max(image.width * image.height, width * image.height, 4 * width * height) > capacity
    || Math.ceil(Math.max(width, height, image.height) / 16) > limits.maxComputeWorkgroupsPerDimension) return undefined;
  const x = axis(image.width, width), y = axis(image.height, height);
  if (Math.max(x.size, y.size) >= 65536 || Math.max(x.weights.byteLength, y.weights.byteLength) > capacity) return undefined;
  const [meanR, meanG, meanB] = config.imageMean, [stdR, stdG, stdB] = config.imageStd;
  const resample = await pinnedKernel("com.xenova.ImageResampleNormalize");
  const { outT, rgbaT } = await resample({
    srcT: { data: uint32Words(image.rgba), shape: [image.height, image.width] },
    winXT: { data: x.bounds, shape: [width, 2] }, winYT: { data: y.bounds, shape: [height, 2] },
    wgtXT: { data: x.weights, shape: [width, x.size] }, wgtYT: { data: y.weights, shape: [height, y.size] },
    levelsT: { data: qwenImage21PixelLevels(config, unitRange), shape: [4, 256] },
  }, {
    context, output: "gpu",
    args: {
      srcH: image.height, srcW: image.width, rowU32: image.width, outW: width, outH: height,
      maxTapsX: x.size, maxTapsY: y.size, shiftX: QWEN_IMAGE21_LANCZOS_SHIFT, shiftY: QWEN_IMAGE21_LANCZOS_SHIFT,
      meanR, meanG, meanB, stdR, stdG, stdB, patchSize: config.patchSize, mergeSize: config.spatialMergeSize,
    },
    outputs: { rgbaT: { dtype: "float32" } },
  });
  return { vae: rgbaT, vision: outT };
}
