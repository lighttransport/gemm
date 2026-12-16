// Kandinsky ImageSR's tiling, on the GPU. The input is cut into overlapping square tiles; each tile is
// resized to the network's size by PyTorch's bicubic interpolation without antialiasing (A = -0.75,
// half-pixel centers, taps clamped to the tile's edges), and the decoded tiles blend under periodic
// Hann windows into the output, which is read back once as 8-bit RGB.
//
// One call's storage is tensors of the pipeline's own context rather than of a component's, since
// a component offloaded between stages takes its context with it. Each stage wraps the buffers on
// the context it runs on.
import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { RawImage } from "../../utils/raw-image.ts";

const ops = kernelGroup({
  slice: "ai.onnx.Slice", resize: "ai.onnx.Resize", clip: "ai.onnx.Clip", mul: "ai.onnx.Mul", add: "ai.onnx.Add",
  div: "ai.onnx.Div", transpose: "ai.onnx.Transpose", cast: "ai.onnx.Cast", axpy: "com.xenova.Axpy", copy: "com.xenova.StridedCopy",
});
/** ONNX's TensorProto enum value for uint8. */
const UINT8 = 2;

/** Where tiles of `tile` pixels start along an axis of `length >= tile`: every `stride` before the far edge, then the far edge. */
export function tileStarts(length: number, tile: number, stride: number): number[] {
  const starts: number[] = [];
  for (let start = 0; start < length - tile; start += stride) starts.push(start);
  starts.push(length - tile);
  return starts;
}

/** A periodic Hann window of `size` samples, set to one over its first half on the image's first tile
 *  along the axis and over its second half on the last. */
function hannWindow(size: number, first: boolean, last: boolean): Float64Array {
  return Float64Array.from({ length: size }, (_, i) =>
    (first && i < size / 2) || (last && i >= size / 2) ? 1 : 0.5 - 0.5 * Math.cos(2 * Math.PI * i / size));
}

const scalar = (value: number) => ({ data: Float32Array.of(value), shape: [] });
const indices = (...values: number[]) => ({ data: Int32Array.from(values), shape: [values.length] });

/**
 * One call's tiles: the source image, each tile's latents, and the canvas the decoded tiles blend into.
 * Tile `i` is row `i / cols` and column `i % cols` of the grid.
 */
export class ImageTiles {
  readonly #factor: number;
  readonly #size: number;
  readonly #tile: number;
  readonly #rows: readonly number[];
  readonly #cols: readonly number[];
  readonly #height: number;
  readonly #width: number;
  readonly #latentShape: readonly number[];
  /** `[3, max(H, tile), max(W, tile)]` in [-1, 1], the last row and column repeated past the image. */
  readonly #source: KernelGpuTensor;
  /** `[tiles, ...latentShape]`: a tile's latent mean, then the latents its decoder reads. */
  readonly #latents: KernelGpuTensor;
  /** `[3, size, size]` each: the encoder's input and the decoder's output, and two scratch planes. */
  readonly #planes: readonly [KernelGpuTensor, KernelGpuTensor, KernelGpuTensor];
  /** `[size, size]`: the current tile's window. */
  readonly #window: KernelGpuTensor;
  /** `[3, canvasH, canvasW]`: the sum of each decoded tile, clamped to [-1, 1], times its window. */
  readonly #canvas: KernelGpuTensor;
  readonly #rowWindows: Float64Array[];
  readonly #colWindows: Float64Array[];

  /** `image`'s tiles of `size / factor` pixels, sharing `overlap` of a tile with each neighbour, for a
   *  network of `size` pixels whose latents are `latentShape`. Their storage is allocated on `context`. */
  constructor(context: KernelContext, image: RawImage, { factor, size, overlap, latentShape }: {
    factor: number; size: number; overlap: number; latentShape: readonly number[];
  }) {
    const tile = size / factor;
    if (!Number.isInteger(tile)) throw new Error(`The tile size ${size} is not a multiple of the upscale factor ${factor}`);
    const stride = Math.max(1, Math.floor(tile * (1 - overlap)));
    const sourceH = Math.max(image.height, tile), sourceW = Math.max(image.width, tile);
    this.#factor = factor;
    this.#size = size;
    this.#tile = tile;
    this.#rows = tileStarts(sourceH, tile, stride);
    this.#cols = tileStarts(sourceW, tile, stride);
    this.#height = image.height;
    this.#width = image.width;
    this.#latentShape = latentShape;
    const windows = (starts: readonly number[]) => starts.map((_, i) => hannWindow(size, i === 0, i === starts.length - 1));
    this.#rowWindows = windows(this.#rows);
    this.#colWindows = windows(this.#cols);

    // The network reads clamp(x, 0, 1) * 2 - 1 of the resized RGB in [0, 1]. Bicubic weights sum to one,
    // so mapping to [-1, 1] before resizing and clamping to [-1, 1] after it is the same affine step.
    const { data, width, height, channels } = image;
    const pixels = new Float32Array(3 * sourceH * sourceW);
    for (let c = 0; c < 3; ++c) for (let y = 0; y < sourceH; ++y) {
      const row = Math.min(y, height - 1) * width;
      for (let x = 0; x < sourceW; ++x) {
        pixels[(c * sourceH + y) * sourceW + x] = data[(row + Math.min(x, width - 1)) * channels + (channels < 3 ? 0 : c)]! / 127.5 - 1;
      }
    }
    const allocated: KernelGpuTensor[] = [];
    const own = (tensor: KernelGpuTensor) => (allocated.push(tensor), tensor);
    const zeros = (...shape: number[]) => own(context.zeros({ dtype: "float32", shape }));
    try {
      this.#source = own(context.constant({ data: pixels, shape: [3, sourceH, sourceW] }));
      this.#latents = zeros(this.count, ...latentShape);
      this.#planes = [zeros(3, size, size), zeros(3, size, size), zeros(3, size, size)];
      this.#window = zeros(size, size);
      this.#canvas = zeros(3, this.#rows.at(-1)! * factor + size, this.#cols.at(-1)! * factor + size);
    } catch (error) {
      for (const tensor of allocated) tensor.destroy();
      throw error;
    }
  }

  get count(): number { return this.#rows.length * this.#cols.length; }

  /** Tile `i`'s latents on `context`: its latent mean once encoded, then the latents its decoder reads. */
  latents(context: KernelContext, i: number): KernelGpuTensor {
    const elements = this.#latentShape.reduce((a, b) => a * b, 1);
    return wrap(context, this.#latents, this.#latentShape, i * elements);
  }

  /** Where the decoder writes a tile's CHW image on `context`, for `blend`. */
  decoded(context: KernelContext): KernelGpuTensor {
    return wrap(context, this.#planes[0], [3, this.#size, this.#size]);
  }

  /** Tile `i`'s encoder input on `context`: its source pixels resized to the network's size, in [-1, 1]. */
  async pixels(context: KernelContext, i: number): Promise<KernelGpuTensor> {
    const k = await ops(), L = this.#tile, size = this.#size;
    const top = this.#rows[Math.floor(i / this.#cols.length)]!, left = this.#cols[i % this.#cols.length]!;
    const source = wrap(context, this.#source, this.#source.shape);
    const pixels = wrap(context, this.#planes[0], [3, size, size]);
    const crop = { starts: indices(top, left), ends: indices(top + L, left + L), axes: indices(1, 2) };
    if (L === size) {
      await k.slice({ data: source, ...crop }, { outputs: { output: pixels } });
      return pixels;
    }
    const tile = wrap(context, this.#planes[1], [3, L, L]);
    const resized = wrap(context, this.#planes[2], [1, 3, size, size]);
    await k.slice({ data: source, ...crop }, { outputs: { output: tile } });
    await k.resize({ x: tile.view({ shape: [1, 3, L, L] }) }, {
      attrs: { mode: "cubic", coordinate_transformation_mode: "pytorch_half_pixel", cubic_coeff_a: -0.75 },
      outputs: { y: resized },
    });
    await k.clip({ input: resized, min: scalar(-1), max: scalar(1) }, { outputs: { output: pixels.view({ shape: [1, 3, size, size] }) } });
    return pixels;
  }

  /** Blend tile `i`'s decoded image (in `decoded`): clamped to [-1, 1], weighted by its window, added to the canvas. */
  async blend(context: KernelContext, i: number): Promise<void> {
    const k = await ops(), size = this.#size, plane = size * size;
    const row = Math.floor(i / this.#cols.length), col = i % this.#cols.length;
    const top = this.#rows[row]! * this.#factor, left = this.#cols[col]! * this.#factor;
    const [, canvasH, canvasW] = this.#canvas.shape as [number, number, number];
    const canvas = wrap(context, this.#canvas, [3, canvasH, canvasW]);
    const clamped = wrap(context, this.#planes[1], [3, size, size]);
    const region = wrap(context, this.#planes[2], [3, size, size]);
    const window = wrap(context, this.#window, [size, size]);
    await k.mul({ a: { data: Float32Array.from(this.#rowWindows[row]!), shape: [size, 1] },
      b: { data: Float32Array.from(this.#colWindows[col]!), shape: [1, size] } }, { outputs: { c: window } });
    await k.clip({ input: this.decoded(context), min: scalar(-1), max: scalar(1) }, { outputs: { output: clamped } });
    await k.slice({ data: canvas, starts: indices(top, left), ends: indices(top + size, left + size), axes: indices(1, 2) },
      { outputs: { output: region } });
    await k.axpy({ xT: region, yT: clamped, gateT: window },
      { args: { count: 3 * plane, alpha: 1, rowLength: plane, gateLayout: "column", gateOffset: 0 }, outputs: { xT: region } });
    for (let c = 0; c < 3; ++c) {
      await k.copy({ srcT: region }, { args: { rows: size, srcStride: size, srcStart: c * plane, dstStride: canvasW,
        dstStart: (c * canvasH + top) * canvasW + left, copyCols: size }, outputs: { dstT: canvas } });
    }
  }

  /**
   * The blended output, `upscale_factor` times the input's size, as 8-bit interleaved RGB. Each pixel
   * is `sum((clamp(x, -1, 1) + 1) / 2 * w) / max(sum(w), 1e-6)` over the tiles covering it, scaled to
   * 255 and rounded, as Diffusers' PIL output is. Every tile pairs a row window with a column window, so the weight sum is the
   * row sums times the column sums; the canvas holds `sum(clamp(x, -1, 1) * w)`, and the numerator is
   * half of that plus the weight sum.
   */
  async image(context: KernelContext): Promise<RawImage> {
    const k = await ops(), size = this.#size;
    const height = this.#height * this.#factor, width = this.#width * this.#factor;
    const sums = (starts: readonly number[], windows: Float64Array[], length: number) => {
      const sum = new Float64Array(length);
      starts.forEach((start, i) => { for (let j = 0; j < size && start * this.#factor + j < length; ++j) sum[start * this.#factor + j] += windows[i]![j]!; });
      return Float32Array.from(sum);
    };
    const temporaries: KernelGpuTensor[] = [];
    const gpu = <T extends KernelGpuTensor>(tensor: T) => (temporaries.push(tensor), tensor);
    try {
      const weight = gpu((await k.mul({ a: { data: sums(this.#rows, this.#rowWindows, height), shape: [height, 1] },
        b: { data: sums(this.#cols, this.#colWindows, width), shape: [1, width] } }, { output: "gpu", context })).c);
      const canvas = wrap(context, this.#canvas, this.#canvas.shape);
      const blended = gpu((await k.slice({ data: canvas, starts: indices(0, 0), ends: indices(height, width), axes: indices(1, 2) }, { output: "gpu" })).output);
      const numerator = gpu((await k.add({ a: blended, b: weight }, { output: "gpu" })).c);
      const denominator = gpu((await k.clip({ input: weight, min: scalar(1e-6) }, { output: "gpu" })).output);
      const ratio = gpu((await k.div({ a: numerator, b: denominator }, { output: "gpu" })).c);
      // The cast to uint8 truncates, so adding one half first rounds.
      const levels = gpu((await k.mul({ a: ratio, b: scalar(127.5) }, { output: "gpu" })).c);
      const halfUp = gpu((await k.add({ a: levels, b: scalar(0.5) }, { output: "gpu" })).c);
      const clamped = gpu((await k.clip({ input: halfUp, min: scalar(0), max: scalar(255) }, { output: "gpu" })).output);
      const interleaved = gpu((await k.transpose({ data: clamped }, { attrs: { perm: [1, 2, 0] }, output: "gpu" })).transposed);
      const { output } = await k.cast({ input: interleaved }, { attrs: { to: UINT8 } });
      return new RawImage(new Uint8ClampedArray((output.data as Uint8Array).buffer, (output.data as Uint8Array).byteOffset, height * width * 3), width, height, 3);
    } finally {
      for (const tensor of temporaries) tensor.destroy();
    }
  }

  destroy(): void {
    for (const tensor of [this.#source, this.#latents, ...this.#planes, this.#window, this.#canvas]) tensor.destroy();
  }
}

/** `tensor`'s storage, from `elementOffset`, as a float32 tensor of `shape` on `context`. */
function wrap(context: KernelContext, tensor: KernelGpuTensor, shape: readonly number[], elementOffset = 0): KernelGpuTensor {
  return context.fromGpuBuffer(tensor.buffer, { dtype: "float32", shape, byteOffset: tensor.byteOffset + elementOffset * 4 });
}
