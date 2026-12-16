// The pipelines' image type, in and out: 8-bit pixels, row-major and channel-interleaved. Its
// fields (`data`, `width`, `height`, `channels`) match transformers.js's RawImage, so an image
// passes between the two libraries without a conversion or a dependency.
import { isNodeRuntime } from "./platform.ts";
import { toArrayBuffer } from "./io/bytes.ts";
import { writeFile } from "./io/file-io.ts";
import { encodePngRgb8, encodePngRgba8 } from "./png-encoder.ts";

export type ImageChannels = 1 | 3 | 4;

/** Anything with 8-bit interleaved pixels: a RawImage, a DOM ImageData (4 channels), or a plain object. */
export interface ImageLike {
  readonly data: Uint8Array | Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
  /** Interleaved channels per pixel; 4 when omitted, as in ImageData. */
  readonly channels?: number;
}

export class RawImage {
  readonly data: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
  readonly channels: ImageChannels;

  constructor(data: Uint8Array | Uint8ClampedArray, width: number, height: number, channels: ImageChannels) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      throw new Error(`Image size must be positive integers, got ${width}x${height}`);
    }
    if (channels !== 1 && channels !== 3 && channels !== 4) throw new Error(`Image channels must be 1, 3 or 4, got ${channels}`);
    if (data.length !== width * height * channels) {
      throw new Error(`Image data holds ${data.length} bytes; ${width}x${height}x${channels} needs ${width * height * channels}`);
    }
    this.data = data instanceof Uint8ClampedArray ? data : new Uint8ClampedArray(data.buffer, data.byteOffset, data.length);
    this.width = width;
    this.height = height;
    this.channels = channels;
  }

  /** Wrap an ImageLike without copying; a RawImage is returned as is. */
  static from(image: ImageLike): RawImage {
    if (image instanceof RawImage) return image;
    return new RawImage(image.data, image.width, image.height, (image.channels ?? 4) as ImageChannels);
  }

  /** The same pixels with 4 channels (opaque alpha for 1 or 3). */
  rgba(): RawImage {
    if (this.channels === 4) return this;
    const pixels = this.width * this.height, out = new Uint8ClampedArray(pixels * 4);
    for (let i = 0; i < pixels; ++i) {
      for (let c = 0; c < 3; ++c) out[i * 4 + c] = this.data[i * this.channels + (this.channels === 1 ? 0 : c)];
      out[i * 4 + 3] = 255;
    }
    return new RawImage(out, this.width, this.height, 4);
  }

  /** The image as PNG bytes. */
  png(): Uint8Array {
    const { data, channels } = this.channels === 1 ? this.rgba() : this;
    return (channels === 3 ? encodePngRgb8 : encodePngRgba8)(this.width, this.height, new Uint8Array(data.buffer, data.byteOffset, data.length));
  }

  /** The image as a PNG Blob. */
  async toBlob(): Promise<Blob> {
    return new Blob([toArrayBuffer(this.png())], { type: "image/png" });
  }

  /** The image drawn on a new canvas (browser and worker contexts). */
  toCanvas(): OffscreenCanvas | HTMLCanvasElement {
    const canvas = typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(this.width, this.height)
      : Object.assign(globalThis.document.createElement("canvas"), { width: this.width, height: this.height });
    const context = canvas.getContext("2d") as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null;
    if (!context) throw new Error("Could not create a 2D canvas context");
    const rgba = this.rgba().data;
    context.putImageData(new ImageData(new Uint8ClampedArray(rgba), this.width, this.height), 0, 0);
    return canvas;
  }

  /** Save a PNG using the file name from `path`. */
  async save(path: string): Promise<void> {
    if (isNodeRuntime()) return writeFile(path, this.png());
    downloadBlob(await this.toBlob(), path.split("/").pop() || "image.png");
  }
}

/** Download `blob` as `name` from the page's document. */
export function downloadBlob(blob: Blob, name: string): void {
  const documentRef = globalThis.document;
  if (!documentRef?.createElement) throw new Error("Downloading a file requires a document");
  const url = URL.createObjectURL(blob);
  try {
    const anchor = documentRef.createElement("a");
    anchor.href = url;
    anchor.download = name;
    anchor.rel = "noopener";
    anchor.style.display = "none";
    documentRef.body?.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    URL.revokeObjectURL(url);
  }
}
