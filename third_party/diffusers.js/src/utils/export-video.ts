// Diffusers' `export_to_video` for browsers: WebCodecs encodes the frames as H.264, and a minimal
// MP4 writer wraps them in a file, so no encoder or container library ships with the package.
import { RawImage, downloadBlob, type ImageLike } from "./raw-image.ts";

/** Tried in order: High, Main and Constrained Baseline at level 4 (1080p at 30 fps), then High at level 5.1. */
const CODECS = ["avc1.640028", "avc1.4d0028", "avc1.42e028", "avc1.640033"];

/** One encoded frame: length-prefixed NAL units, as WebCodecs emits with `avc: { format: "avc" }`. */
export interface Mp4Sample {
  readonly data: Uint8Array;
  readonly key: boolean;
}

/**
 * The frames as an H.264 MP4 at `fps` frames a second (default 10, as in Diffusers; Wan 2.1 makes
 * 16 fps video). Given `output_video_path`, the video also downloads under its file name. Needs
 * WebCodecs' `VideoEncoder`, which browsers provide and Node does not.
 */
export async function export_to_video(video_frames: readonly ImageLike[], output_video_path?: string, fps = 10): Promise<Blob> {
  if (typeof VideoEncoder === "undefined") throw new Error("export_to_video encodes with WebCodecs' VideoEncoder, which browsers provide and Node does not");
  if (!video_frames.length) throw new Error("export_to_video needs at least one frame");
  if (!Number.isFinite(fps) || fps <= 0) throw new Error(`fps must be a positive number, got ${fps}`);
  const { width, height } = video_frames[0]!;
  if (width % 2 || height % 2) throw new Error(`H.264 needs an even width and height, got ${width}x${height}`);
  if (video_frames.some((frame) => frame.width !== width || frame.height !== height)) throw new Error("Every frame must have the first frame's size");
  // About a quarter bit per pixel: generated video stays sharp at a few megabits a second.
  const base = { width, height, framerate: fps, bitrate: Math.round(width * height * fps / 4), avc: { format: "avc" as const } };
  let config: VideoEncoderConfig | undefined;
  for (const codec of CODECS) {
    if ((await VideoEncoder.isConfigSupported({ ...base, codec })).supported) { config = { ...base, codec }; break; }
  }
  if (!config) throw new Error(`This browser cannot encode ${width}x${height} H.264 video`);

  const samples: Mp4Sample[] = [];
  let description: Uint8Array | undefined, failure: unknown, lastTimestamp = -Infinity;
  const encoder = new VideoEncoder({
    output: (chunk, metadata) => {
      const record = metadata?.decoderConfig?.description;
      if (record) description = ArrayBuffer.isView(record) ? new Uint8Array(record.buffer, record.byteOffset, record.byteLength).slice() : new Uint8Array(record).slice();
      // Samples are written in the order they arrive, with no composition offsets.
      if (chunk.timestamp < lastTimestamp) failure ??= new Error("The encoder reordered frames, which this MP4 writer does not support");
      lastTimestamp = chunk.timestamp;
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      samples.push({ data, key: chunk.type === "key" });
    },
    error: (error) => { failure ??= error; },
  });
  try {
    encoder.configure(config);
    const duration = 1e6 / fps, keyInterval = Math.max(1, Math.round(2 * fps));
    for (const [i, image] of video_frames.entries()) {
      // Each queued frame holds a copy of its pixels, so only a few wait at a time.
      while (encoder.encodeQueueSize > 4 && !failure) await new Promise((resolve) => setTimeout(resolve, 1));
      if (failure) break;
      const frame = new VideoFrame(RawImage.from(image).rgba().data, { format: "RGBA", codedWidth: width, codedHeight: height,
        timestamp: Math.round(i * duration), duration: Math.round(duration) });
      encoder.encode(frame, { keyFrame: i % keyInterval === 0 });
      frame.close();
    }
    if (!failure) await encoder.flush().catch((error: unknown) => { failure ??= error; });
  } finally {
    if (encoder.state !== "closed") encoder.close();
  }
  if (failure) throw failure;
  if (!description) throw new Error("The encoder gave no H.264 decoder configuration");
  const blob = new Blob(mp4Parts(samples, { width, height, fps, description }) as BlobPart[], { type: "video/mp4" });
  if (output_video_path !== undefined) downloadBlob(blob, output_video_path.split("/").pop() || "video.mp4");
  return blob;
}

type Part = Uint8Array | readonly number[];
const u32 = (n: number): number[] => [n >>> 24 & 255, n >>> 16 & 255, n >>> 8 & 255, n & 255];
const u16 = (n: number): number[] => [n >>> 8 & 255, n & 255];
const ascii = (text: string): number[] => [...text].map((c) => c.charCodeAt(0));
const zeros = (count: number): number[] => new Array<number>(count).fill(0);

function box(type: string, ...parts: Part[]): Uint8Array {
  const size = parts.reduce((total, part) => total + part.length, 8), out = new Uint8Array(size);
  out.set([...u32(size), ...ascii(type)]);
  let at = 8;
  for (const part of parts) { out.set(part, at); at += part.length; }
  return out;
}
const fullBox = (type: string, version: number, flags: number, ...parts: Part[]): Uint8Array => box(type, [version, ...u32(flags).slice(1)], ...parts);

/**
 * A single-track MP4 of H.264 samples at a constant rate, `moov` first so it plays while it loads.
 * `description` is the avcC record (WebCodecs' `decoderConfig.description`). Every sample sits in
 * one chunk, and frames are presented in the order they are stored.
 */
export function mp4Parts(samples: readonly Mp4Sample[], { width, height, fps, description }:
  { width: number; height: number; fps: number; description: Uint8Array }): Uint8Array[] {
  // The media clock ticks 1000 times a frame, so a fractional rate such as 23.976 stays exact.
  const timescale = Math.round(fps * 1000), count = samples.length, duration = Math.round(count * 1000 / fps);
  const bytes = samples.reduce((total, sample) => total + sample.data.length, 0);
  const matrix = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000].flatMap(u32);
  const keys = samples.flatMap((sample, i) => sample.key ? u32(i + 1) : []);
  const ftyp = box("ftyp", ascii("isom"), u32(0x200), ascii("isomiso2avc1mp41"));
  const moov = (offset: number): Uint8Array => box("moov",
    fullBox("mvhd", 0, 0, u32(0), u32(0), u32(1000), u32(duration), u32(0x10000), u16(0x100), zeros(10), matrix, zeros(24), u32(2)),
    box("trak",
      fullBox("tkhd", 0, 3, u32(0), u32(0), u32(1), u32(0), u32(duration), zeros(16), matrix, u32(width * 0x10000), u32(height * 0x10000)),
      box("mdia",
        fullBox("mdhd", 0, 0, u32(0), u32(0), u32(timescale), u32(count * 1000), u16(0x55c4), u16(0)),
        fullBox("hdlr", 0, 0, u32(0), ascii("vide"), zeros(12), ascii("VideoHandler\0")),
        box("minf",
          fullBox("vmhd", 0, 1, zeros(8)),
          box("dinf", fullBox("dref", 0, 0, u32(1), fullBox("url ", 0, 1))),
          box("stbl",
            fullBox("stsd", 0, 0, u32(1), box("avc1", zeros(6), u16(1), zeros(16), u16(width), u16(height), u32(0x480000), u32(0x480000),
              u32(0), u16(1), zeros(32), u16(0x18), u16(0xffff), box("avcC", description))),
            fullBox("stts", 0, 0, u32(1), u32(count), u32(1000)),
            fullBox("stss", 0, 0, u32(keys.length / 4), keys),
            fullBox("stsc", 0, 0, u32(1), u32(1), u32(count), u32(1)),
            fullBox("stsz", 0, 0, u32(0), u32(count), samples.flatMap((sample) => u32(sample.data.length))),
            fullBox("stco", 0, 0, u32(1), u32(offset)))))));
  const head = ftyp.length + moov(0).length + 8;
  if (head + bytes >= 2 ** 32) throw new Error("The video is too large for an MP4 with 32-bit offsets");
  return [ftyp, moov(head), new Uint8Array([...u32(8 + bytes), ...ascii("mdat")]), ...samples.map((sample) => sample.data)];
}
