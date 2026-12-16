// The pipelines' audio type. Its fields and methods (`audio`, `sampling_rate`, `data`, `toBlob`,
// `save`) match transformers.js's RawAudio, so audio passes between the two libraries without a
// conversion or a dependency. As in RawImage, several channels are interleaved and `channels`
// counts them; transformers.js's mono audio is `channels: 1`.
import { isNodeRuntime } from "./platform.ts";
import { toArrayBuffer } from "./io/bytes.ts";
import { writeFile } from "./io/file-io.ts";
import { downloadBlob } from "./raw-image.ts";

export class RawAudio {
  /** Samples in [-1, 1], interleaved by channel. */
  readonly audio: Float32Array;
  readonly sampling_rate: number;
  readonly channels: number;

  constructor(audio: Float32Array, sampling_rate: number, channels = 1) {
    if (!Number.isInteger(sampling_rate) || sampling_rate <= 0) throw new Error(`sampling_rate must be a positive integer, got ${sampling_rate}`);
    if (!Number.isInteger(channels) || channels <= 0 || audio.length % channels !== 0) {
      throw new Error(`audio holds ${audio.length} samples, which is not a whole number of ${channels}-channel frames`);
    }
    this.audio = audio;
    this.sampling_rate = sampling_rate;
    this.channels = channels;
  }

  /** The samples, as transformers.js's `data`. */
  get data(): Float32Array { return this.audio; }

  /** The audio as a 32-bit float WAV Blob. */
  toBlob(): Blob {
    const header = new DataView(new ArrayBuffer(44)), bytes = this.audio.length * 4;
    const tag = (offset: number, text: string) => { for (let i = 0; i < 4; ++i) header.setUint8(offset + i, text.charCodeAt(i)); };
    tag(0, "RIFF"); header.setUint32(4, 36 + bytes, true); tag(8, "WAVE");
    tag(12, "fmt "); header.setUint32(16, 16, true); header.setUint16(20, 3, true); header.setUint16(22, this.channels, true);
    header.setUint32(24, this.sampling_rate, true); header.setUint32(28, this.sampling_rate * this.channels * 4, true);
    header.setUint16(32, this.channels * 4, true); header.setUint16(34, 32, true);
    tag(36, "data"); header.setUint32(40, bytes, true);
    return new Blob([header.buffer, toArrayBuffer(new Uint8Array(this.audio.buffer, this.audio.byteOffset, bytes))], { type: "audio/wav" });
  }

  /** Save a WAV file using the file name from `path`. */
  async save(path: string): Promise<void> {
    const blob = this.toBlob();
    if (isNodeRuntime()) return writeFile(path, new Uint8Array(await blob.arrayBuffer()));
    downloadBlob(blob, path.split("/").pop() || "audio.wav");
  }
}
