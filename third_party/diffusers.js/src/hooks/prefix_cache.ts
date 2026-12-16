import type { KernelGpuTensor } from "@huggingface/kernels";

/** Keys and values, per layer, of the rows through the last condition image. Every row attends
 *  only to rows before it there, so they do not depend on the prompt text after the images: one
 *  run records them, and runs with the same images and leading text (a negative prompt, a later
 *  call's prompt) start after them. The text encoder also keeps its output rows. */
export class PrefixCache {
  rows = 0;
  /** The full text sequence length that selected the recording's FP32 reductions. */
  sequenceLength = 0;
  recorded = false;
  keys: KernelGpuTensor[] = [];
  values: KernelGpuTensor[] = [];
  /** The text encoder's last hidden rows `[rows, hiddenSize]`, once recorded. */
  hidden: KernelGpuTensor | undefined;

  /** `[rows, width]` per layer, kept while the row count matches. */
  reserve(rows: number, layers: number, allocate: () => KernelGpuTensor): void {
    if (rows === this.rows) return;
    this.release();
    try {
      for (let i = 0; i < layers; ++i) {
        this.keys.push(allocate());
        this.values.push(allocate());
      }
      this.rows = rows;
    } catch (error) {
      this.release();
      throw error;
    }
  }

  release(): void {
    for (const tensor of [...this.keys, ...this.values]) tensor.destroy();
    this.hidden?.destroy();
    this.rows = 0; this.sequenceLength = 0; this.recorded = false; this.keys = []; this.values = []; this.hidden = undefined;
  }
}
