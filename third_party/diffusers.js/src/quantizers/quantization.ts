// Diffusers' quantization configs, for `from_single_file(..., { quantization_config })`.

export type ComputeDtype = "float32" | "float16" | "bfloat16";

/** `compute_dtype` is accepted for compatibility with Diffusers. Quantized matrix
 *  products on WebGPU always accumulate in float32. */
export class GGUFQuantizationConfig {
  readonly quant_method = "gguf" as const;
  readonly compute_dtype: ComputeDtype;

  constructor({ compute_dtype = "float32" }: { compute_dtype?: ComputeDtype } = {}) {
    this.compute_dtype = compute_dtype;
  }
}
