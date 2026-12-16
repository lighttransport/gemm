/** What the components read off a `GPUDevice` to choose their weight layouts and kernels. */
export type DeviceCapabilities = {
  readonly features: { has(feature: string): boolean };
  readonly limits: Pick<GPUSupportedLimits, "maxBufferSize" | "maxStorageBufferBindingSize" | "minStorageBufferOffsetAlignment">;
  /** Absent on a host whose devices do not report their adapter. */
  readonly adapterInfo?: { readonly vendor?: string; readonly architecture?: string };
};

export interface ComputeOptions {
  readonly device: DeviceCapabilities;
  /** Float32 compute where the device could run float16: a caller's explicit Diffusers `dtype`. */
  readonly computeDtype?: "float32";
}

export function computeDtype(rt: ComputeOptions): "float16" | "float32" {
  return rt.computeDtype ?? (rt.device.features.has("shader-f16") ? "float16" : "float32");
}

/** Select matching VAE weight layouts and convolution kernels. On iOS the vendor can
 *  be empty, but the architecture still identifies the Metal backend. */
export function isAppleAdapter(rt: ComputeOptions): boolean {
  const { vendor, architecture } = rt.device.adapterInfo ?? {};
  return vendor === "apple" || /^metal(-\d+)?$/i.test(architecture ?? "");
}
