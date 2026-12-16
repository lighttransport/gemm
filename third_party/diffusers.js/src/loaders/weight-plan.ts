import type { KernelContext, KernelGpuTensor } from "@huggingface/kernels";
import { f32ToBf16Bits } from "../utils/dtypes/float.ts";
import type { DirectByteDestination } from "../utils/io/direct-byte-destination.ts";
import { elementCount } from "../utils/tensor.ts";
import { WeightStream, type TensorByteSource, type WeightSource, type WeightStreamOptions } from "../utils/weights/stream.ts";

export interface WeightOptions extends WeightStreamOptions {
  safeTensors: WeightSource & Pick<TensorByteSource, "has" | "info">;
}

interface Allocation {
  name?: string;
  dtype: string;
  shape: readonly number[];
}

type Upload =
  | { name: string; run(bytes: Uint8Array): void | Promise<void> }
  | { names: readonly string[]; runGroup(values: Record<string, Uint8Array>): void | Promise<void> }
  | {
      name: string;
      directDestination(dtype: string, count: number): DirectByteDestination | null;
      upload(bytes: Uint8Array): KernelGpuTensor;
      assign(tensor: KernelGpuTensor): void | Promise<void>;
    };

/** The support check and the upload use the same layout decisions. Only the
 * first input's element count is needed for header-dependent allocations. */
export type Weight = Upload & {
  sourceDtype?: "BF16";
  progressLabel?: string;
  outputs: readonly Allocation[] | ((count: number) => readonly Allocation[]);
};

export function* allocations(weights: readonly Weight[], header: WeightOptions["safeTensors"]) {
  for (const weight of weights) {
    const names = "names" in weight ? weight.names : [weight.name];
    if (!names.every(name => header.has(name))) continue;
    const { outputs } = weight;
    yield* typeof outputs === "function" ? outputs(elementCount(header.info(names[0]).shape)) : outputs;
  }
}

/** F32 little-endian bytes rounded to BF16 bytes, ties to even. */
function f32BytesToBf16Bytes(bytes: Uint8Array): Uint8Array {
  if (bytes.byteLength % 4 !== 0) throw new Error("F32 tensor bytes must be a multiple of 4");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Uint16Array(bytes.length / 4);
  for (let i = 0; i < out.length; ++i) out[i] = f32ToBf16Bits(view.getFloat32(i * 4, true));
  return new Uint8Array(out.buffer);
}

/** The caller owns the source. Validate the entire plan before streaming any bytes. */
export async function loadWeights(
  weights: readonly Weight[],
  { safeTensors, roundF32, ...options }: WeightOptions & { roundF32?: boolean },
): Promise<void> {
  const stream = new WeightStream();
  for (const weight of weights) {
    const names = "names" in weight ? weight.names : [weight.name];
    const missing = names.filter(name => !safeTensors.has(name));
    if (missing.length) throw new Error(`Missing required ${missing.length === 1 ? "tensor" : "tensors"}: ${missing.join(", ")}`);

    const { progressLabel, sourceDtype } = weight;
    const convert = !sourceDtype ? [] : names.filter(name => {
      const { dtype } = safeTensors.info(name);
      if (dtype === sourceDtype) return false;
      if (roundF32 && dtype === "F32") return true;
      throw new Error(`${name} has dtype ${dtype}; expected ${sourceDtype}`);
    });
    if ("directDestination" in weight) {
      const { name, upload, assign, directDestination } = weight;
      if (convert.length) {
        stream.register(name, bytes => assign(upload(f32BytesToBf16Bytes(bytes))), progressLabel);
        continue;
      }
      const handler = stream.register(name, bytes => assign(upload(bytes)), progressLabel);
      const { dtype, shape } = safeTensors.info(name);
      handler.open = () => directDestination(dtype, elementCount(shape));
      handler.accept = value => assign(value as KernelGpuTensor);
    } else if ("names" in weight) {
      stream.group(names, values => {
        for (const name of convert) values[name] = f32BytesToBf16Bytes(values[name]);
        return weight.runGroup(values);
      }, progressLabel);
    } else {
      stream.register(weight.name, convert.length ? bytes => weight.run(f32BytesToBf16Bytes(bytes)) : weight.run, progressLabel);
    }
  }
  await stream.load(safeTensors, undefined, options);
}

/** Keep the component context alive until both uploads and kernel resolution settle.
 * A successful load transfers ownership of the context to the component. */
export async function loadComponent<P extends { weightSpecs: Weight[]; release(): void; waitForUploads?: boolean }, Ops, T>(
  context: KernelContext, options: WeightOptions & { roundF32?: boolean },
  plan: () => P, kernels: (plan: P) => Promise<Ops>, create: (weights: P, ops: Ops) => T,
): Promise<T> {
  try {
    const weights = plan();
    try {
      const [upload, ops] = await Promise.allSettled([
        loadWeights(weights.weightSpecs, options), Promise.resolve().then(() => kernels(weights)),
      ]);
      if (upload.status === "rejected") throw upload.reason;
      if (weights.waitForUploads) await context.device.queue.onSubmittedWorkDone();
      if (ops.status === "rejected") throw ops.reason;
      return create(weights, ops.value);
    } finally {
      weights.release();
    }
  } catch (error) {
    await context.destroy();
    throw error;
  }
}
