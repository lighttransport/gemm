/** Kernels and resident weights for the Qwen-Image VAE and Wan's causal video VAE, and the layers they share. */
import { type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import type { ShardedSafeTensors } from "../../utils/safetensors/sharded-reader.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { requireWeight } from "../../loaders/component-weights.ts";
import { kernelGroup, pinnedKernel, type PinnedKernel } from "../../kernels/pinned-kernel.ts";

const sharedOps = kernelGroup({
  add: "ai.onnx.Add", attention: "ai.onnx.Attention", conv: "ai.onnx.Conv",
  reduceL2: "ai.onnx.ReduceL2", resize: "ai.onnx.Resize",
  transpose: "ai.onnx.Transpose", norm: "com.xenova.ChannelL2NormScale",
});

/** Each QKV plane starts one channel-major feature map after the previous one. */
export function alignedPlane(context: KernelContext, elements: number) {
  return (elements * Float32Array.BYTES_PER_ELEMENT) % context.device.limits.minStorageBufferOffsetAlignment === 0;
}

export async function vaeOps(dtype: "F32" | "BF16") {
  const [ops, widen] = await Promise.all([sharedOps(), dtype === "BF16" ? pinnedKernel("com.xenova.FloatWiden") : undefined]);
  return { ...ops, widen };
}

export interface VaeKernels {
  readonly context: KernelContext;
  readonly weights: Readonly<Record<string, KernelGpuTensor>>;
  readonly ops: Awaited<ReturnType<typeof vaeOps>>;
}

/** Load the weights into `context`, which the result then owns: a failed load destroys it. */
export async function loadVaeKernels(context: KernelContext, source: ShardedSafeTensors,
  shapes: Readonly<Record<string, readonly number[]>>): Promise<VaeKernels> {
  try {
    const dtype = source.info(Object.keys(shapes)[0]!).dtype;
    if (dtype !== "BF16" && dtype !== "F32") throw new Error(`Unsupported VAE dtype ${dtype}`);
    // Bias and normalization vectors are small. Widening them once avoids a
    // graph dispatch at every layer, while BF16 convolution filters stay packed.
    const upload = uploadWeights(context, source, shapes, {
      dtypes: [dtype],
      convert: (name) => dtype === "F32" || !name.endsWith(".weight") ? "float32" : undefined,
    });
    // Both operations must settle before a failed load closes the source and the context.
    const [ops, uploaded] = await Promise.allSettled([vaeOps(dtype), upload]);
    if (uploaded.status === "rejected") throw uploaded.reason;
    if (ops.status === "rejected") throw ops.reason;
    return { context, weights: uploaded.value, ops: ops.value };
  } catch (error) {
    await context.destroy();
    throw error;
  }
}

type Tensor = KernelSymbolicTensor;

export function vaeLayers(g: KernelGraphBuilder, { ops, weights, context }: VaeKernels, shapes: Readonly<Record<string, readonly number[]>>) {
  const raw = requireWeight(weights, "VAE");
  const weight = (name: string) => {
    const tensor = raw(name);
    const shape = shapes[name];
    if (tensor.dtype === "float32") return tensor;
    const count = shape.reduce((a, b) => a * b, 1);
    return g.op(ops.widen!, { bitsT: tensor }, { args: { count }, outputs: { yT: { shape: [count] } } }).yT.view({ shape });
  };
  const add = (a: Tensor, b: Tensor) => g.op(ops.add, { a, b }).c;
  const conv = (name: string, x: Tensor, kernel: number,
    options: { downsample?: boolean; y?: KernelGpuTensor } = {}) => {
    const pad = Math.floor(kernel / 2);
    return g.op(ops.conv, { x, w: weight(`${name}.weight`), b: weight(`${name}.bias`) }, {
      attrs: options.downsample ? { pads: [0, 0, 1, 1], strides: [2, 2] } : { pads: [pad, pad, pad, pad] },
      ...(options.y && { outputs: { y: options.y } }),
    }).y;
  };
  const norm = (name: string, x: Tensor, applySilu = false) => {
    const channels = x.shape[1];
    const l2 = g.op(ops.reduceL2, { data: x }, { attrs: { axes: [1], keepdims: 1 } }).reduced;
    const gamma = weight(`${name}.gamma`).view({ shape: [channels] });
    return g.op(ops.norm, { xT: x, l2T: l2, gammaT: gamma }, { args: { eps: 1e-12, channelScale: Math.sqrt(channels), applySilu } }).yT;
  };
  const resnet = (name: string, x: Tensor, outC: number) => {
    const shortcut = x.shape[1] === outC ? x : conv(`${name}.conv_shortcut`, x, 1);
    const hidden = conv(`${name}.conv1`, norm(`${name}.norm1`, x, true), 3);
    return add(conv(`${name}.conv2`, norm(`${name}.norm2`, hidden, true), 3), shortcut);
  };
  const attention = (name: string, x: Tensor, slice: PinnedKernel<"ai.onnx.Slice"> | undefined) => {
    const [, C, H, W] = x.shape, N = H * W;
    const qkv = conv(`${name}.to_qkv`, norm(`${name}.norm`, x), 1);
    const index = (n: number) => ({ data: Int32Array.of(n), shape: [1] });
    const toSequence = (i: number) => {
      // Q, K and V occupy contiguous channel planes. Bind a view wherever the
      // offset is legal on this device; Slice also handles odd, unaligned images.
      const offset = i * C * N;
      const cn = alignedPlane(context, offset)
        ? qkv.view({ elementOffset: offset, shape: [C, N] })
        : g.op(slice!, { data: qkv, starts: index(i * C), ends: index((i + 1) * C), axes: index(1) },
          { outputs: { output: { shape: [1, C, H, W] } } }).output.view({ shape: [C, N] });
      return g.op(ops.transpose, { data: cn }, { attrs: { perm: [1, 0] } }).transposed.view({ shape: [1, N, C] });
    };
    const attended = g.op(ops.attention, { q: toSequence(0), k: toSequence(1), v: toSequence(2) },
      { attrs: { q_num_heads: 1, kv_num_heads: 1, scale: 1 / Math.sqrt(C) } }).y;
    const channels = g.op(ops.transpose, { data: attended.view({ shape: [N, C] }) }, { attrs: { perm: [1, 0] } }).transposed;
    return add(conv(`${name}.proj`, channels.view({ shape: x.shape }), 1), x);
  };
  return { weight, add, conv, norm, resnet, attention };
}

export async function readVaeOutput(tensor: KernelGpuTensor): Promise<Float32Array> {
  const output = await tensor.read();
  if (!(output instanceof Float32Array)) throw new Error("Expected float32 VAE output");
  return output;
}
