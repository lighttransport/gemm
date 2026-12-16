/** The BF16 Qwen3-VL vision tower on the public kernels graph API. */
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { emitQwen35VisionBlocks, qwen35VisionDeepstackOutput } from "../qwen35-vision/qwen35-vision-blocks.ts";
import { qwen35VisionGridForSize, qwen35VisionGridShape, qwen35VisionPatchRows, type Qwen35VisionGrid } from "../qwen35-vision/qwen35-vision-geometry.ts";
import { qwen35VisionPositionEmbeddings, qwen35VisionRotaryTables } from "../qwen35-vision/qwen35-vision-rotary.ts";
import type { VisionParameters, QwenImage21VisionConfig } from "./qwen-image21-vision.ts";

export const visionOps = kernelGroup({
  add: "ai.onnx.Add", gelu: "ai.onnx.Gelu", norm: "ai.onnx.LayerNormalization",
  rope: "co.huggingface.RopeApply", biasAdd: "com.microsoft.BiasAdd", attention: "com.xenova.Attention",
  matmul: "com.xenova.GgufLinear", dense: "com.xenova.Linear",
});
type VisionOps = Awaited<ReturnType<typeof visionOps>>;

export interface QwenImage21VisionEncoding<T = Float32Array> {
  readonly grid: Qwen35VisionGrid;
  readonly tokens: number;
  readonly features: T;
  readonly deepstack: readonly T[];
}

function compileVision(context: KernelContext, config: QwenImage21VisionConfig, weights: VisionParameters,
  ops: VisionOps, grid: Qwen35VisionGrid) {
  const { patches } = qwen35VisionGridShape(config, grid);
  const { hiddenSize, numHeads, headDim, inChannels, patchSize } = config;
  const patchWidth = inChannels * patchSize ** 2;
  const { cos, sin } = qwen35VisionRotaryTables(config, grid);
  const shape = [patches, headDim / 2];
  const cosT = { data: cos, shape }, sinT = { data: sin, shape };
  return compileGraph({ context, scratchPooling: "capacity", inputs: {
    pixels: { dtype: "float32", shape: [patches, patchWidth] },
  } }, (g, inputs) => {
    const positions = qwen35VisionPositionEmbeddings(config, weights.positionTable, grid);
    const embedded = g.op(ops.dense, {
      xT: inputs.pixels, wT: weights.patchWeight, bT: weights.patchBias, rT: { data: positions, shape: [patches, hiddenSize] },
    }, { args: { M: patches, inFeatures: patchWidth, outFeatures: hiddenSize, gelu: 0 } }).yT;
    const outputs: Record<string, KernelSymbolicTensor> = {};
    outputs.features = emitQwen35VisionBlocks(config, weights, patches, embedded, {
      view: (x, shape) => x.view({ shape }),
      layerNorm: (x, scale, b) => g.op(ops.norm, { x, scale, b }, { attrs: { axis: -1, epsilon: config.layerNormEps } }).y,
      linear(x, { weight, bias, inFeatures, outFeatures }, { residual, gelu } = {}) {
        const M = x.shape[0];
        // The packed kernel fuses its epilogue only for complete 64-row tiles.
        const fused = M % 64 === 0;
        const y = g.op(ops.matmul, { aT: x, bitsT: weight, ...(fused ? { bT: bias, rT: residual } : {}) }, {
          args: { M, inFeatures, outFeatures, format: "bf16", activation: fused ? gelu : undefined },
          outputs: { yT: { dtype: "float32" } },
        }).yT;
        if (fused) return y;
        if (residual) {
          const shape = [1, M, outFeatures];
          return g.op(ops.biasAdd, { X: y.view({ shape }), bias, skip: residual.view({ shape }) }).Y.view({ shape: y.shape });
        }
        const biased = g.op(ops.add, { a: y, b: bias }).c;
        return gelu ? g.op(ops.gelu, { x: biased }, { attrs: { approximate: gelu === "tanh" ? "tanh" : "none" } }).y : biased;
      },
      attention(q, k, v) {
        const args = { seq: patches, heads: numHeads, headDim, layout: "half", exact: 1 } as const;
        const qT = g.op(ops.rope, { xT: q, cosT, sinT }, { args }).xT;
        const kT = g.op(ops.rope, { xT: k, cosT, sinT }, { args }).xT;
        return g.op(ops.attention, { qT, kT, vT: v }, {
          args: { seq: patches, qHeads: numHeads, kvHeads: numHeads, headDim, scale: headDim ** -0.5, causal: false },
        }).outT;
      },
      deepstackOutput: (index, tensor) => { outputs[qwen35VisionDeepstackOutput(index)] = tensor; },
    });
    return outputs;
  });
}

/** Retain one compiled patch grid with the weights. A change of aspect ratio can change
 * both position and rotary embeddings even when the patch count stays the same. */
export class QwenImage21VisionEncoder {
  readonly #config: QwenImage21VisionConfig;
  readonly #context: KernelContext;
  readonly #weights: VisionParameters;
  readonly #ops: VisionOps;
  #prepared?: { width: number; height: number; graph: Awaited<ReturnType<typeof compileVision>> };

  constructor(context: KernelContext, config: QwenImage21VisionConfig, weights: VisionParameters, ops: VisionOps) {
    this.#context = context;
    this.#config = config;
    this.#weights = weights;
    this.#ops = ops;
  }

  encode(pixels: Float32Array, width: number, height: number): Promise<QwenImage21VisionEncoding> {
    return this.#encode(pixels, width, height, outputs => Promise.all(outputs.map(async tensor => {
      const data = await tensor.read();
      if (!(data instanceof Float32Array)) throw new Error("Expected float32 Qwen3-VL vision features");
      return data;
    })));
  }

  /** Snapshot graph outputs for the text encoder. The caller owns these copy-only buffers
   * even after the tower changes grids or offloads its weights and context. */
  encodeToGpu(pixels: Float32Array | KernelGpuTensor, width: number, height: number): Promise<QwenImage21VisionEncoding<GPUBuffer>> {
    return this.#encode(pixels, width, height, outputs => {
      const device = this.#context.device, encoder = device.createCommandEncoder();
      const buffers: GPUBuffer[] = [];
      try {
        for (const src of outputs) {
          const dst = device.createBuffer({ size: src.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
          buffers.push(dst);
          encoder.copyBufferToBuffer(src.buffer, src.byteOffset, dst, 0, src.byteLength);
        }
        device.queue.submit([encoder.finish()]);
        return buffers;
      } catch (error) {
        for (const buffer of buffers) buffer.destroy();
        throw error;
      }
    });
  }

  async #encode<T>(pixels: Float32Array | KernelGpuTensor, width: number, height: number,
    snapshot: (outputs: KernelGpuTensor[]) => T[] | Promise<T[]>): Promise<QwenImage21VisionEncoding<T>> {
    const grid = qwen35VisionGridForSize(this.#config, { width, height });
    const { tokens, patches } = qwen35VisionGridShape(this.#config, grid);
    const rows = pixels instanceof Float32Array ? qwen35VisionPatchRows(this.#config, grid, pixels)
      : this.#context.fromGpuBuffer(pixels.buffer, {
        dtype: "float32", byteOffset: pixels.byteOffset, shape: [patches, this.#config.inChannels * this.#config.patchSize ** 2],
      });
    if (this.#prepared?.width !== width || this.#prepared.height !== height) {
      this.#clearGraph();
      const graph = await compileVision(this.#context, this.#config, this.#weights, this.#ops, grid);
      // A concurrent encode may have finished preparing another grid in the meantime.
      this.#clearGraph();
      this.#prepared = { width, height, graph };
    }
    const { graph } = this.#prepared;
    graph.run({ pixels: rows });
    // Queue the snapshot before another encode can overwrite these graph outputs.
    const [features, ...deepstack] = await snapshot([graph.outputs.features,
      ...this.#config.deepstackLayers.map((_, i) => graph.outputs[qwen35VisionDeepstackOutput(i)])]);
    return { grid, tokens, features, deepstack };
  }

  #clearGraph(): void {
    this.#prepared?.graph.destroy();
    this.#prepared = undefined;
  }

  dispose(): Promise<void> {
    this.#clearGraph();
    return this.#context.destroy();
  }
}
