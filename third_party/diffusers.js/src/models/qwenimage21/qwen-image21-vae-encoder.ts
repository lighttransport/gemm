/** Single-image FP32 VAE encoder for Qwen-Image 2.1 condition images.
 *
 * Diffusers encodes a still image as the first chunk of its causal video VAE, which
 * skips every temporal convolution, so the encoder is a 2-D network: residual down
 * blocks whose shortcut is `AvgDown3D` (a channel-grouped mean over each 2x2 cell,
 * and over a zero-padded leading frame where the block also halves time), the mid
 * block with its global attention, and `quant_conv`. Latents are the posterior mode,
 * the first `z_dim` channels. */
import { compileGraph, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { vaeLayers, type VaeKernels } from "../autoencoders/vae-layers.ts";
import { qwenImage21VaeEncoderChannels, qwenImage21VaeEncoderWeightShapes, type QwenImage21VaeConfig } from "./qwen-image21-vae-config.ts";

const encoderOps = kernelGroup({ mean: "ai.onnx.ReduceMean", concat: "ai.onnx.Concat", slice: "ai.onnx.Slice" });

export class QwenImage21VaeEncoder {
  readonly #kernels: VaeKernels;
  readonly #config: QwenImage21VaeConfig;

  constructor(kernels: VaeKernels, config: QwenImage21VaeConfig) {
    qwenImage21VaeEncoderChannels(config);
    this.#kernels = kernels;
    this.#config = config;
  }

  /** Encode planar pixels in [-1, 1] to the unnormalized latent mode
   *  `[z_dim, height / factor, width / factor]`. The graph releases the tensor when `consume` finishes. */
  async withEncodedLatents<T>(pixels: Float32Array | KernelGpuTensor, height: number, width: number,
    consume: (mode: KernelGpuTensor) => T): Promise<T> {
    const c = this.#config, { context, ops } = this.#kernels;
    const factor = 2 ** (c.dim_mult.length - 1);
    const size = pixels instanceof Float32Array ? pixels.length : pixels.size;
    if (height % factor || width % factor || size !== c.in_channels! * height * width) {
      throw new Error(`Qwen-Image VAE encoder input must be [${c.in_channels}, H, W] with H and W multiples of ${factor}`);
    }
    const { mean, concat, slice } = await encoderOps();
    const padding: KernelGpuTensor[] = [];
    try {
      const input = { dtype: "float32", shape: [1, c.in_channels!, height, width] } as const;
      const graph = await compileGraph({ context, inputs: { pixels: input } }, (g, inputs) => {
        const { conv, norm, resnet, attention, add } = vaeLayers(g, this.#kernels, qwenImage21VaeEncoderWeightShapes(c));
        /** `AvgDown3D(in, outC, factorT, factorS)` for one frame: channel `c`'s values over
         *  (zero-padded frame, cell row, cell column) become `factorT * factorS^2`
         *  consecutive channels, and each run of `group` of them is averaged. */
        const avgDown = (x: KernelSymbolicTensor, outC: number, factorT: number, factorS: number): KernelSymbolicTensor => {
          const [, C, H, W] = x.shape, cells = factorS * factorS, area = H * W / cells;
          const group = C * factorT * cells / outC;
          if (!Number.isInteger(group) || group > cells) throw new Error("Unsupported Qwen-Image VAE shortcut geometry");
          if (group === 1 && factorT === 1 && cells === 1) return x;
          const spread = factorS === 1 ? x : g.op(ops.transpose, {
            data: x.view({ shape: [C, H / 2, 2, W / 2, 2] }),
          }, { attrs: { perm: [0, 2, 4, 1, 3] } }).transposed;
          // A group never straddles the padded and the real frame.
          const means = g.op(mean, { data: spread.view({ shape: [C * cells / group, group, area] }) },
            { attrs: { axes: [1], keepdims: 1 } }).reduced;
          const shape = [1, outC, H / factorS, W / factorS];
          if (factorT === 1) return means.view({ shape });
          const frame = [C, 1, cells / group * area];
          const zeros = context.zeros({ dtype: "float32", shape: frame });
          padding.push(zeros);
          return g.op(concat, { inputs: [zeros, means.view({ shape: frame })] }, { attrs: { axis: 1 } }).concat_result.view({ shape });
        };
        const dims = qwenImage21VaeEncoderChannels(c), blocks = c.dim_mult.length;
        let hidden = conv("encoder.conv_in", inputs.pixels, 3);
        for (let block = 0; block < blocks; ++block) {
          const input = hidden, to = dims[block + 1], down = block < blocks - 1;
          for (let i = 0; i < c.num_res_blocks; ++i) hidden = resnet(`encoder.down_blocks.${block}.resnets.${i}`, hidden, to);
          if (down) hidden = conv(`encoder.down_blocks.${block}.downsampler.resample.1`, hidden, 3, { downsample: true });
          const temporal = down && c.temperal_downsample[block];
          hidden = add(hidden, avgDown(input, to, temporal ? 2 : 1, down ? 2 : 1));
        }
        const top = dims.at(-1)!;
        hidden = resnet("encoder.mid_block.resnets.0", hidden, top);
        hidden = attention("encoder.mid_block.attentions.0", hidden, slice);
        hidden = resnet("encoder.mid_block.resnets.1", hidden, top);
        hidden = conv("encoder.conv_out", norm("encoder.norm_out", hidden, true), 3);
        const moments = conv("quant_conv", hidden, 1);
        const [h, w] = [height / factor, width / factor];
        return { latents: moments.view({ shape: [1, c.z_dim, h, w] }) };
      });
      try {
        const feed = pixels instanceof Float32Array ? pixels : context.fromGpuBuffer(pixels.buffer, { ...input, byteOffset: pixels.byteOffset });
        graph.run({ pixels: feed });
        return await consume(graph.outputs.latents);
      } finally {
        graph.destroy();
      }
    } finally {
      for (const tensor of padding) tensor.destroy();
    }
  }
}
