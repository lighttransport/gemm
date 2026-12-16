/** The FLUX autoencoder (FLUX.2 and FLUX.3 decode; Kandinsky ImageSR also encodes with FLUX.1's).
 * All layouts, including the four disjoint upsample phases, execute as a single reusable kernels graph. */
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import { kernelGroup, pinnedKernel, type PinnedKernel } from "../../kernels/pinned-kernel.ts";
import { attentionScale, flashAttentionKTile, flashAttentionQueryTile } from "../attention.ts";
import { computeDtype, type ComputeOptions } from "../../utils/device.ts";
import { conv2dPlan, midBlockAttention, type Upsampler,
  type Flux2ConvWeights, type Flux2GroupNormWeights } from "./autoencoder_kl_flux2_kernels.ts";

export const fluxVaeOps = kernelGroup({
  conv: "com.xenova.Conv2d", norm: "com.microsoft.GroupNorm", axpy: "com.xenova.Axpy", transpose: "ai.onnx.Transpose",
});
export type FluxVaeOps = Awaited<ReturnType<typeof fluxVaeOps>>;

const softmaxOps = kernelGroup({ gemm: "ai.onnx.Gemm", softmax: "com.xenova.RowSoftmaxInPlace" });
const patchOps = kernelGroup({ mul: "ai.onnx.Mul", add: "ai.onnx.Add" });

export interface Flux2VaeResnetW {
  norm1: Flux2GroupNormWeights;
  conv1: Flux2ConvWeights;
  norm2: Flux2GroupNormWeights;
  conv2: Flux2ConvWeights;
  conv_shortcut?: Flux2ConvWeights | null;
  inC: number;
  outC: number;
}

export interface Flux2VaeAttentionW {
  group_norm: Flux2GroupNormWeights;
  to_q: Flux2ConvWeights;
  to_k: Flux2ConvWeights;
  to_v: Flux2ConvWeights;
  to_out: Flux2ConvWeights;
  channels: number;
}

interface Flux2VaeUpBlockW {
  resnets: Flux2VaeResnetW[];
  upsampler: Upsampler | null;
  outC: number;
}

/** The encoder's weights; `conv_out` holds only the channels of the latent mean. */
export interface Flux2VaeEncoderW {
  conv_in: Flux2ConvWeights;
  down_blocks: { resnets: Flux2VaeResnetW[]; downsampler: Flux2ConvWeights | null; outC: number }[];
  mid_block: { resnets: Flux2VaeResnetW[]; attentions: Flux2VaeAttentionW[] };
  conv_norm_out: Flux2GroupNormWeights;
  conv_out: Flux2ConvWeights;
}

/** The weight tree the emit walks (AutoencoderKLFlux2Gpu's `w` satisfies it). FLUX.1's autoencoder has no `post_quant_conv`. */
export interface Flux2VaeGraphWeights {
  bn?: { mean: KernelGpuTensor; std: KernelGpuTensor; channelsLast: boolean };
  post_quant_conv: Flux2ConvWeights | null;
  encoder?: Flux2VaeEncoderW;
  decoder: {
    conv_in: Flux2ConvWeights;
    mid_block: { resnets: Flux2VaeResnetW[]; attentions: Flux2VaeAttentionW[] };
    up_blocks: Flux2VaeUpBlockW[];
    conv_norm_out: Flux2GroupNormWeights;
    conv_out: Flux2ConvWeights;
  };
}

interface FluxVaeGraphModel extends ComputeOptions {
  readonly context: KernelContext;
  readonly ops: FluxVaeOps;
  readonly config: { latent_channels: number };
  readonly w: Flux2VaeGraphWeights;
  /** Whether f16 attention may form query-key products in f16. */
  readonly halfPrecisionQk: boolean;
}

/** `image` decodes latents to a float32 CHW image; `mean` encodes a CHW image (`latentH`, `latentW` then
 *  being its size) into its float32 latent mean. */
export type FluxVaeOutput = "image" | "rgb" | "latents" | "mean";

/** Choose attention at the mid-block resolution, which can change between calls on one loaded VAE. */
async function midBlockOps(model: FluxVaeGraphModel, pixels: number, encoder?: Flux2VaeEncoderW) {
  const dtype = computeDtype(model);
  const { channels } = (encoder ?? model.w.decoder).mid_block.attentions[0];
  for (const block of encoder?.down_blocks ?? []) if (block.downsampler) pixels /= 4;
  const mode = midBlockAttention(dtype, model.halfPrecisionQk, channels, pixels);
  if (mode === "flash") return { attention: await pinnedKernel("com.xenova.Attention") };
  const [ops, cast] = await Promise.all([
    softmaxOps(), mode === "float32" && dtype === "float16" ? pinnedKernel("ai.onnx.Cast") : undefined,
  ]);
  return { ...ops, cast, mode };
}
type MidBlockOps = Awaited<ReturnType<typeof midBlockOps>>;

async function decoderOps(model: FluxVaeGraphModel, pixels: number) {
  const { up_blocks } = model.w.decoder;
  // Different channel widths can select different upsamplers within one decoder.
  const [mid, upsample, resize] = await Promise.all([
    midBlockOps(model, pixels),
    up_blocks.some(b => b.upsampler && "phases" in b.upsampler) ? pinnedKernel("com.xenova.UpsampleConv2dPhase") : undefined,
    up_blocks.some(b => b.upsampler && !("phases" in b.upsampler)) ? pinnedKernel("ai.onnx.Resize") : undefined,
  ]);
  return { mid, upsample, resize };
}

export async function compileFluxVae(model: FluxVaeGraphModel, input: KernelGpuTensor, latentH: number, latentW: number, output: FluxVaeOutput) {
  const { context, ops, w } = model;
  const latentC = model.config.latent_channels;
  const dtype = w.bn?.channelsLast ? "float32" : computeDtype(model);
  const size = latentH * latentW;
  if (output === "mean") {
    const [mid, strided] = await Promise.all([midBlockOps(model, size, w.encoder), pinnedKernel("ai.onnx.Conv")]);
    return compileGraph({ context }, g => ({ value: emitEncoder(g, model, mid, strided, input, latentH, latentW) }));
  }
  if (output === "image") {
    const decoder = await decoderOps(model, size);
    return compileGraph({ context }, g => ({ value: emitDecoder(g, model, decoder, input, latentH, latentW, "float32") }));
  }
  if (!w.bn) throw new Error("This autoencoder has no latent batch norm to unpack FLUX.2 latents with");
  const { mean, std, channelsLast } = w.bn;
  const [patches, decoder, rgb] = await Promise.all([
    channelsLast ? patchOps() : pinnedKernel("com.xenova.UnpatchifyLatents"),
    output === "rgb" ? decoderOps(model, size) : undefined,
    output === "rgb" ? pinnedKernel("com.xenova.PackImagePixels") : undefined,
  ]);
  return compileGraph({ context }, g => {
    const shape = [latentC, latentH, latentW];
    let latents: KernelSymbolicTensor;
    if ("mul" in patches) {
      // Ideogram patches are [y, x, channel]. Keep the two float32 roundings of z * std + mean.
      const scaled = g.op(patches.mul, { a: input, b: std }).c;
      const z = g.op(patches.add, { a: scaled, b: mean }).c;
      const data = z.view({ shape: [latentH / 2, latentW / 2, 2, 2, latentC] });
      latents = g.op(ops.transpose, { data }, { attrs: { perm: [4, 0, 2, 1, 3] } }).transposed.view({ shape });
    } else {
      latents = g.op(patches, { packedT: input, meanT: mean, stdT: std }, {
        args: { latentC, latentH, latentW }, outputs: { outT: { dtype: output === "latents" ? "float32" : dtype, shape } },
      }).outT;
    }
    if (!decoder || !rgb) return { value: latents };
    const image = emitDecoder(g, model, decoder, latents, latentH, latentW, dtype);
    return { value: g.op(rgb, { imageT: image }).outT };
  });
}

/** The layers both halves are built from, in the model's compute dtype. */
function vaeLayers(g: KernelGraphBuilder, model: FluxVaeGraphModel, mid: MidBlockOps) {
  const { ops } = model;
  const vaeDtype = computeDtype(model);
  const useSubgroups = model.device.features.has("subgroups");
  const conv = (
    inT: KernelSymbolicTensor,
    convW: Flux2ConvWeights,
    { inC, outC, H, W, k, pad, addT = null, outputDtype = vaeDtype }: {
      inC: number; outC: number; H: number; W: number; k: number; pad: number; addT?: KernelSymbolicTensor | null; outputDtype?: "float16" | "float32";
    },
  ): KernelSymbolicTensor => {
    const plan = conv2dPlan(model, convW, inC, outC, H, W, k, pad);
    const out = g.op(ops.conv, { inputT: inT, weightT: convW.weight, ...(convW.bias && { biasT: convW.bias }),
      ...(plan.fuseAdd && addT && { residualT: addT }) }, {
      args: plan.args, outputs: { outputT: { dtype: outputDtype, shape: [outC, H, W] } },
    }).outputT;
    if (addT && !plan.fuseAdd) g.op(ops.axpy, { xT: out, yT: addT }, { args: { count: outC * H * W, alpha: 1 }, outputs: { xT: out } });
    return out;
  };

  const groupnorm = (
    inT: KernelSymbolicTensor,
    gn: Flux2GroupNormWeights,
    { C, H, W, applySilu }: { C: number; H: number; W: number; applySilu: boolean },
  ): KernelSymbolicTensor => {
    return g.op(ops.norm, { X: inT.view({ shape: [1, C, H, W] }), gamma: gn.weight, beta: gn.bias }, {
      attrs: { groups: 32, epsilon: 1e-6, activation: applySilu ? 1 : 0, channels_last: 0 },
      outputs: { Y: { dtype: vaeDtype, shape: [1, C, H, W] } },
    }).Y.view({ shape: [C, H, W] });
  };

  const resnet = (inT: KernelSymbolicTensor, rn: Flux2VaeResnetW, H: number, W: number): KernelSymbolicTensor => {
    const h1 = groupnorm(inT, rn.norm1, { C: rn.inC, H, W, applySilu: true });
    const c1 = conv(h1, rn.conv1, { inC: rn.inC, outC: rn.outC, H, W, k: 3, pad: 1 });
    const h2 = groupnorm(c1, rn.norm2, { C: rn.outC, H, W, applySilu: true });
    const residual = rn.conv_shortcut
      ? conv(inT, rn.conv_shortcut, { inC: rn.inC, outC: rn.outC, H, W, k: 1, pad: 0 })
      : inT;
    return conv(h2, rn.conv2, { inC: rn.outC, outC: rn.outC, H, W, k: 3, pad: 1, addT: residual });
  };

  // Full-precision attention caps each block of query rows at 2^24 logits (64 MiB).
  // Both materialized routes scale by the plain JS quotient.
  const attentionMid = (inT: KernelSymbolicTensor, attn: Flux2VaeAttentionW, H: number, W: number): KernelSymbolicTensor => {
    const C = attn.channels;
    const N = H * W;
    const xn = groupnorm(inT, attn.group_norm, { C, H, W, applySilu: false });
    const q = conv(xn, attn.to_q, { inC: C, outC: C, H, W, k: 1, pad: 0 });
    const k = conv(xn, attn.to_k, { inC: C, outC: C, H, W, k: 1, pad: 0 });
    const v = conv(xn, attn.to_v, { inC: C, outC: C, H, W, k: 1, pad: 0 });

    const transpose2d = (
      src: KernelSymbolicTensor,
      rows: number,
      cols: number,
      outputShape: readonly number[] = [cols, rows],
    ): KernelSymbolicTensor => {
      const input2d = src.shape.length === 2 && src.shape[0] === rows && src.shape[1] === cols
        ? src
        : src.view({ shape: [rows, cols] });
      const output2d = g.op(ops.transpose, { data: input2d }, { attrs: { perm: [1, 0] } }).transposed;
      return outputShape.length === 2 && outputShape[0] === cols && outputShape[1] === rows
        ? output2d : output2d.view({ shape: outputShape });
    };
    const qNc = transpose2d(q, C, N);
    const kNc = transpose2d(k, C, N);
    // v's own [C, N] layout is the transposed right operand of P.V.
    const vCn = v.view({ shape: [C, N] });

    const attnOut = g.scratch({ dtype: vaeDtype, shape: [N, C] });
    if (mid.attention) {
      const qTile = flashAttentionQueryTile({ useSubgroups, inputDtype: vaeDtype, outputDtype: vaeDtype, headDim: C });
      g.op(mid.attention, { qT: qNc, kT: kNc, vT: transpose2d(v, C, N) }, {
        outputs: { outT: attnOut },
        args: {
          seq: N, qHeads: 1, kvHeads: 1, headDim: C, scale: attentionScale(C),
          qTile, kTile: flashAttentionKTile(qTile), useSubgroups: qTile < 32 && useSubgroups,
          useHalfQk: (qTile === 2 || qTile === 4) && vaeDtype === "float16",
        },
      });
    } else {
      const scale = 1 / Math.sqrt(C);
      // Gemm accumulates in f32 on every device. The packed f16 DenseMatMul it replaced on devices
      // without subgroup matrices accumulated in f16 over 512 channels: the FLUX.3 VAE then decoded
      // at 44 dB against Diffusers instead of 66 dB.
      const matmul = (a: KernelSymbolicTensor, wT: KernelSymbolicTensor, out: KernelSymbolicTensor): void => {
        g.op(mid.gemm, { a, b: wT }, { outputs: { y: out }, attrs: { alpha: 1, beta: 1, transA: 0, transB: 1 } });
      };
      if (mid.mode === "float32") {
        const f32 = (x: KernelSymbolicTensor) => !mid.cast ? x : g.op(mid.cast, { input: x }, { attrs: { to: 1 } }).output;
        const q32 = f32(qNc), k32 = f32(kNc), v32 = f32(vCn);
        const out32 = vaeDtype === "float32" ? attnOut : g.scratch({ dtype: "float32", shape: [N, C] });
        const rows = Math.min(N, Math.floor(2 ** 24 / N));
        const logits = g.scratch({ dtype: "float32", shape: [rows, N] });
        for (let r0 = 0; r0 < N; r0 += rows) {
          const r = Math.min(rows, N - r0), block = r === rows ? logits : logits.view({ shape: [r, N] });
          matmul(q32.view({ elementOffset: r0 * C, shape: [r, C] }), k32, block);
          g.op(mid.softmax, { xT: block }, { outputs: { xT: block }, args: { scale } });
          matmul(block, v32, out32.view({ elementOffset: r0 * C, shape: [r, C] }));
        }
        if (mid.cast) g.op(mid.cast, { input: out32 }, { outputs: { output: attnOut }, attrs: { to: 10 } });
      } else {
        const logits = g.scratch({ dtype: "float16", shape: [N, N] });
        matmul(qNc, kNc, logits);
        g.op(mid.softmax, { xT: logits }, { outputs: { xT: logits }, args: { scale } });
        matmul(logits, vCn, attnOut);
      }
    }

    const attnChw = transpose2d(attnOut, N, C, [C, H, W]);
    return conv(attnChw, attn.to_out, { inC: C, outC: C, H, W, k: 1, pad: 0, addT: inT });
  };
  return { conv, groupnorm, resnet, attentionMid, vaeDtype };
}

/** Diffusers' `Encoder` and `DiagonalGaussianDistribution.mode()`: the latent mean of a CHW image in [-1, 1]. */
function emitEncoder(g: KernelGraphBuilder, model: FluxVaeGraphModel, mid: MidBlockOps, strided: PinnedKernel<"ai.onnx.Conv">,
  image: KernelSymbolicTensor, H: number, W: number) {
  const encoder = model.w.encoder;
  if (!encoder) throw new Error("This autoencoder was loaded without its encoder");
  const { conv, groupnorm, resnet, attentionMid } = vaeLayers(g, model, mid);
  let C = encoder.down_blocks[0]!.resnets[0]!.inC;
  let cur = conv(image, encoder.conv_in, { inC: image.shape[0]!, outC: C, H, W, k: 3, pad: 1 });
  for (const block of encoder.down_blocks) {
    for (const rn of block.resnets) cur = resnet(cur, rn, H, W);
    C = block.outC;
    if (block.downsampler) {
      // Downsample2D: zero-pad one pixel right and bottom, then a 3x3 convolution of stride 2.
      const { weight, bias } = block.downsampler;
      cur = g.op(strided, { x: cur.view({ shape: [1, C, H, W] }), w: weight.view({ shape: [C, C, 3, 3] }), ...(bias && { b: bias }) }, {
        attrs: { kernel_shape: [3, 3], strides: [2, 2], pads: [0, 0, 1, 1] },
      }).y;
      H /= 2;
      W /= 2;
      cur = cur.view({ shape: [C, H, W] });
    }
  }
  cur = resnet(cur, encoder.mid_block.resnets[0]!, H, W);
  cur = attentionMid(cur, encoder.mid_block.attentions[0]!, H, W);
  cur = resnet(cur, encoder.mid_block.resnets[1]!, H, W);
  cur = groupnorm(cur, encoder.conv_norm_out, { C, H, W, applySilu: true });
  return conv(cur, encoder.conv_out, { inC: C, outC: model.config.latent_channels, H, W, k: 3, pad: 1, outputDtype: "float32" });
}

function emitDecoder(g: KernelGraphBuilder, model: FluxVaeGraphModel, ops: Awaited<ReturnType<typeof decoderOps>>,
  latents: KernelSymbolicTensor, latentH: number, latentW: number, outputDtype: "float16" | "float32") {
  const { w } = model;
  const latentC = model.config.latent_channels;
  const { conv, groupnorm, resnet, attentionMid, vaeDtype } = vaeLayers(g, model, ops.mid);
  let cur = w.post_quant_conv ? conv(latents, w.post_quant_conv, { inC: latentC, outC: latentC, H: latentH, W: latentW, k: 1, pad: 0 }) : latents;
  // conv_in widens the latents to the mid block's channel count.
  let curC = w.decoder.mid_block.resnets[0]!.inC;
  cur = conv(cur, w.decoder.conv_in, { inC: latentC, outC: curC, H: latentH, W: latentW, k: 3, pad: 1 });

  let curH = latentH;
  let curW = latentW;

  cur = resnet(cur, w.decoder.mid_block.resnets[0], curH, curW);
  cur = attentionMid(cur, w.decoder.mid_block.attentions[0], curH, curW);
  cur = resnet(cur, w.decoder.mid_block.resnets[1], curH, curW);

  for (const { resnets, upsampler } of w.decoder.up_blocks) {
    for (const rn of resnets) {
      cur = resnet(cur, rn, curH, curW);
      curC = rn.outC;
    }
    if (!upsampler) continue;
    const shape = [curC, curH * 2, curW * 2];
    if ("phases" in upsampler) {
      const out = g.scratch({ dtype: vaeDtype, shape });
      const dims = { inC: curC, outC: curC, H: curH, W: curW };
      for (const [i, weightT] of upsampler.phases.entries()) {
        const args = { ...dims, ...upsampler.args, phaseY: i >> 1, phaseX: i & 1 };
        g.op(ops.upsample!, { inputT: cur, weightT, ...(upsampler.bias && { biasT: upsampler.bias }) },
          { args, outputs: { outputT: out } });
      }
      cur = out;
    } else {
      const up = g.op(ops.resize!, { x: cur.view({ shape: [1, curC, curH, curW] }) }, {
        outputs: { y: { dtype: vaeDtype, shape: [1, ...shape] } },
        attrs: { mode: "nearest", coordinate_transformation_mode: "asymmetric", nearest_mode: "floor" },
      }).y;
      cur = conv(up.view({ shape }), upsampler, { inC: curC, outC: curC, H: curH * 2, W: curW * 2, k: 3, pad: 1 });
    }
    curH *= 2;
    curW *= 2;
  }

  cur = groupnorm(cur, w.decoder.conv_norm_out, { C: curC, H: curH, W: curW, applySilu: true });
  return conv(cur, w.decoder.conv_out, { inC: curC, outC: 3, H: curH, W: curW, k: 3, pad: 1, outputDtype });
}
