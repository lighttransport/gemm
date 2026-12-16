// Diffusers' `DreamLiteUNetModel`: an SD-style UNet whose ResNets use depthwise-separable 3x3
// convolutions (a depthwise 3x3, then a 1x1 that doubles the channels; the second one halves them
// again), whose attention has one key/value head with RMS-normalized queries and keys, and whose
// first down blocks and the matching up block drop self-attention (each transformer block then
// passes `norm1`'s output on, without a residual). The text states go through a Linear and an
// RMSNorm; the output size `(width, height)` is embedded like the timestep and added to it.
//
// Activations are f32 and channel-first `[C, H, W]` for the convolutions, transposed to token rows
// `[H * W, C]` inside each transformer. BF16 matrices widen exactly in the matmul; convolution
// filters, biases and norms are widened to f32 on upload. One graph serves the steps of every call of one
// shape; one before them computes what depends on the prompt alone.
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelGraphBuilder, type KernelSymbolicTensor } from "@huggingface/kernels";
import { assertSourceDtype, sourceBytesToFloat32 } from "../../utils/dtypes/float.ts";
import { kernelGroup } from "../../kernels/pinned-kernel.ts";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { readComponentWeights, requireWeight, type ComponentWeightFiles } from "../../loaders/component-weights.ts";

/** `unet/config.json`: the fields this port reads; the others must keep the values the
 *  checkpoint uses, which `checkDreamLiteUNetConfig` enforces. */
export interface DreamLiteUNetConfig {
  readonly in_channels: number;
  readonly out_channels: number;
  readonly block_out_channels: readonly number[];
  readonly down_block_types: readonly string[];
  readonly up_block_types: readonly string[];
  readonly mid_block_type: string;
  readonly layers_per_block: number;
  readonly transformer_layers_per_block: number | readonly number[];
  readonly reverse_transformer_layers_per_block: readonly number[] | null;
  readonly num_mid_layers: number;
  /** The heads per block, under Diffusers' historical name. */
  readonly attention_head_dim: number | readonly number[];
  readonly num_attention_heads: null;
  readonly num_kv_heads: number;
  readonly cross_attention_dim: number;
  readonly encoder_hid_dim: number;
  readonly encoder_hid_dim_type: "text_proj_rms";
  readonly addition_embed_type: "time";
  readonly addition_time_embed_dim: number;
  readonly projection_class_embeddings_input_dim: number;
  readonly norm_num_groups: number;
  readonly norm_eps: number;
  readonly ff_mult: number;
  readonly qk_norm: "rms_norm";
  readonly use_sep_conv: true;
  readonly use_linear_projection: true;
  readonly flip_sin_to_cos: boolean;
  readonly freq_shift: number;
}

/** Diffusers' fixed epsilons: the transformers' GroupNorm, and the attention and text RMSNorms
 *  (its LayerNorms use their default, the same as the RMSNorms'). */
const TRANSFORMER_NORM_EPS = 1e-6;
const RMS_EPS = 1e-5;

const BLOCKS: Readonly<Record<string, { attention: boolean; selfAttention: boolean }>> = {
  DownBlock2D: { attention: false, selfAttention: false },
  CrossAttnDownBlock2D: { attention: true, selfAttention: true },
  CrossAttnDownRemoveSelfAttnBlock2D: { attention: true, selfAttention: false },
  UpBlock2D: { attention: false, selfAttention: false },
  CrossAttnUpBlock2D: { attention: true, selfAttention: true },
  CrossAttnUpRemoveSelfAttnBlock2D: { attention: true, selfAttention: false },
  CrossAttnUpRemoveSelfAttnBlock2DV1: { attention: true, selfAttention: false },
};

/** The checkpoint's architecture, or an error naming what this port does not run. */
export function checkDreamLiteUNetConfig(c: DreamLiteUNetConfig): void {
  const expected: Partial<Record<keyof DreamLiteUNetConfig | "time_embedding_type" | "resnet_time_scale_shift" | "class_embed_type"
    | "time_cond_proj_dim" | "resnet_out_scale_factor" | "mid_block_scale_factor" | "dual_cross_attention" | "only_cross_attention"
    | "center_input_sample" | "attention_type" | "num_class_embeds" | "time_embedding_act_fn" | "timestep_post_act", unknown>> = {
    encoder_hid_dim_type: "text_proj_rms", addition_embed_type: "time", mid_block_type: "UNetMidBlock2DCrossAttn", qk_norm: "rms_norm",
    use_sep_conv: true, use_linear_projection: true, num_attention_heads: null, time_embedding_type: "positional",
    resnet_time_scale_shift: "default", class_embed_type: null, time_cond_proj_dim: null, resnet_out_scale_factor: 1, mid_block_scale_factor: 1,
    dual_cross_attention: false, only_cross_attention: false, center_input_sample: false, attention_type: "default", num_class_embeds: null,
    time_embedding_act_fn: null, timestep_post_act: null,
  };
  const config = c as unknown as Record<string, unknown>;
  for (const [key, value] of Object.entries(expected)) {
    if (key in config && config[key] !== value) throw new Error(`DreamLiteUNetModel: ${key} ${JSON.stringify(config[key])} is not supported`);
  }
  const levels = c.block_out_channels.length;
  if (c.down_block_types.length !== levels || c.up_block_types.length !== levels) throw new Error("DreamLiteUNetModel: block types do not match block_out_channels");
  for (const type of [...c.down_block_types, ...c.up_block_types]) {
    if (!BLOCKS[type]) throw new Error(`DreamLiteUNetModel: block type ${type} is not supported`);
  }
  if (c.projection_class_embeddings_input_dim !== 2 * c.addition_time_embed_dim) throw new Error("DreamLiteUNetModel: time_ids must be (width, height)");
}

const perLevel = (value: number | readonly number[], levels: number): number[] =>
  typeof value === "number" ? new Array<number>(levels).fill(value) : [...value];

/** Diffusers' `Timesteps(channels, flip_sin_to_cos, freq_shift)` of each value, rounded as torch
 *  computes it in float32, the values' embeddings side by side. */
function timestepSinusoid(values: readonly number[], channels: number, flipSinToCos: boolean, freqShift: number): Float32Array {
  const f = Math.fround, half = channels / 2, out = new Float32Array(values.length * channels), base = f(-Math.log(10000));
  values.forEach((value, i) => {
    for (let j = 0; j < half; ++j) {
      const angle = f(f(value) * f(Math.exp(f(f(base * j) / (half - freqShift)))));
      const [first, second] = flipSinToCos ? [Math.cos(angle), Math.sin(angle)] : [Math.sin(angle), Math.cos(angle)];
      out[i * channels + j] = first;
      out[i * channels + half + j] = second;
    }
  });
  return out;
}

/** Upload the UNet: its matrices as BF16 words; convolution filters, biases and norms as f32. Each GEGLU
 *  projection's bias is split into its halves, `.bias.0` and `.bias.1`: a binding of the second half
 *  would start at an offset the device need not allow. Each upsampler's filter also gets its four
 *  parity filters, `.weight.0` to `.weight.3` (see `upsampleParityFilters`). */
export function loadDreamLiteUNet(context: KernelContext, files: ComponentWeightFiles): Promise<Record<string, KernelGpuTensor>> {
  return readComponentWeights(files, "unet", async (source) => {
    const geglu = source.names().filter((name) => name.endsWith(GEGLU_BIAS));
    const shapes = Object.fromEntries(source.names().filter((name) => !name.endsWith(GEGLU_BIAS)).map((name) => [name, source.info(name).shape]));
    const weights = await uploadWeights(context, source, shapes, { convert: (name) => shapes[name]!.length === 2 ? undefined : "float32" });
    const float32 = async (name: string) => {
      const { dtype } = source.info(name);
      assertSourceDtype(dtype);
      return sourceBytesToFloat32(dtype, await source.tensorBytes(name));
    };
    for (const name of geglu) {
      const bias = await float32(name), half = bias.length / 2;
      for (const i of [0, 1]) weights[`${name}.${i}`] = context.constant({ dtype: "float32", shape: [half], data: bias.slice(i * half, (i + 1) * half) });
    }
    for (const name of source.names().filter((name) => name.endsWith(".upsamplers.0.conv.weight"))) {
      const [out, input] = shapes[name]!;
      upsampleParityFilters(await float32(name), out!, input!).forEach((data, parity) => {
        weights[`${name}.${parity}`] = context.constant({ dtype: "float32", shape: [out!, input!, 2, 2], data });
      });
    }
    return weights;
  });
}

const GEGLU_BIAS = ".ff.net.0.proj.bias";

/**
 * A 3x3 convolution (padding 1) of a nearest 2x upsampling, split by output parity: output pixel
 * `(2m + a, 2n + b)` sees input rows `m - 1 + a` and `m + a` (columns likewise), so each parity is a
 * 2x2 convolution of the input whose taps sum the 3x3 taps that land on the same input pixel. Filter
 * `2a + b` of the four `[out, input, 2, 2]` filters; each sum of up to four taps is rounded once.
 */
function upsampleParityFilters(w: Float32Array, out: number, input: number): Float32Array[] {
  // Rows (or columns) of the 3x3 filter that each 2x2 tap sums, by parity.
  const taps = [[[0], [1, 2]], [[0, 1], [2]]];
  return [0, 1, 2, 3].map((parity) => {
    const rows = taps[parity >> 1]!, cols = taps[parity & 1]!, filter = new Float32Array(out * input * 4);
    for (let f = 0; f < out * input; ++f) {
      for (let r = 0; r < 2; ++r) {
        for (let s = 0; s < 2; ++s) {
          let sum = 0;
          for (const i of rows[r]!) for (const j of cols[s]!) sum += w[f * 9 + i * 3 + j]!;
          filter[f * 4 + r * 2 + s] = sum;
        }
      }
    }
    return filter;
  });
}

const ops = kernelGroup({
  conv: "ai.onnx.Conv", groupNorm: "com.microsoft.GroupNorm", layerNorm: "ai.onnx.LayerNormalization", rms: "co.huggingface.RMSNorm",
  matmul: "com.xenova.GgufLinear", attention: "com.xenova.Attention", transpose: "ai.onnx.Transpose", concat: "ai.onnx.Concat",
  resize: "ai.onnx.Resize", add: "ai.onnx.Add", swish: "ai.onnx.Swish", slice: "ai.onnx.Slice", shuffle: "ai.onnx.DepthToSpace",
});

type Tensor = KernelSymbolicTensor;
type HostTensor = { data: Float32Array; shape: number[] };

type Kernels = Awaited<ReturnType<typeof ops>>;

/** The UNet's layers over graph `g`, each named by its weights' prefix. */
function unetLayers(g: KernelGraphBuilder, k: Kernels, c: DreamLiteUNetConfig, weights: Readonly<Record<string, KernelGpuTensor>>) {
  const weight = requireWeight(weights, "DreamLiteUNetModel");
  /** `x W^T + b` over token rows, the BF16 matrix widened exactly; `out` rows of `W` from `first`, with `bias` (null for none),
   *  then `residual` added, the activation, and the result times `factor`. */
  const linear = (name: string, x: Tensor | HostTensor, out: number, { residual, activation, factor, first = 0, bias = weights[`${name}.bias`] }: {
    residual?: Tensor; activation?: "erf"; factor?: Tensor; first?: number; bias?: KernelGpuTensor | null } = {}): Tensor => {
    const rows = x.shape[0]!, inFeatures = x.shape[1]!;
    return g.op(k.matmul, {
      aT: x, bitsT: weight(`${name}.weight`), ...(bias && { bT: bias }),
      ...(residual && { rT: residual }), ...(factor && { mT: factor }),
    }, {
      args: { M: rows, inFeatures, outFeatures: out, format: "bf16", ...(first && { weightOffset: first * inFeatures }), ...(activation && { activation }) },
      outputs: { yT: { dtype: "float32", shape: [rows, out] } },
    }).yT;
  };
  /** Per-row RMSNorm over the last `dim` values. */
  const rms = (name: string, x: Tensor, dim: number): Tensor => {
    const rows = x.shape.reduce((a, b) => a * b, 1) / dim;
    return g.op(k.rms, { xT: x.view({ shape: [rows, dim] }), wT: weight(name) }, {
      args: { rows, dim, eps: RMS_EPS }, outputs: { yT: { dtype: "float32", shape: [rows, dim] } },
    }).yT.view({ shape: x.shape });
  };
  /** A `[C, H, W]` convolution with `name`'s filter (or `w`) and bias (or `bias`); `pads` default to half the filter. */
  const conv = (name: string, x: Tensor, { stride = 1, depthwise = false, bias, w = weight(`${name}.weight`), pads }: {
    stride?: number; depthwise?: boolean; bias?: Tensor; w?: KernelGpuTensor; pads?: readonly number[] } = {}): Tensor => {
    const [channels, h, wd] = x.shape as [number, number, number], pad = (w.shape[2]! - 1) / 2;
    const b = bias ?? weights[`${name}.bias`];
    const y = g.op(k.conv, { x: x.view({ shape: [1, channels, h, wd] }), w, ...(b && { b }) }, {
      attrs: { pads: pads ?? [pad, pad, pad, pad], strides: [stride, stride], group: depthwise ? channels : 1 },
    }).y;
    return y.view({ shape: y.shape.slice(1) });
  };
  const groupNorm = (name: string, x: Tensor, applySilu: boolean, eps = c.norm_eps): Tensor => {
    const [C, H, W] = x.shape as [number, number, number];
    return g.op(k.groupNorm, { X: x.view({ shape: [1, C, H, W] }), gamma: weight(`${name}.weight`), beta: weight(`${name}.bias`) }, {
      attrs: { groups: c.norm_num_groups, epsilon: eps, activation: applySilu ? 1 : 0, channels_last: 0 },
    }).Y.view({ shape: [C, H, W] });
  };
  return {
    weight, linear, rms, conv, groupNorm,
    add: (a: Tensor, b: Tensor): Tensor => g.op(k.add, { a, b }).c,
    silu: (x: Tensor): Tensor => g.op(k.swish, { x }, { attrs: { alpha: 1 } }).y,
    layerNorm: (name: string, x: Tensor): Tensor =>
      g.op(k.layerNorm, { x, scale: weight(`${name}.weight`), b: weight(`${name}.bias`) }, { attrs: { axis: -1, epsilon: 1e-5 } }).y,
    transpose: (x: Tensor, rows: number, cols: number): Tensor =>
      g.op(k.transpose, { data: x.view({ shape: [rows, cols] }) }, { attrs: { perm: [1, 0] } }).transposed,
  };
}

/** What a compiled UNet is specialized to: latents `[in_channels, height, width]` (the pipeline's input, the noisy
 *  latents beside the image latents), the prediction's first `outputWidth` columns, the prompt's `tokens`, and
 *  the added `timeIds` `(width, height)`. */
export interface DreamLiteDenoiserShape {
  readonly height: number;
  readonly width: number;
  readonly outputWidth: number;
  readonly tokens: number;
  readonly timeIds: readonly [number, number];
}

/** A compiled UNet's key: calls with equal keys can run the same one. */
export const denoiserKey = (s: DreamLiteDenoiserShape): string => `${s.height}x${s.width}>${s.outputWidth} ${s.tokens} ${s.timeIds.join("x")}`;

/**
 * Compile the UNet for calls of one shape. `encode` takes the text encoder's states `[tokens, encoder_hid_dim]`
 * and computes what the following forwards read of them; each `forward` takes the latents and a timestep and
 * resolves to the prediction `[out_channels, height, outputWidth]`.
 */
export async function createDreamLiteDenoiser(gpu: KernelContext, c: DreamLiteUNetConfig, weights: Readonly<Record<string, KernelGpuTensor>>,
  { height, width, outputWidth, tokens, timeIds }: DreamLiteDenoiserShape) {
  // The timestep sinusoid is as wide as the first block, its embedding four times that.
  const timeChannels = c.block_out_channels[0]!, timeEmbedDim = 4 * timeChannels;
  if (!Number.isInteger(tokens) || tokens <= 0) throw new Error("DreamLiteUNetModel input shape mismatch");
  const k = await ops(), kvHeads = c.num_kv_heads;
  const levels = c.block_out_channels.length;
  const heads = perLevel(c.attention_head_dim, levels), layers = perLevel(c.transformer_layers_per_block, levels);
  const upLayers = c.reverse_transformer_layers_per_block ? [...c.reverse_transformer_layers_per_block] : [...layers].reverse();

  // The text states' projection, and from it each cross-attention's keys and values, depend on the
  // prompt alone: a graph of their own computes them once for a call's steps.
  const crossAttentions = Object.keys(weights).filter((name) => name.endsWith(".attn2.to_k.weight")).map((name) => name.slice(0, -".to_k.weight".length));
  const keysAndValues = await compileGraph({
    context: gpu, precomputeConstants: false, inputs: { prompt: { dtype: "float32", shape: [tokens, c.encoder_hid_dim] } },
  }, (g, inputs) => {
    const { linear, rms } = unetLayers(g, k, c, weights);
    const context = rms("encoder_hid_proj.1.weight", linear("encoder_hid_proj.0", inputs.prompt!, c.cross_attention_dim), c.cross_attention_dim);
    return Object.fromEntries(crossAttentions.flatMap((p) => {
      const headDim = weights[`${p}.norm_k.weight`]!.shape[0]!, kvWidth = kvHeads * headDim;
      const keys = rms(`${p}.norm_k.weight`, linear(`${p}.to_k`, context, kvWidth).view({ shape: [tokens * kvHeads, headDim] }), headDim);
      return [[`${p}.keys`, keys.view({ shape: [tokens, kvWidth] })], [`${p}.values`, linear(`${p}.to_v`, context, kvWidth)]];
    }));
  });
  const fail = (error: unknown): never => {
    keysAndValues.destroy();
    throw error;
  };

  const unet = await compileGraph({
    context: gpu, precomputeConstants: false,
    inputs: { sample: { dtype: "float32", shape: [c.in_channels, height, width] }, timestep: { dtype: "float32", shape: [1, timeChannels] } },
  }, (g, inputs) => {
    const { weight, linear, rms, conv, groupNorm, add, silu, layerNorm, transpose } = unetLayers(g, k, c, weights);

    // The timestep's embedding plus the output size's.
    const embedding = (name: string, sinusoid: Tensor | HostTensor) =>
      linear(`${name}.linear_2`, silu(linear(`${name}.linear_1`, sinusoid, timeEmbedDim)), timeEmbedDim);
    const timeIdsSinusoid = { data: timestepSinusoid(timeIds, c.addition_time_embed_dim, c.flip_sin_to_cos, c.freq_shift),
      shape: [1, c.projection_class_embeddings_input_dim] };
    const embSilu = silu(add(embedding("time_embedding", inputs.timestep!), embedding("add_embedding", timeIdsSinusoid)));

    const resnet = (p: string, x: Tensor, out: number): Tensor => {
      const inC = x.shape[0]!;
      let h = conv(`${p}.conv1.depthwise`, groupNorm(`${p}.norm1`, x, true), { depthwise: true });
      // The time embedding's projection is the pointwise convolution's bias. Its own bias is added
      // after, so the projection is a plain matrix-vector product.
      const time = add(linear(`${p}.time_emb_proj`, embSilu, 2 * out, { bias: null }), weight(`${p}.time_emb_proj.bias`));
      h = conv(`${p}.conv1.pointwise`, h, { bias: time.view({ shape: [2 * out] }) });
      h = conv(`${p}.conv2.pointwise`, conv(`${p}.conv2.depthwise`, groupNorm(`${p}.norm2`, h, true), { depthwise: true }));
      return add(inC === out ? x : conv(`${p}.conv_shortcut`, x), h);
    };

    const attention = (p: string, x: Tensor, count: number, selfAttention: boolean): Tensor => {
      const rows = x.shape[0]!, dim = x.shape[1]!, headDim = dim / count;
      const qT = rms(`${p}.norm_q.weight`, linear(`${p}.to_q`, x, dim).view({ shape: [rows * count, headDim] }), headDim).view({ shape: [rows, dim] });
      const [kT, vT] = selfAttention
        ? [rms(`${p}.norm_k.weight`, linear(`${p}.to_k`, x, kvHeads * headDim).view({ shape: [rows * kvHeads, headDim] }), headDim)
          .view({ shape: [rows, kvHeads * headDim] }), linear(`${p}.to_v`, x, kvHeads * headDim)]
        : [keysAndValues.outputs[`${p}.keys`]!, keysAndValues.outputs[`${p}.values`]!];
      return g.op(k.attention, { qT, kT, vT }, {
        args: { seq: rows, ...(!selfAttention && { keySeq: tokens }), qHeads: count, kvHeads, headDim, scale: 1 / Math.sqrt(headDim), causal: false },
        outputs: { outT: { dtype: "float32", shape: [rows, dim] } },
      }).outT;
    };

    /** `DreamLiteTransformer2DModel`: GroupNorm, token rows, `depth` blocks, back to `[C, H, W]`, plus the input. */
    const transformer = (p: string, x: Tensor, count: number, depth: number, selfAttention: boolean): Tensor => {
      const [C, H, W] = x.shape as [number, number, number], rows = H * W, inner = C * c.ff_mult;
      let hidden = linear(`${p}.proj_in`, transpose(groupNorm(`${p}.norm`, x, false, TRANSFORMER_NORM_EPS), C, rows), C);
      for (let i = 0; i < depth; ++i) {
        const b = `${p}.transformer_blocks.${i}`;
        const normed = layerNorm(`${b}.norm1`, hidden);
        hidden = selfAttention ? linear(`${b}.attn1.to_out.0`, attention(`${b}.attn1`, normed, count, true), C, { residual: hidden }) : normed;
        hidden = linear(`${b}.attn2.to_out.0`, attention(`${b}.attn2`, layerNorm(`${b}.norm2`, hidden), count, false), C, { residual: hidden });
        // GEGLU: the projection's first half times the exact GELU of its second half, multiplied as the second is stored.
        const ffIn = layerNorm(`${b}.norm3`, hidden);
        const proj = `${b}.ff.net.0.proj`, hiddenHalf = linear(proj, ffIn, inner, { bias: weight(`${proj}.bias.0`) });
        const gated = linear(proj, ffIn, inner, { first: inner, bias: weight(`${proj}.bias.1`), activation: "erf", factor: hiddenHalf });
        hidden = linear(`${b}.ff.net.2`, gated, C, { residual: hidden });
      }
      return add(transpose(linear(`${p}.proj_out`, hidden, C), rows, C).view({ shape: [C, H, W] }), x);
    };

    let x = conv("conv_in", inputs.sample!);
    const skips: Tensor[] = [x];
    c.down_block_types.forEach((type, level) => {
      const block = BLOCKS[type]!, out = c.block_out_channels[level]!;
      for (let i = 0; i < c.layers_per_block; ++i) {
        x = resnet(`down_blocks.${level}.resnets.${i}`, x, out);
        if (block.attention) x = transformer(`down_blocks.${level}.attentions.${i}`, x, heads[level]!, layers[level]!, block.selfAttention);
        skips.push(x);
      }
      if (level < levels - 1) skips.push(x = conv(`down_blocks.${level}.downsamplers.0.conv`, x, { stride: 2 }));
    });

    const deepest = c.block_out_channels[levels - 1]!;
    x = resnet("mid_block.resnets.0", x, deepest);
    for (let i = 0; i < c.num_mid_layers; ++i) {
      x = transformer(`mid_block.attentions.${i}`, x, heads[levels - 1]!, layers[levels - 1]!, true);
      x = resnet(`mid_block.resnets.${i + 1}`, x, deepest);
    }

    c.up_block_types.forEach((type, i) => {
      const block = BLOCKS[type]!, level = levels - 1 - i, out = c.block_out_channels[level]!;
      for (let j = 0; j <= c.layers_per_block; ++j) {
        const skip = skips.pop()!;
        x = resnet(`up_blocks.${i}.resnets.${j}`, g.op(k.concat, { inputs: [x, skip] }, { attrs: { axis: 0 } }).concat_result, out);
        if (block.attention) x = transformer(`up_blocks.${i}.attentions.${j}`, x, heads[level]!, upLayers[i]!, block.selfAttention);
      }
      if (level > 0) {
        // Nearest upsampling to the next skip's size (twice this one's, unless a downsampling rounded up), then a 3x3 convolution.
        const [, H, W] = skips.at(-1)!.shape as [number, number, number], [C, h, w] = x.shape as [number, number, number];
        const name = `up_blocks.${i}.upsamplers.0.conv`;
        if (H === 2 * h && W === 2 * w) {
          // Twice the size: each output parity is a 2x2 convolution of x (upsampleParityFilters), interleaved by DepthToSpace.
          const parities = [0, 1, 2, 3].map((p) => conv(name, x, { w: weight(`${name}.weight.${p}`), pads: [1 - (p >> 1), 1 - (p & 1), p >> 1, p & 1] }));
          const stacked = g.op(k.concat, { inputs: parities }, { attrs: { axis: 0 } }).concat_result;
          x = g.op(k.shuffle, { input: stacked.view({ shape: [1, 4 * C, h, w] }) }, { attrs: { blocksize: 2, mode: "DCR" } }).output.view({ shape: [C, H, W] });
        } else {
          const up = g.op(k.resize, { x: x.view({ shape: [1, C, h, w] }) }, {
            attrs: { mode: "nearest", coordinate_transformation_mode: "asymmetric", nearest_mode: "floor" }, outputs: { y: { shape: [1, C, H, W] } },
          }).y;
          x = conv(name, up.view({ shape: [C, H, W] }));
        }
      }
    });

    const out = conv("conv_out", groupNorm("conv_norm_out", x, true));
    const index = (value: number) => ({ data: Int32Array.of(value), shape: [1] });
    return { prediction: g.op(k.slice, { data: out, starts: index(0), ends: index(outputWidth), axes: index(2) }).output };
  }).catch(fail);
  return {
    async encode(prompt: Float32Array): Promise<void> {
      await keysAndValues.run({ prompt });
    },
    async forward(sample: Float32Array, timestep: number): Promise<Float32Array> {
      await unet.run({ sample, timestep: timestepSinusoid([timestep], timeChannels, c.flip_sin_to_cos, c.freq_shift) });
      return await unet.outputs.prediction.read() as Float32Array;
    },
    dispose(): void {
      unet.destroy();
      keysAndValues.destroy();
    },
  };
}

export type DreamLiteDenoiser = Awaited<ReturnType<typeof createDreamLiteDenoiser>>;
