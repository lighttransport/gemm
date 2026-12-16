// Diffusers' `AceStepTransformer1DModel`: the ACE-Step DiT. The source latents and chunk mask
// (`context`) and the noisy latents are joined per frame, pairs of frames become tokens (a stride-2
// Conv1d, here a matmul over frame pairs), and each block runs AdaLN-modulated self-attention
// (sliding-window or full), cross-attention to the condition encoder's states, and a modulated
// SwiGLU MLP. The modulation comes from two timestep embeddings, of `t` and of `t - r` (zero at
// inference). A stride-2 ConvTranspose1d (a matmul, then the pairs back to frames) predicts the
// velocity. One graph serves a call's steps; activations are f32 and the BF16 matrices widen exactly.
import { compileGraph, type KernelContext, type KernelGpuTensor, type KernelSymbolicTensor } from "@huggingface/kernels";
import { uploadWeights } from "../../loaders/upload-weights.ts";
import { readComponentWeights, type ComponentWeightFiles } from "../../loaders/component-weights.ts";
import { aceStepLayers, aceStepOps, DIFFUSERS_ATTENTION, readBf16AsFloat32, rotaryTables, slidingWindowMask, type HostTensor, type Tensor } from "./ace-step-layers.ts";
import { aceStepLayerTypes } from "./ace-step-condition-encoder.ts";

/** `transformer/config.json`. */
export interface AceStepTransformerConfig {
  readonly hidden_size: number;
  readonly intermediate_size: number;
  readonly num_hidden_layers: number;
  readonly num_attention_heads: number;
  readonly num_key_value_heads: number;
  readonly head_dim: number;
  readonly in_channels: number;
  readonly audio_acoustic_hidden_dim: number;
  readonly patch_size: number;
  readonly rope_theta: number;
  readonly attention_bias: boolean;
  readonly rms_norm_eps: number;
  readonly sliding_window: number;
  readonly layer_types: readonly string[] | null;
  readonly encoder_hidden_size: number | null;
  readonly is_turbo: boolean;
  readonly model_version: string | null;
}

/** The timestep embedding's sinusoid width and the factor timesteps in [0, 1] are scaled by. */
const TIME_CHANNELS = 256;
const TIME_SCALE = 1000;

export function aceStepTransformerWeightShapes(c: AceStepTransformerConfig): Record<string, readonly number[]> {
  if (c.attention_bias) throw new Error("AceStepTransformer1DModel: attention biases are not supported");
  const d = c.hidden_size, hd = c.head_dim, q = c.num_attention_heads * hd, kv = c.num_key_value_heads * hd, inter = c.intermediate_size;
  const shapes: Record<string, readonly number[]> = {
    "scale_shift_table": [1, 2, d], "norm_out.weight": [d],
    "condition_embedder.weight": [d, c.encoder_hidden_size ?? d], "condition_embedder.bias": [d],
    "proj_in_conv.weight": [d, c.in_channels, c.patch_size], "proj_in_conv.bias": [d],
    "proj_out_conv.weight": [d, c.audio_acoustic_hidden_dim, c.patch_size], "proj_out_conv.bias": [c.audio_acoustic_hidden_dim],
  };
  for (const t of ["time_embed", "time_embed_r"]) {
    Object.assign(shapes, {
      [`${t}.linear_1.weight`]: [d, TIME_CHANNELS], [`${t}.linear_1.bias`]: [d], [`${t}.linear_2.weight`]: [d, d], [`${t}.linear_2.bias`]: [d],
      [`${t}.time_proj.weight`]: [6 * d, d], [`${t}.time_proj.bias`]: [6 * d],
    });
  }
  for (let i = 0; i < c.num_hidden_layers; ++i) {
    const p = `layers.${i}`;
    Object.assign(shapes, { [`${p}.self_attn_norm.weight`]: [d], [`${p}.cross_attn_norm.weight`]: [d], [`${p}.mlp_norm.weight`]: [d],
      [`${p}.scale_shift_table`]: [1, 6, d] });
    for (const a of ["self_attn", "cross_attn"]) {
      Object.assign(shapes, {
        [`${p}.${a}.to_q.weight`]: [q, d], [`${p}.${a}.to_k.weight`]: [kv, d], [`${p}.${a}.to_v.weight`]: [kv, d],
        [`${p}.${a}.to_out.0.weight`]: [d, q], [`${p}.${a}.norm_q.weight`]: [hd], [`${p}.${a}.norm_k.weight`]: [hd],
      });
    }
    Object.assign(shapes, { [`${p}.mlp.gate_proj.weight`]: [inter, d], [`${p}.mlp.up_proj.weight`]: [inter, d], [`${p}.mlp.down_proj.weight`]: [d, inter] });
  }
  return shapes;
}

/** The patch convolutions, rearranged on the host. */
const PATCH_CONVS = ["proj_in_conv.weight", "proj_out_conv.weight", "proj_out_conv.bias"];

/** Upload the denoiser: the matrices as BF16 words, norms, biases and tables widened to f32. The
 *  patch convolutions become f32 matrices over a pair of frames: `proj_in` `[hidden, patch * in_channels]`
 *  reads `(frame, channel)`, `proj_out` `[patch * out, hidden]` writes `(frame, channel)`. */
export function loadAceStepTransformer(context: KernelContext, files: ComponentWeightFiles,
  c: AceStepTransformerConfig): Promise<Record<string, KernelGpuTensor>> {
  const all = aceStepTransformerWeightShapes(c);
  const shapes = Object.fromEntries(Object.entries(all).filter(([name]) => !PATCH_CONVS.includes(name)));
  const d = c.hidden_size, p = c.patch_size, inC = c.in_channels, outC = c.audio_acoustic_hidden_dim;
  return readComponentWeights(files, "transformer", async (source) => {
    const weights = await uploadWeights(context, source, shapes, {
      convert: (name) => name.endsWith(".weight") && shapes[name]!.length === 2 ? undefined : "float32",
    });
    try {
      const [input, output, bias] = await Promise.all(PATCH_CONVS.map((name) => readBf16AsFloat32(source, name, all[name]!)));
      // Conv1d `[hidden, channel, frame]`; ConvTranspose1d `[hidden, channel, frame]`.
      const inMatrix = new Float32Array(input!.length), outMatrix = new Float32Array(output!.length), outBias = new Float32Array(p * outC);
      for (let o = 0; o < d; ++o) {
        for (let ch = 0; ch < inC; ++ch) for (let f = 0; f < p; ++f) inMatrix[(o * p + f) * inC + ch] = input![(o * inC + ch) * p + f]!;
        for (let ch = 0; ch < outC; ++ch) for (let f = 0; f < p; ++f) outMatrix[(f * outC + ch) * d + o] = output![(o * outC + ch) * p + f]!;
      }
      for (let f = 0; f < p; ++f) outBias.set(bias!, f * outC);
      const { "proj_in_conv.bias": inBias, ...rest } = weights;
      return {
        ...rest, "proj_in.bias": inBias!,
        "proj_in.weight": context.constant({ data: inMatrix, shape: [d, p * inC] }),
        "proj_out.weight": context.constant({ data: outMatrix, shape: [p * outC, d] }),
        "proj_out.bias": context.constant({ data: outBias, shape: [p * outC] }),
      };
    } catch (error) {
      for (const tensor of Object.values(weights)) tensor.destroy();
      throw error;
    }
  });
}

/** Diffusers' `Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)` of `t * 1000`, rounded
 *  as torch computes it in float32: `[cos, sin]` of the scaled time over 128 frequencies. */
export function aceStepTimestepSinusoid(t: number): Float32Array {
  const f = Math.fround, half = TIME_CHANNELS / 2, out = new Float32Array(TIME_CHANNELS);
  const scaled = f(f(t) * TIME_SCALE), base = f(-Math.log(10000));
  for (let j = 0; j < half; ++j) {
    const angle = f(scaled * f(Math.exp(f(f(base * j) / half))));
    out[j] = Math.cos(angle);
    out[half + j] = Math.sin(angle);
  }
  return out;
}

/**
 * Compile the denoiser for one call: `frames` latent frames, `context` the source latents and chunk mask
 * `[frames, in_channels - out]`, `encoder` the condition encoder's states `[tokens, encoder_hidden_size]`.
 * Each `forward` takes the noisy latents `[frames, out]` and a timestep in [0, 1] and resolves to the
 * predicted velocity `[frames, out]`.
 */
export async function createAceStepDenoiser(gpu: KernelContext, c: AceStepTransformerConfig, weights: Readonly<Record<string, KernelGpuTensor>>,
  frames: number, context: Float32Array, encoder: Float32Array) {
  const d = c.hidden_size, p = c.patch_size, out = c.audio_acoustic_hidden_dim, contextDim = c.in_channels - out;
  const encoderDim = c.encoder_hidden_size ?? d, tokens = Math.ceil(frames / p), encoderSeq = encoder.length / encoderDim;
  if (contextDim <= 0 || context.length !== frames * contextDim || !Number.isInteger(encoderSeq) || encoderSeq <= 0) {
    throw new Error("AceStepTransformer1DModel input shape mismatch");
  }
  const types = aceStepLayerTypes(c.num_hidden_layers, c.layer_types);
  const k = await aceStepOps();
  const rope = rotaryTables(tokens, c.head_dim, c.rope_theta), mask = slidingWindowMask(tokens, c.sliding_window);
  const one = { data: Float32Array.of(1), shape: [1] };
  const graph = await compileGraph({
    context: gpu, precomputeConstants: false,
    inputs: { latents: { dtype: "float32", shape: [frames, out] }, timestep: { dtype: "float32", shape: [1, TIME_CHANNELS] } },
  }, (g, inputs) => {
    const layers = aceStepLayers(g, k, weights, c);
    const { linear, norm, silu, add, mul } = layers;
    const row = (table: KernelSymbolicTensor, index: number) => table.view({ shape: [d], elementOffset: index * d });
    /** `x * (1 + scale) + shift` for rows of a `[n, d]` table. */
    const modulate = (x: Tensor, table: KernelSymbolicTensor, shift: number, scale: number) => add(mul(x, add(row(table, scale), one)), row(table, shift));
    const embed = (name: string, sinusoid: Tensor | HostTensor) => {
      const temb = linear(`${name}.linear_2`, silu(linear(`${name}.linear_1`, sinusoid, d, { bias: true })), d, { bias: true });
      return { temb, projection: linear(`${name}.time_proj`, silu(temb), 6 * d, { bias: true }) };
    };
    // Dual timesteps: `t`, and `t - r`, which is zero.
    const t = embed("time_embed", inputs.timestep!), r = embed("time_embed_r", { data: aceStepTimestepSinusoid(0), shape: [1, TIME_CHANNELS] });
    const temb = add(t.temb, r.temb), projection = add(t.projection, r.projection).view({ shape: [6, d] });

    // (context, latents) per frame, zero-padded to whole patches, then a patch per token.
    let joined: Tensor = g.op(k.concat, { inputs: [{ data: context, shape: [frames, contextDim] }, inputs.latents!] }, { attrs: { axis: 1 } }).concat_result;
    if (tokens * p > frames) {
      joined = g.op(k.concat, { inputs: [joined, { data: new Float32Array((tokens * p - frames) * c.in_channels), shape: [tokens * p - frames, c.in_channels] }] },
        { attrs: { axis: 0 } }).concat_result;
    }
    let hidden = linear("proj_in", joined.view({ shape: [tokens, p * c.in_channels] }), d, { bias: true });
    const conditions = linear("condition_embedder", { data: encoder, shape: [encoderSeq, encoderDim] }, d, { bias: true });
    for (let i = 0; i < c.num_hidden_layers; ++i) {
      const prefix = `layers.${i}`;
      const table = add(layers.weight(`${prefix}.scale_shift_table`).view({ shape: [6, d] }), projection);
      const attn = layers.selfAttention(`${prefix}.self_attn`, DIFFUSERS_ATTENTION, modulate(norm(`${prefix}.self_attn_norm.weight`, hidden, tokens, d), table, 0, 1),
        d, rope, types[i] === "sliding_attention" ? { mask } : {});
      hidden = add(hidden, mul(attn, row(table, 2)));
      hidden = add(hidden, layers.crossAttention(`${prefix}.cross_attn`, DIFFUSERS_ATTENTION, norm(`${prefix}.cross_attn_norm.weight`, hidden, tokens, d), conditions, d));
      const ff = layers.mlp(`${prefix}.mlp`, modulate(norm(`${prefix}.mlp_norm.weight`, hidden, tokens, d), table, 3, 4), d, c.intermediate_size);
      hidden = add(hidden, mul(ff, row(table, 5)));
    }
    const head = add(layers.weight("scale_shift_table").view({ shape: [2, d] }), temb);
    const velocity = linear("proj_out", modulate(norm("norm_out.weight", hidden, tokens, d), head, 0, 1), p * out, { bias: true });
    return { velocity: velocity.view({ shape: [frames, out] }) };
  });
  return {
    async forward(latents: Float32Array, timestep: number): Promise<Float32Array> {
      await graph.run({ latents, timestep: aceStepTimestepSinusoid(timestep) });
      return await graph.outputs.velocity.read() as Float32Array;
    },
    dispose(): void { graph.destroy(); },
  };
}
