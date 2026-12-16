/** ACE-Step text-to-music, with the API of Diffusers' `AceStepPipeline`. */
import type { Tokenizer } from "@huggingface/tokenizers";
import { denoise, type DenoisingOptions } from "../callable.ts";
import { StreamedPipeline, type StreamedLoadOptions } from "../streamed-pipeline.ts";
import { resolveGenerator, type Generator } from "../../utils/generator.ts";
import { RawAudio } from "../../utils/raw-audio.ts";
import { loadComponents, readPipelineSnapshot } from "../../loaders/hub.ts";
import { checkStreamedPipelineAvailability, type PipelineAvailability } from "../availability.ts";
import { FlowMatchEulerDiscreteScheduler } from "../../schedulers/scheduling_flow_match_euler_discrete.ts";
import { encodeQwen3, loadQwen3, readQwen3Embeddings } from "../../models/ace_step/qwen3-text-encoder.ts";
import { encodeAceStepConditions, loadAceStepConditionEncoder, readAceStepSilenceLatent } from "../../models/ace_step/ace-step-condition-encoder.ts";
import { createAceStepDenoiser, loadAceStepTransformer } from "../../models/ace_step/ace-step-transformer.ts";
import { decodeOobleck, loadAutoencoderOobleckDecoder, oobleckHopLength } from "../../models/ace_step/autoencoder-oobleck.ts";
import { AceStepTransformer1DModel, AceStepConditionEncoder, Qwen3Model, AutoencoderOobleck } from "../../models/ace_step/ace-step-components.ts";

/** Diffusers' `SFT_GEN_PROMPT`, the text-to-music instruction, and the lyrics' format. */
const promptText = (instruction: string, caption: string, metas: string) =>
  `# Instruction\n${instruction}\n\n# Caption\n${caption}\n\n# Metas\n${metas}<|endoftext|>\n`;
const lyricsText = (language: string, lyrics: string) => `# Languages\n${language}\n\n# Lyric\n${lyrics}<|endoftext|>`;
const TEXT2MUSIC_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:";
/** Seconds of the checkpoint's encoded silence that stand in for the reference audio. */
const TIMBRE_SECONDS = 30;
/** -1 dBFS, the peak Diffusers scales its audio to. */
const TARGET_PEAK = 10 ** (-1 / 20);

/** The keyword arguments of Diffusers' `AceStepPipeline.__call__` that this pipeline takes. */
export interface AceStepPipelineCallOptions extends DenoisingOptions<AceStepPipeline> {
  /** What the music sounds like: style, genre, instruments. */
  prompt: string;
  /** Default `""`; section tags such as `[Verse]` and `[Chorus]` structure it. */
  lyrics?: string;
  /** Seconds of audio; default 60, as is any duration that is not positive. */
  audio_duration?: number;
  /** The lyrics' language code; default `"en"`. */
  vocal_language?: string;
  /** Default 8. */
  num_inference_steps?: number;
  /** Default 7; must not be negative. Ignored: the turbo checkpoints are guidance-distilled. */
  guidance_scale?: number;
  /** The schedule's shift; default 3. */
  shift?: number;
  generator?: Generator;
  /** `[latent frames, 64]` noise, overriding the generator's; 25 latent frames a second. */
  latents?: Float32Array;
  /** `"pt"` (default) returns audio; `"latent"` the final latents. */
  output_type?: "pt" | "latent";
  /** The prompt's instruction; default text-to-music's. A colon is appended when it lacks one. */
  instruction?: string;
  /** Default 256 and 2048: the prompt's and the lyrics' tokens are truncated to them. */
  max_text_length?: number;
  max_lyric_length?: number;
  /** The metadata the prompt states; `"N/A"` when left out. */
  bpm?: number;
  keyscale?: string;
  timesignature?: string;
  /** Only `"text2music"` in this release. */
  task_type?: "text2music";
  /** A schedule in [0, 1] to use instead of `num_inference_steps` and `shift`'s. */
  timesteps?: readonly number[];
}

/** Diffusers' `AudioPipelineOutput`: `audios[0]` is the generated audio. */
export interface AudioPipelineOutput<TAudios = RawAudio[]> {
  audios: TAudios;
}

/** How a call's output is typed: latents for `output_type: "latent"`, audio otherwise. */
export interface AceStepPipeline {
  (options: AceStepPipelineCallOptions & { output_type: "latent" }): Promise<AudioPipelineOutput<Float32Array>>;
  (options: AceStepPipelineCallOptions & { output_type?: "pt" }): Promise<AudioPipelineOutput>;
}

/** The schedule Diffusers' `_get_timestep_schedule` computes in float32: `linspace(1, 0, steps + 1)`
 *  as torch fills it from both ends, shifted by `shift * t / (1 + (shift - 1) * t)`, without the final 0. */
function timestepSchedule(steps: number, shift: number): number[] {
  const f = Math.fround, step = f(-1 / steps), schedule: number[] = [];
  for (let i = 0; i < steps; ++i) {
    const t = i < Math.floor((steps + 1) / 2) ? f(1 + f(step * i)) : f(-f(step * (steps - i)));
    schedule.push(shift === 1 ? t : f(f(f(shift) * t) / f(1 + f(f(shift - 1) * t))));
  }
  return schedule;
}

type AceStepComponents = Pick<AceStepPipeline, "transformer" | "condition_encoder" | "text_encoder" | "vae" | "scheduler">;

/**
 * Diffusers' `AceStepPipeline`, for text-to-music:
 *
 *   const pipe = await AceStepPipeline.from_pretrained("ACE-Music/acestep-v15-xl-turbo-diffusers");
 *   const { audios } = await pipe({ prompt, lyrics, audio_duration: 30, generator: new Generator().manual_seed(42) });
 *   await audios[0].save("song.wav");
 *
 * Each component's weights stream onto the GPU the first time a call needs them and stay there;
 * see `enable_model_cpu_offload`.
 */
export class AceStepPipeline extends StreamedPipeline<[AceStepPipelineCallOptions], Promise<AudioPipelineOutput<RawAudio[] | Float32Array>>, "text_encoder" | "condition_encoder" | "transformer" | "vae"> {
  readonly transformer: AceStepTransformer1DModel;
  readonly condition_encoder: AceStepConditionEncoder;
  readonly text_encoder: Qwen3Model;
  readonly vae: AutoencoderOobleck;
  readonly tokenizer: Tokenizer;
  scheduler: FlowMatchEulerDiscreteScheduler;

  readonly #text = this.component("text_encoder", (context, reads) =>
    loadQwen3(context, { ...this.text_encoder.source, reads }, this.text_encoder.config));
  readonly #condition = this.component("condition_encoder", async (context, reads) => {
    const { source, config } = this.condition_encoder;
    const files = { ...source, reads };
    const weights = await loadAceStepConditionEncoder(context, files, config);
    return { weights, silence: await readAceStepSilenceLatent(files, config) };
  });
  readonly #transformer = this.component("transformer", (context, reads) =>
    loadAceStepTransformer(context, { ...this.transformer.source, reads }, this.transformer.config));
  readonly #vae = this.component("vae", (context, reads) =>
    loadAutoencoderOobleckDecoder(context, { ...this.vae.source, reads }, this.vae.config));

  private constructor(components: AceStepComponents & { tokenizer: Tokenizer }, load: StreamedLoadOptions) {
    super(load);
    const t = components.transformer.config, c = components.condition_encoder.config, latent = t.audio_acoustic_hidden_dim;
    if (!t.is_turbo && t.model_version !== "turbo") throw new Error("AceStepPipeline supports only the guidance-distilled (turbo) checkpoints");
    if (t.in_channels !== 3 * latent || c.timbre_hidden_dim !== latent || components.vae.config.decoder_input_channels !== latent
      || (t.encoder_hidden_size ?? t.hidden_size) !== c.hidden_size || c.text_hidden_dim !== components.text_encoder.config.hidden_size) {
      throw new Error("ACE-Step component configurations do not match");
    }
    this.transformer = components.transformer;
    this.condition_encoder = components.condition_encoder;
    this.text_encoder = components.text_encoder;
    this.vae = components.vae;
    this.tokenizer = components.tokenizer;
    this.scheduler = components.scheduler;
  }

  /** Check checkpoint support and WebGPU availability without fetching weights. */
  static checkAvailability(pretrained_model_name_or_path: string, options: { revision?: string } = {}): Promise<PipelineAvailability> {
    return checkStreamedPipelineAvailability(pretrained_model_name_or_path, "AceStepPipeline", options);
  }

  /**
   * Load a supported Hub repository or snapshot URL. Supplied components replace
   * their counterparts in the snapshot. Weights stream during generation, when
   * `progress_callback` reports loading progress and `signal` can cancel reads.
   */
  static async from_pretrained(pretrained_model_name_or_path: string, options: StreamedLoadOptions & Partial<AceStepComponents> = {}): Promise<AceStepPipeline> {
    const { root, readTokenizer, readSchedulerConfig } = await readPipelineSnapshot(pretrained_model_name_or_path, "AceStepPipeline", options);
    const components = await loadComponents({
      transformer: options.transformer ?? AceStepTransformer1DModel.from_pretrained(root),
      condition_encoder: options.condition_encoder ?? AceStepConditionEncoder.from_pretrained(root),
      text_encoder: options.text_encoder ?? Qwen3Model.from_pretrained(root),
      vae: options.vae ?? AutoencoderOobleck.from_pretrained(root),
      tokenizer: readTokenizer(),
      scheduler: options.scheduler ?? readSchedulerConfig().then(FlowMatchEulerDiscreteScheduler.from_config),
    }, options.signal);
    return new AceStepPipeline(components, options).attach();
  }

  /** The output's sampling rate, from the VAE's config. */
  get sample_rate(): number { return this.vae.config.sampling_rate; }

  /** Latent frames per second of audio. */
  get latents_per_second(): number { return this.sample_rate / oobleckHopLength(this.vae.config); }

  async #tokenize(text: string, maxLength: number): Promise<Uint32Array> {
    return Uint32Array.from((await this.tokenizer.encode(text)).ids.slice(0, maxLength));
  }

  async _call(options: AceStepPipelineCallOptions): Promise<AudioPipelineOutput<RawAudio[] | Float32Array>> {
    const { prompt, lyrics = "", vocal_language = "en", num_inference_steps = 8, guidance_scale = 7, shift = 3, latents: inputLatents,
      output_type = "pt", instruction = TEXT2MUSIC_INSTRUCTION, max_text_length = 256, max_lyric_length = 2048, bpm, keyscale, timesignature,
      task_type = "text2music", timesteps, signal } = options;
    signal?.throwIfAborted();
    for (const name of ["src_audio", "reference_audio", "audio_codes"]) {
      if ((options as unknown as Record<string, unknown>)[name] != null) throw new Error(`${name} is not supported yet: this release generates from text only`);
    }
    if (task_type !== "text2music") throw new Error(`task_type ${JSON.stringify(task_type)} is not supported yet: this release supports "text2music"`);
    if (!Number.isInteger(num_inference_steps) || num_inference_steps < 1) throw new Error(`num_inference_steps must be >= 1, got ${num_inference_steps}`);
    if (!(guidance_scale >= 0) || !Number.isFinite(guidance_scale)) throw new Error(`guidance_scale must be >= 0, got ${guidance_scale}`);
    if (!(shift > 0) || !Number.isFinite(shift)) throw new Error(`shift must be > 0, got ${shift}`);
    for (const [name, value] of Object.entries({ max_text_length, max_lyric_length })) {
      if (!Number.isInteger(value) || value <= 0) throw new Error(`${name} must be a positive integer`);
    }
    if (bpm !== undefined && !Number.isInteger(bpm)) throw new Error("bpm must be an integer");
    if (timesteps !== undefined && (timesteps.length === 0 || timesteps.some((t) => !Number.isFinite(t)))) throw new Error("timesteps must be a non-empty list of numbers");
    const given = options.audio_duration ?? 60;
    if (!Number.isFinite(given)) throw new Error("audio_duration must be a finite number");
    const duration = given > 0 ? given : 60;
    const t = this.transformer.config, latent = t.audio_acoustic_hidden_dim;
    const frames = Math.ceil(duration * this.latents_per_second), count = frames * latent;
    if (inputLatents && inputLatents.length !== count) {
      throw new Error(`latents must hold ${frames} x ${latent} values`);
    }

    this.stage(options, "text_encoder");
    const metas = `- bpm: ${bpm !== undefined && bpm > 0 ? bpm : "N/A"}\n- timesignature: ${timesignature?.trim() ? timesignature : "N/A"}\n`
      + `- keyscale: ${keyscale?.trim() ? keyscale : "N/A"}\n- duration: ${Math.trunc(duration)} seconds\n`;
    const [textIds, lyricIds] = await Promise.all([
      this.#tokenize(promptText(instruction.endsWith(":") ? instruction : `${instruction}:`, prompt, metas), max_text_length),
      this.#tokenize(lyricsText(vocal_language, lyrics), max_lyric_length),
    ]);
    const textConfig = this.text_encoder.config;
    const [textEmbeddings, lyricEmbeddings] = await readQwen3Embeddings(
      { ...this.text_encoder.source, signal: this.loadSignal }, textConfig, [textIds, lyricIds]);
    const textStates = await this.#text.run((weights, context) => encodeQwen3(context, textConfig, weights, textEmbeddings!));

    this.stage(options, "condition_encoder");
    const { encoderStates, silence } = await this.#condition.run(async ({ weights, silence }, context) => {
      const timbre = Math.min(Math.ceil(TIMBRE_SECONDS * this.latents_per_second), silence.length / latent);
      const encoderStates = await encodeAceStepConditions(context, this.condition_encoder.config, weights,
        textStates, lyricEmbeddings!, silence.subarray(0, timbre * latent));
      return { encoderStates, silence };
    });

    // Text-to-music's context: the silence as the source latents (repeated when the clip is longer),
    // and a chunk mask of ones, side by side per frame.
    const contextLatents = new Float32Array(frames * 2 * latent), silenceFrames = silence.length / latent;
    for (let frame = 0; frame < frames; ++frame) {
      const from = (frame % silenceFrames) * latent;
      contextLatents.set(silence.subarray(from, from + latent), frame * 2 * latent);
      contextLatents.fill(1, (frame * 2 + 1) * latent, (frame + 1) * 2 * latent);
    }
    // As in Diffusers, the call sets its schedule on `pipe.scheduler`, where a step callback reads it.
    const schedule = this.scheduler;
    schedule.setTimesteps({ sigmas: timesteps ? Float32Array.from(timesteps) : timestepSchedule(num_inference_steps, shift) });
    const noise = inputLatents ? Float32Array.from(inputLatents) : resolveGenerator(options.generator).randn(count);

    this.stage(options, "transformer");
    const latents = await this.#transformer.run(async (weights, context) => {
      const model = await createAceStepDenoiser(context, t, weights, frames, contextLatents, encoderStates);
      try {
        return await denoise(this, options, schedule, noise, (sample, timestep) => model.forward(sample, timestep));
      } finally {
        model.dispose();
      }
    });
    if (output_type === "latent") return { audios: latents };

    this.stage(options, "vae");
    const channels = await this.#vae.run((weights, context) => decodeOobleck(context, this.vae.config, weights, latents));
    // As Diffusers does in float32: a peak above 1 is divided out, then the peak is scaled to -1 dBFS.
    const peakOf = () => channels.reduce((peak, channel) => channel.reduce((max, x) => Math.max(max, Math.abs(x)), peak), 0);
    const peak = peakOf();
    if (peak > 1) for (const channel of channels) for (let i = 0; i < channel.length; ++i) channel[i] = channel[i]! / peak;
    const gain = Math.fround(Math.fround(TARGET_PEAK) / Math.max(peakOf(), Math.fround(1e-6)));
    const samples = channels[0]!.length, audio = new Float32Array(samples * channels.length);
    for (let i = 0; i < samples; ++i) for (let ch = 0; ch < channels.length; ++ch) audio[i * channels.length + ch] = channels[ch]![i]! * gain;
    return { audios: [new RawAudio(audio, this.sample_rate, channels.length)] };
  }
}
