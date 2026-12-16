import {
  FlowMatchEulerDiscreteScheduler,
  type FlowMatchEulerConfig,
} from "../../schedulers/scheduling_flow_match_euler_discrete.ts";

/** Diffusers' calculate_shift uses target latent tokens, before text tokens are appended. */
export function qwenImage21Shift(imageSeqLen: number, config: FlowMatchEulerConfig): number {
  const { base_image_seq_len: baseSeq, max_image_seq_len: maxSeq, base_shift: base, max_shift: max } = config;
  if (!(maxSeq > baseSeq)) throw new Error("max_image_seq_len must exceed base_image_seq_len");
  return base + (imageSeqLen - baseSeq) * (max - base) / (maxSeq - baseSeq);
}

/** The pipeline supplies linspace(1, 1 / steps, steps), then applies the scheduler's dynamic shift. */
export function makeQwenImage21Schedule(
  config: FlowMatchEulerConfig,
  imageSeqLen: number,
  numInferenceSteps: number,
  sigmas?: readonly number[],
  scheduler = new FlowMatchEulerDiscreteScheduler(config),
): FlowMatchEulerDiscreteScheduler {
  if (!Number.isInteger(numInferenceSteps) || numInferenceSteps <= 0) {
    throw new Error("num_inference_steps must be a positive integer");
  }
  const inputSigmas = sigmas ?? Array.from({ length: numInferenceSteps }, (_, i) =>
    numInferenceSteps === 1 ? 1 : 1 - i * (1 - 1 / numInferenceSteps) / (numInferenceSteps - 1));
  scheduler.setTimesteps({
    numInferenceSteps: inputSigmas.length,
    mu: qwenImage21Shift(imageSeqLen, config),
    sigmas: inputSigmas,
  });
  return scheduler;
}
