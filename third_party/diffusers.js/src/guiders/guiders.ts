/** Diffusers' `ClassifierFreeGuidance`, the guider of the modular pipelines that guide (Qwen-Image 2.1,
 *  Wan 2.1): each step also predicts without the prompt (on `negative_prompt`, default `""`) and
 *  takes `uncond + guidance_scale * (cond - uncond)`. Guidance is off at `guidance_scale` 1. */
export class ClassifierFreeGuidance {
  guidance_scale: number;

  constructor({ guidance_scale = 7.5 }: { guidance_scale?: number } = {}) {
    this.guidance_scale = guidance_scale;
  }
}

/** The scale a call guides with: 1 (no guidance) without a guider. Diffusers would also extrapolate
 *  away from the prompt below 1, which these pipelines do not run. */
export function guidanceScale(guider: ClassifierFreeGuidance | null): number {
  const scale = guider?.guidance_scale ?? 1;
  if (!(scale >= 1 && Number.isFinite(scale))) throw new Error("guider.guidance_scale must be a finite number of at least 1");
  return scale;
}
