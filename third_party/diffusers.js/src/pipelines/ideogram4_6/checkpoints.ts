export const checkpoints = {
  // The bitsandbytes NF4 quantization of the denoiser and text encoder, which a browser can hold.
  "ideogram-ai/Ideogram-4.6-dev-nf4": { kind: "pipeline", pipeline: "Ideogram46Pipeline" },
  // Two steps of the pipeline's own schedule, without guidance.
  "linoyts/Ideogram-4.6-dev-DMD2-2steps": { kind: "lora", pipeline: "Ideogram46Pipeline", weight_names: ["pytorch_lora_weights.safetensors"] },
} as const;
