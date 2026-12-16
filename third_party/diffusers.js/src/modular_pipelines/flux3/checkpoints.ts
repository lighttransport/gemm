export const checkpoints = {
  "unsloth/flux-3-image-klein-GGUF": {
    kind: "pipeline", pipeline: "Flux3DistilledModularPipeline", base: "unsloth/flux-3-image-klein",
    gguf: [
      "flux-3-image-klein-UD-Q4_K_XL.gguf", "flux-3-image-klein-UD-Q2_K_XL.gguf", "flux-3-image-klein-Q3_K_M.gguf",
      "flux-3-image-klein-UD-Q3_K_XL.gguf", "flux-3-image-klein-Q4_K_M.gguf", "flux-3-image-klein-Q5_K_M.gguf",
      "flux-3-image-klein-UD-Q5_K_XL.gguf", "flux-3-image-klein-Q6_K.gguf", "flux-3-image-klein-Q8_0.gguf",
      "flux-3-image-klein-BF16.gguf",
    ],
  },
  // Supply a GGUF denoiser with `update_components({ transformer })` for the base checkpoints: the
  // ungated copy, which the GGUF repo uses, and Black Forest Labs' gated original (the same files),
  // which needs a `token`.
  "unsloth/flux-3-image-klein": { kind: "pipeline", pipeline: "Flux3DistilledModularPipeline" },
  "black-forest-labs/flux-3-image-klein": { kind: "pipeline", pipeline: "Flux3DistilledModularPipeline" },
} as const;
