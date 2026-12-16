export const checkpoints = {
  "kandinskylab/Kandinsky-ImageSR-2.0-Diffusers": { kind: "pipeline", pipeline: "KandinskyImageSRModularPipeline" },
  "kandinskylab/Kandinsky-ImageSR-2.0-GGUF": {
    kind: "pipeline", pipeline: "KandinskyImageSRModularPipeline", base: "kandinskylab/Kandinsky-ImageSR-2.0-Diffusers",
    gguf: ["Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"],
  },
} as const;
