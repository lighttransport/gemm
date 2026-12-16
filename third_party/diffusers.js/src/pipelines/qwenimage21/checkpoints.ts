// Qwen-Image 2.1 uses the language model from Qwen3-VL-8B-Instruct.
// The first file of the first repository is the default.
const QWEN3_VL_8B_GGUF = [{
  repo: "unsloth/Qwen3-VL-8B-Instruct-GGUF",
  files: ["UD-Q4_K_XL", "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_M", "Q2_K", "UD-IQ3_XXS", "Q2_K_L", "UD-Q2_K_XL",
    "Q3_K_S", "Q3_K_M", "UD-Q3_K_XL", "IQ4_XS", "IQ4_NL", "Q4_0", "Q4_K_S", "Q4_K_M", "Q4_1", "Q5_K_S", "Q5_K_M",
    "UD-Q5_K_XL", "Q6_K", "UD-Q6_K_XL", "Q8_0", "UD-Q8_K_XL", "BF16"].map((quant) => `Qwen3-VL-8B-Instruct-${quant}.gguf`),
}, {
  repo: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
  files: ["Q4_K_M", "Q8_0", "F16"].map((quant) => `Qwen3VL-8B-Instruct-${quant}.gguf`),
}] as const;

// List the default denoiser first. F16 would expand to 28 GB of float32 weights.
const qwenImage21Quants = (prefix: string): [string, ...string[]] =>
  ["Q4_K_M", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_XL", "Q4_K_S", "Q5_K_S", "Q5_K_M", "Q6_K", "Q6_K_XL", "Q8_0"]
    .map((quant) => `${prefix}-${quant}.gguf`) as [string, ...string[]];

export const checkpoints = {
  "Qwen/Qwen-Image-2.1-Turbo": { kind: "pipeline", pipeline: "QwenImage21Pipeline" },
  "Qwen/Qwen-Image-2.1": { kind: "pipeline", pipeline: "QwenImage21Pipeline" },
  "unsloth/Qwen-Image-2.1-Turbo-GGUF": {
    kind: "pipeline", pipeline: "QwenImage21Pipeline", base: "Qwen/Qwen-Image-2.1-Turbo",
    gguf: qwenImage21Quants("qwen-image-2.1-turbo"), text_encoder_gguf: QWEN3_VL_8B_GGUF,
  },
  "unsloth/Qwen-Image-2.1-GGUF": {
    kind: "pipeline", pipeline: "QwenImage21Pipeline", base: "Qwen/Qwen-Image-2.1",
    gguf: qwenImage21Quants("qwen-image-2.1"), text_encoder_gguf: QWEN3_VL_8B_GGUF,
    // Turbo ships the same text encoder and processor, and the base VAE cast to BF16, so one
    // download serves both checkpoints. The scheduler and denoiser config stay the base's.
    components: { text_encoder: "Qwen/Qwen-Image-2.1-Turbo", vae: "Qwen/Qwen-Image-2.1-Turbo", processor: "Qwen/Qwen-Image-2.1-Turbo" },
  },
  "linoyts/Qwen-Image-2.1-DMD2-2steps": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["pytorch_lora_weights.safetensors", "pytorch_lora_weights_v1_5.safetensors"],
  },
  // One step at sigma 1, without guidance.
  "linoyts/Qwen-Image-2.1-DMD2-1step": {
    kind: "lora", pipeline: "QwenImage21Pipeline",
    weight_names: ["qwen21_1step_dual_critic.safetensors", "qwen21_1step_dual_critic_warmstart.safetensors"],
  },
  "madebyollin/taeqi2_1": { kind: "vae", pipeline: "QwenImage21Pipeline", weight_names: ["taeqi2_1.safetensors", "taeqi2_1_tinier.safetensors"] },
} as const;
