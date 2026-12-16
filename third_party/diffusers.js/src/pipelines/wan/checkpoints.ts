export const checkpoints = {
  "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": {
    kind: "pipeline", pipeline: "WanPipeline",
    // The FP16 variant (2.8 GB) of main's F32 denoiser (5.7 GB).
    transformer: { revision: "dd9313515fdad8a9fcef162db68309090805ed30", variant: "fp16" },
    // The snapshot's own UMT5-XXL encoder is 22.7 GB of F32: city96's quantizations, their recommended one first.
    text_encoder_gguf: [{ repo: "city96/umt5-xxl-encoder-gguf",
      files: ["Q5_K_M", "Q3_K_S", "Q3_K_M", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q6_K", "Q8_0"].map((quant) => `umt5-xxl-encoder-${quant}.gguf`) }],
  },
  // Kijai's rank-32 extraction of CausVid's bidirectional Wan 2.1 T2V 1.3B checkpoint: 4 steps without
  // guidance. CausVid's weights are licensed for non-commercial use (CC BY-NC 4.0 in the file's metadata,
  // CC BY-NC-SA 4.0 in its repo). The repo collects many files and moves on, so the revision is pinned.
  "Kijai/WanVideo_comfy": {
    kind: "lora", pipeline: "WanPipeline", weight_names: ["Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"],
    revision: "8260d429d19fd7a72304cad059160b95d843913f",
  },
} as const;
