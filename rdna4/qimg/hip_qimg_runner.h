/*
 * hip_qimg_runner.h - HIP/ROCm Qwen-Image text-to-image runner (RDNA4)
 *
 * Uses HIPRTC to compile HIP C kernels at runtime (no hipcc needed).
 * F32 weights on GPU, F32 compute. Targets RDNA4 (gfx1200/gfx1201).
 *
 * Port of cuda_qimg_runner.h for AMD ROCm/HIP.
 *
 * Processes the 60-block MMDiT by loading one block at a time
 * (dequant FP8→F32 on CPU, upload, compute, free) to fit within 16GB VRAM.
 *
 * Pipeline:
 *   1. Text encoder (CPU) → hidden states [N_txt, 3584]
 *   2. MMDiT denoising (GPU) × N_steps → latent [16, H/8, W/8]
 *   3. VAE decoder (GPU) → RGB image [3, H, W]
 *
 * Usage:
 *   hip_qimg_runner *r = hip_qimg_init(0, 1);
 *   hip_qimg_load_dit(r, "qwen_image_fp8_e4m3fn.safetensors");
 *   hip_qimg_load_vae(r, "qwen_image_vae.safetensors");
 *   hip_qimg_dit_step(r, img_tok, n_img, txt_tok, n_txt, t, out);
 *   hip_qimg_free(r);
 *
 * SPDX-License-Identifier: MIT
 * Copyright 2025 - Present, Light Transport Entertainment Inc.
 */
#ifndef HIP_QIMG_RUNNER_H
#define HIP_QIMG_RUNNER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hip_qimg_runner hip_qimg_runner;

hip_qimg_runner *hip_qimg_init(int device_id, int verbose);
/* Active HIP device marketing name into dst (proves GPU targeting). 0 on success. */
int  hip_qimg_device_name(const hip_qimg_runner *r, char *dst, size_t cap);
int  hip_qimg_load_dit(hip_qimg_runner *r, const char *safetensors_path);
/* Load an offline-converted "logical" Nunchaku/SVDQuant INT4 DiT (W4A16, all blocks resident). */
int  hip_qimg_load_dit_int4(hip_qimg_runner *r, const char *safetensors_path);
/* Deterministic on-GPU gate: dequant block-0 attn.to_q and compare to the host oracle. Requires the INT4 DiT loaded. */
int  hip_qimg_test_int4_dequant(hip_qimg_runner *r);
/* Dense BF16 DiT from a diffusers transformer/ directory (all shards); weights in pinned host RAM, blocks
 * resident up to QIMG_DIT_VRAM_MB and streamed (double-buffered) beyond it. Requires QIMG_HOST_MOD=1. */
int  hip_qimg_load_dit_bf16(hip_qimg_runner *r, const char *transformer_dir);
/* Same streaming for a diffusion GGUF (Q4_K/Q5_K/Q6_K/Q8_0 linears dequantized to BF16 per GEMM). */
int  hip_qimg_load_dit_gguf(hip_qimg_runner *r, const char *gguf_path);
int  hip_qimg_load_vae(hip_qimg_runner *r, const char *safetensors_path);
/* Free resident DiT weights to reclaim VRAM before VAE (int4 DiT is 14 GB). DiT unusable after. */
void hip_qimg_unload_dit(hip_qimg_runner *r);
void hip_qimg_free(hip_qimg_runner *r);

/* Run single DiT denoising step on GPU.
 *   img_tokens: [n_img, 64] patchified latent (CPU)
 *   txt_tokens: [n_txt, 3584] text hidden states (CPU)
 *   out: [n_img, 64] velocity prediction (CPU, pre-allocated)
 *   Returns 0 on success. */
/* Qwen-Image-Edit layout for subsequent hip_qimg_dit_step calls: img_tokens = [noisy | ref_1 | ...],
 * fhw = n_seg x (frame, h_patches, w_patches); zero_cond_t (Edit-2511) modulates ref tokens with t=0.
 * Callers use only the first f*h*w output rows. n_seg = 0 restores plain text-to-image. */
int hip_qimg_set_edit_layout(hip_qimg_runner *r, int n_seg, const int *fhw, int zero_cond_t);

/* Host-computed per-block modulation ([n_blocks][6*3072] floats): img/txt at the step's t, img0 at t=0
 * (zero_cond_t refs, may be NULL). With QIMG_HOST_MOD=1 at load the INT4 mod weights are not loaded. */
int hip_qimg_set_mod_vectors(hip_qimg_runner *r, const float *img, const float *txt, const float *img0);

int hip_qimg_dit_step(hip_qimg_runner *r,
                      const float *img_tokens, int n_img,
                      const float *txt_tokens, int n_txt,
                      float timestep, float *out);

/* Two CFG states (same shapes) in one block-outer pass: each streamed block is fetched once and used for both. */
int hip_qimg_dit_step_pair(hip_qimg_runner *r,
                           const float *img_tokens_a, int n_img,
                           const float *txt_tokens_a, int n_txt_a,
                           const float *img_tokens_b, const float *txt_tokens_b, int n_txt_b,
                           float timestep, float *out_a, float *out_b);

/* VAE decode on GPU.
 *   latent: [16, lat_h, lat_w] F32 (CPU)
 *   out_rgb: [3, lat_h*8, lat_w*8] F32 (CPU, pre-allocated)
 *   Returns 0 on success. */
int hip_qimg_vae_decode(hip_qimg_runner *r,
                        const float *latent, int lat_h, int lat_w,
                        float *out_rgb);

#ifdef __cplusplus
}
#endif

#endif /* HIP_QIMG_RUNNER_H */
