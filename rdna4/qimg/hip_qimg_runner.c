/*
 * hip_qimg_runner.c - HIP/ROCm Qwen-Image text-to-image runner (RDNA4)
 *
 * GPU-accelerated DiT (60 dual-stream blocks) with block-by-block streaming.
 * VAE decode on GPU.
 *
 * Compiles with plain gcc (no hipcc). Uses rocew for dynamic HIP/HIPRTC loading.
 * F32 weights on GPU, F32 compute. Single-stream sequential kernel launches.
 *
 * Port of cuda_qimg_runner.h for AMD ROCm/HIP.
 *
 * SPDX-License-Identifier: MIT
 * Copyright 2025 - Present, Light Transport Entertainment Inc.
 */

#include "../../common/safetensors.h"
#include "../../common/ggml_dequant.h"
#include "../../common/gguf_loader.h"

#include <stdio.h>

#include "hip_qimg_runner.h"
#include "../rocew.h"
#include "../hip_kernels_common.h"
#include "hip_qimg_kernels.h"
#include "qimg_gemm_wmma.inc"
#include "qimg_fa16.inc"
#include "qimg_gguf_dequant.inc"
#define HIP_RUNNER_COMMON_IMPLEMENTATION
#include "../hip_runner_common.h"

#define _GNU_SOURCE 1
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dirent.h>
#include <stddef.h>

/* ---- FP8 E4M3 → F32 CPU conversion ---- */

static float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1;
    uint32_t exp  = (b >> 3) & 0xF;
    uint32_t mant = b & 0x7;
    if (exp == 0 && mant == 0) return sign ? -0.0f : 0.0f;
    float f;
    if (exp == 0) {
        f = ldexpf((float)mant / 8.0f, -6);
    } else if (exp == 15 && mant == 7) {
        return 0.0f;  /* NaN → 0 */
    } else {
        f = ldexpf(1.0f + (float)mant / 8.0f, (int)exp - 7);
    }
    return sign ? -f : f;
}

static float hip_fp8_to_f32_lut[256];
static int hip_fp8_to_f32_lut_init = 0;

static void init_fp8_to_f32_lut(void) {
    if (hip_fp8_to_f32_lut_init) return;
    for (int i = 0; i < 256; i++)
        hip_fp8_to_f32_lut[i] = fp8_e4m3_to_f32((uint8_t)i);
    hip_fp8_to_f32_lut_init = 1;
}

static uint8_t f32_to_fp8_e4m3_cpu(float f) {
    if (f > 448.0f) f = 448.0f;
    if (f < -448.0f) f = -448.0f;
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = bits >> 31;
    int e = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    int fp8_exp = e + 7;
    if (e < -9) return (uint8_t)(sign << 7);
    if (fp8_exp <= 0) {
        uint32_t full_mant = mant | 0x800000u;
        int shift = 1 - fp8_exp + 20;
        if (shift >= 24) return (uint8_t)(sign << 7);
        uint32_t fp8_mant = (full_mant + (1u << (shift - 1))) >> shift;
        if (fp8_mant > 7) fp8_mant = 7;
        return (uint8_t)((sign << 7) | (fp8_mant & 7u));
    }
    if (fp8_exp >= 15) return (uint8_t)((sign << 7) | (15u << 3) | 6u);
    uint32_t fp8_mant = (mant + (1u << 19)) >> 20;
    if (fp8_mant > 7) { fp8_mant = 0; fp8_exp++; }
    if (fp8_exp >= 15) return (uint8_t)((sign << 7) | (15u << 3) | 6u);
    return (uint8_t)((sign << 7) | ((uint32_t)fp8_exp << 3) | (fp8_mant & 7u));
}

static int cmp_float_asc(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

/* ---- Per-block GPU weight struct ---- */

typedef struct {
    void *attn_q_w, *attn_q_b, *attn_k_w, *attn_k_b, *attn_v_w, *attn_v_b;
    void *attn_out_w, *attn_out_b;
    void *attn_add_q_w, *attn_add_q_b, *attn_add_k_w, *attn_add_k_b;
    void *attn_add_v_w, *attn_add_v_b, *attn_add_out_w, *attn_add_out_b;
    void *norm_q_w, *norm_k_w, *norm_added_q_w, *norm_added_k_w;
    void *img_mod_w, *img_mod_b;
    void *img_mlp_fc1_w, *img_mlp_fc1_b, *img_mlp_fc2_w, *img_mlp_fc2_b;
    void *txt_mod_w, *txt_mod_b;
    void *txt_mlp_fc1_w, *txt_mlp_fc1_b, *txt_mlp_fc2_w, *txt_mlp_fc2_b;
} qimg_block_gpu;

/* ---- Per-linear INT4 (Nunchaku/SVDQuant, W4A16) weight descriptor ----
 * Logical (de-swizzled) layout produced offline by tools/nunchaku_convert_logical.py and uploaded verbatim;
 * the dequant kernel unpacks contiguous nibbles, applies the per-(out, input-group) wscale, divides the BF16
 * activation by `smooth`, and adds the rank-128 BF16 low-rank (lora_up · (lora_down · x)) plus bias. */
typedef struct {
    void  *qint4;      /* device uint8 [n_out, n_in/2]  contiguous logical int4 nibble pack */
    float *wscale;     /* device f32   [n_out, n_in/group_size] */
    float *smooth;     /* device f32   [n_in] */
    void  *lora_down;  /* device bf16  [rank, n_in] */
    void  *lora_up;    /* device bf16  [n_out, rank] */
    float *bias;       /* device f32   [n_out] */
    int lora_folded;   /* lora_down pre-multiplied by smooth (tiled path) */
    int bits;          /* 4 (qint4 nibbles) or 8 (qint8 bytes, tiled path only) */
    int n_out, n_in, rank, group_size;
} qimg_int4_linear;

/* Upper bound on calibration slots = max blocks (64) * 12 main linears/block. */
#define QIMG_CALIB_MAXSLOT (64 * 12)

/* INT8 W8A8: 14 quantized linears per block (12 main + img_mod.1 + txt_mod.1). */
#define QIMG_I8_PER_BLOCK 14
static const char *const qimg_i8_suffix[QIMG_I8_PER_BLOCK] = {
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
    "img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2",
    "img_mod.1", "txt_mod.1",
};

/* ---- Runner struct ---- */

struct hip_qimg_runner {
    int device_id;
    int verbose;

    hipModule_t mod;
    hipFunction_t fn_gemm, fn_gemm_fp8, fn_gemm_opt_fp8;
    hipFunction_t fn_gemm_fp8_wmma;  /* gfx12 BF16 act × FP8 wt matrix-core GEMM */
    hipFunction_t fn_gemm_fp8_fp8_pgr2;  /* gfx12 FP8 act × FP8 wt WMMA (hand-written) */
    /* Vendor (hipBLASLt/Tensile) FP8 GEMM, extracted to a .co. ~1.5x our
     * hand-written kernel; used for the FP8xFP8 path when QIMG_FP8_VENDOR is
     * set and the .co loads. Scalar scale only (scaleA=scaleB=1); bias added
     * separately via fn_add_bias. */
    hipModule_t fp8_vendor_mod;
    hipFunction_t fn_fp8_vendor;
    hipFunction_t fn_add_bias;       /* row-major Y[m,n]+=bias[n] */
    void *d_scale_one;               /* device float[4] = {1,1,1,1} for scaleA/B/C/D */
    int use_fp8_vendor;              /* 1 = vendor .co loaded and enabled */
    hipFunction_t fn_quantize_act_perrow;  /* F32 -> FP8 with per-row max-abs scale */
    hipFunction_t fn_quantize_act_scalar;  /* F32 -> FP8 with scalar scale=1, Comfy-style */
    hipFunction_t fn_quantize_act_clamp;   /* F32 -> FP8 with scale=max(1,maxabs/448) */
    hipFunction_t fn_layernorm, fn_silu, fn_gelu, fn_adaln, fn_gated_add;
    hipFunction_t fn_rmsnorm_ph, fn_flash_attn, fn_flash_attn_wmma, fn_flash_attn_wmma_pq, fn_flash_attn_wmma_sp;
    int use_attn_wmma; /* 1 = use BF16 WMMA flash attention (gfx12, head_dim=128) */
    int use_attn_wmma_pq; /* 1 = use the persistent-Q + double-buffered v2 kernel (opt-in QIMG_ATTN_V2) */
    int use_attn_wmma_sp; /* 1 = use the software-pipelined v3 kernel (opt-in QIMG_ATTN_V3) */
    hipFunction_t fn_qkv_perhead_maxabs, fn_q_quant_fp8, fn_kv_quant_repack_fp8, fn_flash_attn_fp8;
    hipFunction_t fn_q_quant_perrow, fn_k_quant_repack_perrow, fn_flash_attn_fp8_perrow;
    int use_attn_fp8;  /* 1 = QIMG_FP8_ATTN=1 enables FP8 WMMA flash attention */
    hipFunction_t fn_rope_2d, fn_rope_1d, fn_bf16_trunc, fn_add;
    hipFunction_t fn_dequant_int4_main, fn_expand_bf16, fn_gemm_int4w, fn_gemm_bf16w;  /* + BF16 LoRA WMMA */  /* int4 dequant/expand + fused W4A16 GEMM */
    hipFunction_t fn_quant_act_int8, fn_gemm_w8a8, fn_gemm_w8a8_wmma, fn_gemm_w8a8_pgr2;  /* INT8 W8A8 GEMMs */
    hipFunction_t fn_gemm_int4w_g16;  /* simple RTN int4-g16 BF16-act WMMA GEMM (no LoRA/swizzle) */
    hipFunction_t fn_patchify, fn_unpatchify, fn_euler_step, fn_cfg_combine;
    hipFunction_t fn_rmsnorm_weighted, fn_fp8_roundtrip, fn_act_fp8_rt, fn_w_int8_rt, fn_w_int4_rt;
    int act_fp8_rt;  /* QIMG_ACT_FP8_RT=1: per-row fp8/448 act roundtrip pre-GEMM (CUDA repro) */
    int w_int8_rt;   /* QIMG_W_INT8_RT=1: int8 g64 weight roundtrip pre-GEMM (int8 quality check) */
    int w_int4_rt;   /* QIMG_W_INT4_RT=1: simple RTN int4 g16 weight roundtrip (int4 quality check) */
    /* VAE kernels */
    hipFunction_t fn_vae_conv2d, fn_vae_rmsnorm, fn_vae_silu, fn_vae_up2x;
    hipFunction_t fn_vae_conv2d_3x3_wmma, fn_vae_conv2d_1x1_wmma;
    hipFunction_t fn_vae_self_attn;
    hipFunction_t fn_vae_self_attn_qb;
    int use_vae_wmma; /* 1 = use BF16 WMMA conv2d when shapes align */

    /* DiT config */
    int dim, n_heads, head_dim, n_blocks;
    int in_ch, txt_dim, mlp_h;
    int use_fp8;  /* 1 = upload FP8 raw + use LUT GEMM (4x less VRAM) */
    int use_wmma; /* 1 = use BF16 WMMA matrix cores for FP8 GEMMs (gfx12 only) */
    int use_fp8_fp8w; /* 1 = use FP8xFP8 WMMA + act quant when n_tok % 128 == 0 (gfx12) */
    int fast_fp8_matrix_mult; /* 1 = ComfyUI --fast fp8_matrix_mult semantics */
    int prefer_bf16_wmma; /* 1 = QIMG_FP8_WMMA_BF16=1 forces BF16xFP8 even when FP8xFP8 would qualify */

    /* Persistent scratch for FP8xFP8 path. Sized lazily by op_gemm_fp8 to fit
     * (M_pad * max_n_in) bytes for d_act_fp8 and (M_pad * 4) for d_act_scales. */
    void *d_act_fp8;
    float *d_act_scales;
    size_t act_fp8_bytes;
    size_t act_scales_bytes;

    /* Persistent scratch for FP8 flash-attention. Three QKV FP8 buffers sized
     * to fit (max_n_tok × max_dim) bytes plus three per-head scale vectors. */
    void *d_fa_qfp8, *d_fa_kfp8, *d_fa_vfp8;
    float *d_fa_qs, *d_fa_ks, *d_fa_vs;
    size_t fa_qkv_bytes;
    size_t fa_scales_bytes;       /* size of d_fa_vs (per-head, small) */
    size_t fa_perrow_bytes;       /* size of d_fa_qs and d_fa_ks (per-row [n_heads,n_tok]) */

    /* Safetensors context (mmap'd) */
    void *dit_st;
    void *vae_st;

    /* Preloaded blocks on GPU */
    qimg_block_gpu *gpu_blocks;
    int n_preloaded;
    /* Persistent ping-pong buffers for streamed blocks (>= n_preloaded), reused
     * every denoise step instead of malloc/free churn. Async-prefetched on
     * copy_stream and double-buffered to overlap H2D with compute. */
    qimg_block_gpu stream_blk[2];
    int stream_blk_alloc;       /* 1 once both buffers' fields are allocated */
    /* INT4 (Nunchaku/SVDQuant, W4A16 logical layout) path — all blocks resident (no streaming). */
    qimg_int4_linear *int4_linears;  /* [n_blocks * QIMG_INT4_PER_BLOCK] per-block logical-linear descriptors */
    void *int4_arena; size_t int4_arena_cap;
    /* Host-computed modulation (hip_qimg_set_mod_vectors): [n_blocks][6*dim] for img (t), txt (t) and img (t=0,
     * zero_cond_t). QIMG_HOST_MOD=1 at load skips the INT4 mod weights (RTN int4 mods dominated edit error). */
    float *d_hmod_img, *d_hmod_txt, *d_hmod_img0; int host_mod, host_mod_img0, skip_mod_load;
    qimg_int4_linear *int4_mod;      /* [n_blocks * 2] img_mod/txt_mod RTN-int4 (rank0, no smooth) */
    float *i4_ldf, *i4_luf, *i4_dt, *i4_dly; size_t i4_dt_cap, i4_dly_cap;  /* persistent lora scratch */
    void *d_edit_pos; int edit_n_seg, edit_n_tok, edit_txt_start, edit_n_cond, edit_zero_cond;  /* edit layout */
    hipFunction_t fn_rope_pos;
    int int4_lora_f32;  /* QIMG_INT4_LORA_F32=1: legacy scalar f32 LoRA (A/B oracle) */
    /* Tiled WMMA module (qimg_gemm_wmma.hip); QIMG_INT4_GEMM=legacy keeps the old kernels. */
    hipModule_t mod_tiled; int use_tiled, tiled_oom, step_error, pending_gelu, gelu_fused;
    int fast_attn, fast_ew;   /* fa16 / vectorized elementwise: on for the INT4 (edit) DiT; QIMG_ATTN=fa16, QIMG_EW=1 force */
    hipModule_t mod_fa16; hipFunction_t fn_fa16, fn_fa16_pack, fn_fa16_nrp, fn_fa16_vt, fn_fa16_dbvt; void *fa16_buf; size_t fa16_cap; void *fa16_vt_buf; size_t fa16_vt_cap;  /* QIMG_ATTN=fa16 */
    /* QIMG_SAGE=1: INT8-QK / FP8-PV SageAttention from rdna4/qimg21/libq21_hip_fast_sage.so on BF16 head-major Q/K/V */
    hipFunction_t fn_nrp_bf16; int (*sage_hnd)(float *, const void *, void *, const void *, int, int, int, int, int, void *);
    void *sage_lib, *sage_buf; size_t sage_cap;
    hipFunction_t fn_ew_gelu, fn_ew_gadd, fn_ew_trunc, fn_ew_rms, fn_ew_adaln, fn_splitk_bf16, fn_qg_bf16_128, fn_qg_bf16_64, fn_qg_i4_128, fn_qg_i4_64, fn_cast_bf16, fn_qg_bf16_64x64, fn_qg_i4_w8, fn_qg_i4w_w8, fn_qg_i8_w8, fn_qg_i8_64, fn_qg_i4_256, fn_qg_bf16_w8; int tl_variant;
    /* QIMG_BLASLT=1: dequantize-then-hipBLASLt for the large quantized linears (libqimg_blaslt.so) */
    void *blaslt_lib, *blaslt_ctx; hipFunction_t fn_bias_act;
    int (*blaslt_qgemm)(void *, float *, const void *, const unsigned char *, const unsigned short *, int, int, int, int);
    unsigned short *tl_xs, *tl_xb, *tl_dtb; size_t tl_x_cap, tl_dt_cap;
    int use_int4;                    /* 1 when a logical-int4 DiT was loaded */
    /* BF16 streamed DiT (hip_qimg_load_dit_bf16): the 12 dense BF16 linears of each block live in a pinned
     * host arena; blocks < n_preloaded are resident, the rest stream through bf16_slot[2] on copy_stream.
     * Biases and norms are resident for every block (gpu_blocks), modulation comes from host_mod. */
    int use_bf16w, bf16_nst;
    void *bf16_st[16];
    void **bf16_host;                /* [n_blocks] pinned, block-contiguous BF16 weights */
    void **bf16_res;                 /* [n_blocks] resident device chunks (NULL when streamed) */
    void *bf16_slot[2];
    size_t *st_wofs, *st_bytes;      /* [n_blocks*12] weight offsets in a block chunk, [n_blocks] chunk bytes */
    /* Unmerged LoRA (QIMG_STREAM_LORA=<safetensors>): per-linear BF16 down [rank,n_in] and scaled up [n_out,rank],
     * appended to the block chunk; Y = X W^T + (X down^T) up^T via the tiled GEMM's second K phase. */
    size_t *st_ldofs, *st_luofs; int *st_lrank; void *cur_chunk; int n_lora_linears;
    int use_ggw; void *gg_ctx; int *gg_type; unsigned short *gg_wb; size_t gg_wb_cap;  /* GGUF quant streaming */
    hipModule_t mod_gg; hipFunction_t fn_gg[4];   /* Q4_K, Q5_K, Q6_K, Q8_0 -> BF16 */
    double bf16_wait_ms; int bf16_wait_n;
    /* INT8 SmoothQuant (W8A8) path: int8 weights stream via the fp8 byte path (same 1 B/param);
     * the small per-linear scales stay resident. d_xq_int8/d_x_iscale = per-token quant scratch. */
    int use_int8, use_int8_smooth;
    void **i8_ws, **i8_sm;           /* [n_blocks*QIMG_I8_PER_BLOCK] resident weight_scale[n_out] / smooth_scale[n_in] */
    void *d_xq_int8; float *d_x_iscale; size_t i8_xq_cap, i8_is_cap;
    hipStream_t copy_stream;
    hipEvent_t stream_copy_done[2];
    hipEvent_t stream_use_done[2];
    int use_block_stream_db;    /* 1 = async double-buffered streaming enabled */

    /* Global GPU weights */
    void *d_img_in_w, *d_img_in_b;
    void *d_txt_in_w, *d_txt_in_b;
    void *d_txt_norm_w;
    void *d_t_fc1_w, *d_t_fc1_b;
    void *d_t_fc2_w, *d_t_fc2_b;
    void *d_norm_out_w, *d_norm_out_b;
    void *d_proj_out_w, *d_proj_out_b;
    /* Per-global-weight FP8/F32 tags. Mixed-dtype checkpoints
     * (e.g. unsloth/Qwen-Image-2512-FP8) store some global GEMM weights as
     * BF16 instead of FP8. is_fp8_<name> = 1 if the device pointer is raw
     * FP8 bytes (use op_gemm_fp8); 0 if it's an F32 array (use op_gemm). */
    int is_fp8_img_in, is_fp8_txt_in;
    int is_fp8_t_fc1, is_fp8_t_fc2;
    int is_fp8_norm_out, is_fp8_proj_out;

    /* Optional diagnostics, enabled by env or test harness flags:
     * QIMG_PATH_STATS=1 prints and aggregates GEMM dispatches.
     * QIMG_FP8_QUANT_STATS=1 samples FP8xFP8 activation quantization error. */
    int path_stats_enabled;
    int quant_stats_enabled;
    int quant_stats_max;
    int path_prints;
    int quant_prints;
    uint64_t gemm_path_counts[6];
    uint64_t gemm_path_flops[6];
    uint64_t gemm_path_bytes[6];
    int mem_stats_enabled;
    int mem_report_printed;
    const char *fp8_fp8_allow;
    const char *fp8_fp8_deny;
    int fp8_fp8_block_min;
    int fp8_fp8_block_max;
    float fp8_quality_target_db;
    float fp8_act_scale_div;
    int fp8_act_scale_scalar;
    int fp8_act_scale_clamp;
    int current_block;
    char current_gemm_label[64];

    /* Activation-stats calibration (QIMG_CALIB_DUMP=<path>): per-(block,slot) per-input-channel
     * max-abs of each main linear's input, collected in the bf16/fp8 path to drive offline
     * SVDQuant smoothing. Lazily allocated on first hit; dumped (safetensors of F32 [n_in]) and
     * freed in hip_qimg_free. Slot = block*12 + op_proj slot (0..11). */
    const char *calib_dump_path;            /* non-NULL enables collection */
    hipFunction_t fn_calib_amax;            /* amax_per_col_f32 */
    float *calib_amax[QIMG_CALIB_MAXSLOT];  /* device [n_in] per main linear */
    int    calib_nin[QIMG_CALIB_MAXSLOT];   /* n_in per slot (0 = unallocated) */
    /* Modulation activation absmax: img_mod/txt_mod share the d_t_silu input [dim]; one [dim]
     * buffer per block, dumped as img_mod.1.amax + txt_mod.1.amax (the 990x-outlier layer). */
    float *calib_tsilu[64];                 /* device [dim] per block */
};

enum {
    QIMG_GEMM_F32 = 0,
    QIMG_GEMM_FP8_SCALAR,
    QIMG_GEMM_FP8_OPT,
    QIMG_GEMM_BF16_WMMA,
    QIMG_GEMM_FP8_FP8,
    QIMG_GEMM_PATH_COUNT
};

static const char *qimg_gemm_path_name(int path) {
    switch (path) {
    case QIMG_GEMM_F32:       return "f32";
    case QIMG_GEMM_FP8_SCALAR:return "fp8_scalar";
    case QIMG_GEMM_FP8_OPT:   return "fp8_lut128";
    case QIMG_GEMM_BF16_WMMA: return "bf16xfp8_wmma";
    case QIMG_GEMM_FP8_FP8:   return "fp8xfp8_wmma";
    default:                  return "unknown";
    }
}

static uint64_t qimg_ceil_div_u64(uint64_t a, uint64_t b) {
    return (a + b - 1) / b;
}

static uint64_t qimg_estimate_gemm_global_bytes(int path, int n_tok, int n_out, int n_in) {
    uint64_t M = (uint64_t)n_tok, N = (uint64_t)n_out, K = (uint64_t)n_in;
    if (!M || !N || !K) return 0;

    uint64_t mt = qimg_ceil_div_u64(M, 128);
    uint64_t nt = qimg_ceil_div_u64(N, 128);
    uint64_t x_bpe = 4, w_bpe = 4;

    switch (path) {
    case QIMG_GEMM_FP8_SCALAR:
    case QIMG_GEMM_FP8_OPT:
    case QIMG_GEMM_BF16_WMMA:
        w_bpe = 1;
        break;
    case QIMG_GEMM_FP8_FP8:
        x_bpe = 1;
        w_bpe = 1;
        break;
    default:
        break;
    }

    /* GEMM kernel global traffic model:
     *   X is reread for each N tile, W is reread for each M tile, Y is written
     *   once. BF16xFP8 converts FP8 weights to BF16 inside the kernel while
     *   staging LDS, so there is no global BF16 weight copy in this model. */
    uint64_t bytes = 0;
    bytes += nt * M * K * x_bpe;
    bytes += mt * N * K * w_bpe;
    bytes += M * N * 4;              /* F32 output buffer */
    bytes += mt * N * 4;             /* bias reads, approximate */

    if (path == QIMG_GEMM_FP8_FP8) {
        /* Activation quantizer traffic plus per-row scale reloads at writeback. */
        bytes += M * K * 4;          /* read F32 activation */
        bytes += M * K;              /* write FP8 activation scratch */
        bytes += M * 4;              /* write scales */
        bytes += M * N * 4;          /* read row scale, worst-case uncached */
    }
    return bytes;
}

static void qimg_set_gemm_context(hip_qimg_runner *r, int block, const char *label) {
    if (!r) return;
    r->current_block = block;
    if (!label) label = "unnamed";
    snprintf(r->current_gemm_label, sizeof(r->current_gemm_label), "%s", label);
}

static void qimg_record_gemm_path(hip_qimg_runner *r, int path,
                                  int n_tok, int n_out, int n_in) {
    if (!r || path < 0 || path >= QIMG_GEMM_PATH_COUNT) return;
    r->gemm_path_counts[path]++;
    r->gemm_path_flops[path] += 2ULL * (uint64_t)n_tok * (uint64_t)n_out * (uint64_t)n_in;
    r->gemm_path_bytes[path] += qimg_estimate_gemm_global_bytes(path, n_tok, n_out, n_in);
    if (r->path_stats_enabled && r->path_prints < 240) {
        fprintf(stderr, "  gemm[%03d] block=%d %-18s path=%-15s M=%d N=%d K=%d\n",
                r->path_prints, r->current_block, r->current_gemm_label,
                qimg_gemm_path_name(path), n_tok, n_out, n_in);
        r->path_prints++;
    }
}

static int qimg_csv_has_label(const char *csv, const char *label) {
    if (!csv || !csv[0] || !label || !label[0]) return 0;
    const char *p = csv;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        const char *s = p;
        while (*p && *p != ',') p++;
        const char *e = p;
        while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
        size_t n = (size_t)(e - s);
        if ((n == 1 && s[0] == '*') ||
            (strlen(label) == n && strncmp(s, label, n) == 0))
            return 1;
    }
    return 0;
}

static int qimg_has_fp8_fp8_positive_filter(const hip_qimg_runner *r) {
    if (!r) return 0;
    if (r->fp8_fp8_allow && r->fp8_fp8_allow[0]) return 1;
    if (r->fp8_fp8_block_min >= 0 || r->fp8_fp8_block_max >= 0) return 1;
    return 0;
}

static int qimg_allow_fp8_fp8_for_current_label(hip_qimg_runner *r) {
    if (!r) return 0;
    if (!r->fast_fp8_matrix_mult &&
        r->fp8_quality_target_db > 0.0f && !qimg_has_fp8_fp8_positive_filter(r))
        return 0;
    if (r->current_block >= 0) {
        if (r->fp8_fp8_block_min >= 0 && r->current_block < r->fp8_fp8_block_min)
            return 0;
        if (r->fp8_fp8_block_max >= 0 && r->current_block > r->fp8_fp8_block_max)
            return 0;
    } else if (r->fp8_fp8_block_min >= 0 || r->fp8_fp8_block_max >= 0) {
        return 0;
    }
    if (qimg_csv_has_label(r->fp8_fp8_deny, r->current_gemm_label))
        return 0;
    if (r->fp8_fp8_allow && r->fp8_fp8_allow[0])
        return qimg_csv_has_label(r->fp8_fp8_allow, r->current_gemm_label);
    return 1;
}

static void qimg_print_gemm_summary(hip_qimg_runner *r) {
    if (!r || !r->path_stats_enabled) return;
    fprintf(stderr, "hip_qimg: GEMM path summary:");
    for (int i = 0; i < QIMG_GEMM_PATH_COUNT; i++)
        fprintf(stderr, " %s=%llu", qimg_gemm_path_name(i),
                (unsigned long long)r->gemm_path_counts[i]);
    fprintf(stderr, "\n");
    fprintf(stderr, "hip_qimg: GEMM traffic summary:");
    double total_bytes = 0.0, total_flops = 0.0;
    for (int i = 0; i < QIMG_GEMM_PATH_COUNT; i++) {
        total_bytes += (double)r->gemm_path_bytes[i];
        total_flops += (double)r->gemm_path_flops[i];
        if (r->gemm_path_counts[i]) {
            fprintf(stderr, " %s=%.2fGB/%.2fTF",
                    qimg_gemm_path_name(i),
                    (double)r->gemm_path_bytes[i] / 1.0e9,
                    (double)r->gemm_path_flops[i] / 1.0e12);
        }
    }
    fprintf(stderr, " total=%.2fGB/%.2fTF\n", total_bytes / 1.0e9, total_flops / 1.0e12);
    if (r->act_fp8_bytes || r->act_scales_bytes || r->fa_qkv_bytes || r->fa_perrow_bytes || r->fa_scales_bytes) {
        fprintf(stderr,
                "hip_qimg: persistent scratch: act_fp8=%.1fMB act_scales=%.1fMB "
                "fa_qkv=%.1fMB fa_perrow=%.1fMB fa_scales=%.3fMB\n",
                (double)r->act_fp8_bytes / (1024.0 * 1024.0),
                (double)r->act_scales_bytes / (1024.0 * 1024.0),
                (double)(3 * r->fa_qkv_bytes) / (1024.0 * 1024.0),
                (double)(2 * r->fa_perrow_bytes) / (1024.0 * 1024.0),
                (double)r->fa_scales_bytes / (1024.0 * 1024.0));
    }
}

static void qimg_maybe_quant_stats(hip_qimg_runner *r, void *X,
                                   int n_tok, int K, int M_pad) {
    if (!r || !r->quant_stats_enabled || r->quant_prints >= r->quant_stats_max)
        return;
    size_t n = (size_t)n_tok * (size_t)K;
    if (n == 0) return;
    float *h = (float *)malloc(n * sizeof(float));
    if (!h) return;
    hipMemcpy(h, X, n * sizeof(float), hipMemcpyDeviceToHost);
    init_fp8_to_f32_lut();

    double sum_row_max = 0.0, sum_mae = 0.0;
    float global_max = 0.0f, worst_row_max = 0.0f;
    int sat = 0, zeros = 0;
    const int nsamp_max = 8192;
    float *samples = (float *)malloc((size_t)nsamp_max * sizeof(float));
    int nsamp = 0;
    size_t stride = n / (size_t)nsamp_max;
    if (stride < 1) stride = 1;

    for (int m = 0; m < n_tok; m++) {
        const float *row = h + (size_t)m * K;
        float row_max = 0.0f;
        for (int k = 0; k < K; k++) {
            float a = fabsf(row[k]);
            if (a > row_max) row_max = a;
        }
        if (row_max > global_max) global_max = row_max;
        if (row_max > worst_row_max) worst_row_max = row_max;
        sum_row_max += row_max;
        float s = r->fp8_act_scale_scalar ? 1.0f :
                  (r->fp8_act_scale_clamp ? (row_max > 448.0f ? row_max / 448.0f : 1.0f)
                                           : (row_max / r->fp8_act_scale_div));
        if (s < 1e-12f) s = 1e-12f;
        float inv_s = 1.0f / s;
        for (int k = 0; k < K; k++) {
            float scaled = row[k] * inv_s;
            if (fabsf(scaled) >= 448.0f) sat++;
            uint8_t q = f32_to_fp8_e4m3_cpu(scaled);
            if ((q & 0x7fu) == 0) zeros++;
            float recon = fp8_e4m3_to_f32(q) * s;
            float err = fabsf(recon - row[k]);
            sum_mae += err;
            size_t flat = (size_t)m * K + (size_t)k;
            if ((flat % stride) == 0 && nsamp < nsamp_max)
                samples[nsamp++] = err;
        }
    }
    float p99 = 0.0f;
    if (samples && nsamp > 0) {
        qsort(samples, (size_t)nsamp, sizeof(float), cmp_float_asc);
        int idx = (int)(0.99f * (float)(nsamp - 1));
        p99 = samples[idx];
    }

    /* Block-wise (per-row, per-K-group) and per-tensor reconstruction MAE,
     * to test whether finer activation-scale granularity reduces e4m3 quant
     * error vs the shipped per-row scale. scale_div / clamp follow the active
     * mode so the three numbers are directly comparable. Set the K-group with
     * QIMG_FP8_QUANT_STATS_GBLK (default 128). */
    int gblk = 128;
    {
        const char *gv = getenv("QIMG_FP8_QUANT_STATS_GBLK");
        if (gv && atoi(gv) > 0) gblk = atoi(gv);
    }
    double sum_mae_blk = 0.0, sum_mae_tensor = 0.0;
    {
        float st = r->fp8_act_scale_scalar ? 1.0f :
                   (r->fp8_act_scale_clamp ? (global_max > 448.0f ? global_max / 448.0f : 1.0f)
                                            : (global_max / r->fp8_act_scale_div));
        if (st < 1e-12f) st = 1e-12f;
        float inv_st = 1.0f / st;
        for (int m = 0; m < n_tok; m++) {
            const float *row = h + (size_t)m * K;
            for (int kb = 0; kb < K; kb += gblk) {
                int ke = kb + gblk; if (ke > K) ke = K;
                float gmax = 0.0f;
                for (int k = kb; k < ke; k++) { float a = fabsf(row[k]); if (a > gmax) gmax = a; }
                float sb = r->fp8_act_scale_scalar ? 1.0f :
                           (r->fp8_act_scale_clamp ? (gmax > 448.0f ? gmax / 448.0f : 1.0f)
                                                    : (gmax / r->fp8_act_scale_div));
                if (sb < 1e-12f) sb = 1e-12f;
                float inv_sb = 1.0f / sb;
                for (int k = kb; k < ke; k++) {
                    float qb = fp8_e4m3_to_f32(f32_to_fp8_e4m3_cpu(row[k] * inv_sb)) * sb;
                    sum_mae_blk += fabsf(qb - row[k]);
                    float qt = fp8_e4m3_to_f32(f32_to_fp8_e4m3_cpu(row[k] * inv_st)) * st;
                    sum_mae_tensor += fabsf(qt - row[k]);
                }
            }
        }
    }

    fprintf(stderr,
            "  fp8q[%03d] block=%d %-18s M=%d/%d K=%d row_max_avg=%.5g max=%.5g "
            "scale_mode=%s scale_div=%.1f mae=%.5g mae_blk%d=%.5g mae_tensor=%.5g "
            "p99=%.5g zeros=%.2f%% sat=%.2f%%\n",
            r->quant_prints, r->current_block, r->current_gemm_label,
            n_tok, M_pad, K, sum_row_max / (double)n_tok, global_max,
            r->fp8_act_scale_scalar ? "comfy" : (r->fp8_act_scale_clamp ? "clamp" : "perrow"),
            r->fp8_act_scale_div,
            sum_mae / (double)n, gblk, sum_mae_blk / (double)n,
            sum_mae_tensor / (double)n, p99, 100.0 * (double)zeros / (double)n,
            100.0 * (double)sat / (double)n);
    r->quant_prints++;
    free(samples);
    free(h);
}


/* ---- Upload helpers ---- */

/* Upload safetensor as F32 to GPU (handles FP8 E4M3, BF16, F16, F32 inputs) */
/* Bump arena for the ~4300 per-tensor INT4 uploads: one hipMalloc instead of thousands of small,
 * page-rounded ones (measured ~1.5 GB of VRAM overhead at 720 linears). Active only while loading. */
static char *g_qimg_arena; static size_t g_qimg_arena_off, g_qimg_arena_cap;
static hipError_t qimg_dev_malloc(void **p, size_t n) {
    if (g_qimg_arena) {
        size_t off = (g_qimg_arena_off + 255) & ~(size_t)255;
        if (off + n <= g_qimg_arena_cap) { *p = g_qimg_arena + off; g_qimg_arena_off = off + n; return hipSuccess; }
    }
    return hipMalloc(p, n);
}
static int qimg_in_arena(const void *p, const void *base, size_t cap) {
    return base && (const char *)p >= (const char *)base && (const char *)p < (const char *)base + cap;
}

static void *qimg_st_upload_f32(st_context *st, const char *name) {
    int idx = safetensors_find(st, name);
    if (idx < 0) return NULL;
    const uint64_t *shape = safetensors_shape(st, idx);
    int ndims = safetensors_ndims(st, idx);
    size_t n = 1;
    for (int d = 0; d < ndims; d++) n *= shape[d];
    const uint8_t *src = (const uint8_t *)safetensors_data(st, idx);
    const char *dtype = safetensors_dtype(st, idx);

    float *f32 = (float *)malloc(n * sizeof(float));
    if (!f32) return NULL;

    if (strcmp(dtype, "F8_E4M3") == 0 || strcmp(dtype, "F8_E4M3FN") == 0) {
        init_fp8_to_f32_lut();
        for (size_t i = 0; i < n; i++)
            f32[i] = hip_fp8_to_f32_lut[src[i]];
    } else if (strcmp(dtype, "F32") == 0) {
        memcpy(f32, src, n * 4);
    } else if (strcmp(dtype, "BF16") == 0) {
        const uint16_t *bf = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) {
            uint32_t bits = (uint32_t)bf[i] << 16;
            memcpy(&f32[i], &bits, 4);
        }
    } else if (strcmp(dtype, "F16") == 0) {
        const uint16_t *f16 = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) {
            uint32_t bits = f16[i];
            uint32_t s = (bits >> 15) & 1;
            uint32_t e = (bits >> 10) & 0x1F;
            uint32_t m = bits & 0x3FF;
            uint32_t f;
            if (e == 0) f = s << 31;
            else if (e == 31) f = (s << 31) | (0xFF << 23) | (m << 13);
            else f = (s << 31) | ((e + 112) << 23) | (m << 13);
            memcpy(&f32[i], &f, 4);
        }
    } else {
        fprintf(stderr, "hip_qimg: unsupported dtype '%s' for %s\n", dtype, name);
        free(f32);
        return NULL;
    }

    void *d = NULL;
    if (qimg_dev_malloc(&d, n * sizeof(float)) != hipSuccess) {
        fprintf(stderr, "hip_qimg: hipMalloc(%.1f MB) FAILED for %s\n",
                (float)(n * 4) / (1 << 20), name);
        free(f32);
        return NULL;
    }
    hipMemcpy(d, f32, n * sizeof(float), hipMemcpyHostToDevice);
    free(f32);
    return d;
}

/* Upload safetensor as raw FP8 bytes to GPU (no conversion, 1 byte/element).
 * Mixed-dtype checkpoints call this only for tensors that are actually FP8;
 * BF16/F16/F32 global weights go through qimg_upload_weight_auto(). */
static void *qimg_st_upload_fp8_raw(st_context *st, const char *name) {
    int idx = safetensors_find(st, name);
    if (idx < 0) return NULL;
    const char *dtype = safetensors_dtype(st, idx);
    if (strcmp(dtype, "F8_E4M3") != 0 && strcmp(dtype, "F8_E4M3FN") != 0) {
        fprintf(stderr, "hip_qimg: %s has dtype '%s' (expected F8_E4M3) — "
                "caller should route non-FP8 tensors through qimg_upload_weight_auto().\n",
                name, dtype);
        return NULL;
    }
    size_t nbytes = safetensors_nbytes(st, idx);
    const void *data = safetensors_data(st, idx);
    void *d = NULL;
    if (qimg_dev_malloc(&d, nbytes) != hipSuccess) {
        fprintf(stderr, "hip_qimg: hipMalloc(%.1f MB) FAILED for %s (fp8)\n",
                (float)nbytes / (1 << 20), name);
        return NULL;
    }
    hipMemcpy(d, data, nbytes, hipMemcpyHostToDevice);
    return d;
}

/* Upload weight: FP8 raw if use_fp8, else F32 */
/* Upload a tensor's raw bytes to device verbatim (dtype-agnostic) — for the logical INT4 bundle's packed
 * nibbles (uint8) and the BF16 low-rank factors, which the dequant kernel reinterprets. */
static void *qimg_st_upload_raw(st_context *st, const char *name) {
    int idx = safetensors_find(st, name);
    if (idx < 0) return NULL;
    size_t nbytes = safetensors_nbytes(st, idx);
    const void *data = safetensors_data(st, idx);
    void *d = NULL;
    if (qimg_dev_malloc(&d, nbytes) != hipSuccess) {
        fprintf(stderr, "hip_qimg: hipMalloc(%.1f MB) FAILED for %s (raw)\n", (float)nbytes / (1 << 20), name);
        return NULL;
    }
    hipMemcpy(d, data, nbytes, hipMemcpyHostToDevice);
    return d;
}

/* Upload one logical INT4 linear bundle (<key>.qint4/.wscale/.smooth/.lora_down/.lora_up/.bias) into a
 * descriptor; dims inferred from shapes (qint4 [n_out, n_in/2]; lora_up [n_out, rank]). Returns 0 on success.
 * Used by the Nunchaku-format DiT loader — all blocks preloaded (the INT4 model fits VRAM; no streaming). */
static int qimg_upload_int4_linear(st_context *st, const char *key, qimg_int4_linear *L) {
    char nm[256]; int idx;
    memset(L, 0, sizeof(*L)); L->group_size = 64; L->bits = 4;
    const char *qsuf = ".qint4";
    snprintf(nm, sizeof(nm), "%s.qint4", key);
    idx = safetensors_find(st, nm);
    if (idx < 0) { snprintf(nm, sizeof(nm), "%s.qint8", key); idx = safetensors_find(st, nm); L->bits = 8; qsuf = ".qint8"; }
    if (idx < 0) return -1;
    const uint64_t *qs = safetensors_shape(st, idx);          /* [n_out, n_in/2] int4 or [n_out, n_in] int8 */
    L->n_out = (int)qs[0]; L->n_in = (int)(L->bits == 8 ? qs[1] : qs[1] * 2);
    /* Group size from wscale columns: Nunchaku g64 -> n_in/64 cols; simple g16 -> n_in/16. */
    snprintf(nm, sizeof(nm), "%s.wscale", key);
    { int widx = safetensors_find(st, nm);
      if (widx >= 0) { const uint64_t *ws = safetensors_shape(st, widx);
        int wcols = (int)ws[safetensors_ndims(st, widx) - 1];
        if (wcols > 0) L->group_size = L->n_in / wcols; } }
    snprintf(nm, sizeof(nm), "%s.lora_up", key);
    idx = safetensors_find(st, nm); if (idx >= 0) L->rank = (int)safetensors_shape(st, idx)[1];
    snprintf(nm, sizeof(nm), "%s%s", key, qsuf);   L->qint4     = qimg_st_upload_raw(st, nm);
    snprintf(nm, sizeof(nm), "%s.wscale", key);    L->wscale    = (float *)qimg_st_upload_raw(st, nm);   /* bf16, kernel expands */
    snprintf(nm, sizeof(nm), "%s.smooth", key);    L->smooth    = (float *)qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof(nm), "%s.lora_down", key); L->lora_down = qimg_st_upload_raw(st, nm);
    snprintf(nm, sizeof(nm), "%s.lora_up", key);   L->lora_up   = qimg_st_upload_raw(st, nm);
    snprintf(nm, sizeof(nm), "%s.bias", key);      L->bias      = (float *)qimg_st_upload_f32(st, nm);
    if (!L->qint4 || !L->wscale || !L->bias) return -1;        /* mod: no smooth/lora (rank stays 0) */
    return 0;
}

static void *qimg_upload_weight(hip_qimg_runner *r, st_context *st, const char *name) {
    if (r->use_int8) return qimg_st_upload_raw(st, name);   /* int8 bytes (1 B/param, like fp8) */
    if (r->use_fp8) return qimg_st_upload_fp8_raw(st, name);
    return qimg_st_upload_f32(st, name);
}

/* Copy a tensor into an already-allocated device buffer `dest` (same shape as a
 * prior upload of an identically-shaped tensor). Used to re-stream the same set
 * of blocks every denoise step without re-malloc/free. `stream` may be a copy
 * stream for async overlap (host F32-convert temp is synced before reuse).
 * Returns 0 on success, -1 on failure. */
static int qimg_st_upload_fp8_raw_into(st_context *st, const char *name,
                                       void *dest, hipStream_t stream) {
    int idx = safetensors_find(st, name);
    if (idx < 0 || !dest) return -1;
    size_t nbytes = safetensors_nbytes(st, idx);
    const void *data = safetensors_data(st, idx);
    return hipMemcpyAsync(dest, data, nbytes, hipMemcpyHostToDevice, stream) == hipSuccess ? 0 : -1;
}

static int qimg_st_upload_f32_into(st_context *st, const char *name, void *dest) {
    /* Bias/norm tensors: small, host dtype-convert then a synchronous copy.
     * (Kept synchronous — the temp would otherwise need to outlive an async copy.) */
    void *tmp = qimg_st_upload_f32(st, name);  /* mallocs+copies a fresh device buffer */
    if (!tmp || !dest) { if (tmp) hipFree(tmp); return -1; }
    int idx = safetensors_find(st, name);
    const uint64_t *shape = safetensors_shape(st, idx);
    int ndims = safetensors_ndims(st, idx);
    size_t n = 1; for (int d = 0; d < ndims; d++) n *= shape[d];
    int rc = hipMemcpy(dest, tmp, n * sizeof(float), hipMemcpyDeviceToDevice) == hipSuccess ? 0 : -1;
    hipFree(tmp);
    return rc;
}

static int qimg_upload_weight_into(hip_qimg_runner *r, st_context *st,
                                   const char *name, void *dest, hipStream_t stream) {
    /* fp8_raw_into is a dtype-agnostic raw byte copy -> reuse it for int8 bytes too. */
    if (r->use_int8 || r->use_fp8) return qimg_st_upload_fp8_raw_into(st, name, dest, stream);
    return qimg_st_upload_f32_into(st, name, dest);
}

/* Upload a weight whose source dtype may be FP8 or BF16/F16/F32 (mixed-dtype
 * checkpoints like unsloth/Qwen-Image-2512-FP8). Returns a device pointer and
 * sets *out_is_fp8 to 1 when the data is FP8 raw bytes (caller dispatches
 * through the FP8 GEMM path) or 0 when it's an F32 array (caller uses the
 * F32 GEMM path). Returns NULL on failure. */
static void *qimg_upload_weight_auto(hip_qimg_runner *r, st_context *st,
                                      const char *name, int *out_is_fp8) {
    *out_is_fp8 = 0;
    int idx = safetensors_find(st, name);
    if (idx < 0) return NULL;
    const char *dtype = safetensors_dtype(st, idx);
    if (r->use_fp8 && (strcmp(dtype, "F8_E4M3") == 0 || strcmp(dtype, "F8_E4M3FN") == 0)) {
        *out_is_fp8 = 1;
        return qimg_st_upload_fp8_raw(st, name);
    }
    /* BF16/F16/F32 → F32 dequant on host (qimg_st_upload_f32 handles all dtypes) */
    return qimg_st_upload_f32(st, name);
}

/* Upload 3D conv weight → 2D by taking last temporal slice */
static void *qimg_upload_conv3d(st_context *st, const char *name,
                                 int *out_co, int *out_ci) {
    int idx = safetensors_find(st, name);
    if (idx < 0) return NULL;
    const uint64_t *shape = safetensors_shape(st, idx);
    int co = (int)shape[0], ci = (int)shape[1], kd = (int)shape[2];
    int kh = (int)shape[3], kw = (int)shape[4];
    if (out_co) *out_co = co;
    if (out_ci) *out_ci = ci;
    size_t n2d = (size_t)co * ci * kh * kw;
    const uint16_t *bf = (const uint16_t *)safetensors_data(st, idx);
    int d_last = kd - 1;
    float *w2d = (float *)malloc(n2d * sizeof(float));
    for (int o = 0; o < co; o++)
        for (int i = 0; i < ci; i++)
            for (int h = 0; h < kh; h++)
                for (int w = 0; w < kw; w++) {
                    size_t idx3 = ((((size_t)o*ci+i)*kd+d_last)*kh+h)*kw+w;
                    uint32_t bits = (uint32_t)bf[idx3] << 16;
                    float f; memcpy(&f, &bits, 4);
                    w2d[(((size_t)o*ci+i)*kh+h)*kw+w] = f;
                }
    void *dp = NULL;
    hipMalloc(&dp, n2d * sizeof(float));
    hipMemcpy(dp, w2d, n2d * sizeof(float), hipMemcpyHostToDevice);
    free(w2d);
    return dp;
}

/* ---- Load/free one DiT block ---- */

static void qimg_free_block(qimg_block_gpu *b) {
    void **ptrs = (void **)b;
    int n = sizeof(qimg_block_gpu) / sizeof(void *);
    for (int i = 0; i < n; i++) {
        if (ptrs[i]) { hipFree(ptrs[i]); ptrs[i] = NULL; }
    }
}

/* Load all weights of a transformer block into `b`. If `b`'s fields are already
 * allocated (reuse=streaming buffer), copy into them on `stream` (no malloc/free);
 * otherwise malloc fresh (preload path). `stream` is only used for the reuse path. */
static int qimg_load_block_s(hip_qimg_runner *r, int block_idx, qimg_block_gpu *b,
                             hipStream_t stream) {
    st_context *st = (st_context *)r->dit_st;
    char name[256];
    int ok = 1;

    /* BLK_W: upload as FP8 raw or F32 depending on use_fp8 */
    #define BLK_W(field, suffix) do { if (ok) { \
        snprintf(name, sizeof(name), "transformer_blocks.%d." suffix, block_idx); \
        if (b->field) { if (qimg_upload_weight_into(r, st, name, b->field, stream) != 0) ok = 0; } \
        else { b->field = qimg_upload_weight(r, st, name); if (!b->field) ok = 0; } \
    } } while(0)
    /* BLK_F32: always upload as F32 (biases, norms) */
    #define BLK_F32(field, suffix) do { if (ok) { \
        snprintf(name, sizeof(name), "transformer_blocks.%d." suffix, block_idx); \
        if (b->field) { if (qimg_st_upload_f32_into(st, name, b->field) != 0) ok = 0; } \
        else { b->field = qimg_st_upload_f32(st, name); if (!b->field) ok = 0; } \
    } } while(0)

    BLK_W(attn_q_w, "attn.to_q.weight"); BLK_F32(attn_q_b, "attn.to_q.bias");
    BLK_W(attn_k_w, "attn.to_k.weight"); BLK_F32(attn_k_b, "attn.to_k.bias");
    BLK_W(attn_v_w, "attn.to_v.weight"); BLK_F32(attn_v_b, "attn.to_v.bias");
    BLK_W(attn_out_w, "attn.to_out.0.weight"); BLK_F32(attn_out_b, "attn.to_out.0.bias");

    BLK_W(attn_add_q_w, "attn.add_q_proj.weight"); BLK_F32(attn_add_q_b, "attn.add_q_proj.bias");
    BLK_W(attn_add_k_w, "attn.add_k_proj.weight"); BLK_F32(attn_add_k_b, "attn.add_k_proj.bias");
    BLK_W(attn_add_v_w, "attn.add_v_proj.weight"); BLK_F32(attn_add_v_b, "attn.add_v_proj.bias");
    BLK_W(attn_add_out_w, "attn.to_add_out.weight"); BLK_F32(attn_add_out_b, "attn.to_add_out.bias");

    BLK_F32(norm_q_w, "attn.norm_q.weight");
    BLK_F32(norm_k_w, "attn.norm_k.weight");
    BLK_F32(norm_added_q_w, "attn.norm_added_q.weight");
    BLK_F32(norm_added_k_w, "attn.norm_added_k.weight");

    BLK_W(img_mod_w, "img_mod.1.weight"); BLK_F32(img_mod_b, "img_mod.1.bias");
    BLK_W(img_mlp_fc1_w, "img_mlp.net.0.proj.weight"); BLK_F32(img_mlp_fc1_b, "img_mlp.net.0.proj.bias");
    BLK_W(img_mlp_fc2_w, "img_mlp.net.2.weight"); BLK_F32(img_mlp_fc2_b, "img_mlp.net.2.bias");

    BLK_W(txt_mod_w, "txt_mod.1.weight"); BLK_F32(txt_mod_b, "txt_mod.1.bias");
    BLK_W(txt_mlp_fc1_w, "txt_mlp.net.0.proj.weight"); BLK_F32(txt_mlp_fc1_b, "txt_mlp.net.0.proj.bias");
    BLK_W(txt_mlp_fc2_w, "txt_mlp.net.2.weight"); BLK_F32(txt_mlp_fc2_b, "txt_mlp.net.2.bias");

    #undef BLK_W
    #undef BLK_F32

    if (!ok) {
        qimg_free_block(b);
        return -1;
    }
    return 0;
}

/* Preload path: fresh malloc, default stream. */
static int qimg_load_block(hip_qimg_runner *r, int block_idx, qimg_block_gpu *b) {
    return qimg_load_block_s(r, block_idx, b, 0);
}


/* ---- Kernel launch helpers ---- */

static void op_gemm(hip_qimg_runner *r, void *Y, void *W, void *X, void *bias,
                    int n_out, int n_in, int n_tok) {
    qimg_record_gemm_path(r, QIMG_GEMM_F32, n_tok, n_out, n_in);
    void *args[] = {&Y, &W, &X, &bias, &n_out, &n_in, &n_tok};
    unsigned gx = (unsigned)((n_out + 63) / 64);
    unsigned gy = (unsigned)((n_tok + 15) / 16);
    hipModuleLaunchKernel(r->fn_gemm, gx, gy, 1, 16, 16, 1,
                          0, NULL, args, NULL);
}

/* Lazily (re)allocate the FP8 activation scratch + per-row scales to fit
 * (M_pad × n_in) bytes / (M_pad × 4) bytes. Grows but never shrinks. */
static int qimg_ensure_act_scratch(hip_qimg_runner *r, size_t M_pad, size_t K) {
    size_t need_fp8 = M_pad * K;
    size_t need_sc = M_pad * sizeof(float);
    if (need_fp8 > r->act_fp8_bytes) {
        if (r->d_act_fp8) hipFree(r->d_act_fp8);
        if (hipMalloc(&r->d_act_fp8, need_fp8) != hipSuccess) {
            fprintf(stderr, "hip_qimg: hipMalloc(%.1f MB) FAILED for FP8 act scratch\n",
                    (float)need_fp8 / (1 << 20));
            r->d_act_fp8 = NULL; r->act_fp8_bytes = 0;
            return -1;
        }
        r->act_fp8_bytes = need_fp8;
        if (r->mem_stats_enabled)
            fprintf(stderr, "hip_qimg: FP8xFP8 act scratch grew to %.1f MB (M_pad=%zu K=%zu)\n",
                    (double)need_fp8 / (1024.0 * 1024.0), M_pad, K);
    }
    if (need_sc > r->act_scales_bytes) {
        if (r->d_act_scales) hipFree(r->d_act_scales);
        if (hipMalloc((void **)&r->d_act_scales, need_sc) != hipSuccess) {
            fprintf(stderr, "hip_qimg: hipMalloc FAILED for FP8 act scales\n");
            r->d_act_scales = NULL; r->act_scales_bytes = 0;
            return -1;
        }
        r->act_scales_bytes = need_sc;
        if (r->mem_stats_enabled)
            fprintf(stderr, "hip_qimg: FP8xFP8 scale scratch grew to %.3f MB\n",
                    (double)need_sc / (1024.0 * 1024.0));
    }
    return 0;
}

/* FP8 weight GEMM: W is raw FP8 bytes, dequanted via GPU LUT.
 * Dispatch order:
 *   1. FP8×FP8 WMMA + activation FP8 quant (gfx12, n_tok % 128 == 0,
 *      n_out % 128 == 0, K % 32 == 0) — only for ComfyUI-compatible
 *      --fast fp8_matrix_mult mode.
 *   2. BF16×FP8 WMMA matrix-core (gfx12, n_tok ≥ 16) — default FP8
 *      checkpoint compute path when the kernel is present.
 *   3. 128×128 tiled scalar LUT (n_tok ≥ 16) — fallback path
 *   4. 16×16 scalar LUT — fallback for small token batches
 */
/* Launch the extracted vendor (Tensile) FP8 GEMM: D[M,N] = A[N,K] (op=T) @
 * B[M,K] (op=N), scalar scaleA/B (=1). Mirrors rdna4/fp8/bench_fp8_extracted.
 * A operand = weights W[n_out,n_in], B operand = activations X_fp8[n_tok,n_in].
 * Bias is NOT applied here (null slot); caller adds it separately. */
#ifndef HIP_LAUNCH_PARAM_BUFFER_POINTER
#define HIP_LAUNCH_PARAM_BUFFER_POINTER ((void *)0x01)
#define HIP_LAUNCH_PARAM_BUFFER_SIZE    ((void *)0x02)
#define HIP_LAUNCH_PARAM_END            ((void *)0x03)
#endif
static int qimg_launch_fp8_vendor(hip_qimg_runner *r, void *Y, void *W,
                                  void *X_fp8, void *bias, int n_out, int n_in, int n_tok) {
    /* 172-byte kernarg layout (offsets from rdna4/fp8/bench_fp8_extracted). */
    unsigned char ka[176];
    memset(ka, 0, sizeof(ka));
    #define KAU32(off, v) do { uint32_t t_ = (uint32_t)(v); memcpy(ka + (off), &t_, 4); } while (0)
    #define KAPTR(off, p)  do { void *t_ = (void *)(p);     memcpy(ka + (off), &t_, sizeof(void *)); } while (0)
    #define KAF32(off, v) do { float t_ = (float)(v);       memcpy(ka + (off), &t_, 4); } while (0)
    KAU32(0,  1u);            /* GEMM_INFO   */
    KAU32(4,  0x02200001u);   /* INTERNAL0   */
    KAU32(8,  0x08010008u);   /* INTERNAL1   */
    KAU32(12, (unsigned)(n_out / 128));  /* NUMWG */
    KAU32(16, (unsigned)n_out);          /* SIZES_FREE0 = N */
    KAU32(20, (unsigned)n_tok);          /* SIZES_FREE1 = M */
    KAU32(24, 1u);                       /* SIZES_FREE2 = batch */
    KAU32(28, (unsigned)n_in);           /* SIZES_SUM0  = K */
    KAPTR(32, Y);     /* D */
    KAPTR(40, Y);     /* C */
    KAPTR(48, W);     /* A = weights [N,K] */
    KAPTR(56, X_fp8); /* B = activations [M,K] */
    KAU32(64, (unsigned)n_out); /* stride D0 = N */
    KAU32(72, (unsigned)n_out); /* stride C0 = N */
    KAU32(80, (unsigned)n_in);  /* stride A0 = K */
    KAU32(88, (unsigned)n_in);  /* stride B0 = K */
    KAF32(96, 1.0f);  /* alpha */
    KAF32(100, 0.0f); /* beta  */
    KAPTR(104, r->d_scale_one); /* scaleA */
    KAPTR(112, r->d_scale_one); /* scaleB */
    KAPTR(120, r->d_scale_one); /* scaleC */
    KAPTR(128, r->d_scale_one); /* scaleD */
    /* Fuse the per-column F32 bias via the kernel's bias slot (sym has _Bias_).
     * BIAS_TYPE 0 = F32, STRIDE_BIAS 0 = broadcast over rows. scaleAV null. */
    if (bias) {
        KAPTR(144, bias);
        KAU32(152, 0u);  /* BIAS_TYPE = F32 */
        KAU32(156, 0u);  /* STRIDE_BIAS */
    }
    #undef KAU32
    #undef KAPTR
    #undef KAF32
    size_t arg_size = 172;
    void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, ka,
                      HIP_LAUNCH_PARAM_BUFFER_SIZE,    &arg_size,
                      HIP_LAUNCH_PARAM_END};
    hipError_t e = hipModuleLaunchKernel(r->fn_fp8_vendor,
                                         (unsigned)(n_out / 128), (unsigned)(n_tok / 128), 1,
                                         128, 1, 1, 0, NULL, NULL, (void **)config);
    return e == hipSuccess ? 0 : -1;
}

static void op_gemm_fp8(hip_qimg_runner *r, void *Y, void *W, void *X, void *bias,
                        int n_out, int n_in, int n_tok) {
    hipFunction_t quant_fn = r->fp8_act_scale_clamp ? r->fn_quantize_act_clamp :
                             (r->fp8_act_scale_scalar ? r->fn_quantize_act_scalar : r->fn_quantize_act_perrow);
    if (r->use_fp8_fp8w && !r->prefer_bf16_wmma && r->fn_gemm_fp8_fp8_pgr2 &&
        quant_fn && n_tok > 0 &&
        qimg_allow_fp8_fp8_for_current_label(r) &&
        (n_tok % 128) == 0 && (n_out % 128) == 0 && (n_in % 32) == 0) {
        int M_pad = n_tok;  /* already 128-aligned per gate */
        if (qimg_ensure_act_scratch(r, (size_t)M_pad, (size_t)n_in) == 0) {
            void *d_x_fp8 = r->d_act_fp8;
            float *d_scales = r->d_act_scales;
            qimg_record_gemm_path(r, QIMG_GEMM_FP8_FP8, n_tok, n_out, n_in);
            qimg_maybe_quant_stats(r, X, n_tok, n_in, M_pad);
            /* Quantize: F32 X[n_tok, n_in] -> FP8 + row writeback scale. */
            int K = n_in;
            if (r->use_fp8_vendor && r->fn_fp8_vendor) {
                /* Vendor (Tensile) FP8 GEMM: scalar scale=1 quantize, then GEMM,
                 * then a separate per-column bias add. The vendor kernel uses a
                 * scalar scaleA/B, so the activation must be scale=1; per-tensor
                 * == per-row quant error for these activations (see README), so
                 * this is quality-neutral vs the hand-written per-row path. */
                void *qa[] = {&X, &d_x_fp8, &d_scales, &n_tok, &K, &M_pad};
                hipModuleLaunchKernel(r->fn_quantize_act_scalar,
                                      (unsigned)M_pad, 1, 1, 256, 1, 1, 0, NULL, qa, NULL);
                if (qimg_launch_fp8_vendor(r, Y, W, d_x_fp8, bias, n_out, n_in, n_tok) == 0)
                    return;
                /* vendor launch failed -> fall through to hand-written kernel. */
            }
            if (r->fp8_act_scale_scalar || r->fp8_act_scale_clamp) {
                void *qa[] = {&X, &d_x_fp8, &d_scales, &n_tok, &K, &M_pad};
                hipModuleLaunchKernel(quant_fn,
                                      (unsigned)M_pad, 1, 1, 256, 1, 1,
                                      0, NULL, qa, NULL);
            } else {
                float scale_div = r->fp8_act_scale_div;
                void *qa[] = {&X, &d_x_fp8, &d_scales, &n_tok, &K, &M_pad, &scale_div};
                hipModuleLaunchKernel(r->fn_quantize_act_perrow,
                                      (unsigned)M_pad, 1, 1, 256, 1, 1,
                                      0, NULL, qa, NULL);
            }
            /* GEMM: FP8 act × FP8 wt -> F32, scaled writeback. */
            void *ga[] = {&Y, &W, &d_x_fp8, &bias, &d_scales,
                          &n_out, &n_in, &n_tok, &M_pad};
            unsigned gx = (unsigned)(n_out / 128);
            unsigned gy = (unsigned)(M_pad / 128);
            hipModuleLaunchKernel(r->fn_gemm_fp8_fp8_pgr2, gx, gy, 1, 128, 1, 1,
                                  0, NULL, ga, NULL);
            return;
        }
        /* Alloc failure: fall through to BF16xFP8 / scalar paths. */
    }
    if (r->use_wmma && r->fn_gemm_fp8_wmma && n_tok >= 16) {
        qimg_record_gemm_path(r, QIMG_GEMM_BF16_WMMA, n_tok, n_out, n_in);
        void *args[] = {&Y, &W, &X, &bias, &n_out, &n_in, &n_tok};
        unsigned gx = (unsigned)((n_out + 127) / 128);
        unsigned gy = (unsigned)((n_tok + 127) / 128);
        hipModuleLaunchKernel(r->fn_gemm_fp8_wmma, gx, gy, 1, 256, 1, 1,
                              0, NULL, args, NULL);
        return;
    }
    if (r->fn_gemm_opt_fp8 && n_tok >= 16) {
        qimg_record_gemm_path(r, QIMG_GEMM_FP8_OPT, n_tok, n_out, n_in);
        /* gemm_opt_fp8: Y[M,N] = X[M,K] × W[N,K]^T  (N=n_out, K=n_in, M=n_tok) */
        void *args[] = {&Y, &W, &X, &bias, &n_out, &n_in, &n_tok};
        unsigned gx = (unsigned)((n_out + 127) / 128);
        unsigned gy = (unsigned)((n_tok + 127) / 128);
        hipModuleLaunchKernel(r->fn_gemm_opt_fp8, gx, gy, 1, 256, 1, 1,
                              0, NULL, args, NULL);
        return;  /* BF16 truncation fused into kernel */
    }
    qimg_record_gemm_path(r, QIMG_GEMM_FP8_SCALAR, n_tok, n_out, n_in);
    void *args[] = {&Y, &W, &X, &bias, &n_out, &n_in, &n_tok};
    unsigned gx = (unsigned)((n_out + 63) / 64);
    unsigned gy = (unsigned)((n_tok + 15) / 16);
    hipModuleLaunchKernel(r->fn_gemm_fp8, gx, gy, 1, 16, 16, 1,
                          0, NULL, args, NULL);
}

/* Weight GEMM: dispatch FP8 or F32 based on runner config */
static void op_wgemm(hip_qimg_runner *r, void *Y, void *W, void *X, void *bias,
                     int n_out, int n_in, int n_tok) {
    if (r->use_fp8) op_gemm_fp8(r, Y, W, X, bias, n_out, n_in, n_tok);
    else            op_gemm(r, Y, W, X, bias, n_out, n_in, n_tok);
}

static void op_bf16_trunc(hip_qimg_runner *r, void *x, int n) {
    if (r->fn_ew_trunc && r->fast_ew && n % 4 == 0) { long nl = n; void *a[] = {&x, &nl};
        hipModuleLaunchKernel(r->fn_ew_trunc, (unsigned)((nl / 4 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a, NULL); return; }
    void *args[] = {&x, &n};
    hipModuleLaunchKernel(r->fn_bf16_trunc, (unsigned)((n+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
}

/* Weight GEMM + BF16 truncation */
static void op_wgemm_bf16(hip_qimg_runner *r, void *Y, void *W, void *X, void *bias,
                          int n_out, int n_in, int n_tok) {
    if (r->act_fp8_rt && r->fn_act_fp8_rt) {  /* CUDA-repro: lossy fp8/448 acts, accurate GEMM */
        void *a[] = {&X, &n_in}; hipModuleLaunchKernel(r->fn_act_fp8_rt, (unsigned)n_tok, 1, 1, 256, 1, 1, 0, NULL, a, NULL);
    }
    if (r->w_int8_rt && r->fn_w_int8_rt && !r->use_fp8) {  /* int8 g64 weight precision check (bf16 src) */
        void *a[] = {&W, &n_in}; hipModuleLaunchKernel(r->fn_w_int8_rt, (unsigned)n_out, 1, 1, 1, 1, 1, 0, NULL, a, NULL);
    }
    if (r->w_int4_rt && r->fn_w_int4_rt && !r->use_fp8) {  /* simple RTN int4 g16 weight precision check */
        void *a[] = {&W, &n_in}; hipModuleLaunchKernel(r->fn_w_int4_rt, (unsigned)n_out, 1, 1, 1, 1, 1, 0, NULL, a, NULL);
    }
    hipFunction_t quant_fn = r->fp8_act_scale_clamp ? r->fn_quantize_act_clamp :
                             (r->fp8_act_scale_scalar ? r->fn_quantize_act_scalar : r->fn_quantize_act_perrow);
    int fp8_fp8_eligible = (r->use_fp8_fp8w && !r->prefer_bf16_wmma && r->fn_gemm_fp8_fp8_pgr2 &&
                             quant_fn && qimg_allow_fp8_fp8_for_current_label(r) &&
                             (n_tok % 128) == 0 && (n_out % 128) == 0 && (n_in % 32) == 0);
    if (r->use_fp8 && (r->fn_gemm_opt_fp8 || (r->use_wmma && r->fn_gemm_fp8_wmma) || fp8_fp8_eligible) && n_tok >= 16) {
        /* Optimized FP8 paths produce already-effectively-BF16 outputs:
         *  - gemm_opt_fp8 has fused BF16 trunc on writeback
         *  - WMMA path computes BF16×BF16 with F32 accum; downstream code is
         *    tolerant of either F32 or BF16-truncated outputs, so skip the
         *    extra trunc pass to save a kernel launch. */
        op_gemm_fp8(r, Y, W, X, bias, n_out, n_in, n_tok);
        return;
    }
    op_wgemm(r, Y, W, X, bias, n_out, n_in, n_tok);
    op_bf16_trunc(r, Y, n_out * n_tok);
}

/* Like op_wgemm_bf16 but with explicit per-weight FP8 flag. Used for global
 * GEMM weights when the checkpoint is mixed-dtype (some globals are BF16
 * stored as F32 device buffers, others are FP8 raw bytes). */
static void op_wgemm_bf16_auto(hip_qimg_runner *r, int is_fp8,
                                void *Y, void *W, void *X, void *bias,
                                int n_out, int n_in, int n_tok) {
    if (is_fp8) {
        op_wgemm_bf16(r, Y, W, X, bias, n_out, n_in, n_tok);
        return;
    }
    /* F32 weight path: gemm_f32_f32 + downstream BF16 trunc to keep
     * activation magnitudes consistent with the FP8 path's output. */
    op_gemm(r, Y, W, X, bias, n_out, n_in, n_tok);
    op_bf16_trunc(r, Y, n_out * n_tok);
}

/* F32-only GEMM + BF16 truncation (for non-weight GEMMs) */
static void op_gemm_bf16(hip_qimg_runner *r, void *Y, void *W, void *X, void *bias,
                         int n_out, int n_in, int n_tok) {
    op_gemm(r, Y, W, X, bias, n_out, n_in, n_tok);
    op_bf16_trunc(r, Y, n_out * n_tok);
}

/* Unfused W4A16 SVDQuant linear: Y[n_tok,n_out] = (W·wscale/smooth)@X + lora_up@(lora_down@X) + bias.
 * Verified-correct, perf-naive (per-call dense materialize + f32 GEMMs); the fused dequant-LDS WMMA kernel
 * replaces the W-materialize later. L = &int4_linears[block*PER_BLOCK + slot]. X is F32 [n_tok,n_in]. */
/* INT8 SmoothQuant W8A8 linear: quant X per-token to int8 (dividing by `smooth` if non-NULL),
 * int8xint8->int32 dp4a GEMM with fused dequant (xscale[t]*wscale[o]) + bias -> f32 Y[n_tok,n_out].
 * Wq is the (streamed) int8 weight [n_out,n_in]; wscale[n_out]/smooth[n_in] are resident. */
static void op_gemm_int8(hip_qimg_runner *r, void *Y, void *Wq, void *wscale, void *smooth,
                         void *X, void *bias, int n_out, int n_in, int n_tok) {
    size_t xqb = (size_t)n_tok * n_in;
    if (xqb > r->i8_xq_cap) { if (r->d_xq_int8) { hipDeviceSynchronize(); hipFree(r->d_xq_int8); }
        hipMalloc(&r->d_xq_int8, xqb); r->i8_xq_cap = xqb; }
    size_t isb = (size_t)n_tok * 4;
    if (isb > r->i8_is_cap) { if (r->d_x_iscale) { hipDeviceSynchronize(); hipFree(r->d_x_iscale); }
        hipMalloc((void **)&r->d_x_iscale, isb); r->i8_is_cap = isb; }
    void *qa[] = {&X, &smooth, &r->d_xq_int8, &r->d_x_iscale, &n_tok, &n_in};
    hipModuleLaunchKernel(r->fn_quant_act_int8, (unsigned)n_tok, 1, 1, 256, 1, 1, 0, NULL, qa, NULL);
    void *ga[] = {&Y, &Wq, &wscale, &r->d_xq_int8, &r->d_x_iscale, &bias, &n_out, &n_in, &n_tok};
    static int i8_dp4a = -1; if (i8_dp4a < 0) i8_dp4a = getenv("QIMG_INT8_DP4A") ? 1 : 0;
    if (r->fn_gemm_w8a8_pgr2 && !i8_dp4a && (n_tok % 128) == 0 && (n_out % 128) == 0 && (n_in % 32) == 0) {
        /* Pipelined int8 WMMA (double-buffered LDS) — the fast path for the big img linears. */
        void *gp[] = {&Y, &Wq, &r->d_xq_int8, &bias, &r->d_x_iscale, &wscale, &n_out, &n_in, &n_tok, &n_tok};
        hipModuleLaunchKernel(r->fn_gemm_w8a8_pgr2, (unsigned)(n_out / 128), (unsigned)(n_tok / 128), 1, 128, 1, 1, 0, NULL, gp, NULL);
    } else if (r->fn_gemm_w8a8_wmma && !i8_dp4a) {  /* simple int8 WMMA: any size (n_tok=1/19 tails), zero-padded — faster than scalar dp4a even with tile waste */
        hipModuleLaunchKernel(r->fn_gemm_w8a8_wmma, (unsigned)((n_out + 127) / 128), (unsigned)((n_tok + 127) / 128), 1, 256, 1, 1, 0, NULL, ga, NULL);
    } else {  /* scalar dp4a fallback (QIMG_INT8_DP4A=1 or no WMMA) */
        hipModuleLaunchKernel(r->fn_gemm_w8a8, (unsigned)((n_out + 127) / 128), (unsigned)n_tok, 1, 128, 1, 1, 0, NULL, ga, NULL);
    }
    /* One-shot kernel self-test: host reference = (Wq*wscale)·(x/smooth)+bias, vs the GEMM Y. */
    static int i8_dbg_done = 0;
    if (getenv("QIMG_INT8_DEBUG") && !i8_dbg_done && n_tok >= 64 && n_tok <= 256) {
        i8_dbg_done = 1; hipDeviceSynchronize();
        signed char *hW = malloc((size_t)n_out*n_in); float *hws = malloc((size_t)n_out*4);
        float *hsm = smooth ? malloc((size_t)n_in*4) : NULL, *hX = malloc((size_t)n_tok*n_in*4);
        float *hY = malloc((size_t)n_tok*n_out*4), *hb = bias ? malloc((size_t)n_out*4) : NULL;
        hipMemcpy(hW, Wq, (size_t)n_out*n_in, hipMemcpyDeviceToHost);
        hipMemcpy(hws, wscale, (size_t)n_out*4, hipMemcpyDeviceToHost);
        if (hsm) hipMemcpy(hsm, smooth, (size_t)n_in*4, hipMemcpyDeviceToHost);
        hipMemcpy(hX, X, (size_t)n_tok*n_in*4, hipMemcpyDeviceToHost);
        hipMemcpy(hY, Y, (size_t)n_tok*n_out*4, hipMemcpyDeviceToHost);
        if (hb) hipMemcpy(hb, bias, (size_t)n_out*4, hipMemcpyDeviceToHost);
        double dot=0, nr=0, ng=0; int t=0;
        for (int o=0;o<n_out;o++){ double acc=0; for(int k=0;k<n_in;k++){ double xv=hX[(size_t)t*n_in+k]; if(hsm)xv/=hsm[k];
            acc += (double)hW[(size_t)o*n_in+k]*hws[o]*xv; } if(hb)acc+=hb[o];
            double g=hY[(size_t)t*n_out+o]; dot+=acc*g; nr+=acc*acc; ng+=g*g; }
        fprintf(stderr,"[int8dbg] n_out=%d n_in=%d n_tok=%d smooth=%d cos(gpu,host)=%.5f ||host||=%.3g ||gpu||=%.3g\n",
                n_out,n_in,n_tok,smooth?1:0, dot/(sqrt(nr)*sqrt(ng)+1e-30), sqrt(nr), sqrt(ng));
        free(hW);free(hws);free(hX);free(hY); if(hsm)free(hsm); if(hb)free(hb);
    }
}

/* ---- tiled WMMA path (qimg_gemm_wmma.hip) ---- */
#define QIMG_LORA_SPLITS 8
static void qimg_tl_cast(hip_qimg_runner *r, unsigned short *Xb, const void *X, const void *smooth, int K, long n) {
    void *a[] = {&Xb, (void*)&X, (void*)&smooth, &K, &n};   /* 8 elements per thread (K % 8 == 0) */
    hipModuleLaunchKernel(r->fn_cast_bf16, (unsigned)((n / 8 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a, NULL);
}
static void qimg_tl_gemm_full(hip_qimg_runner *r, int int4, void *Y, const void *W, const void *S,
                         const unsigned short *X, const void *bias, int N, int K, int M, int accum, int splits,
                         const unsigned short *X2, const void *W2, int K2) {
    /* Tile choice: narrow N (LoRA rank) -> 64x64 for CTA count; small M -> 64x128;
     * else variant (QIMG_TILED_VARIANT): 0 = 128x128/128thr, 1 = 128x128/256thr, 2 = 128x256/256thr. */
    hipFunction_t f; int bm, bn, thr;
    if (int4 == 2) {   /* int8 weights */
        if (M <= 64) { f = r->fn_qg_i8_64; bm = 64; bn = 128; thr = 128; }
        else         { f = r->fn_qg_i8_w8; bm = 128; bn = 128; thr = 256; }
    } else
    if (!int4 && N <= 128)      { f = r->fn_qg_bf16_64x64; bm = 64; bn = 64; thr = 128; }
    else if (M <= 64)           { f = int4 ? r->fn_qg_i4_64 : r->fn_qg_bf16_64; bm = 64; bn = 128; thr = 128; }
    else if (r->tl_variant == 2 && int4) { f = r->fn_qg_i4_256; bm = 128; bn = 256; thr = 256; }
    else if (r->tl_variant >= 1) { f = int4 ? (r->fn_qg_i4w_w8 ? r->fn_qg_i4w_w8 : r->fn_qg_i4_w8) : r->fn_qg_bf16_w8; bm = 128; bn = 128; thr = 256; }
    else                        { f = int4 ? r->fn_qg_i4_128 : r->fn_qg_bf16_128; bm = 128; bn = 128; thr = 128; }
    void *a[] = {&Y, (void*)&W, (void*)&S, (void*)&X, (void*)&bias, &N, &K, &M, &accum, (void*)&X2, (void*)&W2, &K2};
    unsigned tiles = (unsigned)(((M + bm - 1) / bm) * ((N + bn - 1) / bn));  /* 1-D grouped grid */
    hipModuleLaunchKernel(f, tiles, (unsigned)splits, 1, thr, 1, 1, 0, NULL, a, NULL);
}
static void qimg_tl_gemm_split(hip_qimg_runner *r, int int4, void *Y, const void *W, const void *S,
                         const unsigned short *X, const void *bias, int N, int K, int M, int accum, int splits) {
    qimg_tl_gemm_full(r, int4, Y, W, S, X, bias, N, K, M, accum, splits, NULL, NULL, 0);
}
static void qimg_tl_gemm(hip_qimg_runner *r, int int4, void *Y, const void *W, const void *S,
                         const unsigned short *X, const void *bias, int N, int K, int M, int accum) {
    qimg_tl_gemm_split(r, int4, Y, W, S, X, bias, N, K, M, accum, 1);
}
static int qimg_tl_reserve(hip_qimg_runner *r, size_t x, size_t dt, int need_xb) {
    if (x > r->tl_x_cap || (need_xb && !r->tl_xb)) {
        hipDeviceSynchronize(); hipFree(r->tl_xs); hipFree(r->tl_xb); r->tl_xs = r->tl_xb = NULL; r->tl_x_cap = 0;
        if (hipMalloc((void**)&r->tl_xs, x * 2) != hipSuccess ||
            (need_xb && hipMalloc((void**)&r->tl_xb, x * 2) != hipSuccess)) {
            { size_t fr = 0, tot = 0; hipMemGetInfo(&fr, &tot);
              fprintf(stderr, "hip_qimg: tiled int4 scratch alloc failed (%.0f MB, %.0f MB free)\n", (double)x * 2 * (need_xb ? 2 : 1) / 1048576, (double)fr / 1048576); }
            hipFree(r->tl_xs); r->tl_xs = NULL; return -1;
        }
        r->tl_x_cap = x;
    }
    if (dt > r->tl_dt_cap) {
        hipDeviceSynchronize(); hipFree(r->tl_dtb); hipFree(r->i4_dt); r->tl_dtb = NULL; r->i4_dt = NULL; r->tl_dt_cap = r->i4_dt_cap = 0;
        if (hipMalloc((void**)&r->tl_dtb, dt * 2) != hipSuccess || hipMalloc((void**)&r->i4_dt, dt * 4 * QIMG_LORA_SPLITS) != hipSuccess) {
            fprintf(stderr, "hip_qimg: tiled LoRA scratch alloc failed\n"); return -1;
        }
        r->tl_dt_cap = dt; r->i4_dt_cap = dt;
    }
    return 0;
}
/* lora_down is pre-multiplied by smooth at load (qimg_fold_smooth_into_lora), so the LoRA reuses the
 * smoothed bf16 activations: X@ld^T == (X/smooth)@(ld*smooth)^T. */
static void qimg_tiled_int4_linear(hip_qimg_runner *r, void *Y, void *X, const qimg_int4_linear *L, int n_tok) {
    int n_out = L->n_out, n_in = L->n_in, rk = L->rank;
    long nx = (long)n_tok * n_in;
    int need_xb = rk > 0 && L->lora_down && L->smooth && !L->lora_folded;
    int act = r->pending_gelu ? 2 : 0;   /* caller asked for GELU fused into this linear's epilogue */
    if (qimg_tl_reserve(r, (size_t)nx, (size_t)(rk > 0 ? rk : 1) * n_tok, need_xb) != 0) { r->tiled_oom = 1; return; }
    qimg_tl_cast(r, r->tl_xs, X, L->smooth, n_in, nx);                       /* bf16(X / smooth) */
    /* hipBLASLt (QIMG_BLASLT=1): Y = (X/s) . dequant(W)^T, then the rank-r LoRA up (+bias, +GELU) accumulates
     * with the tiled kernel, or bias/GELU alone run in ew_bias_act4. In isolation the fused tiled GEMM still wins
     * the INT4+LoRA linears at K = 3072, but inside the DiT routing every large linear here is fastest
     * (1024^2 + one reference, real pack: 3.74 -> 3.47 s per call; INT8/INT4-only routing 3.60 s). */
    int use_bl = r->blaslt_qgemm && n_tok >= 1024 && n_out % 4 == 0 && n_in % 64 == 0 && !need_xb;
    if (use_bl) {
        if (r->blaslt_qgemm(r->blaslt_ctx, (float *)Y, r->tl_xs, (const unsigned char *)L->qint4, (const unsigned short *)L->wscale,
                            L->bits == 8 ? 8 : 4, n_out, n_in, n_tok) == 0) {
            if (L->bits != 8 && rk > 0 && L->lora_down) {
                int splits = n_in >= 2048 ? QIMG_LORA_SPLITS : 1; long nd = (long)n_tok * rk;
                qimg_tl_gemm_split(r, 0, r->i4_dt, L->lora_down, NULL, r->tl_xs, NULL, rk, n_in, n_tok, 0, splits);
                void *ra[] = {&r->tl_dtb, &r->i4_dt, &splits, &nd};
                hipModuleLaunchKernel(r->fn_splitk_bf16, (unsigned)((nd + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ra, NULL);
                qimg_tl_gemm(r, 0, Y, L->lora_up, NULL, r->tl_dtb, L->bias, n_out, rk, n_tok, 1 | act);
            } else if (L->bias || act) {
                long ny = (long)n_tok * n_out; const void *b = L->bias; int no = n_out;
                void *ba[] = {&Y, (void *)&b, &no, &ny, &act};
                hipModuleLaunchKernel(r->fn_bias_act, (unsigned)((ny / 4 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ba, NULL);
            }
            if (act) r->gelu_fused = 1;
            return;
        }
        fprintf(stderr, "hip_qimg: hipBLASLt linear failed (%d x %d, M=%d); tiled kernel from here on\n", n_out, n_in, n_tok);
        r->blaslt_qgemm = NULL;
    }
    if (L->bits == 8) {   /* plain int8-g64 weight, no low-rank branch */
        qimg_tl_gemm(r, 2, Y, L->qint4, L->wscale, r->tl_xs, L->bias, n_out, n_in, n_tok, act);
        if (act) r->gelu_fused = 1;
        return;
    }
    if (rk > 0 && L->lora_down) {
        /* dt = X @ ld^T first (split-K), then one GEMM: Y = [X/s | dt] @ [Wq | lora_up]^T + bias. */
        const unsigned short *xa = L->smooth && !L->lora_folded ? NULL : r->tl_xs;
        if (!xa) { qimg_tl_cast(r, r->tl_xb, X, NULL, n_in, nx); xa = r->tl_xb; }
        int splits = n_in >= 2048 ? QIMG_LORA_SPLITS : 1; long nd = (long)n_tok * rk;
        qimg_tl_gemm_split(r, 0, r->i4_dt, L->lora_down, NULL, xa, NULL, rk, n_in, n_tok, 0, splits);
        void *ra[] = {&r->tl_dtb, &r->i4_dt, &splits, &nd};
        hipModuleLaunchKernel(r->fn_splitk_bf16, (unsigned)((nd + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ra, NULL);
        qimg_tl_gemm_full(r, 1, Y, L->qint4, L->wscale, r->tl_xs, L->bias, n_out, n_in, n_tok, act, 1,
                          r->tl_dtb, L->lora_up, rk);
    } else
        qimg_tl_gemm(r, 1, Y, L->qint4, L->wscale, r->tl_xs, L->bias, n_out, n_in, n_tok, act);
    if (act) r->gelu_fused = 1;
}

/* GGUF quant W[n_out, n_in] -> BF16 scratch (reused by every linear; same-stream ordering keeps it safe). */
static void *qimg_gg_dequant(hip_qimg_runner *r, void *W, int type, int n_out, int n_in) {
    if (type == 30) return W;   /* GGML_TYPE_BF16 */
    int k = type == 12 ? 0 : type == 13 ? 1 : type == 14 ? 2 : type == 8 ? 3 : -1;
    if (k < 0 || !r->gg_wb || (size_t)n_out * n_in > r->gg_wb_cap) return NULL;
    void *a[] = {&r->gg_wb, &W, &n_out, &n_in};
    hipModuleLaunchKernel(r->fn_gg[k], (unsigned)n_out, (unsigned)((n_in + 255) / 256), 1, 256, 1, 1, 0, NULL, a, NULL);
    return r->gg_wb;
}

/* Dense BF16 weight [n_out, n_in] (streamed or resident) through the tiled WMMA GEMM; X is F32. The output
 * is BF16-rounded like the diffusers BF16 module; fc1 takes the fused GELU epilogue (pending_gelu). */
static void qimg_bf16_linear(hip_qimg_runner *r, void *Y, void *W, void *X, void *bias, int n_out, int n_in, int n_tok,
                             void *lora_down, void *lora_up, int rank) {
    long nx = (long)n_tok * n_in; int act = r->pending_gelu ? 2 : 0;
    if (!W || qimg_tl_reserve(r, (size_t)nx, (size_t)(rank > 0 ? rank : 1) * n_tok, 0) != 0) { r->step_error = 1; return; }
    qimg_tl_cast(r, r->tl_xs, X, NULL, n_in, nx);
    if (rank > 0) {   /* dt = X down^T (split-K), then Y = [X | dt] [W | up]^T + bias in one GEMM */
        int splits = n_in >= 2048 ? QIMG_LORA_SPLITS : 1; long nd = (long)n_tok * rank;
        qimg_tl_gemm_split(r, 0, r->i4_dt, lora_down, NULL, r->tl_xs, NULL, rank, n_in, n_tok, 0, splits);
        void *ra[] = {&r->tl_dtb, &r->i4_dt, &splits, &nd};
        hipModuleLaunchKernel(r->fn_splitk_bf16, (unsigned)((nd + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ra, NULL);
        qimg_tl_gemm_full(r, 0, Y, W, NULL, r->tl_xs, bias, n_out, n_in, n_tok, act, 1, r->tl_dtb, lora_up, rank);
    } else
    qimg_tl_gemm(r, 0, Y, W, NULL, r->tl_xs, bias, n_out, n_in, n_tok, act);
    op_bf16_trunc(r, Y, n_out * n_tok);
    if (act) r->gelu_fused = 1;
}

/* In place: lora_down[j,k] *= smooth[k] (bf16 RNE). After this the legacy LoRA path is invalid. */
static void qimg_fold_smooth_into_lora(qimg_int4_linear *L) {
    if (!L->smooth || !L->lora_down || L->rank <= 0 || L->lora_folded) return;
    size_t n = (size_t)L->rank * L->n_in;
    uint16_t *ld = (uint16_t*)malloc(n * 2); float *sm = (float*)malloc((size_t)L->n_in * 4);
    hipMemcpy(ld, L->lora_down, n * 2, hipMemcpyDeviceToHost); hipMemcpy(sm, L->smooth, (size_t)L->n_in * 4, hipMemcpyDeviceToHost);
    for (size_t i = 0; i < n; i++) {
        unsigned u = (unsigned)ld[i] << 16; float v; memcpy(&v, &u, 4); v *= sm[i % L->n_in];
        memcpy(&u, &v, 4); u += ((u >> 16) & 1u) + 0x7FFFu; ld[i] = (uint16_t)(u >> 16);
    }
    hipMemcpy(L->lora_down, ld, n * 2, hipMemcpyHostToDevice); free(ld); free(sm); L->lora_folded = 1;
}

static void op_int4_linear(hip_qimg_runner *r, void *Y, void *X, const qimg_int4_linear *L, int n_tok) {
    int n_out = L->n_out, n_in = L->n_in, gs = L->group_size, rk = L->rank;
    if (L->bits == 8 && !(r->use_tiled && r->fn_qg_i8_w8)) { fprintf(stderr, "hip_qimg: int8 linear needs the tiled GEMM\n"); r->step_error = 1; return; }
    if (r->use_tiled && gs == 64 && (n_in % 64) == 0 && (rk % 32) == 0) {
        qimg_tiled_int4_linear(r, Y, X, L, n_tok);
        if (!r->tiled_oom) return;
        r->tiled_oom = 0;
        if (L->lora_folded) { r->step_error = 1; return; }  /* legacy LoRA expects unsmoothed X: fail the step */
        /* out of scratch: fall through to the legacy kernels for this call */
    }
    /* Simple RTN int4-g16 path (no swizzle/LoRA/smooth): plain nibble + per-g16
     * bf16 scale via the validated gemm_int4w_g16 kernel. */
    if (gs == 16 && r->fn_gemm_int4w_g16) {
        void *ga[] = {&Y, (void*)&L->qint4, (void*)&L->wscale, &X, (void*)&L->bias, &n_out, &n_in, &n_tok};
        hipModuleLaunchKernel(r->fn_gemm_int4w_g16, (unsigned)((n_out+127)/128),
                              (unsigned)((n_tok+127)/128), 1, 256, 1, 1, 0, NULL, ga, NULL);
        return;
    }
    /* fused W4A16: dequant-in-LDS bf16 WMMA (main+smooth+bias) — replaces dense materialize */
    void *ga[]={&Y,(void*)&L->qint4,&X,(void*)&L->bias,(void*)&L->wscale,(void*)&L->smooth,&n_out,&n_in,&n_tok};
    hipModuleLaunchKernel(r->fn_gemm_int4w,(unsigned)((n_out+127)/128),(unsigned)((n_tok+127)/128),1,256,1,1,0,NULL,ga,NULL);
    if (rk > 0 && L->lora_down && r->fn_gemm_bf16w && !r->int4_lora_f32) {
        /* rank-r residual on BF16 WMMA: dt[n_tok,rk] = X@lora_down^T ; Y += dt@lora_up^T.
         * Same-stream ordering protects the shared dt scratch; only regrowth syncs. */
        if ((size_t)rk*n_tok > r->i4_dt_cap) { hipDeviceSynchronize(); hipFree(r->i4_dt); hipMalloc(&r->i4_dt,(size_t)rk*n_tok*4); r->i4_dt_cap=(size_t)rk*n_tok; }
        void *dt=r->i4_dt; int zero=0, one=1;
        void *a1[]={&dt,(void*)&L->lora_down,&X,&rk,&n_in,&n_tok,&zero};
        hipModuleLaunchKernel(r->fn_gemm_bf16w,(unsigned)((rk+127)/128),(unsigned)((n_tok+127)/128),1,256,1,1,0,NULL,a1,NULL);
        void *a2[]={&Y,(void*)&L->lora_up,&dt,&n_out,&rk,&n_tok,&one};
        hipModuleLaunchKernel(r->fn_gemm_bf16w,(unsigned)((n_out+127)/128),(unsigned)((n_tok+127)/128),1,256,1,1,0,NULL,a2,NULL);
        return;
    }
    if (rk > 0 && L->lora_down) {                                     /* legacy scalar f32 residual (QIMG_INT4_LORA_F32=1) */
        if (!r->i4_ldf) { hipMalloc(&r->i4_ldf,(size_t)128*12288*4); hipMalloc(&r->i4_luf,(size_t)18432*128*4); }
        /* Growing these shared scratch buffers means hipFree+hipMalloc; sync
         * first so we never free a buffer a prior launch is still reading. Skip
         * and the GEMM faults at the first bigger output (img_mlp_fc1, 12288) and
         * the whole queue hangs. */
        if ((size_t)rk*n_tok > r->i4_dt_cap) { hipDeviceSynchronize(); hipFree(r->i4_dt); hipMalloc(&r->i4_dt,(size_t)rk*n_tok*4); r->i4_dt_cap=(size_t)rk*n_tok; }
        if ((size_t)n_out*n_tok > r->i4_dly_cap) { hipDeviceSynchronize(); hipFree(r->i4_dly); hipMalloc(&r->i4_dly,(size_t)n_out*n_tok*4); r->i4_dly_cap=(size_t)n_out*n_tok; }
        float *ldf=r->i4_ldf,*luf=r->i4_luf,*dt=r->i4_dt,*dly=r->i4_dly;
        int ldn=rk*n_in, lun=n_out*rk; void *e1[]={(void*)&L->lora_down,&ldf,&ldn}, *e2[]={(void*)&L->lora_up,&luf,&lun};
        hipModuleLaunchKernel(r->fn_expand_bf16,(unsigned)((ldn+255)/256),1,1,256,1,1,0,NULL,e1,NULL);
        hipModuleLaunchKernel(r->fn_expand_bf16,(unsigned)((lun+255)/256),1,1,256,1,1,0,NULL,e2,NULL);
        op_gemm(r, dt, ldf, X, NULL, rk, n_in, n_tok); op_gemm(r, dly, luf, dt, NULL, n_out, rk, n_tok);
        int ny=n_out*n_tok; void *aa[]={&Y,&dly,&ny}; hipModuleLaunchKernel(r->fn_add,(unsigned)((ny+255)/256),1,1,256,1,1,0,NULL,aa,NULL);
        /* Drain before the next linear reuses the shared dt/dly scratch: 60
         * blocks x ~6 unsynced launches each overruns the queue and deadlocks
         * at the final block. ~0.06 ms/step cost; safe. */
        hipDeviceSynchronize();
    }
}

/* Route a block projection: int4 descriptor[blk*12+slot] when a logical-INT4 DiT is loaded, else BF16 weight. */
static void op_proj(hip_qimg_runner *r, void *Y, void *W, void *X, void *bias,
                    int n_out, int n_in, int n_tok, int blk, int slot) {
    /* Calibration: accumulate this linear's per-input-channel activation max-abs (offline SVDQuant smoothing).
     * Hooks the activation X before the GEMM; works in the bf16/fp8 path (collected before any INT4 exists). */
    if (r->calib_dump_path && r->fn_calib_amax && X && blk >= 0 && slot >= 0
        && blk * 12 + slot < QIMG_CALIB_MAXSLOT) {
        int idx = blk * 12 + slot;
        if (!r->calib_amax[idx] && hipMalloc(&r->calib_amax[idx], (size_t)n_in * 4) == hipSuccess) {
            hipMemset(r->calib_amax[idx], 0, (size_t)n_in * 4);
            r->calib_nin[idx] = n_in;
        }
        if (r->calib_amax[idx]) {
            void *ca[] = {&r->calib_amax[idx], &X, &n_tok, &n_in};
            hipModuleLaunchKernel(r->fn_calib_amax, (unsigned)((n_in + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ca, NULL);
        }
    }
    if (r->use_int4 && r->int4_linears) { op_int4_linear(r, Y, X, &r->int4_linears[(size_t)blk*12 + slot], n_tok); return; }
    if (r->use_ggw) { W = qimg_gg_dequant(r, W, r->gg_type[(size_t)blk * 12 + slot], n_out, n_in); if (!W) { r->step_error = 1; return; } }
    if (r->use_bf16w) {
        int rk = r->st_lrank ? r->st_lrank[(size_t)blk * 12 + slot] : 0;
        void *ld = rk ? (char *)r->cur_chunk + r->st_ldofs[(size_t)blk * 12 + slot] : NULL;
        void *lu = rk ? (char *)r->cur_chunk + r->st_luofs[(size_t)blk * 12 + slot] : NULL;
        qimg_bf16_linear(r, Y, W, X, bias, n_out, n_in, n_tok, ld, lu, rk); return; }
    if (r->use_int8 && r->i8_ws) {   /* W is the streamed int8 weight; scales resident at [blk,slot] */
        size_t ix = (size_t)blk * QIMG_I8_PER_BLOCK + slot;
        op_gemm_int8(r, Y, W, r->i8_ws[ix], r->use_int8_smooth ? r->i8_sm[ix] : NULL, X, bias, n_out, n_in, n_tok);
        return;
    }
    op_wgemm_bf16(r, Y, W, X, bias, n_out, n_in, n_tok);
}

static void op_silu(hip_qimg_runner *r, void *x, int n) {
    void *args[] = {&x, &n};
    hipModuleLaunchKernel(r->fn_silu, (unsigned)((n+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
}

static void op_gelu(hip_qimg_runner *r, void *x, int n) {
    if (r->fn_ew_gelu && r->fast_ew && n % 4 == 0) { long nl = n; void *a[] = {&x, &nl};
        hipModuleLaunchKernel(r->fn_ew_gelu, (unsigned)((nl / 4 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a, NULL); return; }
    void *args[] = {&x, &n};
    hipModuleLaunchKernel(r->fn_gelu, (unsigned)((n+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
}

static void op_adaln(hip_qimg_runner *r, void *out, void *x,
                     void *shift, void *scale, int N, int dim) {
    if (r->fn_ew_adaln && r->fast_ew && dim % 1024 == 0 && dim <= 4096) { void *a[] = {&out, &x, &shift, &scale, &dim};
        hipModuleLaunchKernel(r->fn_ew_adaln, (unsigned)N, 1, 1, 256, 1, 1, 0, NULL, a, NULL); return; }
    void *args[] = {&out, &x, &shift, &scale, &N, &dim};
    hipModuleLaunchKernel(r->fn_adaln, (unsigned)N, 1, 1, 256, 1, 1,
                          256 * sizeof(float), NULL, args, NULL);
}

static void op_rmsnorm_ph(hip_qimg_runner *r, void *x, void *w,
                          int N, int n_heads, int head_dim) {
    if (r->fn_ew_rms && r->fast_ew && head_dim == 128) { void *a[] = {&x, &w, &N, &n_heads};
        hipModuleLaunchKernel(r->fn_ew_rms, (unsigned)(((long)N * n_heads + 7) / 8), 1, 1, 256, 1, 1, 0, NULL, a, NULL); return; }
    void *args[] = {&x, &w, &N, &n_heads, &head_dim};
    hipModuleLaunchKernel(r->fn_rmsnorm_ph, (unsigned)N, (unsigned)n_heads, 1,
                          32, 1, 1, 0, NULL, args, NULL);
}

static void op_gated_add(hip_qimg_runner *r, void *x, void *proj,
                         void *gate, int N, int dim) {
    if (r->fn_ew_gadd && r->fast_ew && dim % 4 == 0) { long nl = (long)N * dim; void *a[] = {&x, &proj, &gate, &dim, &nl};
        hipModuleLaunchKernel(r->fn_ew_gadd, (unsigned)((nl / 4 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a, NULL); return; }
    int total = N * dim;
    void *args[] = {&x, &proj, &gate, &N, &dim};
    hipModuleLaunchKernel(r->fn_gated_add, (unsigned)((total+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
}

static void op_attn(hip_qimg_runner *r, void *d_out, void *d_q,
                    void *d_k, void *d_v,
                    int n_tok, int n_heads, int head_dim) {
    if (r->fn_fa16 && r->fast_attn && head_dim == 128 && !getenv("QIMG_FP8_ATTN_PERROW")) {
        size_t ne = (size_t)n_tok * n_heads * head_dim, need = ne * 2 * 3;
        if (need > r->fa16_cap) {
            hipDeviceSynchronize(); hipFree(r->fa16_buf); r->fa16_buf = NULL; r->fa16_cap = 0;
            if (hipMalloc(&r->fa16_buf, need) == hipSuccess) r->fa16_cap = need;
        }
        if (r->fa16_buf) {
            void *Qh = r->fa16_buf, *Kt = (char *)r->fa16_buf + ne * 2, *Vt = (char *)r->fa16_buf + ne * 4;
            void *pa[] = {&Qh, &Kt, &Vt, &d_q, &d_k, &d_v, &n_tok, &n_heads};
            hipModuleLaunchKernel(r->fn_fa16_pack, (unsigned)((ne / 8 + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, pa, NULL);
            float isd = 1.0f / sqrtf((float)head_dim);
            void *fa[] = {&d_out, &Qh, &Kt, &Vt, &n_tok, &n_heads, &isd};
            hipModuleLaunchKernel(r->fn_fa16, (unsigned)n_heads, (unsigned)((n_tok + 255) / 256), 1, 512, 1, 1, 0, NULL, fa, NULL);
            return;
        }
        fprintf(stderr, "hip_qimg: fa16 scratch alloc failed; using legacy attention\n");
    }
    if (r->use_attn_fp8 && head_dim == 128 && r->fn_flash_attn_fp8_perrow
        && getenv("QIMG_FP8_ATTN_PERROW")) {
        size_t qkv_bytes = (size_t)n_tok * n_heads * head_dim;
        size_t perrow_bytes = (size_t)n_heads * n_tok * sizeof(float);
        size_t vscales_bytes = (size_t)n_heads * sizeof(float);
        if (qkv_bytes > r->fa_qkv_bytes) {
            if (r->d_fa_qfp8) hipFree(r->d_fa_qfp8);
            if (r->d_fa_kfp8) hipFree(r->d_fa_kfp8);
            if (r->d_fa_vfp8) hipFree(r->d_fa_vfp8);
            hipMalloc(&r->d_fa_qfp8, qkv_bytes);
            hipMalloc(&r->d_fa_kfp8, qkv_bytes);
            hipMalloc(&r->d_fa_vfp8, qkv_bytes);
            r->fa_qkv_bytes = qkv_bytes;
        }
        if (perrow_bytes > r->fa_perrow_bytes) {
            if (r->d_fa_qs) hipFree(r->d_fa_qs);
            if (r->d_fa_ks) hipFree(r->d_fa_ks);
            hipMalloc((void **)&r->d_fa_qs, perrow_bytes);
            hipMalloc((void **)&r->d_fa_ks, perrow_bytes);
            r->fa_perrow_bytes = perrow_bytes;
        }
        if (vscales_bytes > r->fa_scales_bytes) {
            if (r->d_fa_vs) hipFree(r->d_fa_vs);
            hipMalloc((void **)&r->d_fa_vs, vscales_bytes);
            r->fa_scales_bytes = vscales_bytes;
        }
        void *d_qfp8 = r->d_fa_qfp8, *d_kfp8 = r->d_fa_kfp8, *d_vfp8 = r->d_fa_vfp8;
        void *d_qs = r->d_fa_qs, *d_ks = r->d_fa_ks, *d_vs = r->d_fa_vs;
        /* Per-row Q quant: grid (n_tok, n_heads), block 64. */
        {
            int n_th = 64;
            size_t smem = (size_t)n_th * sizeof(float);
            void *aq[] = {&d_qfp8, &d_qs, &d_q, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_q_quant_perrow,
                                  (unsigned)n_tok, (unsigned)n_heads, 1,
                                  (unsigned)n_th, 1, 1, smem, NULL, aq, NULL);
            void *ak[] = {&d_kfp8, &d_ks, &d_k, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_k_quant_repack_perrow,
                                  (unsigned)n_tok, (unsigned)n_heads, 1,
                                  (unsigned)n_th, 1, 1, smem, NULL, ak, NULL);
        }
        /* Per-head V max-abs (use 3-output kernel — outputs Q/K/V max but we ignore Q,K). */
        {
            int n_th = 256;
            size_t smem = (size_t)3 * n_th * sizeof(float);
            /* Reuse d_qs head[0..n_heads-1] is 'per-row'; need a separate small buffer
             * for the 3-output kernel. Hack: allocate temporary on-the-fly is fine here
             * since this is a tiny per-step alloc. */
            void *tmp_q = NULL, *tmp_k = NULL;
            hipMalloc(&tmp_q, (size_t)n_heads*sizeof(float));
            hipMalloc(&tmp_k, (size_t)n_heads*sizeof(float));
            void *args[] = {&tmp_q, &tmp_k, &d_vs, &d_q, &d_k, &d_v, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_qkv_perhead_maxabs, (unsigned)n_heads, 1, 1,
                                  (unsigned)n_th, 1, 1, smem, NULL, args, NULL);
            /* Quantize V into FP8 (head-major) using per-head v_scale. */
            void *av[] = {&d_vfp8, &d_v, &d_vs, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_kv_quant_repack_fp8, (unsigned)n_tok, (unsigned)n_heads, 1,
                                  64, 1, 1, 0, NULL, av, NULL);
            hipFree(tmp_q); hipFree(tmp_k);
        }
        {
            float inv_sqrtd = 1.0f / sqrtf((float)head_dim);
            unsigned gy = (unsigned)((n_tok + 63) / 64);
            void *afa[] = {&d_out, &d_qfp8, &d_kfp8, &d_vfp8, &d_qs, &d_ks, &d_vs,
                           &n_tok, &n_heads, &inv_sqrtd};
            hipModuleLaunchKernel(r->fn_flash_attn_fp8_perrow,
                                  (unsigned)n_heads, gy, 1, 128, 1, 1, 0, NULL, afa, NULL);
        }
        return;
    }
    /* Per-head FP8 FA path (default when QIMG_FP8_ATTN=1). Faster than per-row
     * but lower-quality scale grain. Reuses the persistent FA scratch. */
    if (r->use_attn_fp8 && head_dim == 128) {
        size_t qkv_bytes = (size_t)n_tok * n_heads * head_dim;
        size_t scales_bytes = (size_t)n_heads * sizeof(float);
        if (qkv_bytes > r->fa_qkv_bytes) {
            if (r->d_fa_qfp8) hipFree(r->d_fa_qfp8);
            if (r->d_fa_kfp8) hipFree(r->d_fa_kfp8);
            if (r->d_fa_vfp8) hipFree(r->d_fa_vfp8);
            hipMalloc(&r->d_fa_qfp8, qkv_bytes);
            hipMalloc(&r->d_fa_kfp8, qkv_bytes);
            hipMalloc(&r->d_fa_vfp8, qkv_bytes);
            r->fa_qkv_bytes = qkv_bytes;
        }
        if (scales_bytes > r->fa_scales_bytes) {
            if (r->d_fa_vs) hipFree(r->d_fa_vs);
            hipMalloc((void **)&r->d_fa_vs, scales_bytes);
            r->fa_scales_bytes = scales_bytes;
        }
        /* Reuse d_fa_qs / d_fa_ks (sized for per-row at most n_heads*n_tok floats);
         * for per-head we only touch first n_heads slots. Allocate small if missing. */
        if (!r->d_fa_qs) hipMalloc((void **)&r->d_fa_qs, scales_bytes);
        if (!r->d_fa_ks) hipMalloc((void **)&r->d_fa_ks, scales_bytes);
        void *d_qfp8 = r->d_fa_qfp8, *d_kfp8 = r->d_fa_kfp8, *d_vfp8 = r->d_fa_vfp8;
        void *d_qs = r->d_fa_qs, *d_ks = r->d_fa_ks, *d_vs = r->d_fa_vs;
        {
            int n_th = 256;
            size_t smem = (size_t)3 * n_th * sizeof(float);
            void *args[] = {&d_qs, &d_ks, &d_vs, &d_q, &d_k, &d_v, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_qkv_perhead_maxabs, (unsigned)n_heads, 1, 1,
                                  (unsigned)n_th, 1, 1, smem, NULL, args, NULL);
        }
        {
            void *aq[] = {&d_qfp8, &d_q, &d_qs, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_q_quant_fp8, (unsigned)n_tok, (unsigned)n_heads, 1,
                                  64, 1, 1, 0, NULL, aq, NULL);
            void *ak[] = {&d_kfp8, &d_k, &d_ks, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_kv_quant_repack_fp8, (unsigned)n_tok, (unsigned)n_heads, 1,
                                  64, 1, 1, 0, NULL, ak, NULL);
            void *av[] = {&d_vfp8, &d_v, &d_vs, &n_tok, &n_heads, &head_dim};
            hipModuleLaunchKernel(r->fn_kv_quant_repack_fp8, (unsigned)n_tok, (unsigned)n_heads, 1,
                                  64, 1, 1, 0, NULL, av, NULL);
        }
        {
            float h_qs_buf[64], h_ks_buf[64];
            int n_q = n_heads;
            hipMemcpy(h_qs_buf, d_qs, (size_t)n_q*sizeof(float), hipMemcpyDeviceToHost);
            hipMemcpy(h_ks_buf, d_ks, (size_t)n_q*sizeof(float), hipMemcpyDeviceToHost);
            for (int h = 0; h < n_q; h++) h_qs_buf[h] *= h_ks_buf[h];
            hipMemcpy(d_qs, h_qs_buf, (size_t)n_q*sizeof(float), hipMemcpyHostToDevice);
            float inv_sqrtd = 1.0f / sqrtf((float)head_dim);
            unsigned gy = (unsigned)((n_tok + 63) / 64);
            void *afa[] = {&d_out, &d_qfp8, &d_kfp8, &d_vfp8, &d_qs, &d_vs,
                           &n_tok, &n_heads, &inv_sqrtd};
            hipModuleLaunchKernel(r->fn_flash_attn_fp8,
                                  (unsigned)n_heads, gy, 1, 128, 1, 1, 0, NULL, afa, NULL);
        }
        return;
    }
    if (r->use_attn_wmma_sp && r->fn_flash_attn_wmma_sp && head_dim == 128) {
        unsigned gy = (unsigned)((n_tok + 63) / 64);
        void *args[] = {&d_out, &d_q, &d_k, &d_v, &n_tok, &n_heads, &head_dim};
        hipModuleLaunchKernel(r->fn_flash_attn_wmma_sp,
                              (unsigned)n_heads, gy, 1,
                              128, 1, 1, 0, NULL, args, NULL);
        return;
    }
    if (r->use_attn_wmma_pq && r->fn_flash_attn_wmma_pq && head_dim == 128) {
        unsigned gy = (unsigned)((n_tok + 63) / 64);
        void *args[] = {&d_out, &d_q, &d_k, &d_v, &n_tok, &n_heads, &head_dim};
        hipModuleLaunchKernel(r->fn_flash_attn_wmma_pq,
                              (unsigned)n_heads, gy, 1,
                              128, 1, 1, 0, NULL, args, NULL);
        return;
    }
    if (r->use_attn_wmma && r->fn_flash_attn_wmma && head_dim == 128) {
        unsigned gy = (unsigned)((n_tok + 63) / 64);
        void *args[] = {&d_out, &d_q, &d_k, &d_v, &n_tok, &n_heads, &head_dim};
        hipModuleLaunchKernel(r->fn_flash_attn_wmma,
                              (unsigned)n_heads, gy, 1,
                              128, 1, 1, 0, NULL, args, NULL);
        return;
    }
    int fa2_warps = 4, fa2_bkv = 16;
    unsigned gy = (unsigned)((n_tok + fa2_warps - 1) / fa2_warps);
    unsigned n_threads = (unsigned)(32 * fa2_warps);
    size_t smem = (size_t)2 * fa2_bkv * 128 * sizeof(float);
    void *args[] = {&d_out, &d_q, &d_k, &d_v, &n_tok, &n_heads, &head_dim};
    hipModuleLaunchKernel(r->fn_flash_attn,
                          (unsigned)n_heads, gy, 1,
                          n_threads, 1, 1,
                          smem, NULL, args, NULL);
}

static void op_rmsnorm_weighted(hip_qimg_runner *r, void *x, void *w, int N, int dim) {
    void *args[] = {&x, &w, &N, &dim};
    hipModuleLaunchKernel(r->fn_rmsnorm_weighted, (unsigned)N, 1, 1,
                          256, 1, 1, 256 * sizeof(float), NULL, args, NULL);
}

/* ---- VAE kernel helpers ---- */

static void vae_op_conv2d(hip_qimg_runner *r, void *out, void *inp,
                          void *w, void *b,
                          int ci, int h, int w_s, int co, int kh, int kw, int rep_pad) {
    int sp = h * w_s;
    if (r->use_vae_wmma && (ci % 16) == 0 && (co % 16) == 0 && (sp % 16) == 0) {
        unsigned gx = (unsigned)(co / 16);
        unsigned gy = (unsigned)(sp / 16);
        if (kh == 3 && kw == 3) {
            void *args[] = {&out, &inp, &w, &b, &ci, &h, &w_s, &co, &rep_pad};
            hipModuleLaunchKernel(r->fn_vae_conv2d_3x3_wmma, gx, gy, 1, 32, 1, 1,
                                  0, NULL, args, NULL);
            return;
        }
        if (kh == 1 && kw == 1) {
            void *args[] = {&out, &inp, &w, &b, &ci, &h, &w_s, &co};
            hipModuleLaunchKernel(r->fn_vae_conv2d_1x1_wmma, gx, gy, 1, 32, 1, 1,
                                  0, NULL, args, NULL);
            return;
        }
    }
    int total = co * h * w_s;
    void *args[] = {&out, &inp, &w, &b, &ci, &h, &w_s, &co, &kh, &kw, &rep_pad};
    hipModuleLaunchKernel(r->fn_vae_conv2d, (unsigned)((total+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
}

static void vae_op_gn(hip_qimg_runner *r, void *out, void *inp,
                      void *gamma, int C, int spatial) {
    void *args[] = {&out, &inp, &gamma, &C, &spatial};
    hipModuleLaunchKernel(r->fn_vae_rmsnorm, (unsigned)((spatial+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
}

static void vae_op_silu(hip_qimg_runner *r, void *x, int n) {
    void *args[] = {&x, &n};
    hipModuleLaunchKernel(r->fn_vae_silu, (unsigned)((n+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
}

static void *vae_op_upsample(hip_qimg_runner *r, void *inp, int c, int h, int w) {
    int oh = h*2, ow = w*2;
    void *out = NULL;
    hipMalloc(&out, (size_t)c*oh*ow*sizeof(float));
    int total = c*oh*ow;
    void *args[] = {&out, &inp, &c, &h, &w};
    hipModuleLaunchKernel(r->fn_vae_up2x, (unsigned)((total+255)/256), 1, 1,
                          256, 1, 1, 0, NULL, args, NULL);
    return out;
}

/* GPU VAE ResBlock */
static void *vae_resblock_gpu(hip_qimg_runner *r, void *x,
                               void *n1_g, void *c1_w, void *c1_b,
                               void *n2_g, void *c2_w, void *c2_b,
                               void *sc_w, void *sc_b,
                               int ci, int co, int h, int w) {
    int sp = h * w;
    void *tmp = NULL; hipMalloc(&tmp, (size_t)ci*sp*sizeof(float));
    vae_op_gn(r, tmp, x, n1_g, ci, sp);
    vae_op_silu(r, tmp, ci*sp);
    void *c1_out = NULL; hipMalloc(&c1_out, (size_t)co*sp*sizeof(float));
    vae_op_conv2d(r, c1_out, tmp, c1_w, c1_b, ci, h, w, co, 3, 3, 0);
    hipFree(tmp);

    tmp = NULL; hipMalloc(&tmp, (size_t)co*sp*sizeof(float));
    vae_op_gn(r, tmp, c1_out, n2_g, co, sp);
    vae_op_silu(r, tmp, co*sp);
    void *c2_out = NULL; hipMalloc(&c2_out, (size_t)co*sp*sizeof(float));
    vae_op_conv2d(r, c2_out, tmp, c2_w, c2_b, co, h, w, co, 3, 3, 0);
    hipFree(tmp); hipFree(c1_out);

    void *out = NULL; hipMalloc(&out, (size_t)co*sp*sizeof(float));
    if (sc_w) {
        vae_op_conv2d(r, out, x, sc_w, sc_b, ci, h, w, co, 1, 1, 0);
        int n = co * sp;
        float dt = 1.0f;
        void *ea[] = {&out, &c2_out, &dt, &n};
        hipModuleLaunchKernel(r->fn_euler_step, (unsigned)((n+255)/256), 1, 1,
                              256, 1, 1, 0, NULL, ea, NULL);
    } else {
        int n = co * sp;
        hipMemcpy(out, x, (size_t)n * sizeof(float), hipMemcpyDeviceToDevice);
        float dt = 1.0f;
        void *ea[] = {&out, &c2_out, &dt, &n};
        hipModuleLaunchKernel(r->fn_euler_step, (unsigned)((n+255)/256), 1, 1,
                              256, 1, 1, 0, NULL, ea, NULL);
    }
    hipFree(c2_out);
    return out;
}


/* ---- Init ---- */

int g_hip_initialized = 0;  /* track if HIP was already init'd by another runner */
char g_hip_arch[64] = {0};  /* cached arch string (e.g. "gfx1201") */

/* Standalone correctness gate for gemm_int4w_g16_bf16a_wmma_t: pack a random
 * bf16 weight to simple RTN int4-g16 on the host, run the kernel, and compare to
 * a CPU reference using the SAME dequantized weights (so it isolates kernel
 * arithmetic/indexing, not quant error). Gated by QIMG_INT4_SELFTEST. */
static void qimg_int4_g16_selftest_one(hip_qimg_runner *r, int M, int K, int N) {
    if (!r->fn_gemm_int4w_g16) { fprintf(stderr, "int4-g16 selftest: kernel missing\n"); return; }
    float *X = (float*)malloc((size_t)M*K*4), *W = (float*)malloc((size_t)N*K*4);
    float *Wd = (float*)malloc((size_t)N*K*4); /* dequantized ref */
    unsigned char *q = (unsigned char*)calloc((size_t)N*(K/2),1);
    unsigned short *sc = (unsigned short*)malloc((size_t)N*(K/16)*2);
    unsigned int s=12345;
    #define RND ((s=s*1664525u+1013904223u),((float)(s>>8)*(1.0f/16777216.0f)*2.0f-1.0f))
    for (int i=0;i<M*K;i++) X[i]=RND;
    for (int i=0;i<N*K;i++) W[i]=RND;
    for (int o=0;o<N;o++) for (int g=0; g<K/16; g++) {
        float mx=0; for(int j=0;j<16;j++){float a=fabsf(W[o*K+g*16+j]); if(a>mx)mx=a;}
        float scale=mx/7.0f; if(scale<1e-12f)scale=1e-12f;
        unsigned int sb; float scf=scale; memcpy(&sb,&scf,4); sc[o*(K/16)+g]=(unsigned short)(sb>>16);
        unsigned int sbk=((unsigned int)sc[o*(K/16)+g])<<16; float scq; memcpy(&scq,&sbk,4); /* bf16-rounded scale */
        for (int j=0;j<16;j++){ int kp=g*16+j; int qq=(int)lroundf(W[o*K+kp]/scq); if(qq>7)qq=7; if(qq<-7)qq=-7;
            Wd[o*K+kp]=qq*scq; unsigned char b=q[o*(K/2)+(kp>>1)];
            if(kp&1) b=(b&0x0F)|((qq&0xF)<<4); else b=(b&0xF0)|(qq&0xF); q[o*(K/2)+(kp>>1)]=b; }
    }
    #undef RND
    double *Yr=(double*)malloc((size_t)M*N*8);
    for(int m=0;m<M;m++)for(int n=0;n<N;n++){double a=0;for(int kk=0;kk<K;kk++)a+=(double)X[m*K+kk]*Wd[n*K+kk];Yr[m*N+n]=a;}
    void *dX,*dq,*dsc,*dY; hipMalloc(&dX,(size_t)M*K*4); hipMalloc(&dq,(size_t)N*(K/2)); hipMalloc(&dsc,(size_t)N*(K/16)*2); hipMalloc(&dY,(size_t)M*N*4);
    hipMemcpy(dX,X,(size_t)M*K*4,hipMemcpyHostToDevice); hipMemcpy(dq,q,(size_t)N*(K/2),hipMemcpyHostToDevice); hipMemcpy(dsc,sc,(size_t)N*(K/16)*2,hipMemcpyHostToDevice);
    void *bias=NULL; void *args[]={&dY,&dq,&dsc,&dX,&bias,&N,&K,&M};
    hipModuleLaunchKernel(r->fn_gemm_int4w_g16,(unsigned)((N+127)/128),(unsigned)((M+127)/128),1,256,1,1,0,NULL,args,NULL);
    hipError_t le = hipDeviceSynchronize();
    float *Yg=(float*)malloc((size_t)M*N*4); hipMemcpy(Yg,dY,(size_t)M*N*4,hipMemcpyDeviceToHost);
    double dot=0,nr=0,ng=0,mx=0; for(int i=0;i<M*N;i++){double a=Yr[i],b=Yg[i];dot+=a*b;nr+=a*a;ng+=b*b;double d=fabs(a-b);if(d>mx)mx=d;}
    double cosv = dot/(sqrt(nr)*sqrt(ng)+1e-30);
    fprintf(stderr,"hip_qimg: int4-g16 selftest M%-4d K%-5d N%-5d  cos=%.6f  max=%.3e  sync_err=%d  %s\n",
        M,K,N, cosv, mx, le, (le==0 && cosv>0.9999)?"PASS":"FAIL");
    hipFree(dX);hipFree(dq);hipFree(dsc);hipFree(dY); free(X);free(W);free(Wd);free(q);free(sc);free(Yr);free(Yg);
}
static void qimg_int4_g16_selftest(hip_qimg_runner *r) {
    /* Real DiT linear shapes (N=n_out, K=n_in) at n_tok 256 (img) and 12 (txt). */
    int shapes[][2] = {{3072,3072},{3072,3584},{12288,3072},{3072,12288},{18432,3072}};
    int Ms[3] = {256, 12, 1};   /* img, txt, modulation (n_tok=1) */
    for (int t = 0; t < 3; t++)
        for (int s = 0; s < 5; s++) qimg_int4_g16_selftest_one(r, Ms[t], shapes[s][1], shapes[s][0]);
}

/* QIMG_LORA_SELFTEST=1: BF16-WMMA LoRA residual (Y += (X@ld^T)@lu^T) vs a host double oracle that
 * applies the kernels' BF16 truncation of X and of the rank intermediate, plus timing vs the legacy
 * scalar-f32 path at a 1024^2 image-token count. */
static float qimg_bf16r(float v){ unsigned b; memcpy(&b,&v,4); b&=0xFFFF0000u; memcpy(&v,&b,4); return v; }
static void qimg_lora_selftest_one(hip_qimg_runner *r, int M, int K, int N, int R) {
    unsigned int s=777;
    #define RND ((s=s*1664525u+1013904223u),((float)(s>>8)*(1.0f/16777216.0f)*2.0f-1.0f))
    float *X=(float*)malloc((size_t)M*K*4), *Y0=(float*)malloc((size_t)M*N*4);
    unsigned short *ld=(unsigned short*)malloc((size_t)R*K*2), *lu=(unsigned short*)malloc((size_t)N*R*2);
    for(long i=0;i<(long)M*K;i++)X[i]=RND; for(long i=0;i<(long)M*N;i++)Y0[i]=RND;
    for(long i=0;i<(long)R*K;i++){float v=RND*.05f;unsigned b;memcpy(&b,&v,4);ld[i]=(unsigned short)(b>>16);}
    for(long i=0;i<(long)N*R;i++){float v=RND*.05f;unsigned b;memcpy(&b,&v,4);lu[i]=(unsigned short)(b>>16);}
    #undef RND
    #define BF(u) ({unsigned _b=((unsigned)(u))<<16; float _f; memcpy(&_f,&_b,4); _f;})
    int Mc = M < 64 ? M : 64;  /* host oracle on the first rows only */
    double *dt=(double*)malloc((size_t)Mc*R*8);
    for(int m=0;m<Mc;m++)for(int j=0;j<R;j++){double a=0;for(int k=0;k<K;k++)a+=(double)qimg_bf16r(X[(long)m*K+k])*BF(ld[(long)j*K+k]);dt[m*R+j]=qimg_bf16r((float)a);}
    void *dX,*dld,*dlu,*dY,*ddt; hipMalloc(&dX,(size_t)M*K*4);hipMalloc(&dld,(size_t)R*K*2);hipMalloc(&dlu,(size_t)N*R*2);hipMalloc(&dY,(size_t)M*N*4);hipMalloc(&ddt,(size_t)M*R*4);
    hipMemcpy(dX,X,(size_t)M*K*4,hipMemcpyHostToDevice);hipMemcpy(dld,ld,(size_t)R*K*2,hipMemcpyHostToDevice);
    hipMemcpy(dlu,lu,(size_t)N*R*2,hipMemcpyHostToDevice);hipMemcpy(dY,Y0,(size_t)M*N*4,hipMemcpyHostToDevice);
    int zero=0,one=1;
    void *a1[]={&ddt,&dld,&dX,&R,&K,&M,&zero}, *a2[]={&dY,&dlu,&ddt,&N,&R,&M,&one};
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1); hipEventRecord(e0,NULL);
    hipModuleLaunchKernel(r->fn_gemm_bf16w,(unsigned)((R+127)/128),(unsigned)((M+127)/128),1,256,1,1,0,NULL,a1,NULL);
    hipModuleLaunchKernel(r->fn_gemm_bf16w,(unsigned)((N+127)/128),(unsigned)((M+127)/128),1,256,1,1,0,NULL,a2,NULL);
    hipEventRecord(e1,NULL); hipError_t le=hipDeviceSynchronize(); float ms_w=0; hipEventElapsedTime(&ms_w,e0,e1);
    float *Yg=(float*)malloc((size_t)M*N*4); hipMemcpy(Yg,dY,(size_t)M*N*4,hipMemcpyDeviceToHost);
    double dot=0,nr=0,ng=0; for(int m=0;m<Mc;m++)for(int n=0;n<N;n++){double a=0;for(int j=0;j<R;j++)a+=dt[m*R+j]*BF(lu[(long)n*R+j]);
        a+=Y0[(long)m*N+n]; double b=Yg[(long)m*N+n]; dot+=a*b;nr+=a*a;ng+=b*b;}
    double cosv=dot/(sqrt(nr)*sqrt(ng)+1e-30);
    /* legacy scalar f32 path timing (expand + two op_gemm + add) */
    float *ldf,*luf,*dly; hipMalloc((void**)&ldf,(size_t)R*K*4);hipMalloc((void**)&luf,(size_t)N*R*4);hipMalloc((void**)&dly,(size_t)M*N*4);
    int ldn=R*K,lun=N*R,ny=M*N; void *x1[]={&dld,&ldf,&ldn},*x2[]={&dlu,&luf,&lun},*aa[]={&dY,&dly,&ny};
    hipEventRecord(e0,NULL);
    hipModuleLaunchKernel(r->fn_expand_bf16,(unsigned)((ldn+255)/256),1,1,256,1,1,0,NULL,x1,NULL);
    hipModuleLaunchKernel(r->fn_expand_bf16,(unsigned)((lun+255)/256),1,1,256,1,1,0,NULL,x2,NULL);
    op_gemm(r,ddt,ldf,dX,NULL,R,K,M); op_gemm(r,dly,luf,ddt,NULL,N,R,M);
    hipModuleLaunchKernel(r->fn_add,(unsigned)((ny+255)/256),1,1,256,1,1,0,NULL,aa,NULL);
    hipEventRecord(e1,NULL); hipDeviceSynchronize(); float ms_f=0; hipEventElapsedTime(&ms_f,e0,e1);
    #undef BF
    fprintf(stderr,"hip_qimg: lora-wmma selftest M%-5d K%-5d N%-5d R%d cos=%.6f wmma=%.2fms legacy_f32=%.2fms (%.1fx) err=%d %s\n",
        M,K,N,R,cosv,ms_w,ms_f,ms_f/(ms_w+1e-9),le,(le==0&&cosv>0.9999)?"PASS":"FAIL");
    hipFree(dX);hipFree(dld);hipFree(dlu);hipFree(dY);hipFree(ddt);hipFree(ldf);hipFree(luf);hipFree(dly);
    free(X);free(Y0);free(ld);free(lu);free(dt);free(Yg);
}
static void qimg_lora_selftest(hip_qimg_runner *r) {
    if(getenv("QIMG_LORA_SELFTEST_SMALL")){qimg_lora_selftest_one(r,128,128,128,128);qimg_lora_selftest_one(r,128,256,128,128);qimg_lora_selftest_one(r,256,128,256,128);return;}
    int shapes[][2]={{3072,3072},{12288,3072},{3072,12288}};  /* N,K */
    int Ms[3]={4096+12, 300, 1};  /* 1024^2 img tokens, txt, mod */
    for(int t=0;t<3;t++)for(int i=0;i<3;i++)qimg_lora_selftest_one(r,Ms[t],shapes[i][1],shapes[i][0],128);
}

/* QIMG_TILED_SELFTEST=1: tiled WMMA int4 linear (main+smooth+bias+LoRA) vs the legacy validated kernels
 * (gemm_int4w_bf16a_wmma_t + scalar f32 LoRA) on random SVDQuant-shaped weights; reports cos + timing. */
static void qimg_tiled_selftest_one(hip_qimg_runner *r, int M, int K, int N) {
    int R = getenv("QIMG_TILED_SELFTEST_R0") ? 0 : 128; unsigned int s = 4242;
    #define RND ((s=s*1664525u+1013904223u),((float)(s>>8)*(1.0f/16777216.0f)*2.0f-1.0f))
    #define TOBF(v) ({float _v=(v); unsigned _b; memcpy(&_b,&_v,4); (unsigned short)(_b>>16);})
    unsigned char *q=(unsigned char*)malloc((size_t)N*K/2); unsigned short *ws=(unsigned short*)malloc((size_t)N*(K/64)*2);
    unsigned short *ld=(unsigned short*)malloc((size_t)R*K*2), *lu=(unsigned short*)malloc((size_t)N*R*2);
    float *sm=(float*)malloc((size_t)K*4), *bi=(float*)malloc((size_t)N*4), *X=(float*)malloc((size_t)M*K*4);
    for(long i=0;i<(long)N*K/2;i++){s=s*1664525u+1013904223u;q[i]=(unsigned char)(s>>13);}
    for(long i=0;i<(long)N*(K/64);i++)ws[i]=TOBF(.01f+.01f*fabsf(RND));
    for(long i=0;i<(long)R*K;i++)ld[i]=TOBF(RND*.03f); for(long i=0;i<(long)N*R;i++)lu[i]=TOBF(RND*.03f);
    for(int i=0;i<K;i++)sm[i]=.5f+fabsf(RND); for(int i=0;i<N;i++)bi[i]=RND*.1f; for(long i=0;i<(long)M*K;i++)X[i]=RND;
    #undef RND
    #undef TOBF
    qimg_int4_linear L; memset(&L,0,sizeof L); L.n_out=N;L.n_in=K;L.group_size=64;L.rank=R;
    hipMalloc((void**)&L.qint4,(size_t)N*K/2); hipMemcpy(L.qint4,q,(size_t)N*K/2,hipMemcpyHostToDevice);
    hipMalloc((void**)&L.wscale,(size_t)N*(K/64)*2); hipMemcpy(L.wscale,ws,(size_t)N*(K/64)*2,hipMemcpyHostToDevice);
    hipMalloc((void**)&L.lora_down,(size_t)R*K*2); hipMemcpy(L.lora_down,ld,(size_t)R*K*2,hipMemcpyHostToDevice);
    hipMalloc((void**)&L.lora_up,(size_t)N*R*2); hipMemcpy(L.lora_up,lu,(size_t)N*R*2,hipMemcpyHostToDevice);
    hipMalloc((void**)&L.smooth,(size_t)K*4); hipMemcpy(L.smooth,sm,(size_t)K*4,hipMemcpyHostToDevice);
    hipMalloc((void**)&L.bias,(size_t)N*4); hipMemcpy(L.bias,bi,(size_t)N*4,hipMemcpyHostToDevice);
    void *dX,*dY0,*dY1; hipMalloc(&dX,(size_t)M*K*4); hipMalloc(&dY0,(size_t)M*N*4); hipMalloc(&dY1,(size_t)M*N*4);
    hipMemcpy(dX,X,(size_t)M*K*4,hipMemcpyHostToDevice);
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1); float ms[2]={0,0};
    int keep=r->use_tiled, keepf=r->int4_lora_f32;
    for (int pass=0; pass<2; pass++) {             /* 0 = legacy oracle, 1 = tiled */
        r->use_tiled = pass; r->int4_lora_f32 = (pass==0);
        if (pass==1) qimg_fold_smooth_into_lora(&L);
        void *Y = pass ? dY1 : dY0;
        op_int4_linear(r, Y, dX, &L, M); hipDeviceSynchronize();   /* warm-up / scratch growth */
        hipEventRecord(e0,NULL); for(int it=0;it<3;it++) op_int4_linear(r, Y, dX, &L, M); hipEventRecord(e1,NULL);
        hipDeviceSynchronize(); hipEventElapsedTime(&ms[pass],e0,e1); ms[pass]/=3;
    }
    r->use_tiled=keep; r->int4_lora_f32=keepf;
    hipError_t le=hipDeviceSynchronize();
    float *a=(float*)malloc((size_t)M*N*4),*b=(float*)malloc((size_t)M*N*4);
    hipMemcpy(a,dY0,(size_t)M*N*4,hipMemcpyDeviceToHost); hipMemcpy(b,dY1,(size_t)M*N*4,hipMemcpyDeviceToHost);
    double d=0,na=0,nb=0; for(long i=0;i<(long)M*N;i++){d+=(double)a[i]*b[i];na+=(double)a[i]*a[i];nb+=(double)b[i]*b[i];}
    double cosv=d/(sqrt(na)*sqrt(nb)+1e-30), tf=2.0*M*N*(double)(K+R)+2.0*M*R*(double)K;
    fprintf(stderr,"hip_qimg: tiled int4 selftest M%-5d K%-5d N%-5d cos(tiled,legacy)=%.6f legacy=%.2fms tiled=%.2fms (%.1fx, %.1f TFLOPS) err=%d %s\n",
        M,K,N,cosv,ms[0],ms[1],ms[0]/(ms[1]+1e-9),tf/(ms[1]*1e-3)/1e12,le,(le==0&&cosv>0.9995)?"PASS":"FAIL");
    hipFree(L.qint4);hipFree(L.wscale);hipFree(L.lora_down);hipFree(L.lora_up);hipFree(L.smooth);hipFree(L.bias);
    hipFree(dX);hipFree(dY0);hipFree(dY1); free(q);free(ws);free(ld);free(lu);free(sm);free(bi);free(X);free(a);free(b);
}
static void qimg_tiled_selftest(hip_qimg_runner *r) {
    if (!r->fn_qg_i4_128) { fprintf(stderr,"tiled selftest: module missing\n"); return; }
    {   /* bandwidth sanity of the cast at the fc2 edit shape: 12252 x 12288 */
        long n = 12252L * 12288; void *x, *xb, *sm; hipMalloc(&x, n * 4); hipMalloc(&xb, n * 2); hipMalloc(&sm, 12288 * 4);
        hipMemset(x, 0, n * 4); hipMemset(sm, 0x3f, 12288 * 4);
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        for (int pass = 0; pass < 2; pass++) {
            qimg_tl_cast(r, (unsigned short *)xb, x, pass ? sm : NULL, 12288, n); hipDeviceSynchronize();
            hipEventRecord(e0, NULL); for (int i = 0; i < 5; i++) qimg_tl_cast(r, (unsigned short *)xb, x, pass ? sm : NULL, 12288, n);
            hipEventRecord(e1, NULL); hipDeviceSynchronize(); float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= 5;
            fprintf(stderr, "hip_qimg: cast bench smooth=%d %.2f ms  %.0f GB/s\n", pass, ms, n * 6.0 / (ms * 1e-3) / 1e9);
        }
        hipEventRecord(e0, NULL); for (int i = 0; i < 5; i++) hipMemcpyAsync(xb, x, n * 2, hipMemcpyDeviceToDevice, NULL);
        hipEventRecord(e1, NULL); hipDeviceSynchronize(); { float ms = 0; hipEventElapsedTime(&ms, e0, e1); ms /= 5;
        fprintf(stderr, "hip_qimg: D2D copy %.2f ms  %.0f GB/s (read+write)\n", ms, n * 4.0 / (ms * 1e-3) / 1e9); }
        hipFree(x); hipFree(xb); hipFree(sm);
    }
    int shapes[][2]={{3072,3072},{12288,3072},{3072,12288}};
    int Ms[2]={4096+300, 300};
    if (getenv("QIMG_TILED_SELFTEST_M")) Ms[0] = atoi(getenv("QIMG_TILED_SELFTEST_M"));   /* e.g. 8192: 1024^2 edit, one reference */
    for(int t=0;t<2;t++)for(int i=0;i<3;i++)qimg_tiled_selftest_one(r,Ms[t],shapes[i][1],shapes[i][0]);
}

hip_qimg_runner *hip_qimg_init(int device_id, int verbose) {
    if (rocewInit(ROCEW_INIT_HIP | ROCEW_INIT_HIPRTC) != ROCEW_SUCCESS) {
        fprintf(stderr, "hip_qimg: rocewInit failed (HIP/HIPRTC libraries not found)\n");
        return NULL;
    }
    HIP_CHECK_NULL(hipSetDevice(device_id));

    if (verbose) {
        hipDeviceProp_t props;
        hipGetDeviceProperties(&props, device_id);
        fprintf(stderr, "hip_qimg: %s (%.1f GB)\n",
                props.name, (float)props.totalGlobalMem / (1<<30));
    }

    /* Compile kernels */
    size_t len1 = strlen(hip_kernels_common_src);
    size_t len2 = strlen(hip_qimg_specific_kernels);
    char *full_src = (char *)malloc(len1 + len2 + 1);
    memcpy(full_src, hip_kernels_common_src, len1);
    memcpy(full_src + len1, hip_qimg_specific_kernels, len2);
    full_src[len1 + len2] = '\0';

    hipModule_t mod;
    int compile_verbose = verbose;
    { const char *e = getenv("QIMG_COMPILE_VERBOSE");
      if (e) compile_verbose = atoi(e); }
    int rc = hip_compile_kernels(&mod, device_id, full_src, "qimg.hip", compile_verbose, "hip_qimg");
    free(full_src);
    if (rc < 0) return NULL;

    hip_qimg_runner *r = (hip_qimg_runner *)calloc(1, sizeof(*r));
    r->device_id = device_id;
    r->verbose = verbose;
    r->mod = mod;
    r->current_block = -1;
    snprintf(r->current_gemm_label, sizeof(r->current_gemm_label), "%s", "init");
    {
        const char *e = getenv("QIMG_PATH_STATS");
        r->path_stats_enabled = (e && !(strcmp(e, "0") == 0 || strcmp(e, "false") == 0));
        e = getenv("QIMG_FP8_QUANT_STATS");
        r->quant_stats_enabled = (e && !(strcmp(e, "0") == 0 || strcmp(e, "false") == 0));
        e = getenv("QIMG_MEM_STATS");
        r->mem_stats_enabled = (e && !(strcmp(e, "0") == 0 || strcmp(e, "false") == 0));
        r->quant_stats_max = 80;
        e = getenv("QIMG_FP8_QUANT_STATS_MAX");
        if (e && atoi(e) > 0) r->quant_stats_max = atoi(e);
        { const char *ar = getenv("QIMG_ACT_FP8_RT"); r->act_fp8_rt = (ar && atoi(ar)); }
        { const char *wr = getenv("QIMG_W_INT8_RT"); r->w_int8_rt = (wr && atoi(wr)); }
        { const char *wr = getenv("QIMG_W_INT4_RT"); r->w_int4_rt = (wr && atoi(wr)); }
        { const char *lf = getenv("QIMG_INT4_LORA_F32"); r->int4_lora_f32 = (lf && atoi(lf)); }
        r->fp8_fp8_allow = getenv("QIMG_FP8_FP8_ALLOW");
        r->fp8_fp8_deny = getenv("QIMG_FP8_FP8_DENY");
        r->fp8_fp8_block_min = -1;
        r->fp8_fp8_block_max = -1;
        e = getenv("QIMG_FP8_FP8_BLOCK_MIN");
        if (e && atoi(e) >= 0) r->fp8_fp8_block_min = atoi(e);
        e = getenv("QIMG_FP8_FP8_BLOCK_MAX");
        if (e && atoi(e) >= 0) r->fp8_fp8_block_max = atoi(e);
        r->fp8_quality_target_db = 0.0f;
        e = getenv("QIMG_FP8_QUALITY_TARGET_DB");
        if (e && atof(e) > 0.0) r->fp8_quality_target_db = (float)atof(e);
        r->fp8_act_scale_div = 512.0f;
        e = getenv("QIMG_FP8_ACT_SCALE_DIV");
        if (e && atof(e) > 0.0) r->fp8_act_scale_div = (float)atof(e);
        r->fp8_act_scale_scalar = 0;
        r->fp8_act_scale_clamp = 0;
        e = getenv("QIMG_FP8_ACT_SCALE_MODE");
        if (e && (!strcmp(e, "comfy") || !strcmp(e, "scalar") || !strcmp(e, "scale1")))
            r->fp8_act_scale_scalar = 1;
        if (e && (!strcmp(e, "clamp") || !strcmp(e, "safe") || !strcmp(e, "safe_scalar")))
            r->fp8_act_scale_clamp = 1;
        r->calib_dump_path = getenv("QIMG_CALIB_DUMP");  /* enables per-linear activation max-abs collection */
        if (r->calib_dump_path && !r->calib_dump_path[0]) r->calib_dump_path = NULL;
    }

    #define GET(field, name) hipModuleGetFunction(&r->field, mod, name)
    GET(fn_gemm, "gemm_f32_f32");
    GET(fn_gemm_fp8, "gemm_fp8w_f32");
    GET(fn_gemm_opt_fp8, "gemm_opt_fp8");
    if (hipModuleGetFunction(&r->fn_gemm_fp8_wmma, mod, "gemm_fp8w_bf16a_wmma_t") != hipSuccess)
        r->fn_gemm_fp8_wmma = NULL;
    if (hipModuleGetFunction(&r->fn_gemm_fp8_fp8_pgr2, mod, "gemm_fp8_fp8w_perrow_pgr2") != hipSuccess)
        r->fn_gemm_fp8_fp8_pgr2 = NULL;
    if (hipModuleGetFunction(&r->fn_quantize_act_perrow, mod, "qimg_quantize_act_perrow_fp8") != hipSuccess)
        r->fn_quantize_act_perrow = NULL;
    if (hipModuleGetFunction(&r->fn_quantize_act_scalar, mod, "qimg_quantize_act_scalar_fp8") != hipSuccess)
        r->fn_quantize_act_scalar = NULL;
    if (hipModuleGetFunction(&r->fn_quantize_act_clamp, mod, "qimg_quantize_act_clamp_fp8") != hipSuccess)
        r->fn_quantize_act_clamp = NULL;
    if (hipModuleGetFunction(&r->fn_add_bias, mod, "qimg_add_bias_rowmajor_f32") != hipSuccess)
        r->fn_add_bias = NULL;
    GET(fn_layernorm, "layernorm_f32");
    GET(fn_dequant_int4_main, "dequant_int4_logical_main_f32");
    GET(fn_add, "add_inplace_f32");
    GET(fn_expand_bf16, "expand_bf16_f32");
    GET(fn_gemm_int4w, "gemm_int4w_bf16a_wmma_t");
    GET(fn_gemm_bf16w, "gemm_bf16w_bf16a_wmma_t");
    { const char *g = getenv("QIMG_INT4_GEMM");
      r->use_tiled = !(g && !strcmp(g, "legacy"));
      if (r->use_tiled && hip_compile_kernels(&r->mod_tiled, device_id, qimg_gemm_wmma_source, "qimg_gemm_wmma.hip", compile_verbose, "hip_qimg") >= 0) {
          hipModuleGetFunction(&r->fn_qg_bf16_128, r->mod_tiled, "qgemm_bf16_128x128");
          hipModuleGetFunction(&r->fn_qg_bf16_64, r->mod_tiled, "qgemm_bf16_64x128");
          hipModuleGetFunction(&r->fn_qg_i4_128, r->mod_tiled, "qgemm_i4_128x128");
          hipModuleGetFunction(&r->fn_qg_i4_64, r->mod_tiled, "qgemm_i4_64x128");
          hipModuleGetFunction(&r->fn_cast_bf16, r->mod_tiled, "cast_f32_bf16_smooth");
          hipModuleGetFunction(&r->fn_qg_bf16_64x64, r->mod_tiled, "qgemm_bf16_64x64");
          hipModuleGetFunction(&r->fn_splitk_bf16, r->mod_tiled, "splitk_reduce_bf16");
          if (!getenv("QIMG_EW_LEGACY")) {   /* vectorized elementwise kernels */
              hipModuleGetFunction(&r->fn_ew_gelu, r->mod_tiled, "ew_gelu4");
              hipModuleGetFunction(&r->fn_ew_gadd, r->mod_tiled, "ew_gated_add4");
              hipModuleGetFunction(&r->fn_ew_trunc, r->mod_tiled, "ew_trunc4");
              hipModuleGetFunction(&r->fn_ew_rms, r->mod_tiled, "ew_rmsnorm_ph");
              hipModuleGetFunction(&r->fn_ew_adaln, r->mod_tiled, "ew_adaln");
          }
          hipModuleGetFunction(&r->fn_qg_i4_w8, r->mod_tiled, "qgemm_i4_128x128w8");
          if (!getenv("QIMG_I4_NARROW")) hipModuleGetFunction(&r->fn_qg_i4w_w8, r->mod_tiled, "qgemm_i4w_128x128w8");
          hipModuleGetFunction(&r->fn_qg_i8_w8, r->mod_tiled, "qgemm_i8_128x128w8");
          hipModuleGetFunction(&r->fn_qg_i8_64, r->mod_tiled, "qgemm_i8_64x128");
          hipModuleGetFunction(&r->fn_qg_i4_256, r->mod_tiled, "qgemm_i4_128x256");
          hipModuleGetFunction(&r->fn_qg_bf16_w8, r->mod_tiled, "qgemm_bf16_128x128w8");
          if (hip_compile_kernels(&r->mod_gg, device_id, qimg_gguf_dequant_source, "qimg_gguf_dequant.hip", compile_verbose, "hip_qimg") >= 0) {
              const char *gn[4] = {"gg_q4_K_bf16", "gg_q5_K_bf16", "gg_q6_K_bf16", "gg_q8_0_bf16"};
              for (int q = 0; q < 4; q++) if (hipModuleGetFunction(&r->fn_gg[q], r->mod_gg, gn[q]) != hipSuccess) r->fn_gg[q] = NULL;
          }
          { const char *v = getenv("QIMG_TILED_VARIANT"); r->tl_variant = v ? atoi(v) : 1; }
          { const char *bl = getenv("QIMG_BLASLT");
            if (bl && atoi(bl)) {
                const char *path = getenv("QIMG_BLASLT_PLUGIN"); char buf[4096]; Dl_info info;
                if (!path && dladdr((void *)hip_qimg_init, &info) && info.dli_fname) {
                    snprintf(buf, sizeof buf, "%s", info.dli_fname); char *slash = strrchr(buf, '/');
                    if (slash) { snprintf(slash + 1, sizeof buf - (size_t)(slash + 1 - buf), "libqimg_blaslt.so"); path = buf; }
                }
                r->blaslt_lib = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
                int (*create)(void **) = NULL;
                if (r->blaslt_lib) { *(void **)&create = dlsym(r->blaslt_lib, "qimg_blaslt_create");
                                     *(void **)&r->blaslt_qgemm = dlsym(r->blaslt_lib, "qimg_blaslt_qgemm"); }
                if (create && r->blaslt_qgemm) {   /* one HIP runtime instance, as for the Sage plugin */
                    void *plug = dlsym(r->blaslt_lib, "hipGetDevice"); Dl_info a, b;
                    int same = plug && dladdr(plug, &a) && dladdr((void *)hipGetDevice, &b) && a.dli_fbase == b.dli_fbase;
                    if (!same) fprintf(stderr, "hip_qimg: hipBLASLt path disabled: plugin and rocew use different HIP runtimes; "
                                       "set ROCEW_ROCM_LIB to the ROCm lib dir already in use\n");
                    if (!same || create(&r->blaslt_ctx) != 0) r->blaslt_qgemm = NULL;
                } else r->blaslt_qgemm = NULL;
                hipModuleGetFunction(&r->fn_bias_act, r->mod_tiled, "ew_bias_act4");
                if (!r->fn_bias_act) r->blaslt_qgemm = NULL;
                if (verbose) fprintf(stderr, "hip_qimg: hipBLASLt linears %s (%s)\n", r->blaslt_qgemm ? "enabled" : "UNAVAILABLE", path ? path : "no path");
            } }
      } else r->use_tiled = 0;
      if (verbose) fprintf(stderr, "hip_qimg: int4 GEMM path: %s\n", r->use_tiled ? "tiled WMMA" : "legacy"); }
    { const char *a = getenv("QIMG_ATTN");   /* fa16 (default) | legacy */
      if (!(a && !strcmp(a, "legacy")) &&
          hip_compile_kernels(&r->mod_fa16, device_id, qimg_fa16_source, "qimg_fa16.hip", compile_verbose, "hip_qimg") >= 0) {
          hipModuleGetFunction(&r->fn_fa16, r->mod_fa16, "fa_db");
          hipModuleGetFunction(&r->fn_fa16_pack, r->mod_fa16, "fa16_pack");
          if (!getenv("QIMG_NO_FUSED_QKV")) hipModuleGetFunction(&r->fn_fa16_nrp, r->mod_fa16, "fa16_norm_rope_pack");
          hipModuleGetFunction(&r->fn_nrp_bf16, r->mod_fa16, "nrp_bf16_hnd");
          { const char *sg = getenv("QIMG_SAGE");
            if (sg && atoi(sg)) {
                const char *path = getenv("QIMG_SAGE_PLUGIN"); char buf[4096]; Dl_info info;
                if (!path && dladdr((void *)hip_qimg_init, &info) && info.dli_fname) {
                    snprintf(buf, sizeof buf, "%s", info.dli_fname); char *slash = strrchr(buf, '/');
                    if (slash) { snprintf(slash + 1, sizeof buf - (size_t)(slash + 1 - buf), "../qimg21/libq21_hip_fast_sage.so"); path = buf; }
                }
                r->sage_lib = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
                if (r->sage_lib) *(void **)&r->sage_hnd = dlsym(r->sage_lib, "q21f_sage_attention_hnd");
                if (r->sage_hnd) {   /* the plugin must resolve to the same HIP runtime instance rocew loaded */
                    void *plug = dlsym(r->sage_lib, "hipGetDevice"); Dl_info a, b;
                    int same = plug && dladdr(plug, &a) && dladdr((void *)hipGetDevice, &b) && a.dli_fbase == b.dli_fbase;
                    if (!same) {
                        fprintf(stderr, "hip_qimg: SageAttention disabled: plugin and rocew use different HIP runtimes (%s vs %s); "
                                "set ROCEW_ROCM_LIB to the ROCm lib dir already in use\n",
                                plug && dladdr(plug, &a) ? a.dli_fname : "?", dladdr((void *)hipGetDevice, &b) ? b.dli_fname : "?");
                        r->sage_hnd = NULL;
                    }
                }
                if (verbose) fprintf(stderr, "hip_qimg: SageAttention %s (%s)\n", r->sage_hnd ? "enabled" : "UNAVAILABLE", path ? path : "no path");
            } }
          { const char *vt = getenv("QIMG_FA_VT");
            if (!(vt && !strcmp(vt, "0"))) {
                hipModuleGetFunction(&r->fn_fa16_vt, r->mod_fa16, "fa16_vt");
                hipModuleGetFunction(&r->fn_fa16_dbvt, r->mod_fa16, "fa_db_vt");
            } }
      }
      if (verbose) fprintf(stderr, "hip_qimg: attention: %s\n", r->fn_fa16 ? "fa16 available (INT4/edit DiT default)" : "legacy"); }
    { const char *a = getenv("QIMG_ATTN"); r->fast_attn = a && !strcmp(a, "fa16");
      const char *e = getenv("QIMG_EW");   r->fast_ew = e && atoi(e); }
    GET(fn_silu, "silu_f32");
    GET(fn_gelu, "gelu_f32");
    GET(fn_adaln, "adaln_modulate_f32");
    GET(fn_gated_add, "gated_add_f32");
    GET(fn_rmsnorm_ph, "rmsnorm_per_head_f32");
    GET(fn_flash_attn, "flash_attn_f32");
    if (hipModuleGetFunction(&r->fn_flash_attn_wmma, mod, "flash_attn_sa_wmma_f32") != hipSuccess)
        r->fn_flash_attn_wmma = NULL;
    if (hipModuleGetFunction(&r->fn_flash_attn_wmma_pq, mod, "flash_attn_sa_wmma_pq_f32") != hipSuccess)
        r->fn_flash_attn_wmma_pq = NULL;
    if (hipModuleGetFunction(&r->fn_flash_attn_wmma_sp, mod, "flash_attn_sa_wmma_sp_f32") != hipSuccess)
        r->fn_flash_attn_wmma_sp = NULL;
    GET(fn_rope_2d, "rope_2d_f32");
    GET(fn_rope_1d, "rope_1d_f32");
    GET(fn_rope_pos, "rope_pos_f32");
    GET(fn_bf16_trunc, "truncate_bf16_f32");
    GET(fn_patchify, "patchify_f32");
    GET(fn_unpatchify, "unpatchify_f32");
    GET(fn_euler_step, "euler_step_f32");
    GET(fn_cfg_combine, "cfg_combine_f32");
    GET(fn_rmsnorm_weighted, "rmsnorm_weighted_f32");
    GET(fn_fp8_roundtrip, "quantize_fp8_roundtrip_f32");
    GET(fn_act_fp8_rt, "act_fp8_roundtrip_perrow");
    GET(fn_w_int8_rt, "w_int8_roundtrip_g64");
    GET(fn_w_int4_rt, "w_int4_roundtrip_g16");
    GET(fn_gemm_int4w_g16, "gemm_int4w_g16_bf16a_wmma_t");
    GET(fn_calib_amax, "amax_per_col_f32");
    if (hipModuleGetFunction(&r->fn_quant_act_int8, mod, "quant_act_perrow_int8") != hipSuccess) r->fn_quant_act_int8 = NULL;
    if (hipModuleGetFunction(&r->fn_gemm_w8a8, mod, "gemm_w8a8_perrow_f32") != hipSuccess) r->fn_gemm_w8a8 = NULL;
    if (hipModuleGetFunction(&r->fn_gemm_w8a8_wmma, mod, "gemm_w8a8_wmma") != hipSuccess) r->fn_gemm_w8a8_wmma = NULL;
    if (hipModuleGetFunction(&r->fn_gemm_w8a8_pgr2, mod, "gemm_w8a8_pgr2") != hipSuccess) r->fn_gemm_w8a8_pgr2 = NULL;
    if (r->calib_dump_path)
        fprintf(stderr, "hip_qimg: QIMG_CALIB_DUMP active -> %s (collecting per-linear activation max-abs)\n",
                r->calib_dump_path);
    GET(fn_vae_conv2d, "vae_conv2d_f32");
    if (hipModuleGetFunction(&r->fn_vae_conv2d_3x3_wmma, mod, "vae_conv2d_3x3_wmma_f32") != hipSuccess)
        r->fn_vae_conv2d_3x3_wmma = NULL;
    if (hipModuleGetFunction(&r->fn_vae_conv2d_1x1_wmma, mod, "vae_conv2d_1x1_wmma_f32") != hipSuccess)
        r->fn_vae_conv2d_1x1_wmma = NULL;
    if (hipModuleGetFunction(&r->fn_vae_self_attn, mod, "vae_self_attn_f32") != hipSuccess)
        r->fn_vae_self_attn = NULL;
    if (hipModuleGetFunction(&r->fn_vae_self_attn_qb, mod, "vae_self_attn_qb_f32") != hipSuccess)
        r->fn_vae_self_attn_qb = NULL;
    if (hipModuleGetFunction(&r->fn_qkv_perhead_maxabs, mod, "qimg_qkv_perhead_maxabs_f32") != hipSuccess)
        r->fn_qkv_perhead_maxabs = NULL;
    if (hipModuleGetFunction(&r->fn_q_quant_fp8, mod, "qimg_q_quant_fp8") != hipSuccess)
        r->fn_q_quant_fp8 = NULL;
    if (hipModuleGetFunction(&r->fn_kv_quant_repack_fp8, mod, "qimg_kv_quant_repack_fp8") != hipSuccess)
        r->fn_kv_quant_repack_fp8 = NULL;
    if (hipModuleGetFunction(&r->fn_flash_attn_fp8, mod, "qimg_flash_attn_fp8_4w") != hipSuccess)
        r->fn_flash_attn_fp8 = NULL;
    if (hipModuleGetFunction(&r->fn_q_quant_perrow, mod, "qimg_q_quant_fp8_perrow") != hipSuccess)
        r->fn_q_quant_perrow = NULL;
    if (hipModuleGetFunction(&r->fn_k_quant_repack_perrow, mod, "qimg_k_quant_repack_fp8_perrow") != hipSuccess)
        r->fn_k_quant_repack_perrow = NULL;
    if (hipModuleGetFunction(&r->fn_flash_attn_fp8_perrow, mod, "qimg_flash_attn_fp8_4w_perrow") != hipSuccess)
        r->fn_flash_attn_fp8_perrow = NULL;
    {
        const char *e = getenv("QIMG_FP8_ATTN");
        r->use_attn_fp8 = (e && atoi(e) && r->fn_flash_attn_fp8 && r->fn_qkv_perhead_maxabs
                          && r->fn_q_quant_fp8 && r->fn_kv_quant_repack_fp8) ? 1 : 0;
        if (r->use_attn_fp8) fprintf(stderr, "hip_qimg: FP8 WMMA flash-attention enabled\n");
    }
    GET(fn_vae_rmsnorm, "vae_rmsnorm_f32");
    GET(fn_vae_silu, "vae_silu_f32");
    GET(fn_vae_up2x, "nn_upsample2x_f32");
    #undef GET

    /* Enable FP8 mode: upload FP8→F32 LUT to GPU constant memory */
    r->use_fp8 = 0;
    if (r->fn_gemm_fp8) {
        init_fp8_to_f32_lut();
        hipDeviceptr_t d_lut;
        size_t lut_size;
        hipError_t lut_err = hipModuleGetGlobal(&d_lut, &lut_size, mod, "d_fp8_to_f32_lut");
        if (lut_err == hipSuccess && lut_size == 256 * sizeof(float)) {
            hipMemcpyHtoD(d_lut, hip_fp8_to_f32_lut, 256 * sizeof(float));
            r->use_fp8 = 1;
            if (verbose)
                fprintf(stderr, "hip_qimg: FP8 LUT GEMM enabled (4x less VRAM per block)\n");
        }
    }
    if (getenv("QIMG_FORCE_F32W")) {  /* bf16/f32 ckpt: upload weights as f32, stream (1296MB/blk) */
        r->use_fp8 = 0;
        fprintf(stderr, "hip_qimg: QIMG_FORCE_F32W — fp8 disabled, weights uploaded as F32\n");
    }

    /* BF16xFP8 WMMA matrix-core path (gfx12). Default ON for FP8
     * checkpoints when the kernel is available; opt out with QIMG_FP8_WMMA=0. */
    r->use_wmma = 0;
    {
        const char *v = getenv("QIMG_FP8_WMMA");
        int want_wmma = !(v && (strcmp(v, "0") == 0 || strcmp(v, "false") == 0));
        if (want_wmma) {
            if (!r->fn_gemm_fp8_wmma) {
                if (v)
                    fprintf(stderr, "hip_qimg: WMMA kernel not present (need gfx12); ignoring QIMG_FP8_WMMA\n");
            } else if (!r->use_fp8) {
                if (v)
                    fprintf(stderr, "hip_qimg: QIMG_FP8_WMMA requires FP8 mode; ignoring\n");
            } else {
                r->use_wmma = 1;
                if (verbose)
                    fprintf(stderr, "hip_qimg: BF16xFP8 WMMA (gfx12 matrix cores) enabled\n");
            }
        }
        if (!r->use_wmma && r->fp8_quality_target_db > 0.0f && r->fn_gemm_fp8_wmma && r->use_fp8) {
            r->use_wmma = 1;
            if (verbose)
                fprintf(stderr, "hip_qimg: BF16xFP8 WMMA fallback enabled for FP8 quality target\n");
        }
    }

    /* FP8xFP8 WMMA path (gfx12). This is the ComfyUI --fast fp8_matrix_mult
     * path: activation clamp/cast to FP8, raw FP8 weights, unit scales by
     * default, BF16xFP8 fallback otherwise. QIMG_FP8_WMMA_BF16=1 forces the
     * BF16 path even when FP8xFP8 qualifies. */
    r->use_fp8_fp8w = 0;
    r->fast_fp8_matrix_mult = 0;
    r->prefer_bf16_wmma = 0;
    r->d_act_fp8 = NULL;
    r->d_act_scales = NULL;
    r->act_fp8_bytes = 0;
    r->d_fa_qfp8 = r->d_fa_kfp8 = r->d_fa_vfp8 = NULL;
    r->d_fa_qs = r->d_fa_ks = r->d_fa_vs = NULL;
    r->fa_qkv_bytes = 0;
    r->fa_scales_bytes = 0;
    r->fa_perrow_bytes = 0;
    r->act_scales_bytes = 0;
    {
        const char *v = getenv("QIMG_FAST_FP8_MATRIX_MULT");
        int fast_off = (v && (strcmp(v, "0") == 0 || strcmp(v, "false") == 0));
        int fast_on  = (v && !fast_off);
        r->fast_fp8_matrix_mult = fast_on ? 1 : 0;

        /* Quality-safe default preset (2026-05-23): when the user gives no
         * explicit FP8 fast configuration, route the perceptually-lossless
         * 48 dB tier to FP8xFP8 — img_mlp_fc1 in blocks >=8, clamp activation
         * quant. Measured 49.67 dB latent / PNG indistinguishable from the
         * pure BF16xFP8 default (54.7 dB PNG PSNR, max pixel diff 8/255), at
         * 29% of the WMMA-eligible GEMM pool. Earlier fc1 blocks (0..7) carry
         * the intrinsic e4m3 activation-mantissa error that floors at ~44 dB,
         * so they stay BF16xFP8. See README.native-fp8.md / project memory.
         * Opt out: --fast none (QIMG_FAST_FP8_MATRIX_MULT=0) or
         * QIMG_FP8_WMMA_BF16=1 restores the pure BF16xFP8 path. */
        if (!fast_on && !fast_off && r->use_fp8 &&
            !getenv("QIMG_FP8_WMMA_BF16") &&
            !(r->fp8_fp8_allow && r->fp8_fp8_allow[0]) &&
            !(r->fp8_fp8_deny && r->fp8_fp8_deny[0]) &&
            r->fp8_fp8_block_min < 0 && r->fp8_fp8_block_max < 0 &&
            r->fp8_quality_target_db <= 0.0f &&
            r->fn_gemm_fp8_fp8_pgr2 && r->fn_quantize_act_clamp) {
            r->fast_fp8_matrix_mult = 1;
            r->fp8_act_scale_clamp = 1;
            r->fp8_act_scale_scalar = 0;
            r->fp8_fp8_allow = "img_mlp_fc1";
            r->fp8_fp8_block_min = 8;
            if (verbose)
                fprintf(stderr, "hip_qimg: quality-safe FP8xFP8 default ON "
                        "(img_mlp_fc1 blocks>=8, clamp act; ~48 dB tier)\n");
        }

        if (r->fast_fp8_matrix_mult) {
            if (!r->fp8_act_scale_scalar && !r->fp8_act_scale_clamp)
                r->fp8_act_scale_scalar = 1;
            hipFunction_t quant_fn = r->fp8_act_scale_clamp ? r->fn_quantize_act_clamp :
                                     (r->fp8_act_scale_scalar ? r->fn_quantize_act_scalar : r->fn_quantize_act_perrow);
            if (!r->fn_gemm_fp8_fp8_pgr2 || !quant_fn) {
                fprintf(stderr, "hip_qimg: FP8xFP8 kernel not present (need gfx12); ignoring --fast fp8_matrix_mult\n");
            } else if (!r->use_fp8) {
                fprintf(stderr, "hip_qimg: --fast fp8_matrix_mult requires FP8 mode; ignoring\n");
            } else {
                r->use_fp8_fp8w = 1;
                if (verbose) {
                    const char *mode = r->fp8_act_scale_scalar ? "Comfy scale=1 clamp/cast" :
                                       (r->fp8_act_scale_clamp ? "safe scalar" : "per-row");
                    fprintf(stderr, "hip_qimg: ComfyUI --fast fp8_matrix_mult enabled: FP8xFP8 WMMA + %s act quant\n", mode);
                    if (r->fp8_fp8_allow && r->fp8_fp8_allow[0])
                        fprintf(stderr, "hip_qimg: FP8xFP8 allow labels: %s\n", r->fp8_fp8_allow);
                    if (r->fp8_fp8_deny && r->fp8_fp8_deny[0])
                        fprintf(stderr, "hip_qimg: FP8xFP8 deny labels: %s\n", r->fp8_fp8_deny);
                    if (r->fp8_fp8_block_min >= 0 || r->fp8_fp8_block_max >= 0)
                        fprintf(stderr, "hip_qimg: FP8xFP8 block range: %d..%d\n",
                                r->fp8_fp8_block_min, r->fp8_fp8_block_max);
                    if (r->fp8_quality_target_db > 0.0f)
                        fprintf(stderr, "hip_qimg: FP8 quality target: %.1f dB\n",
                                r->fp8_quality_target_db);
                    if (!r->fp8_act_scale_scalar && !r->fp8_act_scale_clamp && r->fp8_act_scale_div != 512.0f)
                        fprintf(stderr, "hip_qimg: FP8 activation scale divisor: %.1f\n", r->fp8_act_scale_div);
                }
            }
        }
        const char *vb = getenv("QIMG_FP8_WMMA_BF16");
        if (vb && !(strcmp(vb, "0") == 0 || strcmp(vb, "false") == 0)) {
            r->prefer_bf16_wmma = 1;
            if (verbose)
                fprintf(stderr, "hip_qimg: QIMG_FP8_WMMA_BF16=1 -- forcing BF16xFP8 path even where FP8xFP8 would qualify\n");
        }
    }

    /* Vendor (Tensile) FP8 GEMM for the FP8xFP8 fast path. Default ON when
     * --fast is enabled and the extracted .co is present (QIMG_FP8_VENDOR=0
     * forces the hand-written kernel). ~1.5x our kernel, matches torch. The
     * .co is a build artifact: regenerate via rdna4/fp8/extract_fp8_kernel.sh. */
    if (r->use_fp8_fp8w) {
        /* Opt-in (QIMG_FP8_VENDOR=1): the vendor kernel uses a scalar activation
         * scale, so it forces scale=1 quant (~1.5 dB below the hand-written
         * clamp path on knife-edge configs). Default OFF keeps the documented
         * quality-safe configs valid; enable for the ~1.5x GEMM / ~9% e2e win
         * at the 48 dB (perceptually-lossless) tier. */
        const char *vd = getenv("QIMG_FP8_VENDOR");
        int want = (vd && !(strcmp(vd, "0") == 0 || strcmp(vd, "false") == 0));
        if (want && r->fn_add_bias) {
            static const char *VSYM =
                "Cijk_Alik_Bljk_F8SS_BH_Bias_SHB_HA_S_SAB_SCD_SAV_UserArgs_"
                "MT128x128x64_MI16x16x1_SN_LDSB0_AFC1_AFEM1_AFEM1_ASEM1_CLR1_CADS0_"
                "DTLA0_DTLB0_DTVA0_DTVB1_EPS0_FDSI0_GRPM1_GRVWA16_GRVWB16_GSUAMB_GLS0_"
                "ISA1201_IU1_K1_LDSTI0_LBSPPA256_LBSPPB0_LBSPPM0_LPA32_LPB0_LPM0_LRVW16_"
                "LWPMn1_MIAV1_MIWT4_4_MO40_NTn1_NTA0_NTB0_NTC0_NTD0_NTM0_NEPBS0_NLCA1_"
                "NLCB2_ONLL0_PGR2_PLR1_PKA0_SIA3_SS1_SPO0_SRVW0_SSO0_SVW4_SK0_SKFTR0_"
                "SKXCCM0_TLDS1_ULSGRO0_USL1_UIOFGRO0_USFGROn1_VSn1_VWA4_VWB4_WSGRA0_"
                "WSGRB0_WS32_WG32_4_1";
            const char *co_env = getenv("QIMG_FP8_VENDOR_CO");
            const char *cands[3]; int nc = 0;
            if (co_env && co_env[0]) cands[nc++] = co_env;
            cands[nc++] = "../fp8/fp8_kernel_gfx1201.co";
            cands[nc++] = "rdna4/fp8/fp8_kernel_gfx1201.co";
            for (int ci = 0; ci < nc && !r->use_fp8_vendor; ci++) {
                FILE *fp = fopen(cands[ci], "rb");
                if (!fp) continue;
                fclose(fp);
                if (hipModuleLoad(&r->fp8_vendor_mod, cands[ci]) != hipSuccess) continue;
                if (hipModuleGetFunction(&r->fn_fp8_vendor, r->fp8_vendor_mod, VSYM) != hipSuccess) {
                    r->fn_fp8_vendor = NULL;
                    continue;
                }
                if (hipMalloc(&r->d_scale_one, 4 * sizeof(float)) == hipSuccess) {
                    float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    hipMemcpy(r->d_scale_one, ones, sizeof(ones), hipMemcpyHostToDevice);
                    r->use_fp8_vendor = 1;
                    if (verbose)
                        fprintf(stderr, "hip_qimg: FP8xFP8 using vendor Tensile kernel (%s)\n", cands[ci]);
                }
            }
            if (!r->use_fp8_vendor && verbose)
                fprintf(stderr, "hip_qimg: vendor FP8 .co not found; using hand-written FP8xFP8 kernel\n");
        }
    }

    /* BF16 WMMA flash-attention (gfx12, head_dim=128). Opt-in via QIMG_BF16_ATTN=1
     * (matches CUDA sibling's naming). Default ON when the kernel loaded. */
    r->use_attn_wmma = 0;
    if (r->fn_flash_attn_wmma) {
        const char *v = getenv("QIMG_BF16_ATTN");
        int enable = 1;
        if (v) enable = !(strcmp(v, "0") == 0 || strcmp(v, "false") == 0);
        if (enable) {
            r->use_attn_wmma = 1;
            if (verbose)
                fprintf(stderr, "hip_qimg: BF16 WMMA flash-attention enabled\n");
        }
    }

    /* v2 flash-attention: persistent-Q-in-registers + double-buffered K/V (gfx12,
     * head_dim=128). DEFAULT ON when the kernel is loaded and WMMA attention is
     * enabled — numerically bit-identical to v1 but ~10% faster at 1024² (it freed
     * the 16 KB smQ so the load-latency hiding costs no occupancy). QIMG_ATTN_V2=0
     * reverts to the v1 kernel; QIMG_BF16_ATTN=0 (which clears use_attn_wmma) drops
     * all WMMA attention to the scalar fallback — and correctly suppresses v2 too,
     * because the default-enable hangs off the same use_attn_wmma umbrella. */
    r->use_attn_wmma_pq = 0;
    if (r->fn_flash_attn_wmma_pq && r->use_attn_wmma) {
        const char *v = getenv("QIMG_ATTN_V2");
        int enable = 1;
        if (v) enable = !(strcmp(v, "0") == 0 || strcmp(v, "false") == 0);
        if (enable) {
            r->use_attn_wmma_pq = 1;
            if (verbose)
                fprintf(stderr, "hip_qimg: v2 flash-attention (persistent-Q + double-buffer) enabled [default]\n");
        }
    }

    /* v3 flash-attention: software-pipelined ("FA3-idea") lookahead-QK + triple-buffered
     * K/V (gfx12, head_dim=128). Opt-in A/B path via QIMG_ATTN_V3=1; default OFF. */
    r->use_attn_wmma_sp = 0;
    if (r->fn_flash_attn_wmma_sp) {
        const char *v = getenv("QIMG_ATTN_V3");
        if (v && !(strcmp(v, "0") == 0 || strcmp(v, "false") == 0)) {
            r->use_attn_wmma_sp = 1;
            if (verbose)
                fprintf(stderr, "hip_qimg: v3 flash-attention (software-pipelined lookahead-QK) enabled\n");
        }
    }

    /* BF16 WMMA VAE conv2d (gfx12). Default ON when kernels loaded; opt out via QIMG_VAE_WMMA=0. */
    r->use_vae_wmma = 0;
    if (r->fn_vae_conv2d_3x3_wmma && r->fn_vae_conv2d_1x1_wmma) {
        const char *v = getenv("QIMG_VAE_WMMA");
        int enable = 1;
        if (v) enable = !(strcmp(v, "0") == 0 || strcmp(v, "false") == 0);
        if (enable) {
            r->use_vae_wmma = 1;
            if (verbose)
                fprintf(stderr, "hip_qimg: BF16 WMMA VAE conv2d enabled\n");
        }
    }

    if (verbose) fprintf(stderr, "hip_qimg: kernels compiled OK\n");
    if (getenv("QIMG_INT4_SELFTEST")) qimg_int4_g16_selftest(r);
    if (getenv("QIMG_LORA_SELFTEST")) qimg_lora_selftest(r);
    if (getenv("QIMG_TILED_SELFTEST")) qimg_tiled_selftest(r);
    return r;
}

/* Fill dst with the active HIP device's marketing name (e.g. "AMD Radeon RX
 * 9070 XT"). Returns 0 on success. Used by callers to prove the GEMM/VAE work
 * actually targets the GPU. */
int hip_qimg_device_name(const hip_qimg_runner *r, char *dst, size_t cap) {
    if (!r || !dst || cap == 0) return -1;
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, r->device_id) != hipSuccess) {
        snprintf(dst, cap, "(unknown)");
        return -1;
    }
    snprintf(dst, cap, "%s", props.name);
    return 0;
}

/* ---- Load DiT ---- */

/* The 12 logical linears per transformer block, in the order tools/nunchaku_convert_logical.py emits them
 * (fused QKV split into separate q/k/v slots); the per-linear key is "transformer_blocks.{b}.{suffix}". */
#define QIMG_INT4_PER_BLOCK 12
static const char *const qimg_int4_linear_suffix[QIMG_INT4_PER_BLOCK] = {
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
    "img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2",
};

/* Load a Nunchaku/SVDQuant DiT in the offline-converted "logical" INT4 layout (W4A16). All blocks are
 * resident — the ~12 GB INT4 model fits 16 GB, so the block-streaming the FP8 path needs is gone. This loads
 * the per-block quantized-linear descriptors (the novel part); BF16 globals/norms/biases and the modulation
 * still reuse the existing global-upload flow shared with hip_qimg_load_dit (wired in a following step). */
int hip_qimg_load_dit_int4(hip_qimg_runner *r, const char *path) {
    fprintf(stderr, "hip_qimg: loading logical-INT4 DiT %s\n", path);
    st_context *st = safetensors_open(path);
    if (!st) return -1;
    r->dit_st = st; r->use_int4 = 1;
    /* Validated on the INT4 edit DiT only: other (FP8/BF16 text-to-image) paths keep their previous kernels. */
    { const char *a = getenv("QIMG_ATTN"); if (!(a && !strcmp(a, "legacy"))) r->fast_attn = 1;
      const char *e = getenv("QIMG_EW_LEGACY"); if (!(e && atoi(e))) r->fast_ew = 1; }
    size_t free_entry = 0, vram_total = 0; hipMemGetInfo(&free_entry, &vram_total);  /* for the residency delta */
    r->dim = 3072; r->n_heads = 24; r->head_dim = 128;
    r->in_ch = 64; r->txt_dim = 3584; r->mlp_h = 12288;
    r->n_blocks = 0;
    for (int i = 0; i < st->n_tensors; i++) {
        const char *bp = strstr(safetensors_name(st, i), "transformer_blocks.");
        if (bp) { int blk = atoi(bp + 19); if (blk + 1 > r->n_blocks) r->n_blocks = blk + 1; }
    }
    r->int4_linears = (qimg_int4_linear *)calloc((size_t)r->n_blocks * QIMG_INT4_PER_BLOCK, sizeof(qimg_int4_linear));
    if (!r->int4_linears) return -1;
    { const char *hm = getenv("QIMG_HOST_MOD"); r->skip_mod_load = hm && atoi(hm); }
    {   /* arena sized from the file: f32-expanded tensors (smooth/bias/norms) take 4 B/elem */
        size_t need = 0;
        for (int i = 0; i < st->n_tensors; i++) {
            const char *nm = safetensors_name(st, i);
            if (!strstr(nm, "transformer_blocks.")) continue;
            if (r->skip_mod_load && strstr(nm, "_mod.1.")) continue;
            int raw = strstr(nm, ".qint4") || strstr(nm, ".qint8") || strstr(nm, ".wscale") || strstr(nm, ".lora_down") || strstr(nm, ".lora_up");
            size_t nb = safetensors_nbytes(st, i), el = 1; const uint64_t *sh = safetensors_shape(st, i);
            for (int d = 0; d < safetensors_ndims(st, i); d++) el *= sh[d];
            need += (raw ? nb : el * 4) + 256;
        }
        if (hipMalloc((void **)&g_qimg_arena, need) == hipSuccess) {
            g_qimg_arena_off = 0; g_qimg_arena_cap = need; r->int4_arena = g_qimg_arena; r->int4_arena_cap = need;
            fprintf(stderr, "hip_qimg: int4 arena %.0f MB\n", (double)need / 1048576);
        } else g_qimg_arena = NULL;
    }
    int loaded = 0;
    for (int b = 0; b < r->n_blocks; b++) {
        for (int j = 0; j < QIMG_INT4_PER_BLOCK; j++) {
            char key[160];
            snprintf(key, sizeof(key), "transformer_blocks.%d.%s", b, qimg_int4_linear_suffix[j]);
            if (qimg_upload_int4_linear(st, key, &r->int4_linears[(size_t)b * QIMG_INT4_PER_BLOCK + j]) == 0) {
                loaded++;
                /* tiled path: lora_down *= smooth so the LoRA shares the smoothed bf16 activations */
                qimg_int4_linear *Lj = &r->int4_linears[(size_t)b * QIMG_INT4_PER_BLOCK + j];
                int aliased = 0;   /* Nunchaku fused-QKV splits share one lora_down: fold it once */
                for (int jj = 0; jj < j; jj++) {
                    qimg_int4_linear *Lp = &r->int4_linears[(size_t)b * QIMG_INT4_PER_BLOCK + jj];
                    if (Lp->lora_down && Lp->lora_down == Lj->lora_down) { Lj->lora_folded = Lp->lora_folded; aliased = 1; }
                }
                if (r->use_tiled && !aliased) qimg_fold_smooth_into_lora(Lj);
            }
        }
    }
    /* BF16 globals (converter passthrough) — reuse the auto-dtype path: all BF16 here -> f32 upload. */
    r->d_img_in_w = qimg_upload_weight_auto(r, st, "img_in.weight", &r->is_fp8_img_in);
    r->d_img_in_b = qimg_st_upload_f32(st, "img_in.bias");
    r->d_txt_in_w = qimg_upload_weight_auto(r, st, "txt_in.weight", &r->is_fp8_txt_in);
    r->d_txt_in_b = qimg_st_upload_f32(st, "txt_in.bias");
    r->d_txt_norm_w = qimg_st_upload_f32(st, "txt_norm.weight");
    r->d_t_fc1_w = qimg_upload_weight_auto(r, st, "time_text_embed.timestep_embedder.linear_1.weight", &r->is_fp8_t_fc1);
    r->d_t_fc1_b = qimg_st_upload_f32(st, "time_text_embed.timestep_embedder.linear_1.bias");
    r->d_t_fc2_w = qimg_upload_weight_auto(r, st, "time_text_embed.timestep_embedder.linear_2.weight", &r->is_fp8_t_fc2);
    r->d_t_fc2_b = qimg_st_upload_f32(st, "time_text_embed.timestep_embedder.linear_2.bias");
    r->d_norm_out_w = qimg_upload_weight_auto(r, st, "norm_out.linear.weight", &r->is_fp8_norm_out);
    r->d_norm_out_b = qimg_st_upload_f32(st, "norm_out.linear.bias");
    r->d_proj_out_w = qimg_upload_weight_auto(r, st, "proj_out.weight", &r->is_fp8_proj_out);
    r->d_proj_out_b = qimg_st_upload_f32(st, "proj_out.bias");
    if (!r->d_img_in_w || !r->d_txt_in_w || !r->d_proj_out_w)
        fprintf(stderr, "hip_qimg: int4 globals incomplete (some NULL); render needs all BF16 globals\n");
    /* Per-block BF16 passthrough (norms + modulation): qkv/mlp come from int4 descriptors, so blocks fully resident. */
    r->gpu_blocks = (qimg_block_gpu *)calloc((size_t)r->n_blocks, sizeof(qimg_block_gpu)); r->n_preloaded = r->n_blocks;
    r->int4_mod = (qimg_int4_linear *)calloc((size_t)r->n_blocks * 2, sizeof(qimg_int4_linear));
    for (int b = 0; b < r->n_blocks; b++) { qimg_block_gpu *g = &r->gpu_blocks[b]; char nm[160];
        #define MW(f,suf) do{snprintf(nm,sizeof nm,"transformer_blocks.%d." suf,b); g->f=qimg_st_upload_f32(st,nm);}while(0)
        MW(norm_q_w,"attn.norm_q.weight"); MW(norm_k_w,"attn.norm_k.weight");
        MW(norm_added_q_w,"attn.norm_added_q.weight"); MW(norm_added_k_w,"attn.norm_added_k.weight");
        #undef MW
        int e1 = 0, e2 = 0;
        if (!r->skip_mod_load) {
            snprintf(nm,sizeof nm,"transformer_blocks.%d.img_mod.1",b); e1=qimg_upload_int4_linear(st,nm,&r->int4_mod[2*b]);
            snprintf(nm,sizeof nm,"transformer_blocks.%d.txt_mod.1",b); e2=qimg_upload_int4_linear(st,nm,&r->int4_mod[2*b+1]);
        }
        if (e1||e2) fprintf(stderr, "hip_qimg: int4 block %d mod/norm incomplete\n", b);
    }
    if (r->verbose) {
        const qimg_int4_linear *s = &r->int4_linears[0];  /* sample: block 0, attn.to_q */
        fprintf(stderr, "hip_qimg: logical-INT4 — %d blocks, %d/%d linear descriptors loaded; "
                "sample to_q n_out=%d n_in=%d rank=%d group=%d\n",
                r->n_blocks, loaded, r->n_blocks * QIMG_INT4_PER_BLOCK, s->n_out, s->n_in, s->rank, s->group_size);
        size_t free_now = 0, t = 0; hipMemGetInfo(&free_now, &t);
    g_qimg_arena = NULL;  /* later uploads (and other runners) use plain hipMalloc */
        fprintf(stderr, "hip_qimg: logical-INT4 weights resident: %.0f MB (of %.0f MB VRAM; no block streaming)\n",
                (double)(free_entry - free_now) / 1e6, (double)vram_total / 1e6);
    }
    return (loaded == r->n_blocks * QIMG_INT4_PER_BLOCK) ? 0 : -1;
}

/* ---- Streamed DiT: dense BF16 (hip_qimg_load_dit_bf16) or GGUF K/Q8 quants (hip_qimg_load_dit_gguf) ---- */
static const char *const qimg_bf16_suffix[12] = {
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
    "img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2",
};
static const size_t qimg_bf16_wfield[12] = {
    offsetof(qimg_block_gpu, attn_q_w), offsetof(qimg_block_gpu, attn_k_w), offsetof(qimg_block_gpu, attn_v_w),
    offsetof(qimg_block_gpu, attn_out_w), offsetof(qimg_block_gpu, attn_add_q_w), offsetof(qimg_block_gpu, attn_add_k_w),
    offsetof(qimg_block_gpu, attn_add_v_w), offsetof(qimg_block_gpu, attn_add_out_w),
    offsetof(qimg_block_gpu, img_mlp_fc1_w), offsetof(qimg_block_gpu, img_mlp_fc2_w),
    offsetof(qimg_block_gpu, txt_mlp_fc1_w), offsetof(qimg_block_gpu, txt_mlp_fc2_w),
};
static const size_t qimg_bf16_bfield[12] = {
    offsetof(qimg_block_gpu, attn_q_b), offsetof(qimg_block_gpu, attn_k_b), offsetof(qimg_block_gpu, attn_v_b),
    offsetof(qimg_block_gpu, attn_out_b), offsetof(qimg_block_gpu, attn_add_q_b), offsetof(qimg_block_gpu, attn_add_k_b),
    offsetof(qimg_block_gpu, attn_add_v_b), offsetof(qimg_block_gpu, attn_add_out_b),
    offsetof(qimg_block_gpu, img_mlp_fc1_b), offsetof(qimg_block_gpu, img_mlp_fc2_b),
    offsetof(qimg_block_gpu, txt_mlp_fc1_b), offsetof(qimg_block_gpu, txt_mlp_fc2_b),
};

static st_context *qimg_bf16_find(hip_qimg_runner *r, const char *name, int *idx) {
    for (int i = 0; i < r->bf16_nst; i++) {
        int k = safetensors_find((st_context *)r->bf16_st[i], name);
        if (k >= 0) { if (idx) *idx = k; return (st_context *)r->bf16_st[i]; }
    }
    return NULL;
}
static void *qimg_bf16_up_f32(hip_qimg_runner *r, const char *name) {
    st_context *st = qimg_bf16_find(r, name, NULL);
    return st ? qimg_st_upload_f32(st, name) : NULL;
}
static void *qimg_bf16_up_auto(hip_qimg_runner *r, const char *name, int *is_fp8) {
    st_context *st = qimg_bf16_find(r, name, NULL);
    *is_fp8 = 0;
    return st ? qimg_upload_weight_auto(r, st, name, is_fp8) : NULL;
}

/* Point blk's 12 weight fields into block b's chunk (resident or a stream slot). */
static void qimg_bf16_bind(hip_qimg_runner *r, qimg_block_gpu *blk, void *chunk, int b) {
    r->cur_chunk = chunk;
    for (int j = 0; j < 12; j++) *(void **)((char *)blk + qimg_bf16_wfield[j]) = (char *)chunk + r->st_wofs[(size_t)b * 12 + j];
}
/* Queue the H2D copy of streamed block b into its slot once the slot's previous user has finished. */
static void qimg_bf16_prefetch(hip_qimg_runner *r, int b) {
    if (b < r->n_preloaded || b >= r->n_blocks) return;
    int s = (b - r->n_preloaded) & 1;
    hipStreamWaitEvent(r->copy_stream, r->stream_use_done[s], 0);
    hipMemcpyAsync(r->bf16_slot[s], r->bf16_host[b], r->st_bytes[b], hipMemcpyHostToDevice, r->copy_stream);
    hipEventRecord(r->stream_copy_done[s], r->copy_stream);
}

static void qimg_bf16_release(hip_qimg_runner *r) {
    if (!r->use_bf16w) return;
    hipDeviceSynchronize();
    if (r->bf16_res) { for (int b = 0; b < r->n_blocks; b++) if (r->bf16_res[b]) hipFree(r->bf16_res[b]); free(r->bf16_res); r->bf16_res = NULL; }
    for (int s = 0; s < 2; s++) if (r->bf16_slot[s]) { hipFree(r->bf16_slot[s]); r->bf16_slot[s] = NULL; }
    if (r->bf16_host) { for (int b = 0; b < r->n_blocks; b++) if (r->bf16_host[b]) hipHostFree(r->bf16_host[b]); free(r->bf16_host); r->bf16_host = NULL; }
    for (int i = 0; i < r->bf16_nst; i++) if (r->bf16_st[i] && r->bf16_st[i] != r->dit_st) safetensors_close((st_context *)r->bf16_st[i]);
    r->bf16_nst = 0;
    if (r->gg_ctx) { gguf_close((gguf_context *)r->gg_ctx); r->gg_ctx = NULL; }
    if (r->gg_wb) { hipFree(r->gg_wb); r->gg_wb = NULL; r->gg_wb_cap = 0; }
    free(r->st_ldofs); free(r->st_luofs); free(r->st_lrank); r->st_ldofs = r->st_luofs = NULL; r->st_lrank = NULL;
    free(r->st_wofs); r->st_wofs = NULL; free(r->st_bytes); r->st_bytes = NULL; free(r->gg_type); r->gg_type = NULL;
    /* gpu_blocks hold only biases/norms here, for every block (not just n_preloaded) */
    if (r->gpu_blocks) { for (int b = 0; b < r->n_blocks; b++) qimg_free_block(&r->gpu_blocks[b]); free(r->gpu_blocks); r->gpu_blocks = NULL; }
    r->n_preloaded = 0; r->use_bf16w = 0; r->use_ggw = 0;
}

/* Optional LoRA file (logical names transformer_blocks.<b>.<suffix>.lora_down / .lora_up, BF16, rank % 32 == 0).
 * Called per block after the weight layout: extends the chunk and records offsets; fill copies the bytes. */
static st_context *qimg_stream_lora_open(hip_qimg_runner *r) {
    const char *p = getenv("QIMG_STREAM_LORA");
    if (!p || !*p) return NULL;
    st_context *st = safetensors_open(p);
    if (!st) { fprintf(stderr, "hip_qimg: cannot open LoRA %s\n", p); return NULL; }
    r->st_ldofs = (size_t *)calloc((size_t)r->n_blocks * 12, sizeof(size_t));
    r->st_luofs = (size_t *)calloc((size_t)r->n_blocks * 12, sizeof(size_t));
    r->st_lrank = (int *)calloc((size_t)r->n_blocks * 12, sizeof(int));
    return st;
}
static int qimg_stream_lora_layout(hip_qimg_runner *r, st_context *ls, int b, size_t *off) {
    if (!ls) return 0;
    for (int j = 0; j < 12; j++) {
        char dn[192], un[192]; int kd, ku;
        snprintf(dn, sizeof dn, "transformer_blocks.%d.%s.lora_down", b, qimg_bf16_suffix[j]);
        snprintf(un, sizeof un, "transformer_blocks.%d.%s.lora_up", b, qimg_bf16_suffix[j]);
        if ((kd = safetensors_find(ls, dn)) < 0 || (ku = safetensors_find(ls, un)) < 0) continue;
        const uint64_t *sd = safetensors_shape(ls, kd);
        if (strcmp(safetensors_dtype(ls, kd), "BF16") || strcmp(safetensors_dtype(ls, ku), "BF16") || sd[0] % 32) {
            fprintf(stderr, "hip_qimg: LoRA %s must be BF16 with rank %% 32 == 0\n", dn); return -1; }
        size_t i = (size_t)b * 12 + j;
        r->st_lrank[i] = (int)sd[0];
        r->st_ldofs[i] = *off; *off += (safetensors_nbytes(ls, kd) + 255) & ~(size_t)255;
        r->st_luofs[i] = *off; *off += (safetensors_nbytes(ls, ku) + 255) & ~(size_t)255;
        r->n_lora_linears++;
    }
    return 0;
}
static void qimg_stream_lora_fill(hip_qimg_runner *r, st_context *ls, int b) {
    if (!ls) return;
    for (int j = 0; j < 12; j++) {
        size_t i = (size_t)b * 12 + j; if (!r->st_lrank[i]) continue;
        char dn[192], un[192];
        snprintf(dn, sizeof dn, "transformer_blocks.%d.%s.lora_down", b, qimg_bf16_suffix[j]);
        snprintf(un, sizeof un, "transformer_blocks.%d.%s.lora_up", b, qimg_bf16_suffix[j]);
        int kd = safetensors_find(ls, dn), ku = safetensors_find(ls, un);
        memcpy((char *)r->bf16_host[b] + r->st_ldofs[i], safetensors_data(ls, kd), safetensors_nbytes(ls, kd));
        memcpy((char *)r->bf16_host[b] + r->st_luofs[i], safetensors_data(ls, ku), safetensors_nbytes(ls, ku));
    }
}

static int qimg_cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* Residency plan shared by both loaders: preload what fits in QIMG_DIT_VRAM_MB (default: free VRAM) after the
 * workspace reserve (QIMG_WORKSPACE_MB, default 1536) and two stream slots of the largest block; stream the rest. */
static int qimg_stream_plan(hip_qimg_runner *r, size_t free0, double load_s, const char *what) {
    size_t free1 = 0, tot = 0; hipMemGetInfo(&free1, &tot);
    size_t used = free0 > free1 ? free0 - free1 : 0;
    size_t ws = 1536ULL << 20, margin = 256ULL << 20, slot = 0, all = 0;
    { const char *v = getenv("QIMG_WORKSPACE_MB"); if (v && atol(v) >= 128) ws = (size_t)atol(v) << 20; }
    size_t budget = free0;
    { const char *v = getenv("QIMG_DIT_VRAM_MB"); if (v && atol(v) > 0) budget = (size_t)atol(v) << 20; }
    if (budget > free0) budget = free0;
    for (int b = 0; b < r->n_blocks; b++) { all += r->st_bytes[b]; if (r->st_bytes[b] > slot) slot = r->st_bytes[b]; }
    long avail = (long)budget - (long)used - (long)ws - (long)margin;
    int pre = 0;
    if (avail >= (long)all) pre = r->n_blocks;
    else {
        avail -= 2 * (long)slot;
        if (avail < 0) {
            fprintf(stderr, "hip_qimg: budget %.0f MB too small (globals %.0f MB + workspace %.0f MB + 2 stream slots %.0f MB)\n",
                    budget / 1048576.0, used / 1048576.0, ws / 1048576.0, 2 * slot / 1048576.0);
            return -1;
        }
        while (pre < r->n_blocks && (long)r->st_bytes[pre] <= avail) avail -= (long)r->st_bytes[pre++];
    }
    for (int b = 0; b < pre; b++) {
        if (hipMalloc(&r->bf16_res[b], r->st_bytes[b]) != hipSuccess) { r->bf16_res[b] = NULL; pre = b; break; }
        hipMemcpy(r->bf16_res[b], r->bf16_host[b], r->st_bytes[b], hipMemcpyHostToDevice);
    }
    r->n_preloaded = pre;
    if (pre < r->n_blocks) {
        for (int s = 0; s < 2; s++) if (hipMalloc(&r->bf16_slot[s], slot) != hipSuccess) { fprintf(stderr, "hip_qimg: stream slot alloc failed\n"); return -1; }
        if (!r->copy_stream) hipStreamCreateWithFlags(&r->copy_stream, hipStreamNonBlocking);
        for (int s = 0; s < 2; s++) {
            if (!r->stream_copy_done[s]) hipEventCreateWithFlags(&r->stream_copy_done[s], hipEventDisableTiming);
            if (!r->stream_use_done[s]) hipEventCreateWithFlags(&r->stream_use_done[s], hipEventDisableTiming);
            hipEventRecord(r->stream_use_done[s], NULL);
        }
    }
    hipDeviceSynchronize();
    size_t free2 = 0; hipMemGetInfo(&free2, &tot);
    fprintf(stderr, "hip_qimg: %s DiT: %d blocks (%.0f MB/block avg, slot %.0f MB), %d resident + %d streamed; host arena %.1f GB "
            "pinned in %.1f s; DiT VRAM %.0f MB (budget %.0f MB incl. %.0f MB workspace reserve); %.0f MB free\n",
            what, r->n_blocks, all / 1048576.0 / r->n_blocks, slot / 1048576.0, pre, r->n_blocks - pre, all / 1073741824.0,
            load_s, (free0 - free2) / 1048576.0, budget / 1048576.0, ws / 1048576.0, free2 / 1048576.0);
    return 0;
}

static void qimg_stream_common_init(hip_qimg_runner *r) {
    r->use_bf16w = 1; r->use_int4 = 0; r->skip_mod_load = 1;
    { const char *a = getenv("QIMG_ATTN"); if (!(a && !strcmp(a, "legacy"))) r->fast_attn = 1;
      const char *e = getenv("QIMG_EW_LEGACY"); if (!(e && atoi(e))) r->fast_ew = 1; }
    r->dim = 3072; r->n_heads = 24; r->head_dim = 128; r->in_ch = 64; r->txt_dim = 3584; r->mlp_h = 12288;
}
static int qimg_stream_checks(hip_qimg_runner *r) {
    if (!r->use_tiled || !r->fn_qg_bf16_128 || !r->fn_cast_bf16) { fprintf(stderr, "hip_qimg: streamed DiT needs the tiled WMMA module\n"); return -1; }
    const char *hm = getenv("QIMG_HOST_MOD");
    if (!(hm && atoi(hm))) { fprintf(stderr, "hip_qimg: streamed DiT requires QIMG_HOST_MOD=1\n"); return -1; }
    return 0;
}

/* dir: a diffusers transformer/ folder with BF16 safetensors shards (Qwen-Image / Qwen-Image-Edit-2511). */
int hip_qimg_load_dit_bf16(hip_qimg_runner *r, const char *dir) {
    fprintf(stderr, "hip_qimg: loading BF16 streamed DiT %s\n", dir);
    if (qimg_stream_checks(r)) return -1;
    DIR *dp = opendir(dir); if (!dp) { fprintf(stderr, "hip_qimg: cannot open %s\n", dir); return -1; }
    char *names[16]; int nn = 0; struct dirent *de;
    while ((de = readdir(dp)) && nn < 16) {
        size_t l = strlen(de->d_name);
        if (l > 12 && !strcmp(de->d_name + l - 12, ".safetensors")) names[nn++] = strdup(de->d_name);
    }
    closedir(dp);
    if (!nn) { fprintf(stderr, "hip_qimg: no safetensors in %s\n", dir); return -1; }
    qsort(names, nn, sizeof(char *), qimg_cmp_str);
    for (int i = 0; i < nn; i++) {
        char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, names[i]); free(names[i]);
        st_context *st = safetensors_open(path);
        if (!st) { fprintf(stderr, "hip_qimg: failed to open %s\n", path); return -1; }
        r->bf16_st[r->bf16_nst++] = st;
    }
    r->dit_st = r->bf16_st[0];
    qimg_stream_common_init(r);
    r->n_blocks = 0;
    for (int i = 0; i < r->bf16_nst; i++) { st_context *st = (st_context *)r->bf16_st[i];
        for (int k = 0; k < st->n_tensors; k++) { const char *bp = strstr(safetensors_name(st, k), "transformer_blocks.");
            if (bp) { int b = atoi(bp + 19); if (b + 1 > r->n_blocks) r->n_blocks = b + 1; } } }
    if (r->n_blocks <= 0 || r->n_blocks > 64) { fprintf(stderr, "hip_qimg: bad block count %d\n", r->n_blocks); return -1; }
    size_t free0 = 0, tot = 0; hipMemGetInfo(&free0, &tot);
    r->st_wofs = (size_t *)calloc((size_t)r->n_blocks * 12, sizeof(size_t));
    r->st_bytes = (size_t *)calloc((size_t)r->n_blocks, sizeof(size_t));

    r->d_img_in_w = qimg_bf16_up_auto(r, "img_in.weight", &r->is_fp8_img_in);
    r->d_img_in_b = qimg_bf16_up_f32(r, "img_in.bias");
    r->d_txt_in_w = qimg_bf16_up_auto(r, "txt_in.weight", &r->is_fp8_txt_in);
    r->d_txt_in_b = qimg_bf16_up_f32(r, "txt_in.bias");
    r->d_txt_norm_w = qimg_bf16_up_f32(r, "txt_norm.weight");
    r->d_t_fc1_w = qimg_bf16_up_auto(r, "time_text_embed.timestep_embedder.linear_1.weight", &r->is_fp8_t_fc1);
    r->d_t_fc1_b = qimg_bf16_up_f32(r, "time_text_embed.timestep_embedder.linear_1.bias");
    r->d_t_fc2_w = qimg_bf16_up_auto(r, "time_text_embed.timestep_embedder.linear_2.weight", &r->is_fp8_t_fc2);
    r->d_t_fc2_b = qimg_bf16_up_f32(r, "time_text_embed.timestep_embedder.linear_2.bias");
    r->d_norm_out_w = qimg_bf16_up_auto(r, "norm_out.linear.weight", &r->is_fp8_norm_out);
    r->d_norm_out_b = qimg_bf16_up_f32(r, "norm_out.linear.bias");
    r->d_proj_out_w = qimg_bf16_up_auto(r, "proj_out.weight", &r->is_fp8_proj_out);
    r->d_proj_out_b = qimg_bf16_up_f32(r, "proj_out.bias");
    if (!r->d_img_in_w || !r->d_txt_in_w || !r->d_proj_out_w || !r->d_norm_out_w || !r->d_t_fc1_w) {
        fprintf(stderr, "hip_qimg: BF16 globals incomplete\n"); return -1; }

    r->gpu_blocks = (qimg_block_gpu *)calloc((size_t)r->n_blocks, sizeof(qimg_block_gpu));
    r->bf16_host = (void **)calloc((size_t)r->n_blocks, sizeof(void *));
    r->bf16_res = (void **)calloc((size_t)r->n_blocks, sizeof(void *));
    st_context *ls = qimg_stream_lora_open(r);
    if (getenv("QIMG_STREAM_LORA") && *getenv("QIMG_STREAM_LORA") && !ls) return -1;
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int b = 0; b < r->n_blocks; b++) {
        qimg_block_gpu *g = &r->gpu_blocks[b]; char nm[160];
        #define NW(f, suf) do { snprintf(nm, sizeof nm, "transformer_blocks.%d." suf, b); g->f = qimg_bf16_up_f32(r, nm); } while (0)
        NW(norm_q_w, "attn.norm_q.weight"); NW(norm_k_w, "attn.norm_k.weight");
        NW(norm_added_q_w, "attn.norm_added_q.weight"); NW(norm_added_k_w, "attn.norm_added_k.weight");
        #undef NW
        st_context *sts[12]; int ks[12]; size_t off = 0;
        for (int j = 0; j < 12; j++) {
            snprintf(nm, sizeof nm, "transformer_blocks.%d.%s.weight", b, qimg_bf16_suffix[j]);
            sts[j] = qimg_bf16_find(r, nm, &ks[j]);
            if (!sts[j] || strcmp(safetensors_dtype(sts[j], ks[j]), "BF16") || safetensors_ndims(sts[j], ks[j]) != 2) {
                fprintf(stderr, "hip_qimg: %s missing or not 2-D BF16\n", nm); return -1; }
            r->st_wofs[(size_t)b * 12 + j] = off; off += (safetensors_nbytes(sts[j], ks[j]) + 255) & ~(size_t)255;
        }
        if (qimg_stream_lora_layout(r, ls, b, &off)) return -1;
        r->st_bytes[b] = off;
        if (hipHostMalloc(&r->bf16_host[b], off, hipHostMallocDefault) != hipSuccess) {
            fprintf(stderr, "hip_qimg: pinned host alloc failed at block %d (%.0f MB)\n", b, off / 1048576.0); return -1; }
        for (int j = 0; j < 12; j++) {
            memcpy((char *)r->bf16_host[b] + r->st_wofs[(size_t)b * 12 + j], safetensors_data(sts[j], ks[j]), safetensors_nbytes(sts[j], ks[j]));
            snprintf(nm, sizeof nm, "transformer_blocks.%d.%s.bias", b, qimg_bf16_suffix[j]);
            *(void **)((char *)g + qimg_bf16_bfield[j]) = qimg_bf16_up_f32(r, nm);
        }
        qimg_stream_lora_fill(r, ls, b);
    }
    if (ls) { fprintf(stderr, "hip_qimg: LoRA %s: %d linears\n", getenv("QIMG_STREAM_LORA"), r->n_lora_linears); safetensors_close(ls); }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return qimg_stream_plan(r, free0, (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9, "BF16");
}

/* ---- GGUF (city96-style diffusion GGUF: Q4_K/Q5_K/Q6_K/Q8_0 linears, F32 biases/norms) ---- */
static const char *qimg_gg_tname(uint32_t t) {
    switch (t) { case 0: return "F32"; case 1: return "F16"; case 8: return "Q8_0"; case 12: return "Q4_K";
                 case 13: return "Q5_K"; case 14: return "Q6_K"; case 30: return "BF16"; default: return "other"; }
}
static int qimg_gg_find(gguf_context *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++) if (!strcmp(g->tensors[i].name.str, name)) return (int)i;
    return -1;
}
static float *qimg_gg_host_f32(gguf_context *g, int i, size_t *n_out) {
    const gguf_tensor_info *t = &g->tensors[i];
    size_t n = 1; for (uint32_t d = 0; d < t->n_dims; d++) n *= t->dims[d];
    size_t row = t->dims[0], rows = n / row;
    float *f = (float *)malloc(n * 4); const uint8_t *src = (const uint8_t *)gguf_tensor_data(g, i);
    if (!f) return NULL;
    switch (t->type) {
    case GGML_TYPE_F32: memcpy(f, src, n * 4); break;
    case GGML_TYPE_BF16: for (size_t k = 0; k < n; k++) { uint32_t u = (uint32_t)((const uint16_t *)src)[k] << 16; memcpy(&f[k], &u, 4); } break;
    case GGML_TYPE_F16: for (size_t k = 0; k < n; k++) f[k] = ggml_fp16_to_fp32(((const uint16_t *)src)[k]); break;
    case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: {
        size_t rb = gguf_tensor_size(g, i) / rows;
        for (size_t rr = 0; rr < rows; rr++) {
            const void *s = src + rr * rb; float *d = f + rr * row;
            if (t->type == GGML_TYPE_Q8_0) dequantize_row_q8_0(s, d, (int)row);
            else if (t->type == GGML_TYPE_Q4_K) dequantize_row_q4_K(s, d, (int)row);
            else if (t->type == GGML_TYPE_Q5_K) dequantize_row_q5_K(s, d, (int)row);
            else dequantize_row_q6_K(s, d, (int)row);
        }
        break; }
    default: fprintf(stderr, "hip_qimg: GGUF type %s unsupported for %s\n", qimg_gg_tname(t->type), t->name.str); free(f); return NULL;
    }
    if (n_out) *n_out = n;
    return f;
}
static void *qimg_gg_up_f32(gguf_context *g, const char *name) {
    int i = qimg_gg_find(g, name); if (i < 0) return NULL;
    size_t n; float *f = qimg_gg_host_f32(g, i, &n); if (!f) return NULL;
    void *d = NULL;
    if (hipMalloc(&d, n * 4) != hipSuccess) { free(f); return NULL; }
    hipMemcpy(d, f, n * 4, hipMemcpyHostToDevice); free(f);
    return d;
}

int hip_qimg_load_dit_gguf(hip_qimg_runner *r, const char *path) {
    fprintf(stderr, "hip_qimg: loading GGUF streamed DiT %s\n", path);
    if (qimg_stream_checks(r)) return -1;
    if (!r->fn_gg[0]) { fprintf(stderr, "hip_qimg: GGUF dequant module missing\n"); return -1; }
    gguf_context *g = gguf_open(path, 1);
    if (!g) { fprintf(stderr, "hip_qimg: gguf_open failed: %s\n", path); return -1; }
    r->gg_ctx = g;
    qimg_stream_common_init(r); r->use_ggw = 1;
    r->n_blocks = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) { const char *bp = strstr(g->tensors[i].name.str, "transformer_blocks.");
        if (bp) { int b = atoi(bp + 19); if (b + 1 > r->n_blocks) r->n_blocks = b + 1; } }
    if (r->n_blocks <= 0 || r->n_blocks > 64) { fprintf(stderr, "hip_qimg: bad block count %d\n", r->n_blocks); return -1; }
    size_t free0 = 0, tot = 0; hipMemGetInfo(&free0, &tot);
    r->st_wofs = (size_t *)calloc((size_t)r->n_blocks * 12, sizeof(size_t));
    r->st_bytes = (size_t *)calloc((size_t)r->n_blocks, sizeof(size_t));
    r->gg_type = (int *)calloc((size_t)r->n_blocks * 12, sizeof(int));
    /* globals as F32, like the other loaders (small; the global GEMMs take F32 weights) */
    r->d_img_in_w = qimg_gg_up_f32(g, "img_in.weight"); r->d_img_in_b = qimg_gg_up_f32(g, "img_in.bias");
    r->d_txt_in_w = qimg_gg_up_f32(g, "txt_in.weight"); r->d_txt_in_b = qimg_gg_up_f32(g, "txt_in.bias");
    r->d_txt_norm_w = qimg_gg_up_f32(g, "txt_norm.weight");
    r->d_t_fc1_w = qimg_gg_up_f32(g, "time_text_embed.timestep_embedder.linear_1.weight");
    r->d_t_fc1_b = qimg_gg_up_f32(g, "time_text_embed.timestep_embedder.linear_1.bias");
    r->d_t_fc2_w = qimg_gg_up_f32(g, "time_text_embed.timestep_embedder.linear_2.weight");
    r->d_t_fc2_b = qimg_gg_up_f32(g, "time_text_embed.timestep_embedder.linear_2.bias");
    r->d_norm_out_w = qimg_gg_up_f32(g, "norm_out.linear.weight"); r->d_norm_out_b = qimg_gg_up_f32(g, "norm_out.linear.bias");
    r->d_proj_out_w = qimg_gg_up_f32(g, "proj_out.weight"); r->d_proj_out_b = qimg_gg_up_f32(g, "proj_out.bias");
    r->is_fp8_img_in = r->is_fp8_txt_in = r->is_fp8_t_fc1 = r->is_fp8_t_fc2 = r->is_fp8_norm_out = r->is_fp8_proj_out = 0;
    if (!r->d_img_in_w || !r->d_txt_in_w || !r->d_proj_out_w || !r->d_norm_out_w || !r->d_t_fc1_w) {
        fprintf(stderr, "hip_qimg: GGUF globals incomplete\n"); return -1; }
    r->gpu_blocks = (qimg_block_gpu *)calloc((size_t)r->n_blocks, sizeof(qimg_block_gpu));
    r->bf16_host = (void **)calloc((size_t)r->n_blocks, sizeof(void *));
    r->bf16_res = (void **)calloc((size_t)r->n_blocks, sizeof(void *));
    size_t max_el = 0;
    st_context *ls = qimg_stream_lora_open(r);
    if (getenv("QIMG_STREAM_LORA") && *getenv("QIMG_STREAM_LORA") && !ls) return -1;
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int b = 0; b < r->n_blocks; b++) {
        qimg_block_gpu *gb = &r->gpu_blocks[b]; char nm[160]; int ix[12]; size_t off = 0;
        #define NW(f, suf) do { snprintf(nm, sizeof nm, "transformer_blocks.%d." suf, b); gb->f = qimg_gg_up_f32(g, nm); } while (0)
        NW(norm_q_w, "attn.norm_q.weight"); NW(norm_k_w, "attn.norm_k.weight");
        NW(norm_added_q_w, "attn.norm_added_q.weight"); NW(norm_added_k_w, "attn.norm_added_k.weight");
        #undef NW
        for (int j = 0; j < 12; j++) {
            snprintf(nm, sizeof nm, "transformer_blocks.%d.%s.weight", b, qimg_bf16_suffix[j]);
            ix[j] = qimg_gg_find(g, nm);
            if (ix[j] < 0) { fprintf(stderr, "hip_qimg: %s missing\n", nm); return -1; }
            const gguf_tensor_info *t = &g->tensors[ix[j]];
            int ty = (int)t->type;
            if (ty != GGML_TYPE_Q4_K && ty != GGML_TYPE_Q5_K && ty != GGML_TYPE_Q6_K && ty != GGML_TYPE_Q8_0 && ty != GGML_TYPE_BF16) {
                fprintf(stderr, "hip_qimg: %s has unsupported type %s\n", nm, qimg_gg_tname(t->type)); return -1; }
            if (t->n_dims != 2 || (t->dims[0] % 256)) { fprintf(stderr, "hip_qimg: %s unexpected shape\n", nm); return -1; }
            r->gg_type[(size_t)b * 12 + j] = ty;
            size_t el = (size_t)t->dims[0] * t->dims[1]; if (el > max_el) max_el = el;
            r->st_wofs[(size_t)b * 12 + j] = off; off += (gguf_tensor_size(g, ix[j]) + 255) & ~(size_t)255;
        }
        if (qimg_stream_lora_layout(r, ls, b, &off)) return -1;
        r->st_bytes[b] = off;
        if (hipHostMalloc(&r->bf16_host[b], off, hipHostMallocDefault) != hipSuccess) {
            fprintf(stderr, "hip_qimg: pinned host alloc failed at block %d\n", b); return -1; }
        for (int j = 0; j < 12; j++) {
            memcpy((char *)r->bf16_host[b] + r->st_wofs[(size_t)b * 12 + j], gguf_tensor_data(g, ix[j]), gguf_tensor_size(g, ix[j]));
            snprintf(nm, sizeof nm, "transformer_blocks.%d.%s.bias", b, qimg_bf16_suffix[j]);
            *(void **)((char *)gb + qimg_bf16_bfield[j]) = qimg_gg_up_f32(g, nm);
        }
        qimg_stream_lora_fill(r, ls, b);
    }
    if (ls) { fprintf(stderr, "hip_qimg: LoRA %s: %d linears\n", getenv("QIMG_STREAM_LORA"), r->n_lora_linears); safetensors_close(ls); }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    /* dequant target for the largest linear (BF16) */
    if (hipMalloc((void **)&r->gg_wb, max_el * 2) != hipSuccess) { fprintf(stderr, "hip_qimg: GGUF dequant scratch alloc failed\n"); return -1; }
    r->gg_wb_cap = max_el;
    return qimg_stream_plan(r, free0, (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9, "GGUF");
}

/* Deterministic on-GPU gate for the int4-logical "main" weight dequant. Assumes hip_qimg_load_dit_int4 has
 * run (descriptors resident, r->dit_st host bytes available). Runs fn_dequant_int4_main on block-0 attn.to_q's
 * packed nibbles+scales, copies the dense weight back, and compares element-wise against a host nibble-decode of
 * the *same* bytes — so any mismatch is purely a kernel-indexing bug (the converter's host decode is the proven
 * oracle). Bit-exact expected: identical float ops on identical operands. Returns 0 on success. */
int hip_qimg_test_int4_dequant(hip_qimg_runner *r) {
    if (!r->use_int4 || !r->int4_linears || !r->dit_st || !r->fn_dequant_int4_main) {
        fprintf(stderr, "hip_qimg: int4-dequant test prerequisites missing (load logical-INT4 DiT first)\n");
        return -1;
    }
    const char *key = "transformer_blocks.0.attn.to_q";   /* descriptor slot [0]; an unfused logical bundle */
    const qimg_int4_linear *L = &r->int4_linears[0];
    int n_out = L->n_out, n_in = L->n_in, gs = L->group_size, ng = n_in / gs;
    long total = (long)n_out * n_in;

    /* host-side raw bytes the descriptor was built from (still mapped in r->dit_st) */
    st_context *st = (st_context *)r->dit_st;
    char nm[256];
    snprintf(nm, sizeof(nm), "%s.qint4", key);  int iq = safetensors_find(st, nm);
    snprintf(nm, sizeof(nm), "%s.wscale", key); int iw = safetensors_find(st, nm);
    if (iq < 0 || iw < 0) { fprintf(stderr, "hip_qimg: int4-dequant test — host tensors for %s absent\n", key); return -1; }
    const unsigned char *qb = (const unsigned char *)safetensors_data(st, iq);
    const unsigned short *wsb = (const unsigned short *)safetensors_data(st, iw);  /* bf16 scales */
    #define WS(idx) ({unsigned _u=(unsigned)wsb[idx]<<16; float _f; memcpy(&_f,&_u,4); _f;})

    /* GPU dense weight */
    float *d_W = NULL;
    if (hipMalloc(&d_W, (size_t)total * sizeof(float)) != hipSuccess) { fprintf(stderr, "hip_qimg: int4-dequant test hipMalloc failed\n"); return -1; }
    void *smnull = NULL;  /* pure-decode check uses no smooth (bit-exact vs raw nibble*scale) */
    void *args[] = { (void *)&L->qint4, (void *)&L->wscale, &smnull, &d_W, &n_out, &n_in, &gs };
    hipModuleLaunchKernel(r->fn_dequant_int4_main, (unsigned)((total + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, args, NULL);
    hipDeviceSynchronize();
    float *h_W = (float *)malloc((size_t)total * sizeof(float));
    hipMemcpy(h_W, d_W, (size_t)total * sizeof(float), hipMemcpyDeviceToHost);

    /* host reference (the proven converter decode) + max-diff and norm */
    double max_abs_diff = 0.0, sumsq = 0.0; long n_nonfinite = 0;
    for (int o = 0; o < n_out; o++) {
        for (int i = 0; i < n_in; i++) {
            unsigned char byte = qb[(long)o * (n_in / 2) + (i >> 1)];
            int nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
            if (nib >= 8) nib -= 16;
            float ref = (float)nib * WS((long)o * ng + (i / gs));
            float got = h_W[(long)o * n_in + i];
            double d = fabs((double)got - (double)ref);
            if (d > max_abs_diff) max_abs_diff = d;
            sumsq += (double)ref * ref;
            if (!isfinite(got)) n_nonfinite++;
        }
    }
    fprintf(stderr, "hip_qimg: int4-dequant gate — %s  Ŵ[%d,%d] group=%d  ||W||=%.1f  max|gpu-host|=%.3g  nonfinite=%ld\n",
            key, n_out, n_in, gs, sqrt(sumsq), max_abs_diff, n_nonfinite);

    /* int4-main forward hookup: feed the dense weight through the F32 GEMM (bias) on a small batch,
     * compare to a host matmul. lora/smoothing deferred — this just proves decode->GEMM wiring. */
    int n_tok = 4; float *xh = (float *)malloc((size_t)n_tok * n_in * sizeof(float));
    for (long k = 0; k < (long)n_tok * n_in; k++) xh[k] = ((k * 1103515245u + 12345u) % 2048) / 2048.0f - 0.5f;
    float *dx = NULL, *dy = NULL; hipMalloc(&dx, (size_t)n_tok*n_in*4); hipMalloc(&dy, (size_t)n_tok*n_out*4);
    hipMemcpy(dx, xh, (size_t)n_tok*n_in*4, hipMemcpyHostToDevice);
    /* GPU: re-dequant with smoothing folded, then GEMM+bias — main + smooth + bias on GPU */
    snprintf(nm, sizeof(nm), "%s.smooth", key); int ism = safetensors_find(st, nm); const float *smh = (const float *)safetensors_data(st, ism);
    void *args2[] = { (void *)&L->qint4, (void *)&L->wscale, (void *)&L->smooth, &d_W, &n_out, &n_in, &gs };
    hipModuleLaunchKernel(r->fn_dequant_int4_main, (unsigned)((total + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, args2, NULL);
    op_gemm(r, dy, d_W, dx, L->bias, n_out, n_in, n_tok);  /* main+smooth+bias */
    /* + rank-128 low-rank residual on the RAW activation: y += lora_up @ (lora_down @ x). bf16->f32 for the f32 GEMMs. */
    int rk = L->rank; float *ldf = (float*)malloc((size_t)rk*n_in*4), *luf = (float*)malloc((size_t)n_out*rk*4);
    const uint16_t *ldb = (const uint16_t*)safetensors_data(st, safetensors_find(st, (snprintf(nm,sizeof nm,"%s.lora_down",key),nm)));
    const uint16_t *lub = (const uint16_t*)safetensors_data(st, safetensors_find(st, (snprintf(nm,sizeof nm,"%s.lora_up",key),nm)));
    for (long k=0;k<(long)rk*n_in;k++){unsigned u=ldb[k]<<16; memcpy(&ldf[k],&u,4);} for (long k=0;k<(long)n_out*rk;k++){unsigned u=lub[k]<<16; memcpy(&luf[k],&u,4);}
    float *dld=0,*dlu=0,*dt=0,*dly=0; hipMalloc(&dld,(size_t)rk*n_in*4);hipMalloc(&dlu,(size_t)n_out*rk*4);hipMalloc(&dt,(size_t)n_tok*rk*4);hipMalloc(&dly,(size_t)n_tok*n_out*4);
    hipMemcpy(dld,ldf,(size_t)rk*n_in*4,hipMemcpyHostToDevice); hipMemcpy(dlu,luf,(size_t)n_out*rk*4,hipMemcpyHostToDevice);
    op_gemm(r, dt, dld, dx, NULL, rk, n_in, n_tok); op_gemm(r, dly, dlu, dt, NULL, n_out, rk, n_tok);
    hipDeviceSynchronize();
    float *yh = (float *)malloc((size_t)n_tok*n_out*4); hipMemcpy(yh, dy, (size_t)n_tok*n_out*4, hipMemcpyDeviceToHost);
    float *lyh = (float *)malloc((size_t)n_tok*n_out*4); hipMemcpy(lyh, dly, (size_t)n_tok*n_out*4, hipMemcpyDeviceToHost);
    for (long k=0;k<(long)n_tok*n_out;k++) yh[k]+=lyh[k]; free(lyh);  /* GPU lora GEMMs + accumulate */
    float *bh = (float *)malloc(n_out*4); hipMemcpy(bh, L->bias, n_out*4, hipMemcpyDeviceToHost);
    double dot = 0, ng2 = 0, rg2 = 0;
    for (int t = 0; t < n_tok; t++) for (int o = 0; o < n_out; o++) {
        double acc = 0; for (int i = 0; i < n_in; i++) acc += (double)(h_W[(long)o*n_in+i]/smh[i]) * xh[(long)t*n_in+i];
        for (int rkk=0; rkk<rk; rkk++){ double d=0; for(int i=0;i<n_in;i++) d+=(double)ldf[(long)rkk*n_in+i]*xh[(long)t*n_in+i]; acc+=luf[(long)o*rk+rkk]*d; }
        double ref = acc + bh[o]; float got = yh[(long)t*n_out+o]; dot += ref*got; rg2 += ref*ref; ng2 += (double)got*got;
    }
    fprintf(stderr, "hip_qimg: int4 full linear — y[%d,%d] cos(gpu,host)=%.6f (main+smooth+bias+lora%d)\n",
            n_tok, n_out, dot / (sqrt(rg2)*sqrt(ng2) + 1e-30), rk);
    /* fused kernel main+smooth+bias (no lora) vs host main+bias */
    hipModuleLaunchKernel(r->fn_gemm_int4w,(unsigned)((n_out+127)/128),(unsigned)((n_tok+127)/128),1,256,1,1,0,NULL,
        (void*[]){&dy,(void*)&L->qint4,&dx,(void*)&L->bias,(void*)&L->wscale,(void*)&L->smooth,&n_out,&n_in,&n_tok},NULL);
    hipDeviceSynchronize(); float *fy=(float*)malloc((size_t)n_tok*n_out*4); hipMemcpy(fy,dy,(size_t)n_tok*n_out*4,hipMemcpyDeviceToHost);
    double fd=0,fg=0,fr=0; for(int t=0;t<n_tok;t++)for(int o=0;o<n_out;o++){double a=bh[o];for(int i=0;i<n_in;i++)a+=(double)(h_W[(long)o*n_in+i]/smh[i])*xh[(long)t*n_in+i];double g=fy[(long)t*n_out+o];fd+=a*g;fr+=a*a;fg+=g*g;}
    fprintf(stderr,"hip_qimg: fused int4 GEMM cos(fused,host main+smooth+bias)=%.6f\n",fd/(sqrt(fr)*sqrt(fg)+1e-30)); free(fy);
    free(bh); free(ldf); free(luf); hipFree(dld); hipFree(dlu); hipFree(dt); hipFree(dly);
    free(xh); free(yh); hipFree(dx); hipFree(dy);
    free(h_W); hipFree(d_W);
    return (max_abs_diff == 0.0 && n_nonfinite == 0) ? 0 : -1;
}

int hip_qimg_load_dit(hip_qimg_runner *r, const char *path) {
    fprintf(stderr, "hip_qimg: loading DiT %s\n", path);
    st_context *st = safetensors_open(path);
    if (!st) return -1;
    r->dit_st = st;

    r->dim = 3072; r->n_heads = 24; r->head_dim = 128;
    r->in_ch = 64; r->txt_dim = 3584; r->mlp_h = 12288;

    /* Count blocks */
    r->n_blocks = 0;
    for (int i = 0; i < st->n_tensors; i++) {
        const char *nm = safetensors_name(st, i);
        const char *bp = strstr(nm, "transformer_blocks.");
        if (bp) {
            int blk = atoi(bp + 19);
            if (blk + 1 > r->n_blocks) r->n_blocks = blk + 1;
        }
    }

    /* INT8 SmoothQuant (W8A8) detection: if .weight is I8, stream int8 weight bytes via the fp8
     * byte path and keep the small per-linear scales resident. Must precede global upload so
     * use_fp8=0 routes the bf16 globals through F32. */
    if (r->fn_quant_act_int8 && r->fn_gemm_w8a8) {
        int qi = safetensors_find(st, "transformer_blocks.0.attn.to_q.weight");
        if (qi >= 0 && strcmp(safetensors_dtype(st, qi), "I8") == 0) {
            r->use_int8 = 1; r->use_fp8 = 0; r->use_wmma = 0; r->use_fp8_fp8w = 0;
            r->use_int8_smooth = (safetensors_find(st, "transformer_blocks.0.attn.to_q.smooth_scale") >= 0);
            fprintf(stderr, "hip_qimg: INT8 W8A8 path%s (per-token act quant + per-out wscale; int8 weights streamed)\n",
                    r->use_int8_smooth ? " + SmoothQuant" : "");
        }
    }

    /* Upload global weights. Each *.weight may be FP8 or BF16/F32 depending on
     * the checkpoint (mixed-dtype like unsloth/Qwen-Image-2512-FP8). The auto
     * helper sets the per-weight is_fp8 flag, which is_fp8_<name> later uses
     * for FP8 vs F32 GEMM dispatch. Biases/norms always go through F32. */
    r->d_img_in_w = qimg_upload_weight_auto(r, st, "img_in.weight", &r->is_fp8_img_in);
    r->d_img_in_b = qimg_st_upload_f32(st, "img_in.bias");
    r->d_txt_in_w = qimg_upload_weight_auto(r, st, "txt_in.weight", &r->is_fp8_txt_in);
    r->d_txt_in_b = qimg_st_upload_f32(st, "txt_in.bias");
    r->d_txt_norm_w = qimg_st_upload_f32(st, "txt_norm.weight");
    r->d_t_fc1_w = qimg_upload_weight_auto(r, st,
        "time_text_embed.timestep_embedder.linear_1.weight", &r->is_fp8_t_fc1);
    r->d_t_fc1_b = qimg_st_upload_f32(st, "time_text_embed.timestep_embedder.linear_1.bias");
    r->d_t_fc2_w = qimg_upload_weight_auto(r, st,
        "time_text_embed.timestep_embedder.linear_2.weight", &r->is_fp8_t_fc2);
    r->d_t_fc2_b = qimg_st_upload_f32(st, "time_text_embed.timestep_embedder.linear_2.bias");
    r->d_norm_out_w = qimg_upload_weight_auto(r, st,
        "norm_out.linear.weight", &r->is_fp8_norm_out);
    r->d_norm_out_b = qimg_st_upload_f32(st, "norm_out.linear.bias");
    r->d_proj_out_w = qimg_upload_weight_auto(r, st, "proj_out.weight", &r->is_fp8_proj_out);
    r->d_proj_out_b = qimg_st_upload_f32(st, "proj_out.bias");

    /* Diagnostic: report which globals are FP8 vs F32 */
    if (r->verbose) {
        int n_f32 = (!r->is_fp8_img_in) + (!r->is_fp8_txt_in) + (!r->is_fp8_t_fc1)
                  + (!r->is_fp8_t_fc2) + (!r->is_fp8_norm_out) + (!r->is_fp8_proj_out);
        if (n_f32 > 0) {
            fprintf(stderr, "hip_qimg: %d/6 global weights are F32 (BF16-stored): "
                    "img_in=%s txt_in=%s t_fc1=%s t_fc2=%s norm_out=%s proj_out=%s\n",
                    n_f32,
                    r->is_fp8_img_in ? "fp8" : "f32",
                    r->is_fp8_txt_in ? "fp8" : "f32",
                    r->is_fp8_t_fc1  ? "fp8" : "f32",
                    r->is_fp8_t_fc2  ? "fp8" : "f32",
                    r->is_fp8_norm_out ? "fp8" : "f32",
                    r->is_fp8_proj_out ? "fp8" : "f32");
        }
    }

    /* Bail early on any failed global weight upload — this happens when the
     * checkpoint is mixed-dtype (e.g. unsloth/Qwen-Image-2512-FP8 stores some
     * global weights as BF16 instead of FP8) and `qimg_st_upload_fp8_raw`
     * returns NULL with a printed error. Without this check the runner would
     * crash or hang in the GEMM kernel with a NULL device pointer. */
    {
        void *globals[] = {
            r->d_img_in_w,  r->d_img_in_b,  r->d_txt_in_w,  r->d_txt_in_b,
            r->d_txt_norm_w, r->d_t_fc1_w,  r->d_t_fc1_b,  r->d_t_fc2_w,
            r->d_t_fc2_b,   r->d_norm_out_w, r->d_norm_out_b,
            r->d_proj_out_w, r->d_proj_out_b
        };
        const char *names[] = {
            "img_in.weight", "img_in.bias", "txt_in.weight", "txt_in.bias",
            "txt_norm.weight", "time_text_embed.timestep_embedder.linear_1.weight",
            "time_text_embed.timestep_embedder.linear_1.bias",
            "time_text_embed.timestep_embedder.linear_2.weight",
            "time_text_embed.timestep_embedder.linear_2.bias",
            "norm_out.linear.weight", "norm_out.linear.bias",
            "proj_out.weight", "proj_out.bias"
        };
        for (int i = 0; i < 13; i++) {
            if (!globals[i]) {
                fprintf(stderr, "hip_qimg: global weight '%s' failed to upload — aborting load_dit.\n",
                        names[i]);
                return -1;
            }
        }
    }

    /* INT8: load the small per-linear scales (weight_scale[n_out] + smooth_scale[n_in]) resident
     * (~40 MB for all 60 blocks); only the int8 weight bytes are streamed. */
    if (r->use_int8) {
        size_t n = (size_t)r->n_blocks * QIMG_I8_PER_BLOCK;
        r->i8_ws = (void **)calloc(n, sizeof(void *));
        r->i8_sm = (void **)calloc(n, sizeof(void *));
        int miss = 0;
        for (int b = 0; b < r->n_blocks; b++)
            for (int s = 0; s < QIMG_I8_PER_BLOCK; s++) {
                char nm[256]; size_t ix = (size_t)b * QIMG_I8_PER_BLOCK + s;
                snprintf(nm, sizeof(nm), "transformer_blocks.%d.%s.weight_scale", b, qimg_i8_suffix[s]);
                r->i8_ws[ix] = qimg_st_upload_f32(st, nm);
                if (!r->i8_ws[ix]) miss++;
                if (r->use_int8_smooth) {
                    snprintf(nm, sizeof(nm), "transformer_blocks.%d.%s.smooth_scale", b, qimg_i8_suffix[s]);
                    r->i8_sm[ix] = qimg_st_upload_f32(st, nm);
                }
            }
        if (miss) fprintf(stderr, "hip_qimg: INT8 — %d weight_scale tensors missing (render will be wrong)\n", miss);
        else if (r->verbose) fprintf(stderr, "hip_qimg: INT8 — loaded %zu weight_scale%s vectors resident\n",
                                     n, r->use_int8_smooth ? "+smooth_scale" : "");
    }

    /* Preload as many blocks as fit in VRAM */
    {
        size_t free_mem = 0, total_mem = 0;
        hipMemGetInfo(&free_mem, &total_mem);
        /* FP8: ~324M params × 1 byte = ~324 MB/block (+ ~20MB F32 biases/norms)
         * F32:  ~324M params × 4 bytes = ~1296 MB/block */
        size_t block_bytes = (r->use_fp8 || r->use_int8) ? 344ULL * 1024 * 1024
                                        : 1296ULL * 1024 * 1024;
        /* Workspace budget for per-step activation allocations. At 512×512
         * peak usage is ~300 MB (Q/K/V 72 MB, scratch3 48 MB, scratch1/2
         * 18 MB each, img/txt 18 MB, joint attn_out 18 MB + slack). Keeping
         * a 512 MB reserve lets us preload ~4 more blocks than the old
         * conservative 2 GB reserve, eliminating ~340 ms/step of PCIe
         * streaming at 512×512 (and ~300 ms/step at 256×256). An env knob
         * `QIMG_WORKSPACE_MB` lets a caller raise this if they run at
         * higher resolutions where scratch grows. */
        size_t workspace = 512ULL * 1024 * 1024;
        {
            const char *v = getenv("QIMG_WORKSPACE_MB");
            if (v) {
                long mb = atol(v);
                if (mb >= 128 && mb <= 8192) workspace = (size_t)mb * 1024 * 1024;
            }
        }
        int max_preload = (free_mem > workspace)
            ? (int)((free_mem - workspace) / block_bytes) : 0;
        if (max_preload > r->n_blocks) max_preload = r->n_blocks;

        r->gpu_blocks = (qimg_block_gpu *)calloc((size_t)r->n_blocks,
                                                  sizeof(qimg_block_gpu));
        r->n_preloaded = max_preload;
        fprintf(stderr, "hip_qimg: preloading %d/%d blocks to GPU "
                "(%.1f GB free, %.0f MB/block)\n",
                max_preload, r->n_blocks,
                (float)free_mem / (1<<30), (float)block_bytes / (1<<20));

        for (int i = 0; i < max_preload; i++) {
            if (qimg_load_block(r, i, &r->gpu_blocks[i]) != 0) {
                fprintf(stderr, "hip_qimg: stopped preloading at block %d (OOM)\n", i);
                r->n_preloaded = i;
                break;
            }
        }
        hipDeviceSynchronize();

        hipMemGetInfo(&free_mem, &total_mem);
        fprintf(stderr, "hip_qimg: after preload: %.1f GB free\n",
                (float)free_mem / (1<<30));
    }

    /* Streamed blocks (>= n_preloaded) reuse a persistent buffer + async copy
     * instead of malloc/copy/free every step. Default ON; QIMG_BLOCK_STREAM=0
     * reverts to the per-step malloc/free path. */
    r->use_block_stream_db = (r->n_preloaded < r->n_blocks);
    {
        const char *v = getenv("QIMG_BLOCK_STREAM");
        if (v && (strcmp(v, "0") == 0 || strcmp(v, "false") == 0))
            r->use_block_stream_db = 0;
    }
    if (r->use_block_stream_db && r->verbose)
        fprintf(stderr, "hip_qimg: persistent streamed-block buffer enabled (%d blocks streamed)\n",
                r->n_blocks - r->n_preloaded);

    fprintf(stderr, "hip_qimg: loaded %d blocks, dim=%d\n", r->n_blocks, r->dim);
    return 0;
}

/* ---- Load VAE ---- */

int hip_qimg_load_vae(hip_qimg_runner *r, const char *path) {
    fprintf(stderr, "hip_qimg: loading VAE %s\n", path);
    st_context *st = safetensors_open(path);
    if (!st) return -1;
    r->vae_st = st;
    fprintf(stderr, "hip_qimg: VAE loaded (%d tensors)\n", st->n_tensors);
    return 0;
}

/* Write collected calibration stats as a minimal safetensors of F32 [n_in] vectors keyed
 * transformer_blocks.{b}.{suffix}.amax — consumed by tools/svdquant_from_bf16.py --calib. */
static void qimg_calib_dump(hip_qimg_runner *r) {
    if (!r->calib_dump_path) return;
    size_t total_floats = 0; int present = 0;
    for (int idx = 0; idx < QIMG_CALIB_MAXSLOT; idx++)
        if (r->calib_amax[idx]) { total_floats += (size_t)r->calib_nin[idx]; present++; }
    for (int b = 0; b < 64; b++)                          /* tsilu -> img_mod.1 + txt_mod.1 (data written twice) */
        if (r->calib_tsilu[b]) { total_floats += (size_t)r->dim * 2; present += 2; }
    if (!present) { fprintf(stderr, "hip_qimg: calib dump: no stats collected (run with a bf16/fp8 DiT)\n"); return; }
    char *json = (char *)malloc((size_t)present * 256 + 64);
    float *data = (float *)malloc(total_floats * 4);
    if (!json || !data) { free(json); free(data); fprintf(stderr, "hip_qimg: calib dump: OOM\n"); return; }
    size_t jp = 0, foff = 0; int first = 1;
    jp += sprintf(json + jp, "{");
    for (int b = 0; b < QIMG_CALIB_MAXSLOT / QIMG_INT4_PER_BLOCK; b++)
        for (int s = 0; s < QIMG_INT4_PER_BLOCK; s++) {
            int idx = b * QIMG_INT4_PER_BLOCK + s;
            if (!r->calib_amax[idx]) continue;
            int nin = r->calib_nin[idx];
            hipMemcpy(data + foff, r->calib_amax[idx], (size_t)nin * 4, hipMemcpyDeviceToHost);
            jp += sprintf(json + jp,
                "%s\"transformer_blocks.%d.%s.amax\":{\"dtype\":\"F32\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]}",
                first ? "" : ",", b, qimg_int4_linear_suffix[s], nin, foff * 4, (foff + (size_t)nin) * 4);
            foff += (size_t)nin; first = 0;
        }
    for (int b = 0; b < 64; b++) {                        /* modulation: same d_t_silu amax for img_mod.1 + txt_mod.1 */
        if (!r->calib_tsilu[b]) continue;
        int nin = r->dim;
        float *hbuf = data + foff;
        hipMemcpy(hbuf, r->calib_tsilu[b], (size_t)nin * 4, hipMemcpyDeviceToHost);
        jp += sprintf(json + jp, "%s\"transformer_blocks.%d.img_mod.1.amax\":{\"dtype\":\"F32\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]}",
                      first ? "" : ",", b, nin, foff * 4, (foff + (size_t)nin) * 4);
        foff += (size_t)nin; first = 0;
        memcpy(data + foff, hbuf, (size_t)nin * 4);
        jp += sprintf(json + jp, ",\"transformer_blocks.%d.txt_mod.1.amax\":{\"dtype\":\"F32\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]}",
                      b, nin, foff * 4, (foff + (size_t)nin) * 4);
        foff += (size_t)nin;
    }
    jp += sprintf(json + jp, "}");
    while (jp % 8) json[jp++] = ' ';                 /* pad header to 8-byte alignment */
    FILE *f = fopen(r->calib_dump_path, "wb");
    if (!f) { fprintf(stderr, "hip_qimg: calib dump: cannot open %s\n", r->calib_dump_path); free(json); free(data); return; }
    uint64_t hlen = (uint64_t)jp;
    fwrite(&hlen, 8, 1, f); fwrite(json, 1, jp, f); fwrite(data, 4, foff, f); fclose(f);
    fprintf(stderr, "hip_qimg: calib dump wrote %d vectors (%zu floats) -> %s\n", present, foff, r->calib_dump_path);
    free(json); free(data);
}

/* ---- Free ---- */

void hip_qimg_free(hip_qimg_runner *r) {
    if (!r) return;
    qimg_print_gemm_summary(r);
    qimg_calib_dump(r);
    if (r->blaslt_ctx && r->blaslt_lib) {
        void (*destroy)(void *) = NULL; *(void **)&destroy = dlsym(r->blaslt_lib, "qimg_blaslt_destroy");
        if (destroy) destroy(r->blaslt_ctx);
        r->blaslt_ctx = NULL; r->blaslt_qgemm = NULL;
    }
    for (int idx = 0; idx < QIMG_CALIB_MAXSLOT; idx++)
        if (r->calib_amax[idx]) { hipFree(r->calib_amax[idx]); r->calib_amax[idx] = NULL; }
    for (int b = 0; b < 64; b++)
        if (r->calib_tsilu[b]) { hipFree(r->calib_tsilu[b]); r->calib_tsilu[b] = NULL; }
    if (r->i8_ws || r->i8_sm) {
        size_t n = (size_t)r->n_blocks * QIMG_I8_PER_BLOCK;
        for (size_t i = 0; i < n; i++) {
            if (r->i8_ws && r->i8_ws[i]) hipFree(r->i8_ws[i]);
            if (r->i8_sm && r->i8_sm[i]) hipFree(r->i8_sm[i]);
        }
        free(r->i8_ws); free(r->i8_sm); r->i8_ws = r->i8_sm = NULL;
    }
    if (r->d_xq_int8) { hipFree(r->d_xq_int8); r->d_xq_int8 = NULL; }
    if (r->d_x_iscale) { hipFree(r->d_x_iscale); r->d_x_iscale = NULL; }
    qimg_bf16_release(r);
    qimg_free_block(&r->stream_blk[0]);
    qimg_free_block(&r->stream_blk[1]);
    if (r->gpu_blocks) {
        for (int i = 0; i < r->n_preloaded; i++)
            qimg_free_block(&r->gpu_blocks[i]);
        free(r->gpu_blocks);
    }
    /* Free global weights */
    void **globals[] = {
        &r->d_img_in_w, &r->d_img_in_b, &r->d_txt_in_w, &r->d_txt_in_b,
        &r->d_txt_norm_w, &r->d_t_fc1_w, &r->d_t_fc1_b, &r->d_t_fc2_w,
        &r->d_t_fc2_b, &r->d_norm_out_w, &r->d_norm_out_b,
        &r->d_proj_out_w, &r->d_proj_out_b
    };
    for (int i = 0; i < 13; i++) {
        if (*globals[i]) { hipFree(*globals[i]); *globals[i] = NULL; }
    }
    if (r->d_act_fp8) { hipFree(r->d_act_fp8); r->d_act_fp8 = NULL; }
    if (r->d_act_scales) { hipFree(r->d_act_scales); r->d_act_scales = NULL; }
    if (r->d_fa_qfp8) { hipFree(r->d_fa_qfp8); r->d_fa_qfp8 = NULL; }
    if (r->d_fa_kfp8) { hipFree(r->d_fa_kfp8); r->d_fa_kfp8 = NULL; }
    if (r->d_fa_vfp8) { hipFree(r->d_fa_vfp8); r->d_fa_vfp8 = NULL; }
    if (r->d_fa_qs) { hipFree(r->d_fa_qs); r->d_fa_qs = NULL; }
    if (r->d_fa_ks) { hipFree(r->d_fa_ks); r->d_fa_ks = NULL; }
    if (r->d_fa_vs) { hipFree(r->d_fa_vs); r->d_fa_vs = NULL; }
    if (r->dit_st) safetensors_close((st_context *)r->dit_st);
    if (r->vae_st) safetensors_close((st_context *)r->vae_st);
    if (r->mod) hipModuleUnload(r->mod);
    free(r);
}

/* Free resident DiT weights (int4/bf16) to reclaim VRAM before VAE decode. The
 * int4 model is 14 GB resident — keeping it through decode leaves too little for
 * the VAE on a 16 GB card. Safe to call after the denoise loop; DiT is unusable
 * afterward. */
void hip_qimg_unload_dit(hip_qimg_runner *r) {
    if (!r) return;
    hipDeviceSynchronize();
    qimg_bf16_release(r);
    /* Fused-QKV split linears alias one lora_down/lora_up/smooth across the 3
     * descriptors, so free each unique device pointer exactly once. */
    int n4 = r->int4_linears ? r->n_blocks * QIMG_INT4_PER_BLOCK : 0;
    int nm = r->int4_mod ? r->n_blocks * 2 : 0;
    size_t cap = (size_t)(n4 + nm) * 6 + 8;
    void **seen = (void **)malloc(cap * sizeof(void *)); size_t ns = 0;
    #define FREE1(p) do{ if(p){ size_t _j; for(_j=0;_j<ns;_j++) if(seen[_j]==(void*)(p)) break; \
        if(_j==ns){ if(!qimg_in_arena((p), r->int4_arena, r->int4_arena_cap)) hipFree(p); seen[ns++]=(void*)(p);} (p)=NULL; } }while(0)
    for (int i = 0; i < n4; i++) { qimg_int4_linear *L=&r->int4_linears[i];
        FREE1(L->qint4); FREE1(L->wscale); FREE1(L->smooth); FREE1(L->lora_down); FREE1(L->lora_up); FREE1(L->bias); }
    for (int i = 0; i < nm; i++) { qimg_int4_linear *L=&r->int4_mod[i];
        FREE1(L->qint4); FREE1(L->wscale); FREE1(L->smooth); FREE1(L->lora_down); FREE1(L->lora_up); FREE1(L->bias); }
    #undef FREE1
    free(seen);
    if (r->int4_arena) { hipFree(r->int4_arena); r->int4_arena = NULL; r->int4_arena_cap = 0; }
    free(r->int4_linears); r->int4_linears = NULL;
    free(r->int4_mod); r->int4_mod = NULL;
    if (r->gpu_blocks) {
        for (int i = 0; i < r->n_preloaded; i++) qimg_free_block(&r->gpu_blocks[i]);
        free(r->gpu_blocks); r->gpu_blocks = NULL; r->n_preloaded = 0;
    }
    if (r->i4_ldf) { hipFree(r->i4_ldf); r->i4_ldf = NULL; }
    if (r->i4_luf) { hipFree(r->i4_luf); r->i4_luf = NULL; }
    if (r->i4_dt)  { hipFree(r->i4_dt);  r->i4_dt = NULL; r->i4_dt_cap = 0; }
    if (r->i4_dly) { hipFree(r->i4_dly); r->i4_dly = NULL; r->i4_dly_cap = 0; }
    r->n_blocks = 0; r->use_int4 = 0;
    hipDeviceSynchronize();
    { size_t f=0,t=0; hipMemGetInfo(&f,&t); fprintf(stderr,"hip_qimg: DiT unloaded; %.0f/%.0f MB free\n",f/1e6,t/1e6); }
}


/* ---- DiT single step ---- */

/* Edit layout + fa16: RMSNorm + RoPE + f16 pack in one pass, then fa_db. Returns 0 if it ran. */
static int qimg_fused_qkv_attn(hip_qimg_runner *r, void *d_out, void *d_q, void *d_k, void *d_v, int n_tok, int n_txt,
                               int n_heads, const qimg_block_gpu *blk, int t_dim, int h_dim, int w_dim, float theta) {
    if (!r->fn_fa16_nrp || !r->fn_fa16 || !r->fast_attn || r->edit_n_seg <= 0) return -1;
    size_t ne = (size_t)n_tok * n_heads * 128, need = ne * 2 * 3;
    if (need > r->fa16_cap) {
        hipDeviceSynchronize(); hipFree(r->fa16_buf); r->fa16_buf = NULL; r->fa16_cap = 0;
        if (hipMalloc(&r->fa16_buf, need) != hipSuccess) return -1;
        r->fa16_cap = need;
    }
    int ts = r->edit_txt_start;
    if (r->sage_hnd && r->fn_nrp_bf16) {
        /* + zeroed slack: Sage's K quantization reads whole 64-row groups past the last head's rows */
        int np = (n_tok + 127) / 128 * 128; size_t nq = (size_t)n_heads * 128 * np, slack = (size_t)128 * 128 * 2, need_s = (nq + 2 * ne) * 2 + slack;
        if (need_s > r->sage_cap) {
            hipDeviceSynchronize(); hipFree(r->sage_buf); r->sage_buf = NULL; r->sage_cap = 0;
            if (hipMalloc(&r->sage_buf, need_s) != hipSuccess) return -1;
            r->sage_cap = need_s;
        }
        void *Qs = r->sage_buf, *Ks = (char *)r->sage_buf + nq * 2, *Vs = (char *)Ks + ne * 2;
        hipMemsetAsync(Qs, 0, nq * 2, NULL);   /* padded query rows */
        hipMemsetAsync((char *)Vs + ne * 2, 0, slack, NULL);
        void *a[] = {&Qs, &Ks, &Vs, &d_q, &d_k, &d_v, &n_tok, &np, &n_heads, &n_txt,
                     (void *)&blk->norm_q_w, (void *)&blk->norm_k_w, (void *)&blk->norm_added_q_w, (void *)&blk->norm_added_k_w,
                     &r->d_edit_pos, &ts, &t_dim, &h_dim, &w_dim, &theta};
        hipModuleLaunchKernel(r->fn_nrp_bf16, (unsigned)(((long)n_tok * n_heads + 7) / 8), 1, 1, 256, 1, 1, 0, NULL, a, NULL);
        static int sync_dbg = -1; if (sync_dbg < 0) sync_dbg = getenv("QIMG_SAGE_SYNC") ? 1 : 0;
        if (sync_dbg) hipDeviceSynchronize();
        int src = r->sage_hnd((float *)d_out, Qs, Ks, Vs, n_tok, np, n_tok, n_heads, n_heads * 128, NULL);
        if (sync_dbg) hipDeviceSynchronize();
        static int check_left = -1; if (check_left < 0) check_left = getenv("QIMG_SAGE_CHECK") ? atoi(getenv("QIMG_SAGE_CHECK")) : 0;
        if (src == 0 && check_left > 0) {   /* debug: compare against fa16 on the same block */
            check_left--; hipDeviceSynchronize();
            size_t no = (size_t)n_tok * n_heads * 128; float *hs = (float *)malloc(no * 4), *hf = (float *)malloc(no * 4);
            unsigned short *hk = (unsigned short *)malloc(ne * 2), *hv = (unsigned short *)malloc(ne * 2), *hq = (unsigned short *)malloc(nq * 2);
            hipMemcpy(hs, d_out, no * 4, hipMemcpyDeviceToHost); hipMemcpy(hq, Qs, nq * 2, hipMemcpyDeviceToHost);
            hipMemcpy(hk, Ks, ne * 2, hipMemcpyDeviceToHost); hipMemcpy(hv, Vs, ne * 2, hipMemcpyDeviceToHost);
            void *tmp = NULL; hipMalloc(&tmp, no * 4);
            void *keep = (void *)r->sage_hnd; r->sage_hnd = NULL;
            qimg_fused_qkv_attn(r, tmp, d_q, d_k, d_v, n_tok, n_txt, n_heads, blk, t_dim, h_dim, w_dim, theta);
            *(void **)&r->sage_hnd = keep; hipDeviceSynchronize(); hipMemcpy(hf, tmp, no * 4, hipMemcpyDeviceToHost); hipFree(tmp);
            double d = 0, n = 0; long bad = 0, badf = 0;
            for (size_t i = 0; i < no; i++) { if (!isfinite(hs[i])) { bad++; continue; } if (!isfinite(hf[i])) { badf++; continue; } d += (hs[i]-hf[i])*(double)(hs[i]-hf[i]); n += (double)hf[i]*hf[i]; }
            float mq = 0, mk = 0, mv = 0; long nfq = 0, nfk = 0, nfv = 0;
            #define BFV(x) ({ unsigned u_ = (unsigned)(x) << 16; float f_; memcpy(&f_, &u_, 4); f_; })
            for (size_t i = 0; i < nq; i++) { float f = BFV(hq[i]); if (!isfinite(f)) nfq++; else mq = fmaxf(mq, fabsf(f)); }
            for (size_t i = 0; i < ne; i++) { float f = BFV(hk[i]); if (!isfinite(f)) nfk++; else mk = fmaxf(mk, fabsf(f));
                                              float g = BFV(hv[i]); if (!isfinite(g)) nfv++; else mv = fmaxf(mv, fabsf(g)); }
            if (getenv("QIMG_SAGE_DUMP") && check_left == atoi(getenv("QIMG_SAGE_CHECK")) - 1) {   /* first checked block */
                char nm[4096]; FILE *f;
                snprintf(nm, sizeof nm, "%s_q.bin", getenv("QIMG_SAGE_DUMP")); f = fopen(nm, "wb"); fwrite(hq, 2, nq, f); fclose(f);
                snprintf(nm, sizeof nm, "%s_k.bin", getenv("QIMG_SAGE_DUMP")); f = fopen(nm, "wb"); fwrite(hk, 2, ne, f); fclose(f);
                snprintf(nm, sizeof nm, "%s_v.bin", getenv("QIMG_SAGE_DUMP")); f = fopen(nm, "wb"); fwrite(hv, 2, ne, f); fclose(f);
                snprintf(nm, sizeof nm, "%s_fa16.bin", getenv("QIMG_SAGE_DUMP")); f = fopen(nm, "wb"); fwrite(hf, 4, no, f); fclose(f);
                snprintf(nm, sizeof nm, "%s_sage.bin", getenv("QIMG_SAGE_DUMP")); f = fopen(nm, "wb"); fwrite(hs, 4, no, f); fclose(f);
                fprintf(stderr, "sage-check: dumped n_tok=%d np=%d heads=%d\n", n_tok, np, n_heads);
            }
            fprintf(stderr, "sage-check: rel_l2=%.4f sage_nonfinite=%ld fa16_nonfinite=%ld |q|=%.3g(%ld) |k|=%.3g(%ld) |v|=%.3g(%ld)\n",
                    sqrt(d / (n + 1e-30)), bad, badf, mq, nfq, mk, nfk, mv, nfv);
            free(hs); free(hf); free(hk); free(hv); free(hq);
            /* keep the sage result in d_out for the rest of the step */
        }
        if (src == 0) return 0;
        fprintf(stderr, "hip_qimg: SageAttention failed; falling back to fa16\n"); r->sage_hnd = NULL;
    }
    void *Qh = r->fa16_buf, *Kt = (char *)r->fa16_buf + ne * 2, *Vt = (char *)r->fa16_buf + ne * 4;
    void *a[] = {&Qh, &Kt, &Vt, &d_q, &d_k, &d_v, &n_tok, &n_heads, &n_txt,
                 (void *)&blk->norm_q_w, (void *)&blk->norm_k_w, (void *)&blk->norm_added_q_w, (void *)&blk->norm_added_k_w,
                 &r->d_edit_pos, &ts, &t_dim, &h_dim, &w_dim, &theta};
    hipModuleLaunchKernel(r->fn_fa16_nrp, (unsigned)(((long)n_tok * n_heads + 7) / 8), 1, 1, 256, 1, 1, 0, NULL, a, NULL);
    float isd = 1.0f / sqrtf(128.0f);
    if (r->fn_fa16_dbvt && r->fn_fa16_vt) {
        int np = (n_tok + 31) / 32 * 32; size_t nv = (size_t)n_heads * 128 * np;
        if (nv * 2 > r->fa16_vt_cap) {
            hipDeviceSynchronize(); hipFree(r->fa16_vt_buf); r->fa16_vt_buf = NULL; r->fa16_vt_cap = 0;
            if (hipMalloc(&r->fa16_vt_buf, nv * 2) == hipSuccess) r->fa16_vt_cap = nv * 2;
        }
        if (r->fa16_vt_buf) {
            void *V2 = r->fa16_vt_buf;
            void *ta[] = {&V2, &Vt, &n_tok, &n_heads, &np};
            hipModuleLaunchKernel(r->fn_fa16_vt, (unsigned)((nv + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ta, NULL);
            void *fa[] = {&d_out, &Qh, &Kt, &V2, &n_tok, &n_heads, &isd, &np};
            hipModuleLaunchKernel(r->fn_fa16_dbvt, (unsigned)n_heads, (unsigned)((n_tok + 255) / 256), 1, 512, 1, 1, 0, NULL, fa, NULL);
            return 0;
        }
    }
    void *fa[] = {&d_out, &Qh, &Kt, &Vt, &n_tok, &n_heads, &isd};
    hipModuleLaunchKernel(r->fn_fa16, (unsigned)n_heads, (unsigned)((n_tok + 255) / 256), 1, 512, 1, 1, 0, NULL, fa, NULL);
    return 0;
}

/* Timestep embedding: sinusoidal(256) -> fc1 -> SiLU -> fc2 (device [dim], caller frees). */
static void *qimg_time_embed(hip_qimg_runner *r, float timestep) {
    int dim = r->dim;
    float t_sin[256]; int half = 128;
    for (int i = 0; i < half; i++) {
        float freq = expf(-(float)i / (float)half * logf(10000.0f));
        float angle = timestep * freq;
        t_sin[i] = cosf(angle); t_sin[half + i] = sinf(angle);
    }
    void *d_t_sin = NULL, *d_a = NULL, *d_b = NULL;
    hipMalloc(&d_t_sin, 256 * sizeof(float)); hipMalloc(&d_a, (size_t)dim * 4); hipMalloc(&d_b, (size_t)dim * 4);
    hipMemcpy(d_t_sin, t_sin, 256 * sizeof(float), hipMemcpyHostToDevice);
    qimg_set_gemm_context(r, -1, "time_fc1");
    op_wgemm_bf16_auto(r, r->is_fp8_t_fc1, d_a, r->d_t_fc1_w, d_t_sin, r->d_t_fc1_b, dim, 256, 1);
    op_silu(r, d_a, dim);
    qimg_set_gemm_context(r, -1, "time_fc2");
    op_wgemm_bf16_auto(r, r->is_fp8_t_fc2, d_b, r->d_t_fc2_w, d_a, r->d_t_fc2_b, dim, dim, 1);
    hipFree(d_a); hipFree(d_t_sin);
    return d_b;
}

#define QIMG_MOD(base, i) ((void *)((char *)(base) + (size_t)(i) * dim * sizeof(float)))
/* Image-stream adaLN / gated residual with zero_cond_t: rows [0,n_cond) use mod, [n_cond,n) use mod0.
 * which = 0 (shift1/scale1) or 3 (shift2/scale2); gate index 2 or 5. */
static void qimg_img_adaln(hip_qimg_runner *r, void *out, void *x, void *mod, void *mod0, int which,
                           int n, int n_cond, int dim) {
    op_adaln(r, out, x, QIMG_MOD(mod, which), QIMG_MOD(mod, which + 1), n_cond, dim);
    if (mod0 && n > n_cond) {
        size_t o = (size_t)n_cond * dim * sizeof(float);
        op_adaln(r, (char *)out + o, (char *)x + o, QIMG_MOD(mod0, which), QIMG_MOD(mod0, which + 1), n - n_cond, dim);
    }
}
static void qimg_img_gated_add(hip_qimg_runner *r, void *x, void *proj, void *mod, void *mod0, int gate,
                               int n, int n_cond, int dim) {
    op_gated_add(r, x, proj, QIMG_MOD(mod, gate), n_cond, dim);
    if (mod0 && n > n_cond) {
        size_t o = (size_t)n_cond * dim * sizeof(float);
        op_gated_add(r, (char *)x + o, (char *)proj + o, QIMG_MOD(mod0, gate), n - n_cond, dim);
    }
}
#undef QIMG_MOD

/* Edit layout: segments (frame,h,w) in patch units; segment 0 = noisy latent, 1.. = reference latents.
 * Per-token RoPE positions follow diffusers QwenEmbedRope(scale_rope=True): frame = segment index,
 * h in [-(h - h/2), h/2), w likewise; text starts at max over segments of max(h/2, w/2). */
int hip_qimg_set_edit_layout(hip_qimg_runner *r, int n_seg, const int *fhw, int zero_cond_t) {
    hipFree(r->d_edit_pos); r->d_edit_pos = NULL; r->edit_n_seg = 0; r->edit_zero_cond = 0;
    if (n_seg <= 0) return 0;
    long n = 0; for (int s = 0; s < n_seg; s++) n += (long)fhw[3*s] * fhw[3*s+1] * fhw[3*s+2];
    int *pos = (int *)malloc((size_t)n * 3 * sizeof(int)); long t = 0; int txt = 0;
    for (int s = 0; s < n_seg; s++) {
        int f = fhw[3*s], h = fhw[3*s+1], w = fhw[3*s+2];
        for (int fi = 0; fi < f; fi++) for (int y = 0; y < h; y++) for (int x = 0; x < w; x++, t++) {
            pos[3*t] = s + fi; pos[3*t+1] = y - (h - h / 2); pos[3*t+2] = x - (w - w / 2);
        }
        if (h / 2 > txt) txt = h / 2;
        if (w / 2 > txt) txt = w / 2;
    }
    hipMalloc(&r->d_edit_pos, (size_t)n * 3 * sizeof(int));
    hipMemcpy(r->d_edit_pos, pos, (size_t)n * 3 * sizeof(int), hipMemcpyHostToDevice); free(pos);
    r->edit_n_seg = n_seg; r->edit_n_tok = (int)n; r->edit_txt_start = txt;
    r->edit_n_cond = fhw[0] * fhw[1] * fhw[2]; r->edit_zero_cond = zero_cond_t;
    return 0;
}

/* Host-computed modulation: img/txt [n_blocks][6*dim] at timestep t, img0 (may be NULL) at t=0 for zero_cond_t
 * reference tokens. Replaces the on-GPU mod linears until called with img == NULL. */
int hip_qimg_set_mod_vectors(hip_qimg_runner *r, const float *img, const float *txt, const float *img0) {
    size_t n = (size_t)r->n_blocks * 6 * r->dim * sizeof(float);
    if (!img) { r->host_mod = 0; return 0; }
    if (!r->d_hmod_img) {
        if (hipMalloc((void **)&r->d_hmod_img, n) != hipSuccess || hipMalloc((void **)&r->d_hmod_txt, n) != hipSuccess ||
            hipMalloc((void **)&r->d_hmod_img0, n) != hipSuccess) return -1;
    }
    hipMemcpy(r->d_hmod_img, img, n, hipMemcpyHostToDevice);
    hipMemcpy(r->d_hmod_txt, txt, n, hipMemcpyHostToDevice);
    if (img0) hipMemcpy(r->d_hmod_img0, img0, n, hipMemcpyHostToDevice);
    r->host_mod = 1; r->host_mod_img0 = img0 != NULL;
    return 0;
}

int hip_qimg_dit_step_pair(hip_qimg_runner *r,
                           const float *img_tokens_a, int n_img,
                           const float *txt_tokens_a, int n_txt_a,
                           const float *img_tokens_b, const float *txt_tokens_b, int n_txt_b,
                           float timestep, float *out_a, float *out_b) {
    if (!r || !img_tokens_a || !txt_tokens_a || !img_tokens_b || !txt_tokens_b || !out_a || !out_b) return -1;
    if (!r->use_bf16w) { fprintf(stderr, "hip_qimg: paired CFG needs the streamed BF16/GGUF DiT\n"); return -1; }
    if (r->skip_mod_load && !r->host_mod) { fprintf(stderr, "hip_qimg: QIMG_HOST_MOD set but no modulation vectors\n"); return -1; }
    r->step_error = 0;
    const float *img_in[2] = { img_tokens_a, img_tokens_b };
    const float *txt_in[2] = { txt_tokens_a, txt_tokens_b };
    float *outs[2] = { out_a, out_b };
    int dim = r->dim;
    int nh = r->n_heads, hd = r->head_dim;
    int in_ch = r->in_ch, txt_dim = r->txt_dim, mlp_h = r->mlp_h;
    int txt_sizes[2] = { n_txt_a, n_txt_b };
    int max_txt = n_txt_a > n_txt_b ? n_txt_a : n_txt_b;
    int max_total = n_img + max_txt;

    void *d_img[2] = {NULL, NULL}, *d_txt[2] = {NULL, NULL};
    void *d_scratch1[2] = {NULL, NULL}, *d_scratch2[2] = {NULL, NULL}, *d_scratch3[2] = {NULL, NULL};
    void *d_q[2] = {NULL, NULL}, *d_k[2] = {NULL, NULL}, *d_v[2] = {NULL, NULL}, *d_attn_out[2] = {NULL, NULL};

    void *d_t_emb = qimg_time_embed(r, timestep);
    void *d_t_emb0 = r->edit_zero_cond ? qimg_time_embed(r, 0.0f) : NULL;

    size_t max_scratch = (size_t)max_total * dim * sizeof(float);
    int mlp_chunk = 4096;
    { const char *e = getenv("QIMG_MLP_CHUNK"); if (e && atoi(e) > 0) mlp_chunk = atoi(e); }
    int ffn_rows = n_img < mlp_chunk ? n_img : mlp_chunk;
    if (max_txt > ffn_rows) ffn_rows = max_txt;
    size_t ffn_scratch = (size_t)ffn_rows * mlp_h * sizeof(float);
    {
        size_t need = 0;
        for (int st = 0; st < 2; st++) {
            int nt = n_img + txt_sizes[st];
            need += ((size_t)n_img + (size_t)txt_sizes[st]) * (size_t)dim * sizeof(float);
            need += 2 * (size_t)nt * (size_t)dim * sizeof(float);
            need += ffn_scratch + 4 * (size_t)nt * (size_t)dim * sizeof(float);
        }
        need += ((size_t)2 + 13) * (size_t)dim * sizeof(float) + (256ULL << 20);
        size_t free_b = 0, total_b = 0; hipMemGetInfo(&free_b, &total_b);
        if (free_b < need) {
            fprintf(stderr, "hip_qimg: paired CFG needs %.0f MB free for the second activation state, only %.0f MB available\n",
                    need / 1048576.0, free_b / 1048576.0);
            return -2;
        }
    }

    if ((r->use_int4 || r->use_bf16w) && r->use_tiled) {
        int mt = n_img > max_txt ? n_img : max_txt;
        size_t xmax = (size_t)ffn_rows * mlp_h; if ((size_t)mt * dim > xmax) xmax = (size_t)mt * dim;
        if (qimg_tl_reserve(r, xmax, (size_t)128 * mt, 0) != 0) r->step_error = 1;
    } else if (r->use_int4) {
        int mt = n_img > max_txt ? n_img : max_txt;
        if (!r->i4_ldf) { hipMalloc(&r->i4_ldf,(size_t)128*12288*4); hipMalloc(&r->i4_luf,(size_t)18432*128*4); }
        size_t need_dt=(size_t)128*mt, need_dly=(size_t)mlp_h*mt;
        if (need_dt > r->i4_dt_cap)  { hipFree(r->i4_dt);  hipMalloc(&r->i4_dt,  need_dt*4);  r->i4_dt_cap=need_dt; }
        if (need_dly> r->i4_dly_cap) { hipFree(r->i4_dly); hipMalloc(&r->i4_dly, need_dly*4); r->i4_dly_cap=need_dly; }
    }

    int n_cond = (r->edit_n_seg > 0 && r->edit_zero_cond) ? r->edit_n_cond : n_img;
    int hp_rope = (int)sqrtf((float)n_img);
    int wp_rope = n_img / hp_rope;
    float rope_theta = 10000.0f;
    int t_dim_rope = 16, h_dim_rope = 56, w_dim_rope = 56;

    for (int st = 0; st < 2; st++) {
        int n_txt = txt_sizes[st], n_total = n_img + n_txt;
        hipMalloc(&d_img[st], (size_t)n_img * dim * sizeof(float));
        hipMalloc(&d_txt[st], (size_t)n_txt * dim * sizeof(float));
        void *d_img_in = NULL, *d_txt_in = NULL;
        hipMalloc(&d_img_in, (size_t)n_img * in_ch * sizeof(float));
        hipMemcpy(d_img_in, img_in[st], (size_t)n_img * in_ch * sizeof(float), hipMemcpyHostToDevice);
        hipMalloc(&d_txt_in, (size_t)n_txt * txt_dim * sizeof(float));
        hipMemcpy(d_txt_in, txt_in[st], (size_t)n_txt * txt_dim * sizeof(float), hipMemcpyHostToDevice);
        op_bf16_trunc(r, d_img_in, n_img * in_ch);
        op_bf16_trunc(r, d_txt_in, n_txt * txt_dim);
        if (r->d_txt_norm_w) op_rmsnorm_weighted(r, d_txt_in, r->d_txt_norm_w, n_txt, txt_dim);
        qimg_set_gemm_context(r, -1, "txt_in");
        op_wgemm_bf16_auto(r, r->is_fp8_txt_in, d_txt[st], r->d_txt_in_w, d_txt_in, r->d_txt_in_b, dim, txt_dim, n_txt);
        hipFree(d_txt_in);
        qimg_set_gemm_context(r, -1, "img_in");
        op_wgemm_bf16_auto(r, r->is_fp8_img_in, d_img[st], r->d_img_in_w, d_img_in, r->d_img_in_b, dim, in_ch, n_img);
        hipFree(d_img_in);
        op_bf16_trunc(r, d_img[st], n_img * dim);
        op_bf16_trunc(r, d_txt[st], n_txt * dim);

        hipMalloc(&d_scratch1[st], max_scratch);
        hipMalloc(&d_scratch2[st], max_scratch);
        hipMalloc(&d_scratch3[st], ffn_scratch);
        hipMalloc(&d_q[st], (size_t)n_total * dim * sizeof(float));
        hipMalloc(&d_k[st], (size_t)n_total * dim * sizeof(float));
        hipMalloc(&d_v[st], (size_t)n_total * dim * sizeof(float));
        hipMalloc(&d_attn_out[st], (size_t)n_total * dim * sizeof(float));
    }
    op_bf16_trunc(r, d_t_emb, dim);

    void *d_t_silu = NULL, *d_img_mod = NULL, *d_txt_mod = NULL;
    hipMalloc(&d_t_silu, (size_t)dim * sizeof(float));
    hipMalloc(&d_img_mod, (size_t)6 * dim * sizeof(float));
    hipMalloc(&d_txt_mod, (size_t)6 * dim * sizeof(float));
    void *d_img_mod0 = NULL, *d_t_silu0 = NULL;
    if (n_cond < n_img) { hipMalloc(&d_img_mod0, (size_t)6 * dim * sizeof(float)); hipMalloc(&d_t_silu0, (size_t)dim * sizeof(float)); }

    int qimg_stats = 0;
    { const char *e = getenv("QIMG_STEP_STATS"); qimg_stats = (e && atoi(e) && r->use_bf16w); }
    hipEvent_t qimg_e0 = NULL, qimg_e1 = NULL, *qimg_w0 = NULL, *qimg_w1 = NULL;
    int qimg_nw = 0; float qimg_copy_wait_ms = 0;
    if (qimg_stats) {
        hipEventCreateWithFlags(&qimg_e0, 0); hipEventCreate(&qimg_e1);
        qimg_w0 = (hipEvent_t *)calloc((size_t)r->n_blocks, sizeof(hipEvent_t));
        qimg_w1 = (hipEvent_t *)calloc((size_t)r->n_blocks, sizeof(hipEvent_t));
        for (int b = 0; b < r->n_blocks - r->n_preloaded; b++) { hipEventCreate(&qimg_w0[b]); hipEventCreate(&qimg_w1[b]); }
        hipEventRecord(qimg_e0, NULL);
    }
    /* 4. Process all blocks */
    for (int L = 0; L < r->n_blocks; L++) {
        if (r->verbose && (L % 10 == 0 || L == r->n_blocks - 1))
            fprintf(stderr, "\r  hip_qimg: block %d/%d", L + 1, r->n_blocks);

        /* Use preloaded block if available, otherwise stream on-demand. Streamed
         * blocks reuse a persistent buffer (no per-step malloc/free) and copy
         * async on the default stream so the host queues ahead instead of
         * blocking — the dominant denoise overhead (see attention profile note). */
        qimg_block_gpu blk;
        int need_free = 0;
        if (r->use_bf16w) {
            blk = r->gpu_blocks[L];   /* biases + norms */
            if (L == 0) qimg_bf16_prefetch(r, r->n_preloaded);
            if (L < r->n_preloaded) qimg_bf16_bind(r, &blk, r->bf16_res[L], L);
            else {
                int s = (L - r->n_preloaded) & 1;
                if (r->mem_stats_enabled) {   /* measure copy stalls (host-blocking; diagnostics only) */
                    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); hipEventSynchronize(r->stream_copy_done[s]);
                    clock_gettime(CLOCK_MONOTONIC, &b); r->bf16_wait_ms += (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) * 1e-6; r->bf16_wait_n++;
                }
                if (qimg_stats) hipEventRecord(qimg_w0[L - r->n_preloaded], NULL);
                hipStreamWaitEvent(NULL, r->stream_copy_done[s], 0);
                if (qimg_stats) { hipEventRecord(qimg_w1[L - r->n_preloaded], NULL); qimg_nw++; }
                qimg_bf16_bind(r, &blk, r->bf16_slot[s], L);
                qimg_bf16_prefetch(r, L + 1);
            }
        } else if (r->use_int4) {
            /* INT4: weights live in int4_linears/int4_mod; gpu_blocks[L] holds only the
             * per-head norm weights (attn_q_w is intentionally NULL). Use it directly —
             * never stream (the int4 checkpoint has no fp8/bf16 QKV to stream). */
            blk = r->gpu_blocks[L];
        } else if (L < r->n_preloaded && r->gpu_blocks[L].attn_q_w) {
            blk = r->gpu_blocks[L];
        } else if (r->use_block_stream_db) {
            qimg_load_block_s(r, L, &r->stream_blk[0], 0);
            blk = r->stream_blk[0];
        } else {
            memset(&blk, 0, sizeof(blk));
            qimg_load_block(r, L, &blk);
            need_free = 1;
        }

        /* Image modulation: SiLU(t_emb) → Linear → 6×dim */
        hipMemcpyAsync(d_t_silu, d_t_emb, (size_t)dim * sizeof(float),
                       hipMemcpyDeviceToDevice, NULL);
        op_silu(r, d_t_silu, dim);

        /* Calibration: modulation input (d_t_silu, shared by img_mod/txt_mod) per-channel abs-max. */
        if (r->calib_dump_path && r->fn_calib_amax && L >= 0 && L < 64) {
            if (!r->calib_tsilu[L] && hipMalloc(&r->calib_tsilu[L], (size_t)dim * 4) == hipSuccess)
                hipMemset(r->calib_tsilu[L], 0, (size_t)dim * 4);
            if (r->calib_tsilu[L]) {
                int one = 1;
                void *ca[] = {&r->calib_tsilu[L], &d_t_silu, &one, &dim};
                hipModuleLaunchKernel(r->fn_calib_amax, (unsigned)((dim + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ca, NULL);
            }
        }

        if (r->host_mod) {   /* host-computed modulation vectors for this block */
            size_t o = (size_t)L * 6 * dim;
            hipMemcpyAsync(d_img_mod, r->d_hmod_img + o, (size_t)6 * dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
            hipMemcpyAsync(d_txt_mod, r->d_hmod_txt + o, (size_t)6 * dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
            if (d_img_mod0)
                hipMemcpyAsync(d_img_mod0, (r->host_mod_img0 ? r->d_hmod_img0 : r->d_hmod_img) + o,
                               (size_t)6 * dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
        } else {
        qimg_set_gemm_context(r, L, "img_mod");
        if (r->use_int4) op_int4_linear(r, d_img_mod, d_t_silu, &r->int4_mod[2*L], 1);
        else if (r->use_int8 && r->i8_ws) op_gemm_int8(r, d_img_mod, blk.img_mod_w,
            r->i8_ws[(size_t)L*QIMG_I8_PER_BLOCK+12], r->use_int8_smooth ? r->i8_sm[(size_t)L*QIMG_I8_PER_BLOCK+12] : NULL,
            d_t_silu, blk.img_mod_b, 6 * dim, dim, 1);
        else op_wgemm_bf16(r, d_img_mod, blk.img_mod_w, d_t_silu, blk.img_mod_b, 6 * dim, dim, 1);
        if (d_img_mod0) {
            hipMemcpyAsync(d_t_silu0, d_t_emb0, (size_t)dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
            op_silu(r, d_t_silu0, dim);
            if (r->use_int4) op_int4_linear(r, d_img_mod0, d_t_silu0, &r->int4_mod[2*L], 1);
            else if (r->use_int8 && r->i8_ws) op_gemm_int8(r, d_img_mod0, blk.img_mod_w,
                r->i8_ws[(size_t)L*QIMG_I8_PER_BLOCK+12], r->use_int8_smooth ? r->i8_sm[(size_t)L*QIMG_I8_PER_BLOCK+12] : NULL,
                d_t_silu0, blk.img_mod_b, 6 * dim, dim, 1);
            else op_wgemm_bf16(r, d_img_mod0, blk.img_mod_w, d_t_silu0, blk.img_mod_b, 6 * dim, dim, 1);
        }
        qimg_set_gemm_context(r, L, "txt_mod");
        if (r->use_int4) op_int4_linear(r, d_txt_mod, d_t_silu, &r->int4_mod[2*L+1], 1);
        else if (r->use_int8 && r->i8_ws) op_gemm_int8(r, d_txt_mod, blk.txt_mod_w,
            r->i8_ws[(size_t)L*QIMG_I8_PER_BLOCK+13], r->use_int8_smooth ? r->i8_sm[(size_t)L*QIMG_I8_PER_BLOCK+13] : NULL,
            d_t_silu, blk.txt_mod_b, 6 * dim, dim, 1);
        else op_wgemm_bf16(r, d_txt_mod, blk.txt_mod_w, d_t_silu, blk.txt_mod_b, 6 * dim, dim, 1);
        }

        for (int st = 0; st < 2; st++) {
        int n_txt = txt_sizes[st], n_total = n_img + n_txt;
        /* Modulation offsets */
        #define MOD_OFF(base, idx) ((void *)((char *)(base) + (size_t)(idx) * dim * sizeof(float)))

        void *txt_sh1 = MOD_OFF(d_txt_mod, 0);
        void *txt_sc1 = MOD_OFF(d_txt_mod, 1);
        void *txt_g1  = MOD_OFF(d_txt_mod, 2);
        void *txt_sh2 = MOD_OFF(d_txt_mod, 3);
        void *txt_sc2 = MOD_OFF(d_txt_mod, 4);
        void *txt_g2  = MOD_OFF(d_txt_mod, 5);
        #undef MOD_OFF

        /* adaLN image → d_scratch1[st] */
        qimg_img_adaln(r, d_scratch1[st], d_img[st], d_img_mod, d_img_mod0, 0, n_img, n_cond, dim);
        /* adaLN text → d_scratch2[st] */
        op_adaln(r, d_scratch2[st], d_txt[st], txt_sh1, txt_sc1, n_txt, dim);

        /* Image QKV → offset into joint buffers at [n_txt:] */
        void *d_img_q = (char *)d_q[st] + (size_t)n_txt * dim * sizeof(float);
        void *d_img_k = (char *)d_k[st] + (size_t)n_txt * dim * sizeof(float);
        void *d_img_v = (char *)d_v[st] + (size_t)n_txt * dim * sizeof(float);
        qimg_set_gemm_context(r, L, "img_q");
        op_proj(r, d_img_q, blk.attn_q_w, d_scratch1[st], blk.attn_q_b, dim, dim, n_img, L, 0);
        qimg_set_gemm_context(r, L, "img_k");
        op_proj(r, d_img_k, blk.attn_k_w, d_scratch1[st], blk.attn_k_b, dim, dim, n_img, L, 1);
        qimg_set_gemm_context(r, L, "img_v");
        op_proj(r, d_img_v, blk.attn_v_w, d_scratch1[st], blk.attn_v_b, dim, dim, n_img, L, 2);

        /* Text QKV → offset at [0:n_txt] */
        void *d_txt_q = d_q[st];
        void *d_txt_k = d_k[st];
        void *d_txt_v = d_v[st];
        qimg_set_gemm_context(r, L, "txt_q");
        op_proj(r, d_txt_q, blk.attn_add_q_w, d_scratch2[st], blk.attn_add_q_b, dim, dim, n_txt, L, 4);
        qimg_set_gemm_context(r, L, "txt_k");
        op_proj(r, d_txt_k, blk.attn_add_k_w, d_scratch2[st], blk.attn_add_k_b, dim, dim, n_txt, L, 5);
        qimg_set_gemm_context(r, L, "txt_v");
        op_proj(r, d_txt_v, blk.attn_add_v_w, d_scratch2[st], blk.attn_add_v_b, dim, dim, n_txt, L, 6);

        if (hd == 128 && qimg_fused_qkv_attn(r, d_attn_out[st], d_q[st], d_k[st], d_v[st], n_total, n_txt, nh, &blk,
                                             t_dim_rope, h_dim_rope, w_dim_rope, rope_theta) == 0) {
            /* norm + RoPE + pack + attention done in the fused path */
        } else {
        /* QK RMSNorm */
        op_rmsnorm_ph(r, d_img_q, blk.norm_q_w, n_img, nh, hd);
        op_rmsnorm_ph(r, d_img_k, blk.norm_k_w, n_img, nh, hd);
        op_rmsnorm_ph(r, d_txt_q, blk.norm_added_q_w, n_txt, nh, hd);
        op_rmsnorm_ph(r, d_txt_k, blk.norm_added_k_w, n_txt, nh, hd);

        /* RoPE */
        {
            void *rope2d_args[] = {&d_img_q, &d_img_k,
                                   &n_img, &nh, &hd, &hp_rope, &wp_rope,
                                   &t_dim_rope, &h_dim_rope, &w_dim_rope, &rope_theta};
            int txt_start = hp_rope > wp_rope ? hp_rope / 2 : wp_rope / 2;
            if (r->edit_n_seg > 0) {   /* multi-segment (edit) layout: exact diffusers QwenEmbedRope positions */
                void *pa[] = {&d_img_q, &d_img_k, &n_img, &nh, &hd, &r->d_edit_pos,
                              &t_dim_rope, &h_dim_rope, &w_dim_rope, &rope_theta};
                hipModuleLaunchKernel(r->fn_rope_pos, (unsigned)n_img, 1, 1, (unsigned)(hd / 2), 1, 1, 0, NULL, pa, NULL);
                txt_start = r->edit_txt_start;
            } else
            hipModuleLaunchKernel(r->fn_rope_2d, (unsigned)n_img, 1, 1,
                                  (unsigned)nh, 1, 1, 0, NULL, rope2d_args, NULL);

            void *rope1d_args[] = {&d_txt_q, &d_txt_k,
                                   &n_txt, &nh, &hd, &txt_start,
                                   &t_dim_rope, &h_dim_rope, &w_dim_rope, &rope_theta};
            hipModuleLaunchKernel(r->fn_rope_1d, (unsigned)n_txt, 1, 1,
                                  (unsigned)nh, 1, 1, 0, NULL, rope1d_args, NULL);
        }

        /* Joint attention */
        op_attn(r, d_attn_out[st], d_q[st], d_k[st], d_v[st], n_total, nh, hd);
        }

        /* Output projections */
        void *d_img_attn = (char *)d_attn_out[st] + (size_t)n_txt * dim * sizeof(float);
        void *d_txt_attn = d_attn_out[st];
        qimg_set_gemm_context(r, L, "img_attn_out");
        op_proj(r, d_scratch1[st], blk.attn_out_w, d_img_attn, blk.attn_out_b, dim, dim, n_img, L, 3);
        qimg_set_gemm_context(r, L, "txt_attn_out");
        op_proj(r, d_scratch2[st], blk.attn_add_out_w, d_txt_attn, blk.attn_add_out_b, dim, dim, n_txt, L, 7);

        /* Gated residual */
        qimg_img_gated_add(r, d_img[st], d_scratch1[st], d_img_mod, d_img_mod0, 2, n_img, n_cond, dim);
        op_gated_add(r, d_txt[st], d_scratch2[st], txt_g1, n_txt, dim);

        /* MLP: Image (GELU) */
        qimg_img_adaln(r, d_scratch1[st], d_img[st], d_img_mod, d_img_mod0, 3, n_img, n_cond, dim);
        /* Image MLP in token chunks: the fc1 scratch is chunk*mlp_h instead of n_img*mlp_h (multi-reference
         * edit steps reach 16k+ tokens). fc2 writes back into the chunk's own rows of d_scratch1[st]. */
        for (int c0 = 0; c0 < n_img; c0 += mlp_chunk) {
            int cn = n_img - c0 < mlp_chunk ? n_img - c0 : mlp_chunk;
            void *rows = (char *)d_scratch1[st] + (size_t)c0 * dim * sizeof(float);
            qimg_set_gemm_context(r, L, "img_mlp_fc1");
            r->pending_gelu = 1; r->gelu_fused = 0;
            op_proj(r, d_scratch3[st], blk.img_mlp_fc1_w, rows, blk.img_mlp_fc1_b, mlp_h, dim, cn, L, 8);
            r->pending_gelu = 0;
            if (!r->gelu_fused) op_gelu(r, d_scratch3[st], cn * mlp_h);
            qimg_set_gemm_context(r, L, "img_mlp_fc2");
            op_proj(r, rows, blk.img_mlp_fc2_w, d_scratch3[st], blk.img_mlp_fc2_b, dim, mlp_h, cn, L, 9);
        }
        qimg_img_gated_add(r, d_img[st], d_scratch1[st], d_img_mod, d_img_mod0, 5, n_img, n_cond, dim);

        /* MLP: Text (GELU) */
        op_adaln(r, d_scratch2[st], d_txt[st], txt_sh2, txt_sc2, n_txt, dim);
        qimg_set_gemm_context(r, L, "txt_mlp_fc1");
        r->pending_gelu = 1; r->gelu_fused = 0;
        op_proj(r, d_scratch3[st], blk.txt_mlp_fc1_w, d_scratch2[st], blk.txt_mlp_fc1_b, mlp_h, dim, n_txt, L, 10);
        r->pending_gelu = 0;
        if (!r->gelu_fused) op_gelu(r, d_scratch3[st], n_txt * mlp_h);
        qimg_set_gemm_context(r, L, "txt_mlp_fc2");
        op_proj(r, d_scratch2[st], blk.txt_mlp_fc2_w, d_scratch3[st], blk.txt_mlp_fc2_b, dim, mlp_h, n_txt, L, 11);
        op_gated_add(r, d_txt[st], d_scratch2[st], txt_g2, n_txt, dim);

        /* BF16 truncation (image only — text is tiny, not worth a separate launch) */
        op_bf16_trunc(r, d_img[st], n_img * dim);

        }
        if (r->use_bf16w && L >= r->n_preloaded) hipEventRecord(r->stream_use_done[(L - r->n_preloaded) & 1], NULL);
    }

    hipFree(d_t_silu); hipFree(d_img_mod); hipFree(d_txt_mod);
    for (int st = 0; st < 2; st++) {
        void *d_t_silu_f = NULL;
        hipMalloc(&d_t_silu_f, (size_t)dim * sizeof(float));
        hipMemcpy(d_t_silu_f, d_t_emb, (size_t)dim * sizeof(float), hipMemcpyDeviceToDevice);
        op_silu(r, d_t_silu_f, dim);
        void *d_final_mod = NULL;
        hipMalloc(&d_final_mod, (size_t)2 * dim * sizeof(float));
        qimg_set_gemm_context(r, -1, "norm_out_mod");
        op_wgemm_bf16_auto(r, r->is_fp8_norm_out, d_final_mod,
                           r->d_norm_out_w, d_t_silu_f, r->d_norm_out_b,
                           2 * dim, dim, 1);
        hipFree(d_t_silu_f);
        void *f_scale = d_final_mod;
        void *f_shift = (char *)d_final_mod + (size_t)dim * sizeof(float);
        op_adaln(r, d_scratch1[st], d_img[st], f_shift, f_scale, n_img, dim);
        hipFree(d_final_mod);
        void *d_out = NULL;
        hipMalloc(&d_out, (size_t)n_img * in_ch * sizeof(float));
        qimg_set_gemm_context(r, -1, "proj_out");
        op_wgemm_bf16_auto(r, r->is_fp8_proj_out, d_out,
                           r->d_proj_out_w, d_scratch1[st], r->d_proj_out_b,
                           in_ch, dim, n_img);
        hipDeviceSynchronize();
        hipMemcpy(outs[st], d_out, (size_t)n_img * in_ch * sizeof(float), hipMemcpyDeviceToHost);
        hipFree(d_out);
    }
    if (qimg_stats) {
        hipEventRecord(qimg_e1, NULL); hipEventSynchronize(qimg_e1);
        float total_ms = 0; hipEventElapsedTime(&total_ms, qimg_e0, qimg_e1);
        for (int i = 0; i < qimg_nw; i++) { float ms = 0; hipEventElapsedTime(&ms, qimg_w0[i], qimg_w1[i]); qimg_copy_wait_ms += ms; }
        fprintf(stderr, "hip_qimg: step %.1f ms, exposed stream-copy wait %.1f ms over %d blocks (no per-block host sync)\n",
                total_ms, qimg_copy_wait_ms, qimg_nw);
        hipEventDestroy(qimg_e0); hipEventDestroy(qimg_e1);
        for (int b = 0; b < r->n_blocks - r->n_preloaded; b++) { hipEventDestroy(qimg_w0[b]); hipEventDestroy(qimg_w1[b]); }
        free(qimg_w0); free(qimg_w1);
    }
    if (r->step_error) fprintf(stderr, "hip_qimg: paired DiT step failed\n");
    hipFree(d_t_emb); hipFree(d_t_emb0); hipFree(d_img_mod0); hipFree(d_t_silu0);
    for (int st = 0; st < 2; st++) {
        hipFree(d_img[st]); hipFree(d_txt[st]);
        hipFree(d_scratch1[st]); hipFree(d_scratch2[st]); hipFree(d_scratch3[st]);
        hipFree(d_q[st]); hipFree(d_k[st]); hipFree(d_v[st]); hipFree(d_attn_out[st]);
    }
    return r->step_error ? -1 : 0;
}

int hip_qimg_dit_step(hip_qimg_runner *r,
                      const float *img_tokens, int n_img,
                      const float *txt_tokens, int n_txt,
                      float timestep, float *out) {
    if (r->skip_mod_load && !r->host_mod) { fprintf(stderr, "hip_qimg: QIMG_HOST_MOD set but no modulation vectors\n"); return -1; }
    r->step_error = 0;
    int dim = r->dim;
    int nh = r->n_heads, hd = r->head_dim;
    int in_ch = r->in_ch, txt_dim = r->txt_dim, mlp_h = r->mlp_h;
    int n_total = n_img + n_txt;

    /* Allocate GPU activation buffers */
    void *d_img = NULL, *d_txt = NULL, *d_t_emb = NULL;
    hipMalloc(&d_img, (size_t)n_img * dim * sizeof(float));
    hipMalloc(&d_txt, (size_t)n_txt * dim * sizeof(float));
    hipMalloc(&d_t_emb, (size_t)dim * sizeof(float));

    /* Upload inputs */
    void *d_img_in = NULL, *d_txt_in = NULL;
    hipMalloc(&d_img_in, (size_t)n_img * in_ch * sizeof(float));
    hipMemcpy(d_img_in, img_tokens, (size_t)n_img * in_ch * sizeof(float), hipMemcpyHostToDevice);
    hipMalloc(&d_txt_in, (size_t)n_txt * txt_dim * sizeof(float));
    hipMemcpy(d_txt_in, txt_tokens, (size_t)n_txt * txt_dim * sizeof(float), hipMemcpyHostToDevice);

    /* BF16 truncate inputs (match ComfyUI) */
    op_bf16_trunc(r, d_img_in, n_img * in_ch);
    op_bf16_trunc(r, d_txt_in, n_txt * txt_dim);

    /* 1. Timestep embedding: sinusoidal(256) → SiLU(GEMM) → GEMM (+ t=0 copy for zero_cond_t) */
    hipFree(d_t_emb); d_t_emb = qimg_time_embed(r, timestep);
    void *d_t_emb0 = r->edit_zero_cond ? qimg_time_embed(r, 0.0f) : NULL;

    /* 2. Text input: RMSNorm → Linear */
    if (r->d_txt_norm_w) {
        op_rmsnorm_weighted(r, d_txt_in, r->d_txt_norm_w, n_txt, txt_dim);
    }
    qimg_set_gemm_context(r, -1, "txt_in");
    op_wgemm_bf16_auto(r, r->is_fp8_txt_in, d_txt, r->d_txt_in_w, d_txt_in, r->d_txt_in_b, dim, txt_dim, n_txt);
    hipFree(d_txt_in);

    /* 3. Image input: GEMM(64→3072) */
    qimg_set_gemm_context(r, -1, "img_in");
    op_wgemm_bf16_auto(r, r->is_fp8_img_in, d_img, r->d_img_in_w, d_img_in, r->d_img_in_b, dim, in_ch, n_img);
    hipFree(d_img_in);

    /* BF16 truncation after projection */
    op_bf16_trunc(r, d_img, n_img * dim);
    op_bf16_trunc(r, d_txt, n_txt * dim);
    op_bf16_trunc(r, d_t_emb, dim);

    /* Scratch buffers */
    void *d_scratch1 = NULL, *d_scratch2 = NULL, *d_scratch3 = NULL;
    size_t max_scratch = (size_t)n_total * dim * sizeof(float);
    hipMalloc(&d_scratch1, max_scratch);
    hipMalloc(&d_scratch2, max_scratch);
    int mlp_chunk = 4096;
    { const char *e = getenv("QIMG_MLP_CHUNK"); if (e && atoi(e) > 0) mlp_chunk = atoi(e); }
    int ffn_rows = n_img < mlp_chunk ? n_img : mlp_chunk;
    if (n_txt > ffn_rows) ffn_rows = n_txt;
    size_t ffn_scratch = (size_t)ffn_rows * mlp_h * sizeof(float);
    hipMalloc(&d_scratch3, ffn_scratch);

    /* Joint Q/K/V buffers */
    void *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_attn_out = NULL;
    hipMalloc(&d_q, (size_t)n_total * dim * sizeof(float));
    hipMalloc(&d_k, (size_t)n_total * dim * sizeof(float));
    hipMalloc(&d_v, (size_t)n_total * dim * sizeof(float));
    hipMalloc(&d_attn_out, (size_t)n_total * dim * sizeof(float));

    /* RoPE params */
    int hp_rope = (int)sqrtf((float)n_img);
    int wp_rope = n_img / hp_rope;
    float rope_theta = 10000.0f;
    int t_dim_rope = 16, h_dim_rope = 56, w_dim_rope = 56;

    /* Pre-size the int4 LoRA scratch once for this step's largest linear
     * (rank-128 down, mlp_h-wide up, max(n_img,n_txt) tokens), so the per-block
     * grow path never reallocs a buffer the GPU is mid-using. */
    if ((r->use_int4 || r->use_bf16w) && r->use_tiled) {
        /* tiled path: only the bf16 activation (largest n_in = mlp_h) and rank scratch; the legacy
         * n_out*n_tok f32 LoRA buffer (~600 MB at edit sizes) is never touched. */
        /* largest bf16 activation: fc2 input of one MLP chunk, or a full-length dim-wide projection */
        int mt = n_img > n_txt ? n_img : n_txt;
        size_t xmax = (size_t)ffn_rows * mlp_h; if ((size_t)mt * dim > xmax) xmax = (size_t)mt * dim;
        if (qimg_tl_reserve(r, xmax, (size_t)128 * mt, 0) != 0) r->step_error = 1;
    } else if (r->use_int4) {
        int mt = n_img > n_txt ? n_img : n_txt;
        if (!r->i4_ldf) { hipMalloc(&r->i4_ldf,(size_t)128*12288*4); hipMalloc(&r->i4_luf,(size_t)18432*128*4); }
        size_t need_dt=(size_t)128*mt, need_dly=(size_t)mlp_h*mt;
        if (need_dt > r->i4_dt_cap)  { hipFree(r->i4_dt);  hipMalloc(&r->i4_dt,  need_dt*4);  r->i4_dt_cap=need_dt; }
        if (need_dly> r->i4_dly_cap) { hipFree(r->i4_dly); hipMalloc(&r->i4_dly, need_dly*4); r->i4_dly_cap=need_dly; }
    }

    /* Pre-allocate per-block modulation buffers (avoid malloc/free inside loop) */
    void *d_t_silu = NULL, *d_img_mod = NULL, *d_txt_mod = NULL;
    hipMalloc(&d_t_silu, (size_t)dim * sizeof(float));
    hipMalloc(&d_img_mod, (size_t)6 * dim * sizeof(float));
    hipMalloc(&d_txt_mod, (size_t)6 * dim * sizeof(float));
    /* zero_cond_t: reference tokens [n_cond, n_img) are modulated with t=0. */
    int n_cond = (r->edit_n_seg > 0 && r->edit_zero_cond) ? r->edit_n_cond : n_img;
    void *d_img_mod0 = NULL, *d_t_silu0 = NULL;
    if (n_cond < n_img) { hipMalloc(&d_img_mod0, (size_t)6 * dim * sizeof(float)); hipMalloc(&d_t_silu0, (size_t)dim * sizeof(float)); }
    if (r->mem_stats_enabled && !r->mem_report_printed) {
        size_t state_bytes = ((size_t)n_img + (size_t)n_txt) * (size_t)dim * sizeof(float)
                           + (size_t)dim * sizeof(float);
        size_t scratch_bytes = 2 * max_scratch + ffn_scratch;
        size_t qkv_bytes = 4 * (size_t)n_total * (size_t)dim * sizeof(float);
        size_t mod_bytes = ((size_t)1 + (size_t)6 + (size_t)6) * (size_t)dim * sizeof(float);
        size_t steady_bytes = state_bytes + scratch_bytes + qkv_bytes + mod_bytes;
        size_t fp8_img_fc1_scratch = (size_t)n_img * (size_t)mlp_h + (size_t)n_img * sizeof(float);
        size_t free_mem = 0, total_mem = 0;
        hipMemGetInfo(&free_mem, &total_mem);
        fprintf(stderr,
                "hip_qimg: DiT workspace: n_img=%d n_txt=%d n_total=%d steady=%.1fMB "
                "(state=%.1f scratch=%.1f qkv/attn=%.1f mod=%.1f) fp8xfp8_max_extra=%.1fMB\n",
                n_img, n_txt, n_total,
                (double)steady_bytes / (1024.0 * 1024.0),
                (double)state_bytes / (1024.0 * 1024.0),
                (double)scratch_bytes / (1024.0 * 1024.0),
                (double)qkv_bytes / (1024.0 * 1024.0),
                (double)mod_bytes / (1024.0 * 1024.0),
                (double)fp8_img_fc1_scratch / (1024.0 * 1024.0));
        fprintf(stderr, "hip_qimg: device memory after DiT workspace alloc: %.1f/%.1f GB free\n",
                (double)free_mem / (1024.0 * 1024.0 * 1024.0),
                (double)total_mem / (1024.0 * 1024.0 * 1024.0));
        r->mem_report_printed = 1;
    }

    int qimg_stats = 0;
    { const char *e = getenv("QIMG_STEP_STATS"); qimg_stats = (e && atoi(e) && r->use_bf16w); }
    hipEvent_t qimg_e0 = NULL, qimg_e1 = NULL, *qimg_w0 = NULL, *qimg_w1 = NULL;
    int qimg_nw = 0; float qimg_copy_wait_ms = 0;
    if (qimg_stats) {
        hipEventCreateWithFlags(&qimg_e0, 0); hipEventCreate(&qimg_e1);
        qimg_w0 = (hipEvent_t *)calloc((size_t)r->n_blocks, sizeof(hipEvent_t));
        qimg_w1 = (hipEvent_t *)calloc((size_t)r->n_blocks, sizeof(hipEvent_t));
        for (int b = 0; b < r->n_blocks - r->n_preloaded; b++) { hipEventCreate(&qimg_w0[b]); hipEventCreate(&qimg_w1[b]); }
        hipEventRecord(qimg_e0, NULL);
    }
    /* 4. Process all blocks */
    for (int L = 0; L < r->n_blocks; L++) {
        if (r->verbose && (L % 10 == 0 || L == r->n_blocks - 1))
            fprintf(stderr, "\r  hip_qimg: block %d/%d", L + 1, r->n_blocks);

        /* Use preloaded block if available, otherwise stream on-demand. Streamed
         * blocks reuse a persistent buffer (no per-step malloc/free) and copy
         * async on the default stream so the host queues ahead instead of
         * blocking — the dominant denoise overhead (see attention profile note). */
        qimg_block_gpu blk;
        int need_free = 0;
        if (r->use_bf16w) {
            blk = r->gpu_blocks[L];   /* biases + norms */
            if (L == 0) qimg_bf16_prefetch(r, r->n_preloaded);
            if (L < r->n_preloaded) qimg_bf16_bind(r, &blk, r->bf16_res[L], L);
            else {
                int s = (L - r->n_preloaded) & 1;
                if (r->mem_stats_enabled) {   /* measure copy stalls (host-blocking; diagnostics only) */
                    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); hipEventSynchronize(r->stream_copy_done[s]);
                    clock_gettime(CLOCK_MONOTONIC, &b); r->bf16_wait_ms += (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) * 1e-6; r->bf16_wait_n++;
                }
                if (qimg_stats) hipEventRecord(qimg_w0[L - r->n_preloaded], NULL);
                hipStreamWaitEvent(NULL, r->stream_copy_done[s], 0);
                if (qimg_stats) { hipEventRecord(qimg_w1[L - r->n_preloaded], NULL); qimg_nw++; }
                qimg_bf16_bind(r, &blk, r->bf16_slot[s], L);
                qimg_bf16_prefetch(r, L + 1);
            }
        } else if (r->use_int4) {
            /* INT4: weights live in int4_linears/int4_mod; gpu_blocks[L] holds only the
             * per-head norm weights (attn_q_w is intentionally NULL). Use it directly —
             * never stream (the int4 checkpoint has no fp8/bf16 QKV to stream). */
            blk = r->gpu_blocks[L];
        } else if (L < r->n_preloaded && r->gpu_blocks[L].attn_q_w) {
            blk = r->gpu_blocks[L];
        } else if (r->use_block_stream_db) {
            qimg_load_block_s(r, L, &r->stream_blk[0], 0);
            blk = r->stream_blk[0];
        } else {
            memset(&blk, 0, sizeof(blk));
            qimg_load_block(r, L, &blk);
            need_free = 1;
        }

        /* Image modulation: SiLU(t_emb) → Linear → 6×dim */
        hipMemcpyAsync(d_t_silu, d_t_emb, (size_t)dim * sizeof(float),
                       hipMemcpyDeviceToDevice, NULL);
        op_silu(r, d_t_silu, dim);

        /* Calibration: modulation input (d_t_silu, shared by img_mod/txt_mod) per-channel abs-max. */
        if (r->calib_dump_path && r->fn_calib_amax && L >= 0 && L < 64) {
            if (!r->calib_tsilu[L] && hipMalloc(&r->calib_tsilu[L], (size_t)dim * 4) == hipSuccess)
                hipMemset(r->calib_tsilu[L], 0, (size_t)dim * 4);
            if (r->calib_tsilu[L]) {
                int one = 1;
                void *ca[] = {&r->calib_tsilu[L], &d_t_silu, &one, &dim};
                hipModuleLaunchKernel(r->fn_calib_amax, (unsigned)((dim + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ca, NULL);
            }
        }

        if (r->host_mod) {   /* host-computed modulation vectors for this block */
            size_t o = (size_t)L * 6 * dim;
            hipMemcpyAsync(d_img_mod, r->d_hmod_img + o, (size_t)6 * dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
            hipMemcpyAsync(d_txt_mod, r->d_hmod_txt + o, (size_t)6 * dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
            if (d_img_mod0)
                hipMemcpyAsync(d_img_mod0, (r->host_mod_img0 ? r->d_hmod_img0 : r->d_hmod_img) + o,
                               (size_t)6 * dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
        } else {
        qimg_set_gemm_context(r, L, "img_mod");
        if (r->use_int4) op_int4_linear(r, d_img_mod, d_t_silu, &r->int4_mod[2*L], 1);
        else if (r->use_int8 && r->i8_ws) op_gemm_int8(r, d_img_mod, blk.img_mod_w,
            r->i8_ws[(size_t)L*QIMG_I8_PER_BLOCK+12], r->use_int8_smooth ? r->i8_sm[(size_t)L*QIMG_I8_PER_BLOCK+12] : NULL,
            d_t_silu, blk.img_mod_b, 6 * dim, dim, 1);
        else op_wgemm_bf16(r, d_img_mod, blk.img_mod_w, d_t_silu, blk.img_mod_b, 6 * dim, dim, 1);
        if (d_img_mod0) {
            hipMemcpyAsync(d_t_silu0, d_t_emb0, (size_t)dim * sizeof(float), hipMemcpyDeviceToDevice, NULL);
            op_silu(r, d_t_silu0, dim);
            if (r->use_int4) op_int4_linear(r, d_img_mod0, d_t_silu0, &r->int4_mod[2*L], 1);
            else if (r->use_int8 && r->i8_ws) op_gemm_int8(r, d_img_mod0, blk.img_mod_w,
                r->i8_ws[(size_t)L*QIMG_I8_PER_BLOCK+12], r->use_int8_smooth ? r->i8_sm[(size_t)L*QIMG_I8_PER_BLOCK+12] : NULL,
                d_t_silu0, blk.img_mod_b, 6 * dim, dim, 1);
            else op_wgemm_bf16(r, d_img_mod0, blk.img_mod_w, d_t_silu0, blk.img_mod_b, 6 * dim, dim, 1);
        }
        qimg_set_gemm_context(r, L, "txt_mod");
        if (r->use_int4) op_int4_linear(r, d_txt_mod, d_t_silu, &r->int4_mod[2*L+1], 1);
        else if (r->use_int8 && r->i8_ws) op_gemm_int8(r, d_txt_mod, blk.txt_mod_w,
            r->i8_ws[(size_t)L*QIMG_I8_PER_BLOCK+13], r->use_int8_smooth ? r->i8_sm[(size_t)L*QIMG_I8_PER_BLOCK+13] : NULL,
            d_t_silu, blk.txt_mod_b, 6 * dim, dim, 1);
        else op_wgemm_bf16(r, d_txt_mod, blk.txt_mod_w, d_t_silu, blk.txt_mod_b, 6 * dim, dim, 1);
        }

        /* Modulation offsets */
        #define MOD_OFF(base, idx) ((void *)((char *)(base) + (size_t)(idx) * dim * sizeof(float)))

        void *txt_sh1 = MOD_OFF(d_txt_mod, 0);
        void *txt_sc1 = MOD_OFF(d_txt_mod, 1);
        void *txt_g1  = MOD_OFF(d_txt_mod, 2);
        void *txt_sh2 = MOD_OFF(d_txt_mod, 3);
        void *txt_sc2 = MOD_OFF(d_txt_mod, 4);
        void *txt_g2  = MOD_OFF(d_txt_mod, 5);
        #undef MOD_OFF

        /* adaLN image → d_scratch1 */
        qimg_img_adaln(r, d_scratch1, d_img, d_img_mod, d_img_mod0, 0, n_img, n_cond, dim);
        /* adaLN text → d_scratch2 */
        op_adaln(r, d_scratch2, d_txt, txt_sh1, txt_sc1, n_txt, dim);

        /* Image QKV → offset into joint buffers at [n_txt:] */
        void *d_img_q = (char *)d_q + (size_t)n_txt * dim * sizeof(float);
        void *d_img_k = (char *)d_k + (size_t)n_txt * dim * sizeof(float);
        void *d_img_v = (char *)d_v + (size_t)n_txt * dim * sizeof(float);
        qimg_set_gemm_context(r, L, "img_q");
        op_proj(r, d_img_q, blk.attn_q_w, d_scratch1, blk.attn_q_b, dim, dim, n_img, L, 0);
        qimg_set_gemm_context(r, L, "img_k");
        op_proj(r, d_img_k, blk.attn_k_w, d_scratch1, blk.attn_k_b, dim, dim, n_img, L, 1);
        qimg_set_gemm_context(r, L, "img_v");
        op_proj(r, d_img_v, blk.attn_v_w, d_scratch1, blk.attn_v_b, dim, dim, n_img, L, 2);

        /* Text QKV → offset at [0:n_txt] */
        void *d_txt_q = d_q;
        void *d_txt_k = d_k;
        void *d_txt_v = d_v;
        qimg_set_gemm_context(r, L, "txt_q");
        op_proj(r, d_txt_q, blk.attn_add_q_w, d_scratch2, blk.attn_add_q_b, dim, dim, n_txt, L, 4);
        qimg_set_gemm_context(r, L, "txt_k");
        op_proj(r, d_txt_k, blk.attn_add_k_w, d_scratch2, blk.attn_add_k_b, dim, dim, n_txt, L, 5);
        qimg_set_gemm_context(r, L, "txt_v");
        op_proj(r, d_txt_v, blk.attn_add_v_w, d_scratch2, blk.attn_add_v_b, dim, dim, n_txt, L, 6);

        if (hd == 128 && qimg_fused_qkv_attn(r, d_attn_out, d_q, d_k, d_v, n_total, n_txt, nh, &blk,
                                             t_dim_rope, h_dim_rope, w_dim_rope, rope_theta) == 0) {
            /* norm + RoPE + pack + attention done in the fused path */
        } else {
        /* QK RMSNorm */
        op_rmsnorm_ph(r, d_img_q, blk.norm_q_w, n_img, nh, hd);
        op_rmsnorm_ph(r, d_img_k, blk.norm_k_w, n_img, nh, hd);
        op_rmsnorm_ph(r, d_txt_q, blk.norm_added_q_w, n_txt, nh, hd);
        op_rmsnorm_ph(r, d_txt_k, blk.norm_added_k_w, n_txt, nh, hd);

        /* RoPE */
        {
            void *rope2d_args[] = {&d_img_q, &d_img_k,
                                   &n_img, &nh, &hd, &hp_rope, &wp_rope,
                                   &t_dim_rope, &h_dim_rope, &w_dim_rope, &rope_theta};
            int txt_start = hp_rope > wp_rope ? hp_rope / 2 : wp_rope / 2;
            if (r->edit_n_seg > 0) {   /* multi-segment (edit) layout: exact diffusers QwenEmbedRope positions */
                void *pa[] = {&d_img_q, &d_img_k, &n_img, &nh, &hd, &r->d_edit_pos,
                              &t_dim_rope, &h_dim_rope, &w_dim_rope, &rope_theta};
                hipModuleLaunchKernel(r->fn_rope_pos, (unsigned)n_img, 1, 1, (unsigned)(hd / 2), 1, 1, 0, NULL, pa, NULL);
                txt_start = r->edit_txt_start;
            } else
            hipModuleLaunchKernel(r->fn_rope_2d, (unsigned)n_img, 1, 1,
                                  (unsigned)nh, 1, 1, 0, NULL, rope2d_args, NULL);

            void *rope1d_args[] = {&d_txt_q, &d_txt_k,
                                   &n_txt, &nh, &hd, &txt_start,
                                   &t_dim_rope, &h_dim_rope, &w_dim_rope, &rope_theta};
            hipModuleLaunchKernel(r->fn_rope_1d, (unsigned)n_txt, 1, 1,
                                  (unsigned)nh, 1, 1, 0, NULL, rope1d_args, NULL);
        }

        /* Joint attention */
        op_attn(r, d_attn_out, d_q, d_k, d_v, n_total, nh, hd);
        }

        /* Output projections */
        void *d_img_attn = (char *)d_attn_out + (size_t)n_txt * dim * sizeof(float);
        void *d_txt_attn = d_attn_out;
        qimg_set_gemm_context(r, L, "img_attn_out");
        op_proj(r, d_scratch1, blk.attn_out_w, d_img_attn, blk.attn_out_b, dim, dim, n_img, L, 3);
        qimg_set_gemm_context(r, L, "txt_attn_out");
        op_proj(r, d_scratch2, blk.attn_add_out_w, d_txt_attn, blk.attn_add_out_b, dim, dim, n_txt, L, 7);

        /* Gated residual */
        qimg_img_gated_add(r, d_img, d_scratch1, d_img_mod, d_img_mod0, 2, n_img, n_cond, dim);
        op_gated_add(r, d_txt, d_scratch2, txt_g1, n_txt, dim);

        /* MLP: Image (GELU) */
        qimg_img_adaln(r, d_scratch1, d_img, d_img_mod, d_img_mod0, 3, n_img, n_cond, dim);
        /* Image MLP in token chunks: the fc1 scratch is chunk*mlp_h instead of n_img*mlp_h (multi-reference
         * edit steps reach 16k+ tokens). fc2 writes back into the chunk's own rows of d_scratch1. */
        for (int c0 = 0; c0 < n_img; c0 += mlp_chunk) {
            int cn = n_img - c0 < mlp_chunk ? n_img - c0 : mlp_chunk;
            void *rows = (char *)d_scratch1 + (size_t)c0 * dim * sizeof(float);
            qimg_set_gemm_context(r, L, "img_mlp_fc1");
            r->pending_gelu = 1; r->gelu_fused = 0;
            op_proj(r, d_scratch3, blk.img_mlp_fc1_w, rows, blk.img_mlp_fc1_b, mlp_h, dim, cn, L, 8);
            r->pending_gelu = 0;
            if (!r->gelu_fused) op_gelu(r, d_scratch3, cn * mlp_h);
            qimg_set_gemm_context(r, L, "img_mlp_fc2");
            op_proj(r, rows, blk.img_mlp_fc2_w, d_scratch3, blk.img_mlp_fc2_b, dim, mlp_h, cn, L, 9);
        }
        qimg_img_gated_add(r, d_img, d_scratch1, d_img_mod, d_img_mod0, 5, n_img, n_cond, dim);

        /* MLP: Text (GELU) */
        op_adaln(r, d_scratch2, d_txt, txt_sh2, txt_sc2, n_txt, dim);
        qimg_set_gemm_context(r, L, "txt_mlp_fc1");
        r->pending_gelu = 1; r->gelu_fused = 0;
        op_proj(r, d_scratch3, blk.txt_mlp_fc1_w, d_scratch2, blk.txt_mlp_fc1_b, mlp_h, dim, n_txt, L, 10);
        r->pending_gelu = 0;
        if (!r->gelu_fused) op_gelu(r, d_scratch3, n_txt * mlp_h);
        qimg_set_gemm_context(r, L, "txt_mlp_fc2");
        op_proj(r, d_scratch2, blk.txt_mlp_fc2_w, d_scratch3, blk.txt_mlp_fc2_b, dim, mlp_h, n_txt, L, 11);
        op_gated_add(r, d_txt, d_scratch2, txt_g2, n_txt, dim);

        /* BF16 truncation (image only — text is tiny, not worth a separate launch) */
        op_bf16_trunc(r, d_img, n_img * dim);

        if (r->use_bf16w && L >= r->n_preloaded) hipEventRecord(r->stream_use_done[(L - r->n_preloaded) & 1], NULL);
        /* Free on-demand block weights (async — no sync needed, hipFree is ordered) */
        if (need_free) {
            void **ptrs = (void **)&blk;
            int np = sizeof(qimg_block_gpu) / sizeof(void *);
            for (int pi = 0; pi < np; pi++)
                if (ptrs[pi]) hipFree(ptrs[pi]);
        }
    }
    if (r->verbose) fprintf(stderr, "\n");
    if (r->use_bf16w && r->mem_stats_enabled && r->bf16_wait_n) {
        fprintf(stderr, "hip_qimg: BF16 stream stalls this step: %.1f ms over %d streamed blocks\n", r->bf16_wait_ms, r->bf16_wait_n);
        r->bf16_wait_ms = 0; r->bf16_wait_n = 0;
    }

    /* Free pre-allocated modulation buffers */
    hipFree(d_t_silu); hipFree(d_img_mod); hipFree(d_txt_mod);

    /* 5. Final output: adaLN → proj_out */
    {
        void *d_t_silu = NULL;
        hipMalloc(&d_t_silu, (size_t)dim * sizeof(float));
        hipMemcpy(d_t_silu, d_t_emb, (size_t)dim * sizeof(float), hipMemcpyDeviceToDevice);
        op_silu(r, d_t_silu, dim);
        void *d_final_mod = NULL;
        hipMalloc(&d_final_mod, (size_t)2 * dim * sizeof(float));
        qimg_set_gemm_context(r, -1, "norm_out_mod");
        op_wgemm_bf16_auto(r, r->is_fp8_norm_out, d_final_mod,
                           r->d_norm_out_w, d_t_silu, r->d_norm_out_b,
                           2 * dim, dim, 1);
        hipFree(d_t_silu);

        void *f_scale = d_final_mod;
        void *f_shift = (char *)d_final_mod + (size_t)dim * sizeof(float);
        op_adaln(r, d_scratch1, d_img, f_shift, f_scale, n_img, dim);
        hipFree(d_final_mod);

        void *d_out = NULL;
        hipMalloc(&d_out, (size_t)n_img * in_ch * sizeof(float));
        qimg_set_gemm_context(r, -1, "proj_out");
        op_wgemm_bf16_auto(r, r->is_fp8_proj_out, d_out,
                           r->d_proj_out_w, d_scratch1, r->d_proj_out_b,
                           in_ch, dim, n_img);

        hipDeviceSynchronize();
        hipMemcpy(out, d_out, (size_t)n_img * in_ch * sizeof(float), hipMemcpyDeviceToHost);
        hipFree(d_out);
    }

    if (qimg_stats) {
        hipEventRecord(qimg_e1, NULL); hipEventSynchronize(qimg_e1);
        float total_ms = 0; hipEventElapsedTime(&total_ms, qimg_e0, qimg_e1);
        for (int i = 0; i < qimg_nw; i++) { float ms = 0; hipEventElapsedTime(&ms, qimg_w0[i], qimg_w1[i]); qimg_copy_wait_ms += ms; }
        fprintf(stderr, "hip_qimg: step %.1f ms, exposed stream-copy wait %.1f ms over %d blocks (no per-block host sync)\n",
                total_ms, qimg_copy_wait_ms, qimg_nw);
        hipEventDestroy(qimg_e0); hipEventDestroy(qimg_e1);
        for (int b = 0; b < r->n_blocks - r->n_preloaded; b++) { hipEventDestroy(qimg_w0[b]); hipEventDestroy(qimg_w1[b]); }
        free(qimg_w0); free(qimg_w1);
    }
    /* Cleanup */
    if (r->step_error) fprintf(stderr, "hip_qimg: DiT step failed (tiled int4 scratch out of memory)\n");
    hipFree(d_img); hipFree(d_txt); hipFree(d_t_emb); hipFree(d_t_emb0); hipFree(d_img_mod0); hipFree(d_t_silu0);
    hipFree(d_scratch1); hipFree(d_scratch2); hipFree(d_scratch3);
    hipFree(d_q); hipFree(d_k); hipFree(d_v); hipFree(d_attn_out);

    return r->step_error ? -1 : 0;
}


/* ---- VAE decode on GPU ---- */

/* Env-gated per-stage VAE dump for layer-by-layer comparison vs the CUDA fp8
 * reference. When QIMG_VAE_DUMP_PREFIX is set, each decode stage's current
 * activation d_x is copied D->H and written as raw little-endian f32 [c,h,w]
 * (C-contiguous, channel-major) to "<prefix>_<name>.bin" — matching the layout
 * of the CUDA cuda_vae_*.npy dumps. No effect when the env var is unset. */
static void qimg_vae_dump(const char *prefix, const char *name,
                          void *d_buf, int c, int h, int w) {
    if (!prefix || !d_buf) return;
    size_t n = (size_t)c * h * w;
    float *host = (float *)malloc(n * sizeof(float));
    if (!host) return;
    hipDeviceSynchronize();
    hipMemcpy(host, d_buf, n * sizeof(float), hipMemcpyDeviceToHost);
    char path[1024];
    snprintf(path, sizeof(path), "%s_%s.bin", prefix, name);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(host, sizeof(float), n, f);
        fclose(f);
        fprintf(stderr, "  [vae-dump] %s [%d,%d,%d]\n", path, c, h, w);
    } else {
        fprintf(stderr, "  [vae-dump] failed to open %s\n", path);
    }
    free(host);
}

int hip_qimg_vae_decode(hip_qimg_runner *r,
                        const float *latent, int lat_h, int lat_w,
                        float *out_rgb) {
    st_context *st = (st_context *)r->vae_st;
    if (!st) { fprintf(stderr, "hip_qimg: VAE not loaded\n"); return -1; }
    const char *vae_dump_prefix = getenv("QIMG_VAE_DUMP_PREFIX");

    /* Free DiT weights to make room for the VAE. INT4 keeps ~14 GB resident with
     * no streaming, so it must be freed here or every VAE hipMalloc fails (OOM ->
     * gray output). hip_qimg_unload_dit frees int4_linears/int4_mod + scratch +
     * gpu_blocks; for the fp8 path (no int4) fall back to the block-only free. */
    if (r->int4_linears || r->int4_mod) {
        hip_qimg_unload_dit(r);
    } else if (r->gpu_blocks) {
        for (int i = 0; i < r->n_preloaded; i++)
            qimg_free_block(&r->gpu_blocks[i]);
        r->n_preloaded = 0;
    }
    hipDeviceSynchronize();

    int h = lat_h, w = lat_w, c = 16;
    fprintf(stderr, "hip_qimg_vae: decoding [%d, %d, %d] on GPU\n", c, h, w);

    /* Upload latent */
    void *d_x = NULL;
    hipMalloc(&d_x, (size_t)c * h * w * sizeof(float));
    hipMemcpy(d_x, latent, (size_t)c * h * w * sizeof(float), hipMemcpyHostToDevice);

    /* post_quant_conv */
    void *d_pqc_w = qimg_st_upload_f32(st, "conv2.weight");
    void *d_pqc_b = qimg_st_upload_f32(st, "conv2.bias");
    if (d_pqc_w) {
        void *d_tmp = NULL; hipMalloc(&d_tmp, (size_t)c*h*w*sizeof(float));
        vae_op_conv2d(r, d_tmp, d_x, d_pqc_w, d_pqc_b, c, h, w, c, 1, 1, 0);
        hipFree(d_x); d_x = d_tmp;
        hipFree(d_pqc_w); hipFree(d_pqc_b);
    }
    qimg_vae_dump(vae_dump_prefix, "post_quant", d_x, c, h, w);

    /* decoder.conv1: 16→384, 3×3 */
    int co_c1, ci_c1;
    void *d_c1_w = qimg_upload_conv3d(st, "decoder.conv1.weight", &co_c1, &ci_c1);
    void *d_c1_b = qimg_st_upload_f32(st, "decoder.conv1.bias");
    c = co_c1;
    {
        void *d_tmp = NULL; hipMalloc(&d_tmp, (size_t)c*h*w*sizeof(float));
        vae_op_conv2d(r, d_tmp, d_x, d_c1_w, d_c1_b, ci_c1, h, w, c, 3, 3, 0);
        hipFree(d_x); d_x = d_tmp;
        hipFree(d_c1_w); hipFree(d_c1_b);
    }
    fprintf(stderr, "  after conv1: [%d, %d, %d]\n", c, h, w);
    qimg_vae_dump(vae_dump_prefix, "conv1", d_x, c, h, w);

    /* Load resblock weights helper macro */
    #define LOAD_RB_NAMED(pfx_str, n1, c1w, c1b, n2, c2w, c2b, scw, scb) \
        void *n1, *c1w, *c1b, *n2, *c2w, *c2b, *scw = NULL, *scb = NULL; \
        { char _nm[256]; \
          snprintf(_nm, sizeof(_nm), "%s.residual.0.gamma", pfx_str); n1 = qimg_st_upload_f32(st, _nm); \
          snprintf(_nm, sizeof(_nm), "%s.residual.2.weight", pfx_str); { int _co, _ci; c1w = qimg_upload_conv3d(st, _nm, &_co, &_ci); } \
          snprintf(_nm, sizeof(_nm), "%s.residual.2.bias", pfx_str); c1b = qimg_st_upload_f32(st, _nm); \
          snprintf(_nm, sizeof(_nm), "%s.residual.3.gamma", pfx_str); n2 = qimg_st_upload_f32(st, _nm); \
          snprintf(_nm, sizeof(_nm), "%s.residual.6.weight", pfx_str); { int _co2, _ci2; c2w = qimg_upload_conv3d(st, _nm, &_co2, &_ci2); } \
          snprintf(_nm, sizeof(_nm), "%s.residual.6.bias", pfx_str); c2b = qimg_st_upload_f32(st, _nm); \
          snprintf(_nm, sizeof(_nm), "%s.shortcut.weight", pfx_str); \
          if (safetensors_find(st, _nm) >= 0) { scw = qimg_st_upload_f32(st, _nm); \
            snprintf(_nm, sizeof(_nm), "%s.shortcut.bias", pfx_str); scb = qimg_st_upload_f32(st, _nm); } }

    /* mid.0 */
    { LOAD_RB_NAMED("decoder.middle.0", n1, c1w, c1b, n2, c2w, c2b, scw, scb);
      void *d_tmp = vae_resblock_gpu(r, d_x, n1, c1w, c1b, n2, c2w, c2b, scw, scb, c, c, h, w);
      hipFree(d_x); d_x = d_tmp;
      hipFree(n1); hipFree(c1w); hipFree(c1b); hipFree(n2); hipFree(c2w); hipFree(c2b);
      if (scw) { hipFree(scw); } if (scb) { hipFree(scb); } }
    qimg_vae_dump(vae_dump_prefix, "middle_0", d_x, c, h, w);

    /* Middle attention: CPU fallback for spatial self-attention */
    {
        hipDeviceSynchronize();
        struct timespec _t0; clock_gettime(CLOCK_MONOTONIC, &_t0);
        int spatial = h * w;
        void *d_gn_g = qimg_st_upload_f32(st, "decoder.middle.1.norm.gamma");
        void *d_qkv_w = qimg_st_upload_f32(st, "decoder.middle.1.to_qkv.weight");
        void *d_qkv_b = qimg_st_upload_f32(st, "decoder.middle.1.to_qkv.bias");
        void *d_proj_w = qimg_st_upload_f32(st, "decoder.middle.1.proj.weight");
        void *d_proj_b = qimg_st_upload_f32(st, "decoder.middle.1.proj.bias");

        void *d_normed = NULL; hipMalloc(&d_normed, (size_t)c*spatial*sizeof(float));
        vae_op_gn(r, d_normed, d_x, d_gn_g, c, spatial);
        hipFree(d_gn_g);

        void *d_qkv = NULL; hipMalloc(&d_qkv, (size_t)3*c*spatial*sizeof(float));
        vae_op_conv2d(r, d_qkv, d_normed, d_qkv_w, d_qkv_b, c, h, w, 3*c, 1, 1, 0);
        hipFree(d_normed); hipFree(d_qkv_w); hipFree(d_qkv_b);

        /* GPU spatial self-attention: vae_self_attn_f32 reads QKV laid out as
         * [3*c, spatial], writes [c, spatial]. Single head, head_dim=c=384. */
        void *d_attn_chw = NULL; hipMalloc(&d_attn_chw, (size_t)c*spatial*sizeof(float));
        if (r->fn_vae_self_attn_qb && (c % 32) == 0) {
            int QB = 8, BKV = 16;
            size_t smem = (size_t)2 * BKV * c * sizeof(float);
            unsigned grid = (unsigned)((spatial + QB - 1) / QB);
            void *args[] = {&d_attn_chw, &d_qkv, &spatial, &c};
            hipModuleLaunchKernel(r->fn_vae_self_attn_qb,
                                  grid, 1, 1, (unsigned)(QB*32), 1, 1,
                                  smem, NULL, args, NULL);
        } else if (r->fn_vae_self_attn && (c % 32) == 0) {
            int BKV = 8;
            size_t smem = (size_t)2 * BKV * c * sizeof(float);
            void *args[] = {&d_attn_chw, &d_qkv, &spatial, &c};
            hipModuleLaunchKernel(r->fn_vae_self_attn,
                                  (unsigned)spatial, 1, 1, 32, 1, 1,
                                  smem, NULL, args, NULL);
        } else {
            /* Fallback: CPU attention (legacy) */
            float *h_qkv = (float *)malloc((size_t)3 * c * spatial * sizeof(float));
            hipMemcpy(h_qkv, d_qkv, (size_t)3 * c * spatial * sizeof(float), hipMemcpyDeviceToHost);
            float *h_attn_chw = (float *)malloc((size_t)c * spatial * sizeof(float));
            float scale_at = 1.0f / sqrtf((float)c);
            for (int i = 0; i < spatial; i++) {
                float mx = -1e30f;
                for (int j = 0; j < spatial; j++) {
                    float dot = 0;
                    for (int d = 0; d < c; d++) dot += h_qkv[d*spatial+i] * h_qkv[(c+d)*spatial+j];
                    dot *= scale_at;
                    if (dot > mx) mx = dot;
                }
                float esum = 0;
                float *o_row = (float *)alloca((size_t)c * sizeof(float));
                memset(o_row, 0, (size_t)c * sizeof(float));
                for (int j = 0; j < spatial; j++) {
                    float dot = 0;
                    for (int d = 0; d < c; d++) dot += h_qkv[d*spatial+i] * h_qkv[(c+d)*spatial+j];
                    float w_at = expf(dot * scale_at - mx);
                    esum += w_at;
                    for (int d = 0; d < c; d++) o_row[d] += w_at * h_qkv[(2*c+d)*spatial+j];
                }
                float inv = 1.0f / esum;
                for (int d = 0; d < c; d++) h_attn_chw[d*spatial+i] = o_row[d] * inv;
            }
            free(h_qkv);
            hipMemcpy(d_attn_chw, h_attn_chw, (size_t)c*spatial*sizeof(float), hipMemcpyHostToDevice);
            free(h_attn_chw);
        }
        hipFree(d_qkv);

        void *d_proj_out_v = NULL; hipMalloc(&d_proj_out_v, (size_t)c*spatial*sizeof(float));
        vae_op_conv2d(r, d_proj_out_v, d_attn_chw, d_proj_w, d_proj_b, c, h, w, c, 1, 1, 0);
        hipFree(d_attn_chw); hipFree(d_proj_w); hipFree(d_proj_b);

        /* Residual: d_x += d_proj_out_v */
        {
            int n = c * spatial;
            float dt_one = 1.0f;
            void *ea[] = {&d_x, &d_proj_out_v, &dt_one, &n};
            hipModuleLaunchKernel(r->fn_euler_step, (unsigned)((n+255)/256), 1, 1,
                                  256, 1, 1, 0, NULL, ea, NULL);
        }
        hipFree(d_proj_out_v);
        hipDeviceSynchronize();
        struct timespec _t1; clock_gettime(CLOCK_MONOTONIC, &_t1);
        double _ms = (_t1.tv_sec-_t0.tv_sec)*1e3 + (_t1.tv_nsec-_t0.tv_nsec)/1e6;
        fprintf(stderr, "  vae middle attention: %.0f ms (spatial=%d, c=%d)\n", _ms, h*w, c);
    }
    qimg_vae_dump(vae_dump_prefix, "middle_1", d_x, c, h, w);

    /* mid.2 */
    { LOAD_RB_NAMED("decoder.middle.2", n1, c1w, c1b, n2, c2w, c2b, scw, scb);
      void *d_tmp = vae_resblock_gpu(r, d_x, n1, c1w, c1b, n2, c2w, c2b, scw, scb, c, c, h, w);
      hipFree(d_x); d_x = d_tmp;
      hipFree(n1); hipFree(c1w); hipFree(c1b); hipFree(n2); hipFree(c2w); hipFree(c2b);
      if (scw) { hipFree(scw); } if (scb) { hipFree(scb); } }
    fprintf(stderr, "  after middle: [%d, %d, %d]\n", c, h, w);
    qimg_vae_dump(vae_dump_prefix, "middle_2", d_x, c, h, w);

    /* Upsample blocks 0-14 */
    for (int i = 0; i < 15; i++) {
        char pfx[128];
        snprintf(pfx, sizeof(pfx), "decoder.upsamples.%d.residual.2.weight", i);
        if (safetensors_find(st, pfx) >= 0) {
            char rb_pfx[128];
            snprintf(rb_pfx, sizeof(rb_pfx), "decoder.upsamples.%d", i);
            LOAD_RB_NAMED(rb_pfx, n1, c1w, c1b, n2, c2w, c2b, scw, scb);
            snprintf(pfx, sizeof(pfx), "decoder.upsamples.%d.residual.2.weight", i);
            int _idx = safetensors_find(st, pfx);
            int new_co = (int)safetensors_shape(st, _idx)[0];
            int old_ci = c;
            void *d_tmp = vae_resblock_gpu(r, d_x, n1, c1w, c1b, n2, c2w, c2b,
                                           scw, scb, old_ci, new_co, h, w);
            hipFree(d_x); d_x = d_tmp;
            c = new_co;
            hipFree(n1); hipFree(c1w); hipFree(c1b);
            hipFree(n2); hipFree(c2w); hipFree(c2b);
            if (scw) { hipFree(scw); } if (scb) { hipFree(scb); }
        }

        snprintf(pfx, sizeof(pfx), "decoder.upsamples.%d.resample.1.weight", i);
        if (safetensors_find(st, pfx) >= 0) {
            void *rs_w = qimg_st_upload_f32(st, pfx);
            snprintf(pfx, sizeof(pfx), "decoder.upsamples.%d.resample.1.bias", i);
            void *rs_b = qimg_st_upload_f32(st, pfx);
            void *d_up = vae_op_upsample(r, d_x, c, h, w);
            h *= 2; w *= 2;
            snprintf(pfx, sizeof(pfx), "decoder.upsamples.%d.resample.1.weight", i);
            int rs_idx = safetensors_find(st, pfx);
            int new_c = (int)safetensors_shape(st, rs_idx)[0];
            void *d_tmp = NULL; hipMalloc(&d_tmp, (size_t)new_c*h*w*sizeof(float));
            vae_op_conv2d(r, d_tmp, d_up, rs_w, rs_b, c, h, w, new_c, 3, 3, 0);
            hipFree(d_up); hipFree(d_x);
            hipFree(rs_w); hipFree(rs_b);
            d_x = d_tmp; c = new_c;
            fprintf(stderr, "  upsample %d: [%d, %d, %d]\n", i, c, h, w);
        }
        if (vae_dump_prefix) {
            char nm[32]; snprintf(nm, sizeof(nm), "upsample_%d", i);
            qimg_vae_dump(vae_dump_prefix, nm, d_x, c, h, w);
        }
    }
    #undef LOAD_RB_NAMED

    /* Head: GroupNorm → SiLU → Conv(96→3) */
    {
        void *d_gn = qimg_st_upload_f32(st, "decoder.head.0.gamma");
        int spatial = h * w;
        void *d_tmp = NULL; hipMalloc(&d_tmp, (size_t)c*spatial*sizeof(float));
        vae_op_gn(r, d_tmp, d_x, d_gn, c, spatial);
        vae_op_silu(r, d_tmp, c * spatial);
        hipFree(d_gn);

        int head_co, head_ci;
        void *d_hw = qimg_upload_conv3d(st, "decoder.head.2.weight", &head_co, &head_ci);
        void *d_hb = qimg_st_upload_f32(st, "decoder.head.2.bias");
        void *d_rgb = NULL; hipMalloc(&d_rgb, (size_t)3*spatial*sizeof(float));
        vae_op_conv2d(r, d_rgb, d_tmp, d_hw, d_hb, c, h, w, 3, 3, 3, 0);
        hipFree(d_tmp); hipFree(d_x); hipFree(d_hw); hipFree(d_hb);
        d_x = d_rgb;
        c = 3;
    }

    hipDeviceSynchronize();
    hipMemcpy(out_rgb, d_x, (size_t)3 * h * w * sizeof(float), hipMemcpyDeviceToHost);
    hipFree(d_x);

    fprintf(stderr, "hip_qimg_vae: decode complete [%d, %d, %d]\n", c, h, w);
    return 0;
}
