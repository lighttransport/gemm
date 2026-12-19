/*
 * hip_longcat_runner.c - LongCat-Image(-Edit) DiT on RDNA4 (gfx1201) without PyTorch.
 *
 * FLUX.1 layout: 10 double-stream + 20 single-stream blocks, dim 3072, 24x128 heads.
 *  - Block linears are 8-bit and VRAM-resident: INT8 W8A8 + SmoothQuant, or FP8 e4m3 W8A8 (per-row act
 *    scale, per-channel weight scale). Kernels are reused from rdna4/qimg (HIPRTC).
 *  - Modulation vectors depend only on the timestep, so the host passes them in (longcat_host.py). The
 *    1.7B-parameter modulation linears never reach the GPU.
 *  - LoRA adapters (PEFT A/B, or the MARCUS batched "align" set) stay bf16 in slots and run as a
 *    side branch: Y += (X A^T) (s B)^T.
 *  - A batch of B elements shares one joint attention over all B*(txt+img) tokens. For B=1 that is the
 *    stock processor; for B>1 it is MARCUS's CrossIntrinsicAttnProcessor (non-decoupled), where every
 *    query attends to every element's keys.
 *
 * SPDX-License-Identifier: MIT
 */
#include "../../common/safetensors.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include "../rocew.h"
#include "../hip_kernels_common.h"
#include "../qimg/hip_qimg_kernels.h"
#include "../qimg/qimg_fa16.inc"
#define HIP_RUNNER_COMMON_IMPLEMENTATION
#include "../hip_runner_common.h"
#include "hip_longcat_runner.h"

#define DIM 3072
#define NH 24
#define HD 128
#define FF 12288
#define NDBL 10
#define NSGL 20
#define MAX_SLOTS 16

/* per-block linear ids */
enum { D_Q, D_K, D_V, D_O, D_AQ, D_AK, D_AV, D_AO, D_FF0, D_FF2, D_CF0, D_CF2, D_N };
enum { S_Q, S_K, S_V, S_MLP, S_OUT, S_N };
static const char *const dbl_name[D_N] = {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
    "ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj", "ff_context.net.2"};
static const char *const sgl_name[S_N] = {"attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp", "proj_out"};

typedef struct {
    void *w;          /* int8 or fp8 bytes [n_out, n_in] */
    float *wscale;    /* [n_out] */
    float *smooth;    /* [n_in] or NULL */
    float *bias;      /* [n_out] f32 */
    int n_out, n_in, fmt;  /* fmt: 1 int8, 2 fp8, 3 bf16 */
    unsigned short *la[MAX_SLOTS], *lb[MAX_SLOTS];  /* LoRA A [r, n_in] bf16; B*scale [n_out, r] bf16 */
    signed char *laq[MAX_SLOTS]; float *las[MAX_SLOTS];  /* INT8 path: (A*smooth) per-row int8 + row scales */
    int lr[MAX_SLOTS];
} lc_lin;

typedef struct { void *w; float *b; int n_out, n_in; } lc_dense;  /* bf16 weight, f32 bias */

struct longcat_runner {
    int dev, verbose, fmt;  /* fmt: 1 = int8, 2 = fp8, 3 = bf16 */
    hipModule_t mod, mod_fa, mod_lc;
    int act_bf16;  /* fp8 weights: 1 = BF16 activations (weight-only), 0 = FP8 activations (W8A8) */
    hipFunction_t f_pack_hnd, f_i8_epi, f_i8_epi_lora; void *blt_lib; int (*blt)(int *, const void *, const void *, int, int, int, void *); void *sage_lib; int (*sage)(float *, const void *, void *, const void *, int, int, int, int, int, void *);
    hipFunction_t f_fa_vt, f_fa_dbvt, f_fp8w_bf16a, f_rope_half, f_attn, f_silu_mul, f_gelu_erf, f_add, f_rmsnorm;
    struct lc_te *te;
    hipFunction_t f_quant_i8, f_w8a8_pgr2, f_w8a8_wmma, f_quant_fp8, f_fp8_pgr2, f_bf16w, f_adaln, f_rms, f_gelu,
                  f_gadd, f_bias, f_fa, f_fa_pack, f_rope, f_scale_bias, f_cat2, f_add_rows;
    lc_lin dbl[NDBL][D_N], sgl[NSGL][S_N];
    float *nq[NDBL], *nk[NDBL], *naq[NDBL], *nak[NDBL], *snq[NSGL], *snk[NSGL];  /* qk rmsnorm weights f32 [128] */
    lc_dense x_emb, ctx_emb, proj_out;
    /* scratch */
    void *xq; size_t xq_cap; float *xs; size_t xs_cap; float *lt; size_t lt_cap;
    void *fa_buf; size_t fa_cap;
};

static const char lc_kernels[] =
"typedef unsigned short u16;\n"
"extern \"C\" {\n"
/* Y[m,n] = Y[m,n]*ws[n] + b[n] */
"__global__ void lc_scale_bias(float *Y, const float *ws, const float *b, int M, int N) {\n"
"  long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= (long)M*N) return; int n = (int)(i % N);\n"
"  float v = Y[i]*ws[n]; if (b) v += b[n]; Y[i] = v; }\n"
/* interleaved-pair RoPE on q and k rows [M, H*128], cos/sin [M,128] */
"__global__ void lc_rope(float *q, float *k, const float *c, const float *s, int M, int H) {\n"
"  long i = (long)blockIdx.x*blockDim.x + threadIdx.x; long np = (long)M*H*64; if (i >= np) return;\n"
"  int p = (int)(i % 64); long th = i / 64; int t = (int)(th / H); long off = th*128 + 2*p;\n"
"  float cc = c[(long)t*128+2*p], ss = s[(long)t*128+2*p];\n"
"  float a = q[off], b = q[off+1]; q[off] = a*cc - b*ss; q[off+1] = b*cc + a*ss;\n"
"  a = k[off]; b = k[off+1]; k[off] = a*cc - b*ss; k[off+1] = b*cc + a*ss; }\n"
/* dst[m, 0:Da] = a[m,:], dst[m, Da:Da+Db] = b[m,:] */
"__global__ void lc_cat2(float *dst, const float *a, const float *b, int M, int Da, int Db) {\n"
"  long i = (long)blockIdx.x*blockDim.x + threadIdx.x; int W = Da+Db; if (i >= (long)M*W) return;\n"
"  int m = (int)(i / W), c = (int)(i % W); dst[i] = c < Da ? a[(long)m*Da+c] : b[(long)m*Db+c-Da]; }\n"
/* rotate_half RoPE on rows [M, H*hd] (row stride ld floats); cos/sin [M, hd] */
"__global__ void lc_rope_half(float *x, const float *c, const float *s, int M, int H, int hd, int ld) {\n"
"  long i = (long)blockIdx.x*blockDim.x + threadIdx.x; int h2 = hd/2; if (i >= (long)M*H*h2) return;\n"
"  int p = (int)(i % h2); long th = i / h2; int h = (int)(th % H); int t = (int)(th / H);\n"
"  float *v = x + (long)t*ld + h*hd; float a = v[p], b = v[p+h2];\n"
"  float cc = c[(long)t*hd+p], ss = s[(long)t*hd+p], cc2 = c[(long)t*hd+p+h2], ss2 = s[(long)t*hd+p+h2];\n"
"  v[p] = a*cc - b*ss; v[p+h2] = b*cc2 + a*ss2; }\n"
/* masked attention, one wave32 per (query, head); GQA via kv head = h / (H/Hkv).
 * key j visible iff (!causal || j <= i) && (!kvalid || kvalid[j]) && (!win || win[j] == win[i]). hd <= 128. */
"__global__ void lc_attn(float *O, const float *Q, const float *K, const float *V, int N, int H, int Hkv, int hd,\n"
"                        int ldq, int ldkv, int ldo, float scale, int causal, const int *kvalid, const int *win) {\n"
"  int i = blockIdx.x, h = blockIdx.y, lane = threadIdx.x; int kh = h / (H / Hkv);\n"
"  const float *q = Q + (long)i*ldq + h*hd; float qr[4], acc[4]; int nd = 0;\n"
"  for (int d = lane; d < hd; d += 32) { qr[nd] = q[d]*scale; acc[nd] = 0.f; nd++; }\n"
"  float m = -1e30f, l = 0.f; int jend = causal ? i+1 : N; int wi = win ? win[i] : 0;\n"
"  for (int j = 0; j < jend; j++) {\n"
"    if (kvalid && !kvalid[j]) continue; if (win && win[j] != wi) continue;\n"
"    const float *k = K + (long)j*ldkv + kh*hd; float p = 0.f; int t = 0;\n"
"    for (int d = lane; d < hd; d += 32) p += qr[t++]*k[d];\n"
"    for (int o = 16; o > 0; o >>= 1) p += __shfl_xor(p, o, 32);\n"
"    float mn = fmaxf(m, p), cs = __expf(m - mn), e = __expf(p - mn); l = l*cs + e; m = mn;\n"
"    const float *v = V + (long)j*ldkv + kh*hd; t = 0;\n"
"    for (int d = lane; d < hd; d += 32) { acc[t] = acc[t]*cs + e*v[d]; t++; } }\n"
"  float inv = l > 0.f ? 1.f/l : 0.f; float *o = O + (long)i*ldo + h*hd; int t = 0;\n"
"  for (int d = lane; d < hd; d += 32) o[d] = acc[t++]*inv; }\n"
/* f32 token-major q/k/v [N, H*128] -> bf16 (RNE) head-major: Qh [H][Np][128] (rows >= N zero), Kh/Vh [H][N][128] */
"__global__ void lc_pack_hnd(unsigned short *Qh, unsigned short *Kh, unsigned short *Vh, const float *q, const float *k,\n"
"                            const float *v, int N, int Np, int H) {\n"
"  long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= (long)Np*H*128) return;\n"
"  int d = (int)(i % 128); long t2 = i / 128; int t = (int)(t2 % Np); int h = (int)(t2 / Np);\n"
"  long src = (long)t*H*128 + h*128 + d;\n"
"  #define RNE(f) ((unsigned short)((__float_as_uint(f) + 0x7FFFu + ((__float_as_uint(f) >> 16) & 1u)) >> 16))\n"
"  Qh[i] = t < N ? RNE(q[src]) : 0;\n"
"  if (t < N) { long o = ((long)h*N + t)*128 + d; Kh[o] = RNE(k[src]); Vh[o] = RNE(v[src]); } }\n"
/* W8A8 dequant on the int32 GEMM output (in place): Y = acc * xs[m] * ws[n] + b[n] */
"__global__ void lc_i8_epi(float *Y, const float *xs, const float *ws, const float *b, int M, int N) {\n"
"  long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= (long)M*N) return; int n = (int)(i % N); int m = (int)(i / N);\n"
"  float v = (float)((const int *)Y)[i]*xs[m]*ws[n]; if (b) v += b[n]; Y[i] = v; }\n"
/* W8A8 dequant + fused rank-32 LoRA up-projection (in place on the int32 GEMM output):
 * Y[m,n] = acc[m,n]*xs[m]*ws[n] + b[n] + sum_j (T[m,j]*xs[m]*as[j]) * B[n,j]
 * T = int32 xq . aq^T [M, 32]; B bf16 [N, 32] (already * LoRA scale). Tile 16 rows x 128 cols, 256 threads. */
"__global__ void lc_i8_epi_lora(float *Y, const float *xs, const float *ws, const float *b, const int *T,\n"
"                               const float *as, const unsigned short *B, int M, int N) {\n"
"  __shared__ float tf[16][33];\n"
"  int m0 = blockIdx.y*16, c = blockIdx.x*128 + (threadIdx.x & 127), rg = threadIdx.x >> 7;\n"
"  for (int i = threadIdx.x; i < 16*32; i += 256) { int mm = m0 + i/32, j = i%32;\n"
"    tf[i/32][j] = mm < M ? (float)T[(long)mm*32 + j]*xs[mm]*as[j] : 0.f; }\n"
"  __syncthreads(); if (c >= N) return;\n"
"  float bb[32]; const unsigned short *br = B + (long)c*32;\n"
"  #pragma unroll\n"
"  for (int j = 0; j < 32; j++) bb[j] = __uint_as_float(((unsigned)br[j]) << 16);\n"
"  float wsc = ws[c], bias = b ? b[c] : 0.f;\n"
"  for (int k = 0; k < 8; k++) { int mi = rg*8 + k, m = m0 + mi; if (m >= M) break;\n"
"    long i = (long)m*N + c; float v = (float)((const int *)Y)[i]*xs[m]*wsc + bias;\n"
"    #pragma unroll\n"
"    for (int j = 0; j < 32; j++) v += tf[mi][j]*bb[j];\n"
"    Y[i] = v; } }\n"
"__global__ void lc_silu_mul(float *g, const float *u, long n) { long i = (long)blockIdx.x*blockDim.x + threadIdx.x;\n"
"  if (i < n) { float a = g[i]; g[i] = a/(1.f+__expf(-a))*u[i]; } }\n"
"__global__ void lc_gelu_erf(float *x, long n) { long i = (long)blockIdx.x*blockDim.x + threadIdx.x;\n"
"  if (i < n) { float a = x[i]; x[i] = 0.5f*a*(1.f+erff(a*0.70710678f)); } }\n"
"__global__ void lc_add(float *x, const float *y, long n) { long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i < n) x[i] += y[i]; }\n"
/* out[r,:] = x[r,:] * rsqrt(mean(x^2)+eps) * w ; one 256-thread block per row */
"__global__ void lc_rmsnorm(float *out, const float *x, const float *w, int D, float eps) {\n"
"  __shared__ float sh[256]; const float *xr = x + (long)blockIdx.x*D; float *orow = out + (long)blockIdx.x*D; float ss = 0.f;\n"
"  for (int d = threadIdx.x; d < D; d += 256) ss += xr[d]*xr[d]; sh[threadIdx.x] = ss; __syncthreads();\n"
"  for (int o = 128; o > 0; o >>= 1) { if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x+o]; __syncthreads(); }\n"
"  float inv = rsqrtf(sh[0]/D + eps); for (int d = threadIdx.x; d < D; d += 256) orow[d] = xr[d]*inv*w[d]; }\n"
"}\n";

/* ------------------------------------------------------------------ helpers */
#include <time.h>
static int g_prof = -1; static double g_pt[8]; static const char *g_pn[8] = {"lin", "lora", "attn", "norm/ew", "dense", "alloc/upload", "quant", "other"};
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }
static double g_t0;
static void pb(void) { if (g_prof < 0) g_prof = getenv("LONGCAT_PROFILE") != NULL; if (g_prof) { hipDeviceSynchronize(); g_t0 = now_s(); } }
static void pe(int c) { if (g_prof) { hipDeviceSynchronize(); g_pt[c] += now_s() - g_t0; } }

static float bf16f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static void *up(const void *h, size_t n) { void *d = NULL; if (hipMalloc(&d, n) != hipSuccess) return NULL; hipMemcpy(d, h, n, hipMemcpyHostToDevice); return d; }

static float *up_f32_from(st_context *st, int i) {  /* any of BF16/F32 -> device f32 */
    size_t n = safetensors_nbytes(st, i); const char *dt = safetensors_dtype(st, i); void *src = safetensors_data(st, i);
    if (!strcmp(dt, "F32")) return (float *)up(src, n);
    size_t ne = n/2; float *h = malloc(ne*4); const uint16_t *s = src;
    for (size_t k = 0; k < ne; k++) h[k] = bf16f(s[k]);
    float *d = up(h, ne*4); free(h); return d;
}

static int need(st_context *st, const char *k) { int i = safetensors_find(st, k); if (i < 0) fprintf(stderr, "longcat: missing %s\n", k); return i; }

static void ensure(void **p, size_t *cap, size_t n) { if (n > *cap) { if (*p) { hipDeviceSynchronize(); hipFree(*p); } hipMalloc(p, n); *cap = n; } }

#define L1(f, grid, blk, ...) do { void *a_[] = {__VA_ARGS__}; hipModuleLaunchKernel(f, (unsigned)(grid), 1, 1, blk, 1, 1, 0, NULL, a_, NULL); } while (0)

/* Y[n_tok, n_out] = X @ W^T + b + sum LoRA(slot) */
static void lin(longcat_runner *r, float *Y, const float *X, lc_lin *L, int n_tok, int slot) {
    int n_out = L->n_out, n_in = L->n_in;
    pb();
    int M_pad = (n_tok + 127) / 128 * 128;
    if (L->fmt == 3) {  /* bf16 weights x bf16 activations, f32 accumulate */
        int zero = 0;
        void *ga[] = {&Y, &L->w, &X, &n_out, &n_in, &n_tok, &zero};
        hipModuleLaunchKernel(r->f_bf16w, (unsigned)((n_out+127)/128), (unsigned)((n_tok+127)/128), 1, 256, 1, 1, 0, NULL, ga, NULL);
        unsigned g = (unsigned)(((size_t)n_tok*n_out + 255)/256);
        void *b[] = {&Y, &L->bias, &n_tok, &n_out};
        if (L->bias) hipModuleLaunchKernel(r->f_bias, g, 1, 1, 256, 1, 1, 0, NULL, b, NULL);
    } else if (L->fmt == 1) {
        ensure(&r->xq, &r->xq_cap, (size_t)M_pad*n_in);
        ensure((void **)&r->xs, &r->xs_cap, (size_t)M_pad*4);
        void *qa[] = {&X, &L->smooth, &r->xq, &r->xs, &n_tok, &n_in};
        hipModuleLaunchKernel(r->f_quant_i8, (unsigned)n_tok, 1, 1, 256, 1, 1, 0, NULL, qa, NULL);
        int lora = slot >= 0 && slot < MAX_SLOTS && L->laq[slot];
        if (r->blt && r->blt((int *)Y, L->w, r->xq, n_tok, n_out, n_in, NULL) == 0) {
            if (lora) {  /* fused LoRA: int8 down-projection on the same quantised activations */
                ensure((void **)&r->lt, &r->lt_cap, (size_t)n_tok*32*4);
                int rk = 32;
                if (r->blt((int *)r->lt, L->laq[slot], r->xq, n_tok, rk, n_in, NULL) == 0) {
                    pe(0); pb();
                    void *ea[] = {&Y, &r->xs, &L->wscale, &L->bias, &r->lt, &L->las[slot], &L->lb[slot], &n_tok, &n_out};
                    hipModuleLaunchKernel(r->f_i8_epi_lora, (unsigned)((n_out+127)/128), (unsigned)((n_tok+15)/16), 1, 256, 1, 1, 0, NULL, ea, NULL);
                    pe(1); return;
                }
                lora = 0;
            }
            long tot = (long)n_tok*n_out;
            L1(r->f_i8_epi, (tot+255)/256, 256, &Y, &r->xs, &L->wscale, &L->bias, &n_tok, &n_out);
        } else if ((n_out % 128) == 0 && (n_in % 32) == 0) {  /* ragged last row tile: grid over M_pad, stores check n_tok */
            void *ga[] = {&Y, &L->w, &r->xq, &L->bias, &r->xs, &L->wscale, &n_out, &n_in, &n_tok, &M_pad};
            hipModuleLaunchKernel(r->f_w8a8_pgr2, (unsigned)(n_out/128), (unsigned)(M_pad/128), 1, 128, 1, 1, 0, NULL, ga, NULL);
        } else {
            void *ga[] = {&Y, &L->w, &L->wscale, &r->xq, &r->xs, &L->bias, &n_out, &n_in, &n_tok};
            hipModuleLaunchKernel(r->f_w8a8_wmma, (unsigned)((n_out+127)/128), (unsigned)((n_tok+127)/128), 1, 256, 1, 1, 0, NULL, ga, NULL);
        }
    } else if (r->act_bf16) {  /* FP8 weight x BF16 activation WMMA, then per-channel weight scale + bias */
        void *nb = NULL;
        void *ga[] = {&Y, &L->w, &X, &nb, &n_out, &n_in, &n_tok};
        hipModuleLaunchKernel(r->f_fp8w_bf16a, (unsigned)((n_out+127)/128), (unsigned)((n_tok+127)/128), 1, 256, 1, 1, 0, NULL, ga, NULL);
        long tot = (long)n_tok*n_out;
        L1(r->f_scale_bias, (tot+255)/256, 256, &Y, &L->wscale, &L->bias, &n_tok, &n_out);
    } else {
        ensure(&r->xq, &r->xq_cap, (size_t)M_pad*n_in);
        ensure((void **)&r->xs, &r->xs_cap, (size_t)M_pad*4);
        float div = 448.0f; void *nb = NULL;
        void *qa[] = {&X, &r->xq, &r->xs, &n_tok, &n_in, &M_pad, &div};
        hipModuleLaunchKernel(r->f_quant_fp8, (unsigned)M_pad, 1, 1, 256, 1, 1, 0, NULL, qa, NULL);
        void *ga[] = {&Y, &L->w, &r->xq, &nb, &r->xs, &n_out, &n_in, &n_tok, &M_pad};
        hipModuleLaunchKernel(r->f_fp8_pgr2, (unsigned)(n_out/128), (unsigned)(M_pad/128), 1, 128, 1, 1, 0, NULL, ga, NULL);
        long tot = (long)n_tok*n_out;
        L1(r->f_scale_bias, (tot+255)/256, 256, &Y, &L->wscale, &L->bias, &n_tok, &n_out);
    }
    pe(0); pb();
    if (slot >= 0 && slot < MAX_SLOTS && L->la[slot]) {
        int rk = L->lr[slot], zero = 0, one = 1;
        ensure((void **)&r->lt, &r->lt_cap, (size_t)n_tok*rk*4);
        void *a1[] = {&r->lt, &L->la[slot], &X, &rk, &n_in, &n_tok, &zero};
        hipModuleLaunchKernel(r->f_bf16w, (unsigned)((rk+127)/128), (unsigned)((n_tok+127)/128), 1, 256, 1, 1, 0, NULL, a1, NULL);
        void *a2[] = {&Y, &L->lb[slot], &r->lt, &n_out, &rk, &n_tok, &one};
        hipModuleLaunchKernel(r->f_bf16w, (unsigned)((n_out+127)/128), (unsigned)((n_tok+127)/128), 1, 256, 1, 1, 0, NULL, a2, NULL);
    }
    pe(1);
}

static void dense(longcat_runner *r, float *Y, const float *X, lc_dense *L, int n_tok) {
    int zero = 0, N = L->n_out, K = L->n_in;
    void *a[] = {&Y, &L->w, &X, &N, &K, &n_tok, &zero};
    hipModuleLaunchKernel(r->f_bf16w, (unsigned)((N+127)/128), (unsigned)((n_tok+127)/128), 1, 256, 1, 1, 0, NULL, a, NULL);
    unsigned g = (unsigned)(((size_t)n_tok*N + 255)/256);
    void *b[] = {&Y, &L->b, &n_tok, &N};
    hipModuleLaunchKernel(r->f_bias, g, 1, 1, 256, 1, 1, 0, NULL, b, NULL);
}

static void adaln(longcat_runner *r, float *out, const float *x, const float *shift, const float *scale, int N) {
    int dim = DIM; void *a[] = {&out, &x, &shift, &scale, &N, &dim};
    hipModuleLaunchKernel(r->f_adaln, (unsigned)N, 1, 1, 256, 1, 1, 256*sizeof(float), NULL, a, NULL);
}
static void rms(longcat_runner *r, float *x, const float *w, int N) {
    int nh = NH, hd = HD; void *a[] = {&x, &w, &N, &nh, &hd};
    hipModuleLaunchKernel(r->f_rms, (unsigned)N, (unsigned)NH, 1, 32, 1, 1, 0, NULL, a, NULL);
}
static void gelu(longcat_runner *r, float *x, long n) { int ni = (int)n; L1(r->f_gelu, (n+255)/256, 256, &x, &ni); }
static void gadd(longcat_runner *r, float *x, const float *p, const float *g, int N) {
    int dim = DIM; int tot = N*DIM; L1(r->f_gadd, (tot+255)/256, 256, &x, &p, &g, &N, &dim);
}

static void attention(longcat_runner *r, float *out, float *q, float *k, float *v, int N) {
    pb();
    if (r->sage) {  /* SageAttention gfx12: INT8 QK (K mean-smoothed), FP8 PV */
        int Np = (N + 255)/256*256, H = NH;  /* longcat_sage.hip: 256 query rows per block */
        size_t nq = (size_t)Np*NH*HD, nk = (size_t)N*NH*HD;
        ensure(&r->fa_buf, &r->fa_cap, (nq + 2*nk)*2);
        void *Qh = r->fa_buf, *Kh = (char *)r->fa_buf + nq*2, *Vh = (char *)r->fa_buf + nq*2 + nk*2;
        long tot = (long)nq; L1(r->f_pack_hnd, (tot+255)/256, 256, &Qh, &Kh, &Vh, &q, &k, &v, &N, &Np, &H);
        hipError_t pend = hipGetLastError();
        int rc = r->sage(out, Qh, Kh, Vh, N, Np, N, NH, NH*HD, NULL);
        if (pend != hipSuccess || rc) fprintf(stderr, "longcat: sage attention rc %d (pending error before call: %d), N=%d\n",
                                             rc, (int)pend, N);
        if (!rc) { pe(2); return; }
        /* fall through to fa16 attention (K was mean-shifted in place by Sage: softmax-invariant) */
    }
    int Np = (N + 31) / 32 * 32, H = NH;
    size_t ne = (size_t)N*NH*HD, nv = (size_t)NH*HD*Np;
    ensure(&r->fa_buf, &r->fa_cap, (ne*3 + nv)*2);
    void *Qh = r->fa_buf, *Kt = (char *)r->fa_buf + ne*2, *Vt = (char *)r->fa_buf + ne*4, *Vt2 = (char *)r->fa_buf + ne*6;
    void *pa[] = {&Qh, &Kt, &Vt, &q, &k, &v, &N, &H};
    hipModuleLaunchKernel(r->f_fa_pack, (unsigned)((ne/8 + 255)/256), 1, 1, 256, 1, 1, 0, NULL, pa, NULL);
    void *va[] = {&Vt2, &Vt, &N, &H, &Np};
    hipModuleLaunchKernel(r->f_fa_vt, (unsigned)((nv + 255)/256), 1, 1, 256, 1, 1, 0, NULL, va, NULL);
    float isd = 1.0f/sqrtf((float)HD);
    void *fa[] = {&out, &Qh, &Kt, &Vt2, &N, &H, &isd, &Np};
    hipModuleLaunchKernel(r->f_fa_dbvt, (unsigned)NH, (unsigned)((N+255)/256), 1, 512, 1, 1, 0, NULL, fa, NULL);
    pe(2);
}

/* ------------------------------------------------------------------ init / load */
static void self_dir(char *buf, size_t n) {
    Dl_info info; buf[0] = 0;
    if (dladdr((void *)&self_dir, &info) && info.dli_fname) {
        snprintf(buf, n, "%s", info.dli_fname); char *sl = strrchr(buf, '/'); if (sl) *sl = 0; else snprintf(buf, n, ".");
    }
}
/* Number of distinct libamdhip64 images mapped into this process (plugins must share the runner's). */
static int hip_runtimes(void) {
    FILE *f = fopen("/proc/self/maps", "r"); if (!f) return 1;
    char line[1024], seen[4][512]; int n = 0;
    while (fgets(line, sizeof line, f)) {
        char *p = strstr(line, "/"); if (!p || !strstr(p, "libamdhip64.so")) continue;
        p[strcspn(p, "\n")] = 0; int dup = 0;
        for (int i = 0; i < n; i++) if (!strcmp(seen[i], p)) dup = 1;
        if (!dup && n < 4) snprintf(seen[n++], 512, "%s", p);
    }
    fclose(f); return n;
}
static void *load_plugin(const char *env, const char *def_name, const char *sym, void **fn) {
    char dir[512], path[700]; self_dir(dir, sizeof dir);
    const char *sp = getenv(env); if (!sp) { snprintf(path, sizeof path, "%s/%s", dir, def_name); sp = path; }
    void *h = dlopen(sp, RTLD_NOW | RTLD_LOCAL); *fn = NULL;
    if (!h) { fprintf(stderr, "longcat: %s not loaded (%s)\n", sp, dlerror()); return NULL; }
    if (hip_runtimes() > 1) {
        fprintf(stderr, "longcat: %s links a different libamdhip64 than the runner; set ROCEW_ROCM_LIB to its directory. Disabled.\n", sp);
        return h;
    }
    *fn = dlsym(h, sym); return h;
}
longcat_runner *longcat_init(int dev, int verbose) {
    if (rocewInit(ROCEW_INIT_HIP | ROCEW_INIT_HIPRTC) != ROCEW_SUCCESS) { fprintf(stderr, "longcat: rocewInit failed\n"); return NULL; }
    if (hipSetDevice(dev) != hipSuccess) return NULL;
    longcat_runner *r = calloc(1, sizeof(*r)); r->dev = dev; r->verbose = verbose;
    size_t l1 = strlen(hip_kernels_common_src), l2 = strlen(hip_qimg_specific_kernels);
    char *src = malloc(l1+l2+1); memcpy(src, hip_kernels_common_src, l1); memcpy(src+l1, hip_qimg_specific_kernels, l2); src[l1+l2] = 0;
    int rc = hip_compile_kernels(&r->mod, dev, src, "longcat_qimg.hip", verbose, "longcat"); free(src);
    if (rc < 0 || hip_compile_kernels(&r->mod_fa, dev, qimg_fa16_source, "qimg_fa16.hip", verbose, "longcat") < 0 ||
        hip_compile_kernels(&r->mod_lc, dev, lc_kernels, "longcat.hip", verbose, "longcat") < 0) { free(r); return NULL; }
    struct { hipFunction_t *f; hipModule_t m; const char *n; } fs[] = {
        {&r->f_quant_i8, r->mod, "quant_act_perrow_int8"}, {&r->f_w8a8_pgr2, r->mod, "gemm_w8a8_pgr2"},
        {&r->f_w8a8_wmma, r->mod, "gemm_w8a8_wmma"}, {&r->f_quant_fp8, r->mod, "qimg_quantize_act_perrow_fp8"},
        {&r->f_fp8_pgr2, r->mod, "gemm_fp8_fp8w_perrow_pgr2"}, {&r->f_bf16w, r->mod, "gemm_bf16w_bf16a_wmma_t"},
        {&r->f_adaln, r->mod, "adaln_modulate_f32"}, {&r->f_rms, r->mod, "rmsnorm_per_head_f32"},
        {&r->f_gelu, r->mod, "gelu_f32"}, {&r->f_gadd, r->mod, "gated_add_f32"}, {&r->f_bias, r->mod, "qimg_add_bias_rowmajor_f32"},
        {&r->f_fa, r->mod_fa, "fa_db"}, {&r->f_fa_vt, r->mod_fa, "fa16_vt"}, {&r->f_fa_dbvt, r->mod_fa, "fa_db_vt"}, {&r->f_fa_pack, r->mod_fa, "fa16_pack"},
        {&r->f_rope, r->mod_lc, "lc_rope"}, {&r->f_rope_half, r->mod_lc, "lc_rope_half"}, {&r->f_attn, r->mod_lc, "lc_attn"},
        {&r->f_silu_mul, r->mod_lc, "lc_silu_mul"}, {&r->f_gelu_erf, r->mod_lc, "lc_gelu_erf"}, {&r->f_add, r->mod_lc, "lc_add"},
        {&r->f_rmsnorm, r->mod_lc, "lc_rmsnorm"}, {&r->f_pack_hnd, r->mod_lc, "lc_pack_hnd"}, {&r->f_i8_epi, r->mod_lc, "lc_i8_epi"}, {&r->f_i8_epi_lora, r->mod_lc, "lc_i8_epi_lora"}, {&r->f_scale_bias, r->mod_lc, "lc_scale_bias"}, {&r->f_cat2, r->mod_lc, "lc_cat2"}};
    for (size_t i = 0; i < sizeof fs/sizeof fs[0]; i++)
        if (hipModuleGetFunction(fs[i].f, fs[i].m, fs[i].n) != hipSuccess) { fprintf(stderr, "longcat: kernel %s missing\n", fs[i].n); return NULL; }
    if (hipModuleGetFunction(&r->f_fp8w_bf16a, r->mod, "gemm_fp8w_bf16a_wmma_t") != hipSuccess) return NULL;
    { float lut[256]; for (int i = 0; i < 256; i++) lut[i] = hip_fp8_e4m3_to_f32((uint8_t)i);
      hipDeviceptr_t d_lut; size_t sz; if (hipModuleGetGlobal(&d_lut, &sz, r->mod, "d_fp8_to_f32_lut") != hipSuccess) return NULL;
      hipMemcpyHtoD(d_lut, lut, sizeof lut); }
    { const char *e = getenv("LONGCAT_ACT"); r->act_bf16 = !(e && !strcmp(e, "fp8")); }
    if (getenv("LONGCAT_SAGE") && atoi(getenv("LONGCAT_SAGE"))) {
        void *fn; r->sage_lib = load_plugin("LONGCAT_SAGE_LIB", "libhip_longcat_sage.so", "q21f_sage_attention_hnd", &fn);
        r->sage = (int (*)(float *, const void *, void *, const void *, int, int, int, int, int, void *))fn;
        if (verbose) fprintf(stderr, "longcat: SageAttention %s\n", r->sage ? "on" : "off");
    }
    if (!getenv("LONGCAT_BLASLT") || atoi(getenv("LONGCAT_BLASLT"))) {
        void *fn; r->blt_lib = load_plugin("LONGCAT_BLASLT_LIB", "libhip_longcat_blaslt.so", "lcb_gemm_i8", &fn);
        r->blt = (int (*)(int *, const void *, const void *, int, int, int, void *))fn;
        if (verbose) fprintf(stderr, "longcat: hipBLASLt INT8 GEMM %s\n", r->blt ? "on" : "off");
    }
    return r;
}

static int load_lin(st_context *st, const char *base, lc_lin *L, int *fmt) {
    char k[256];
    snprintf(k, sizeof k, "%s.weight", base); int iw = need(st, k); if (iw < 0) return -1;
    const char *dt = safetensors_dtype(st, iw);
    int f = !strcmp(dt, "I8") ? 1 : !strcmp(dt, "F8_E4M3") ? 2 : !strcmp(dt, "BF16") ? 3 : 0;
    if (!f) { fprintf(stderr, "longcat: %s is %s, expected I8/F8_E4M3/BF16\n", k, dt); return -1; }
    if (*fmt && *fmt != f) { fprintf(stderr, "longcat: mixed formats\n"); return -1; }
    *fmt = f; L->fmt = f;
    const uint64_t *sh = safetensors_shape(st, iw); L->n_out = (int)sh[0]; L->n_in = (int)sh[1];
    L->w = up(safetensors_data(st, iw), safetensors_nbytes(st, iw));
    int i;
    if (f != 3) { snprintf(k, sizeof k, "%s.wscale", base); i = need(st, k); if (i < 0) return -1; L->wscale = up_f32_from(st, i); }
    snprintf(k, sizeof k, "%s.bias", base); i = safetensors_find(st, k); L->bias = i >= 0 ? up_f32_from(st, i) : NULL;
    snprintf(k, sizeof k, "%s.smooth", base); i = safetensors_find(st, k); L->smooth = i >= 0 ? up_f32_from(st, i) : NULL;
    return L->w ? 0 : -1;
}

static int load_dense(st_context *st, const char *base, lc_dense *D) {
    char k[256]; snprintf(k, sizeof k, "%s.weight", base); int i = need(st, k); if (i < 0) return -1;
    const uint64_t *sh = safetensors_shape(st, i); D->n_out = (int)sh[0]; D->n_in = (int)sh[1];
    if (strcmp(safetensors_dtype(st, i), "BF16")) { fprintf(stderr, "longcat: %s not BF16\n", k); return -1; }
    D->w = up(safetensors_data(st, i), safetensors_nbytes(st, i));
    snprintf(k, sizeof k, "%s.bias", base); i = need(st, k); if (i < 0) return -1; D->b = up_f32_from(st, i);
    return 0;
}

int longcat_load_dit(longcat_runner *r, const char *path) {
    st_context *st = safetensors_open(path); if (!st) return -1;
    char b[256]; int fmt = 0;
    for (int L = 0; L < NDBL; L++) {
        for (int j = 0; j < D_N; j++) { snprintf(b, sizeof b, "transformer_blocks.%d.%s", L, dbl_name[j]); if (load_lin(st, b, &r->dbl[L][j], &fmt)) return -1; }
        const char *nn[4] = {"norm_q", "norm_k", "norm_added_q", "norm_added_k"}; float **dst[4] = {&r->nq[L], &r->nk[L], &r->naq[L], &r->nak[L]};
        for (int j = 0; j < 4; j++) { snprintf(b, sizeof b, "transformer_blocks.%d.attn.%s.weight", L, nn[j]); int i = need(st, b); if (i < 0) return -1; *dst[j] = up_f32_from(st, i); }
    }
    for (int L = 0; L < NSGL; L++) {
        for (int j = 0; j < S_N; j++) { snprintf(b, sizeof b, "single_transformer_blocks.%d.%s", L, sgl_name[j]); if (load_lin(st, b, &r->sgl[L][j], &fmt)) return -1; }
        snprintf(b, sizeof b, "single_transformer_blocks.%d.attn.norm_q.weight", L); int i = need(st, b); if (i < 0) return -1; r->snq[L] = up_f32_from(st, i);
        snprintf(b, sizeof b, "single_transformer_blocks.%d.attn.norm_k.weight", L); i = need(st, b); if (i < 0) return -1; r->snk[L] = up_f32_from(st, i);
    }
    if (load_dense(st, "x_embedder", &r->x_emb) || load_dense(st, "context_embedder", &r->ctx_emb) || load_dense(st, "proj_out", &r->proj_out)) return -1;
    safetensors_close(st);
    r->fmt = fmt;
    if (r->verbose) { size_t fr, tot; hipMemGetInfo(&fr, &tot); fprintf(stderr, "longcat: DiT loaded (%s), %.2f/%.2f GB free\n", fmt == 1 ? "int8" : fmt == 2 ? "fp8" : "bf16", fr/1e9, tot/1e9); }
    return 0;
}

/* Upload one adapter into slot(s).
 *   PEFT file:  base_model.model.<lin>.lora_A/B.weight -> slot `slot`, B scaled by `scale`.
 *   align file: <lin>.<e>.lora_down/up.weight (e = 0..n-1) -> slots slot+e, scale `scale`. Returns #slots. */
static int put_lora(lc_lin *L, int slot, const uint16_t *A, const uint16_t *B, int rk, float scale) {
    if (slot >= MAX_SLOTS) return -1;
    uint16_t *Bs = malloc((size_t)L->n_out*rk*2);
    for (size_t i = 0; i < (size_t)L->n_out*rk; i++) {
        float f = bf16f(B[i])*scale; uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); Bs[i] = (uint16_t)(u >> 16);
    }
    if (L->la[slot]) { hipFree(L->la[slot]); hipFree(L->lb[slot]); }
    if (L->laq[slot]) { hipFree(L->laq[slot]); hipFree(L->las[slot]); L->laq[slot] = NULL; L->las[slot] = NULL; }
    L->la[slot] = up(A, (size_t)rk*L->n_in*2); L->lb[slot] = up(Bs, (size_t)L->n_out*rk*2); L->lr[slot] = rk; free(Bs);
    if (L->fmt == 1 && rk == 32 && !getenv("LONGCAT_LORA_BF16")) {  /* A' = A*diag(smooth), per-row int8 */
        int K = L->n_in; float *sm = malloc((size_t)K*4);
        if (L->smooth) hipMemcpy(sm, L->smooth, (size_t)K*4, hipMemcpyDeviceToHost); else for (int k = 0; k < K; k++) sm[k] = 1.f;
        signed char *aq = malloc((size_t)rk*K); float as[32];
        for (int j = 0; j < rk; j++) {
            float mx = 0; for (int k = 0; k < K; k++) { float v = fabsf(bf16f(A[(size_t)j*K + k])*sm[k]); if (v > mx) mx = v; }
            float sc = mx > 1e-30f ? mx/127.f : 1.f; as[j] = sc;
            for (int k = 0; k < K; k++) { float q = rintf(bf16f(A[(size_t)j*K + k])*sm[k]/sc); aq[(size_t)j*K + k] = (signed char)(q > 127 ? 127 : q < -127 ? -127 : q); }
        }
        L->laq[slot] = up(aq, (size_t)rk*K); L->las[slot] = up(as, sizeof as); free(aq); free(sm);
    }
    return 0;
}

int longcat_load_lora(longcat_runner *r, int slot, const char *path, float scale) {
    st_context *st = safetensors_open(path); if (!st) return -1;
    int nslots = 0;
    for (int pass = 0; pass < 2; pass++) for (int L = 0; L < (pass ? NSGL : NDBL); L++) for (int j = 0; j < (pass ? 3 : D_N); j++) {
        lc_lin *lin_ = pass ? &r->sgl[L][j] : &r->dbl[L][j];
        const char *blk = pass ? "single_transformer_blocks" : "transformer_blocks", *nm = pass ? sgl_name[j] : dbl_name[j];
        char ka[320], kb[320];
        snprintf(ka, sizeof ka, "base_model.model.%s.%d.%s.lora_A.weight", blk, L, nm);
        snprintf(kb, sizeof kb, "base_model.model.%s.%d.%s.lora_B.weight", blk, L, nm);
        int ia = safetensors_find(st, ka), ib = safetensors_find(st, kb);
        if (ia >= 0 && ib >= 0) {
            int rk = (int)safetensors_shape(st, ia)[0];
            if (put_lora(lin_, slot, safetensors_data(st, ia), safetensors_data(st, ib), rk, scale)) return -1;
            if (nslots < 1) nslots = 1;
            continue;
        }
        for (int e = 0; e < MAX_SLOTS; e++) {
            snprintf(ka, sizeof ka, "%s.%d.%s.%d.lora_down.weight", blk, L, nm, e);
            snprintf(kb, sizeof kb, "%s.%d.%s.%d.lora_up.weight", blk, L, nm, e);
            ia = safetensors_find(st, ka); ib = safetensors_find(st, kb);
            if (ia < 0 || ib < 0) break;
            int rk = (int)safetensors_shape(st, ia)[0];
            if (put_lora(lin_, slot+e, safetensors_data(st, ia), safetensors_data(st, ib), rk, scale)) return -1;
            if (nslots < e+1) nslots = e+1;
        }
    }
    safetensors_close(st);
    if (r->verbose) fprintf(stderr, "longcat: LoRA %s -> slots %d..%d\n", path, slot, slot+nslots-1);
    return nslots;
}

/* ------------------------------------------------------------------ forward */
int longcat_forward(longcat_runner *r, int B, const int *slots,
                    const float *img_in, int n_img, const float *txt_in, int n_txt,
                    const float *rope_cos, const float *rope_sin,
                    const float *mod_dbl, const float *mod_sgl, const float *mod_out,
                    float *out, float *dbg_blocks) {
    const int T = n_txt, I = n_img, Lt = T + I, N = B*Lt;
    memset(g_pt, 0, sizeof g_pt); double tf0 = now_s(); pb();
    size_t dsz = (size_t)DIM*4;
    float *H, *Q, *K, *V, *A, *nb, *tb, *mlp, *cat, *cs, *sn, *md, *ms, *mo, *in_img, *in_txt;
    hipMalloc((void **)&H, (size_t)N*dsz); hipMalloc((void **)&Q, (size_t)N*dsz); hipMalloc((void **)&K, (size_t)N*dsz);
    hipMalloc((void **)&V, (size_t)N*dsz); hipMalloc((void **)&A, (size_t)N*dsz);
    hipMalloc((void **)&nb, (size_t)Lt*dsz); hipMalloc((void **)&tb, (size_t)Lt*dsz);
    hipMalloc((void **)&mlp, (size_t)Lt*FF*4); hipMalloc((void **)&cat, (size_t)Lt*(DIM+FF)*4);
    cs = up(rope_cos, (size_t)Lt*HD*4); sn = up(rope_sin, (size_t)Lt*HD*4);
    md = up(mod_dbl, (size_t)NDBL*2*6*dsz); ms = up(mod_sgl, (size_t)NSGL*3*dsz); mo = up(mod_out, 2*dsz);
    in_img = up(img_in, (size_t)B*I*64*4); in_txt = up(txt_in, (size_t)B*T*3584*4);
    if (!H || !Q || !K || !V || !A || !nb || !tb || !mlp || !cat || !cs || !md || !in_img || !in_txt) { fprintf(stderr, "longcat: OOM in forward\n"); return -1; }
    pe(5);
    /* embed: H[b] = [ctx_emb(txt[b]) ; x_emb(img[b])] */
    for (int b = 0; b < B; b++) {
        dense(r, H + (size_t)b*Lt*DIM, in_txt + (size_t)b*T*3584, &r->ctx_emb, T);
        dense(r, H + ((size_t)b*Lt + T)*DIM, in_img + (size_t)b*I*64, &r->x_emb, I);
    }
    for (int L = 0; L < NDBL; L++) {
        const float *mi = md + (size_t)(L*2+0)*6*DIM, *mt = md + (size_t)(L*2+1)*6*DIM;  /* shift,scale,gate x2 */
        lc_lin *W = r->dbl[L];
        for (int b = 0; b < B; b++) {
            size_t o = (size_t)b*Lt*DIM; int s = slots ? slots[b] : -1;
            float *Ht = H + o, *Hi = H + o + (size_t)T*DIM;
            adaln(r, nb, Hi, mi + 0*DIM, mi + 1*DIM, I);
            lin(r, Q + o + (size_t)T*DIM, nb, &W[D_Q], I, s); lin(r, K + o + (size_t)T*DIM, nb, &W[D_K], I, s); lin(r, V + o + (size_t)T*DIM, nb, &W[D_V], I, s);
            adaln(r, tb, Ht, mt + 0*DIM, mt + 1*DIM, T);
            lin(r, Q + o, tb, &W[D_AQ], T, s); lin(r, K + o, tb, &W[D_AK], T, s); lin(r, V + o, tb, &W[D_AV], T, s);
            rms(r, Q + o + (size_t)T*DIM, r->nq[L], I); rms(r, K + o + (size_t)T*DIM, r->nk[L], I);
            rms(r, Q + o, r->naq[L], T); rms(r, K + o, r->nak[L], T);
            int lt = Lt, h = NH; long np = (long)Lt*NH*64; float *qq = Q + o, *kk = K + o;
            L1(r->f_rope, (np+255)/256, 256, &qq, &kk, &cs, &sn, &lt, &h);
        }
        attention(r, A, Q, K, V, N);
        for (int b = 0; b < B; b++) {
            size_t o = (size_t)b*Lt*DIM; int s = slots ? slots[b] : -1;
            float *Ht = H + o, *Hi = H + o + (size_t)T*DIM;
            /* image stream */
            lin(r, nb, A + o + (size_t)T*DIM, &W[D_O], I, s); gadd(r, Hi, nb, mi + 2*DIM, I);
            adaln(r, nb, Hi, mi + 3*DIM, mi + 4*DIM, I);
            for (int c0 = 0; c0 < I; c0 += Lt) {  /* MLP in row chunks of <= Lt (mlp scratch is [Lt, FF]) */
                int nc = I - c0 < Lt ? I - c0 : Lt;
                lin(r, mlp, nb + (size_t)c0*DIM, &W[D_FF0], nc, s); gelu(r, mlp, (long)nc*FF);
                lin(r, tb, mlp, &W[D_FF2], nc, s); gadd(r, Hi + (size_t)c0*DIM, tb, mi + 5*DIM, nc);
            }
            /* text stream */
            lin(r, tb, A + o, &W[D_AO], T, s); gadd(r, Ht, tb, mt + 2*DIM, T);
            adaln(r, tb, Ht, mt + 3*DIM, mt + 4*DIM, T);
            lin(r, mlp, tb, &W[D_CF0], T, s); gelu(r, mlp, (long)T*FF);
            lin(r, nb, mlp, &W[D_CF2], T, s); gadd(r, Ht, nb, mt + 5*DIM, T);
        }
        if (dbg_blocks) hipMemcpy(dbg_blocks + (size_t)L*N*DIM, H, (size_t)N*dsz, hipMemcpyDeviceToHost);
    }
    for (int L = 0; L < NSGL; L++) {
        const float *m3 = ms + (size_t)L*3*DIM;  /* shift, scale, gate */
        lc_lin *W = r->sgl[L];
        for (int b = 0; b < B; b++) {
            size_t o = (size_t)b*Lt*DIM; int s = slots ? slots[b] : -1;
            adaln(r, nb, H + o, m3, m3 + DIM, Lt);
            lin(r, Q + o, nb, &W[S_Q], Lt, s); lin(r, K + o, nb, &W[S_K], Lt, s); lin(r, V + o, nb, &W[S_V], Lt, s);
            rms(r, Q + o, r->snq[L], Lt); rms(r, K + o, r->snk[L], Lt);
            int lt = Lt, h = NH; long np = (long)Lt*NH*64; float *qq = Q + o, *kk = K + o;
            L1(r->f_rope, (np+255)/256, 256, &qq, &kk, &cs, &sn, &lt, &h);
        }
        attention(r, A, Q, K, V, N);
        for (int b = 0; b < B; b++) {
            size_t o = (size_t)b*Lt*DIM; int s = slots ? slots[b] : -1;
            adaln(r, nb, H + o, m3, m3 + DIM, Lt);  /* recompute norm (cheap) instead of keeping B copies */
            lin(r, mlp, nb, &W[S_MLP], Lt, s); gelu(r, mlp, (long)Lt*FF);
            int lt = Lt, da = DIM, db = FF; long tot = (long)Lt*(DIM+FF); float *ao = A + o;
            L1(r->f_cat2, (tot+255)/256, 256, &cat, &ao, &mlp, &lt, &da, &db);
            lin(r, nb, cat, &W[S_OUT], Lt, s); gadd(r, H + o, nb, m3 + 2*DIM, Lt);
        }
        if (dbg_blocks) hipMemcpy(dbg_blocks + (size_t)(NDBL+L)*N*DIM, H, (size_t)N*dsz, hipMemcpyDeviceToHost);
    }
    /* norm_out (AdaLayerNormContinuous: scale, shift) + proj_out on image tokens */
    float *res; hipMalloc((void **)&res, (size_t)I*64*4);
    for (int b = 0; b < B; b++) {
        adaln(r, nb, H + ((size_t)b*Lt + T)*DIM, mo + DIM, mo, I);
        dense(r, res, nb, &r->proj_out, I);
        hipMemcpy(out + (size_t)b*I*64, res, (size_t)I*64*4, hipMemcpyDeviceToHost);
    }
    hipError_t e = hipDeviceSynchronize();
    if (g_prof) { double tot = now_s() - tf0, acc = 0; fprintf(stderr, "longcat profile: total %.3f s |", tot);
        for (int i = 0; i < 7; i++) { fprintf(stderr, " %s %.3f", g_pn[i], g_pt[i]); acc += g_pt[i]; } fprintf(stderr, " | rest %.3f\n", tot - acc); }
    float *fr[] = {H, Q, K, V, A, nb, tb, mlp, cat, cs, sn, md, ms, mo, in_img, in_txt, res};
    for (size_t i = 0; i < sizeof fr/sizeof fr[0]; i++) hipFree(fr[i]);
    return e == hipSuccess ? 0 : -1;
}

#include "longcat_te.inc"

static void free_lin_all(lc_lin *L) {
    for (int k = 0; k < MAX_SLOTS; k++) {
        if (L->la[k]) { hipFree(L->la[k]); hipFree(L->lb[k]); }
        if (L->laq[k]) { hipFree(L->laq[k]); hipFree(L->las[k]); }
    }
    free_lin(L);
}
void longcat_free(longcat_runner *r) {
    if (!r) return;
    longcat_te_free(r);
    for (int L = 0; L < NDBL; L++) { for (int j = 0; j < D_N; j++) free_lin_all(&r->dbl[L][j]);
        hipFree(r->nq[L]); hipFree(r->nk[L]); hipFree(r->naq[L]); hipFree(r->nak[L]); }
    for (int L = 0; L < NSGL; L++) { for (int j = 0; j < S_N; j++) free_lin_all(&r->sgl[L][j]); hipFree(r->snq[L]); hipFree(r->snk[L]); }
    lc_dense *dd[3] = {&r->x_emb, &r->ctx_emb, &r->proj_out};
    for (int i = 0; i < 3; i++) { hipFree(dd[i]->w); hipFree(dd[i]->b); }
    hipDeviceSynchronize();
    if (r->xq) hipFree(r->xq); if (r->xs) hipFree(r->xs); if (r->lt) hipFree(r->lt); if (r->fa_buf) hipFree(r->fa_buf);
    if (r->sage_lib) dlclose(r->sage_lib);
    if (r->blt_lib) dlclose(r->blt_lib);
    free(r);
}

/* Debug: return and clear the pending HIP error (0 = none). */
int longcat_last_error(void) { hipDeviceSynchronize(); return (int)hipGetLastError(); }
