/*
 * qimg_vae_enc.c - native Qwen-Image VAE *encoder* (single frame) for the torch-free Edit-2511 path.
 *
 * Built as libhip_qimg_vae.so (Makefile.torchfree). It #includes hip_qimg_runner.c read-only so it can
 * reuse the decoder's static GPU helpers (conv2d WMMA, channel-RMS norm, SiLU, resblock, mid attention).
 * Weights: the diffusers AutoencoderKLQwenImage file (base/vae/diffusion_pytorch_model.safetensors),
 * diffusers tensor names. Single frame => every causal 3D conv reduces to its last temporal slice, and
 * the Downsample3d time_conv is skipped (diffusers skips it for the first chunk too).
 * Downsample = ZeroPad2d(0,1,0,1) + 3x3 stride-2 conv == stride-1 pad-1 conv sampled at odd pixels.
 *
 * API (extern "C"):
 *   int hip_qimg_vae_encode(hip_qimg_runner *r, const char *vae_path, const float *rgb, int H, int W,
 *                           float *mu_out);   rgb [3,H,W] in [-1,1]; mu_out [16,H/8,W/8] (posterior mean,
 *                                             un-normalized; caller applies (mu-mean)/std).
 * Decode goes through hip_qimg_vae_decode with a renamed (Wan-name) copy of the file, see tools/vae_wan_names.py.
 *
 * SPDX-License-Identifier: MIT
 */
#include "hip_qimg_runner.c"

static hipModule_t g_enc_mod;
static hipFunction_t g_fn_sub_odd;
static const char enc_src[] =
"extern \"C\" __global__ void qe_sub_odd(float *dst, const float *src, int C, int H, int W) {\n"
"  int Ho = H/2, Wo = W/2; long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= (long)C*Ho*Wo) return;\n"
"  int x = (int)(i % Wo); long t = i / Wo; int y = (int)(t % Ho); int c = (int)(t / Ho);\n"
"  dst[i] = src[((long)c*H + 2*y+1)*W + 2*x+1]; }\n";

/* Checked device allocation: an unchecked hipMalloc failure (OOM next to another GPU user) left a NULL buffer that
 * the next kernel wrote through -> amdgpu page fault at a low address and a hung GPU (2026-12-21). */
static void *qe_alloc(size_t n) {
    void *p = NULL;
    hipError_t e = hipMalloc(&p, n);
    if (e != hipSuccess || !p) {
        size_t fr = 0, tot = 0; hipMemGetInfo(&fr, &tot);
        fprintf(stderr, "qimg_vae_enc: hipMalloc(%zu MB) failed: hip error %d (free %zu / %zu MB)\n", n >> 20,
                (int)e, fr >> 20, tot >> 20);
        return NULL;
    }
    return p;
}

static int enc_kernels(void) {
    if (g_fn_sub_odd) return 0;
    int dev = 0; hipGetDevice(&dev);
    if (hip_compile_kernels(&g_enc_mod, dev, enc_src, "qimg_vae_enc.hip", 0, "qimg_vae_enc") < 0) return -1;
    return hipModuleGetFunction(&g_fn_sub_odd, g_enc_mod, "qe_sub_odd") == hipSuccess ? 0 : -1;
}

static void *enc_conv(st_context *st, const char *name, int *co, int *ci) {
    int idx = safetensors_find(st, name);
    if (idx < 0) { fprintf(stderr, "qimg_vae_enc: missing %s\n", name); return NULL; }
    const uint64_t *s = safetensors_shape(st, idx);
    if (safetensors_ndims(st, idx) == 5) return qimg_upload_conv3d(st, name, co, ci);
    if (co) *co = (int)s[0];
    if (ci) *ci = (int)s[1];
    return qimg_st_upload_f32(st, name);
}

static void *enc_resblock(hip_qimg_runner *r, st_context *st, const char *pfx, void *x, int *c, int h, int w) {
    char nm[256]; int co, ci;
    snprintf(nm, sizeof nm, "%s.norm1.gamma", pfx); void *n1 = qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof nm, "%s.conv1.weight", pfx); void *c1w = enc_conv(st, nm, &co, &ci);
    snprintf(nm, sizeof nm, "%s.conv1.bias", pfx); void *c1b = qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof nm, "%s.norm2.gamma", pfx); void *n2 = qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof nm, "%s.conv2.weight", pfx); void *c2w = enc_conv(st, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "%s.conv2.bias", pfx); void *c2b = qimg_st_upload_f32(st, nm);
    if (!n1 || !c1w || !c1b || !n2 || !c2w || !c2b) { fprintf(stderr, "qimg_vae_enc: upload failed in %s\n", pfx); return NULL; }
    void *scw = NULL, *scb = NULL;
    snprintf(nm, sizeof nm, "%s.conv_shortcut.weight", pfx);
    if (safetensors_find(st, nm) >= 0) {
        scw = enc_conv(st, nm, NULL, NULL);
        snprintf(nm, sizeof nm, "%s.conv_shortcut.bias", pfx); scb = qimg_st_upload_f32(st, nm);
        if (!scw || !scb) { fprintf(stderr, "qimg_vae_enc: upload failed in %s\n", pfx); return NULL; }
    }
    void *y = vae_resblock_gpu(r, x, n1, c1w, c1b, n2, c2w, c2b, scw, scb, *c, co, h, w);
    hipFree(n1); hipFree(c1w); hipFree(c1b); hipFree(n2); hipFree(c2w); hipFree(c2b);
    if (scw) hipFree(scw);
    if (scb) hipFree(scb);
    hipFree(x);
    *c = co;
    return y;
}

static void *enc_attn(hip_qimg_runner *r, st_context *st, const char *pfx, void *d_x, int c, int h, int w) {
    char nm[256]; int sp = h * w;
    snprintf(nm, sizeof nm, "%s.norm.gamma", pfx); void *g = qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof nm, "%s.to_qkv.weight", pfx); void *qw = qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof nm, "%s.to_qkv.bias", pfx); void *qb = qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof nm, "%s.proj.weight", pfx); void *pw = qimg_st_upload_f32(st, nm);
    snprintf(nm, sizeof nm, "%s.proj.bias", pfx); void *pb = qimg_st_upload_f32(st, nm);
    if (!g || !qw || !qb || !pw || !pb) { fprintf(stderr, "qimg_vae_enc: upload failed in %s\n", pfx); return NULL; }
    void *nrm = qe_alloc((size_t)c * sp * 4); if (!nrm) return NULL;
    vae_op_gn(r, nrm, d_x, g, c, sp);
    void *qkv = qe_alloc((size_t)3 * c * sp * 4); if (!qkv) return NULL;
    vae_op_conv2d(r, qkv, nrm, qw, qb, c, h, w, 3 * c, 1, 1, 0);
    hipFree(nrm);
    void *att = qe_alloc((size_t)c * sp * 4); if (!att) return NULL;
    if (!r->fn_vae_self_attn_qb) { fprintf(stderr, "qimg_vae_enc: no vae attention kernel\n"); return NULL; }
    { int QB = 8, BKV = 16; size_t smem = (size_t)2 * BKV * c * 4; unsigned grid = (unsigned)((sp + QB - 1) / QB);
      void *args[] = {&att, &qkv, &sp, &c};
      hipModuleLaunchKernel(r->fn_vae_self_attn_qb, grid, 1, 1, (unsigned)(QB * 32), 1, 1, smem, NULL, args, NULL); }
    hipFree(qkv);
    void *po = qe_alloc((size_t)c * sp * 4); if (!po) return NULL;
    vae_op_conv2d(r, po, att, pw, pb, c, h, w, c, 1, 1, 0);
    hipFree(att);
    int n = c * sp; float one = 1.0f;
    void *ea[] = {&d_x, &po, &one, &n};
    hipModuleLaunchKernel(r->fn_euler_step, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, ea, NULL);
    hipFree(po); hipFree(g); hipFree(qw); hipFree(qb); hipFree(pw); hipFree(pb);
    return d_x;
}

int hip_qimg_vae_encode(hip_qimg_runner *r, const char *vae_path, const float *rgb, int H, int W, float *mu_out) {
    if (enc_kernels() < 0) { fprintf(stderr, "qimg_vae_enc: kernel compile failed\n"); return -1; }
    if (H % 8 || W % 8) { fprintf(stderr, "qimg_vae_enc: H/W must be multiples of 8\n"); return -1; }
    st_context *st = safetensors_open(vae_path);
    if (!st) return -1;
    int c = 3, h = H, w = W, co, ci;
    void *x = qe_alloc((size_t)3 * h * w * 4); if (!x) return -1;
    hipMemcpy(x, rgb, (size_t)3 * h * w * 4, hipMemcpyHostToDevice);

    void *wt = enc_conv(st, "encoder.conv_in.weight", &co, &ci), *bs = qimg_st_upload_f32(st, "encoder.conv_in.bias");
    if (!wt || !bs) return -1;
    void *y = qe_alloc((size_t)co * h * w * 4); if (!y) return -1;
    vae_op_conv2d(r, y, x, wt, bs, ci, h, w, co, 3, 3, 0);
    hipFree(x); hipFree(wt); hipFree(bs); x = y; c = co;

    for (int i = 0; i < 11; i++) {
        char nm[160], pfx[96];
        snprintf(pfx, sizeof pfx, "encoder.down_blocks.%d", i);
        snprintf(nm, sizeof nm, "%s.conv1.weight", pfx);
        if (safetensors_find(st, nm) >= 0) { x = enc_resblock(r, st, pfx, x, &c, h, w); if (!x) return -1; continue; }
        snprintf(nm, sizeof nm, "%s.resample.1.weight", pfx);
        wt = enc_conv(st, nm, &co, &ci);
        snprintf(nm, sizeof nm, "%s.resample.1.bias", pfx); bs = qimg_st_upload_f32(st, nm);
        if (!wt || !bs) return -1;
        void *full = qe_alloc((size_t)co * h * w * 4); if (!full) return -1;
        vae_op_conv2d(r, full, x, wt, bs, c, h, w, co, 3, 3, 0);
        hipFree(x); hipFree(wt); hipFree(bs);
        int n = co * (h / 2) * (w / 2);
        void *sub = qe_alloc((size_t)n * 4); if (!sub) return -1;
        { void *a[] = {&sub, &full, &co, &h, &w};
          hipModuleLaunchKernel(g_fn_sub_odd, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, a, NULL); }
        hipFree(full); x = sub; c = co; h /= 2; w /= 2;
    }
    x = enc_resblock(r, st, "encoder.mid_block.resnets.0", x, &c, h, w);
    if (!x) return -1;
    x = enc_attn(r, st, "encoder.mid_block.attentions.0", x, c, h, w);
    if (!x) return -1;
    x = enc_resblock(r, st, "encoder.mid_block.resnets.1", x, &c, h, w);
    if (!x) return -1;

    int sp = h * w;
    void *g = qimg_st_upload_f32(st, "encoder.norm_out.gamma");
    if (!g) return -1;
    void *t = qe_alloc((size_t)c * sp * 4); if (!t) return -1;
    vae_op_gn(r, t, x, g, c, sp);
    vae_op_silu(r, t, c * sp);
    hipFree(g); hipFree(x);
    wt = enc_conv(st, "encoder.conv_out.weight", &co, &ci); bs = qimg_st_upload_f32(st, "encoder.conv_out.bias");
    if (!wt || !bs) return -1;
    void *z = qe_alloc((size_t)co * sp * 4); if (!z) return -1;
    vae_op_conv2d(r, z, t, wt, bs, c, h, w, co, 3, 3, 0);
    hipFree(t); hipFree(wt); hipFree(bs);
    wt = enc_conv(st, "quant_conv.weight", &co, &ci); bs = qimg_st_upload_f32(st, "quant_conv.bias");
    if (!wt || !bs) return -1;
    void *q = qe_alloc((size_t)co * sp * 4); if (!q) return -1;
    vae_op_conv2d(r, q, z, wt, bs, ci, h, w, co, 1, 1, 0);
    hipFree(z); hipFree(wt); hipFree(bs);
    hipDeviceSynchronize();
    hipMemcpy(mu_out, q, (size_t)16 * sp * 4, hipMemcpyDeviceToHost);   /* first 16 channels = mean */
    hipFree(q);
    safetensors_close(st);
    return 0;
}
