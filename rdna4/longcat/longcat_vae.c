/*
 * longcat_vae.c - FLUX.1 16-ch AutoencoderKL (LongCat-Image VAE) on RDNA4.
 *
 * Decoder: the rdna4/flux2 HIP VAE as is. The loader takes latent_channels from decoder.conv_in, and the
 *          FLUX.2 batch-norm stage is skipped because the FLUX.1 VAE has no bn.* tensors.
 * Encoder: new, built from the same static GPU helpers (conv3x3, resblock, mid attention, GroupNorm+SiLU).
 *          This file #includes hip_flux2_runner.c so it can call them. Downsample is diffusers'
 *          pad(0,1,0,1) + 3x3 stride-2 conv, computed as a stride-1 pad-1 conv sampled at odd pixels.
 *          The two agree exactly: taps beyond the bottom/right edge read the zero padding either way.
 *
 * SPDX-License-Identifier: MIT
 */
#include "../flux2/hip_flux2_runner.c"

static hipModule_t g_enc_mod;
static hipFunction_t g_fn_sub;
static const char enc_src[] =
"extern \"C\" __global__ void lc_sub_odd(float *dst, const float *src, int C, int H, int W) {\n"
"  int Ho = H/2, Wo = W/2; long i = (long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= (long)C*Ho*Wo) return;\n"
"  int x = (int)(i % Wo); long t = i / Wo; int y = (int)(t % Ho); int c = (int)(t / Ho);\n"
"  dst[i] = src[((long)c*H + 2*y+1)*W + 2*x+1]; }\n";

static int enc_kernels(void) {
    if (g_fn_sub) return 0;
    int dev = 0; hipGetDevice(&dev);
    if (hip_compile_kernels(&g_enc_mod, dev, enc_src, "longcat_vae_enc.hip", 0, "longcat_vae") < 0) return -1;
    return hipModuleGetFunction(&g_fn_sub, g_enc_mod, "lc_sub_odd") == hipSuccess ? 0 : -1;
}

static void *upload_key(const st_context *st, const char *k, size_t *n) {
    size_t ne = 0; float *h = flux2_vae_load_tensor(st, k, &ne);
    if (!h) { fprintf(stderr, "longcat_vae: missing %s\n", k); return NULL; }
    void *d = gpu_upload_f32(h, ne); free(h); if (n) *n = ne; return d;
}

static void run_resblock(hip_flux2_runner *r, const st_context *st, const char *pre, int ci, int co,
                         void **x, int h, int w) {
    flux2_vae_resblock rb; memset(&rb, 0, sizeof rb);
    flux2_vae_load_resblock(&rb, st, pre, ci, co);
    vae_gpu_resblock g = upload_resblock(&rb);
    void *y = vae_alloc((size_t)co*h*w*sizeof(float));
    vae_resblock_gpu(r, y, *x, g.n1w, g.n1b, g.c1w, g.c1b, g.n2w, g.n2b, g.c2w, g.c2b, g.sw, g.sb, g.ci, g.co, h, w, 32);
    vae_free(*x); *x = y;
    hipFree(g.n1w); hipFree(g.n1b); hipFree(g.c1w); hipFree(g.c1b); hipFree(g.n2w); hipFree(g.n2b);
    hipFree(g.c2w); hipFree(g.c2b); if (g.sw) { hipFree(g.sw); hipFree(g.sb); }
    free(rb.norm1_w); free(rb.norm1_b); free(rb.conv1_w); free(rb.conv1_b); free(rb.norm2_w); free(rb.norm2_b);
    free(rb.conv2_w); free(rb.conv2_b); free(rb.skip_w); free(rb.skip_b);
}

/* rgb [3, H, W] in [-1,1] -> moments mean [16, H/8, W/8] (unscaled; caller applies (z - shift) * scale). */
int longcat_vae_encode(hip_flux2_runner *r, const char *vae_path, const float *rgb, int H, int W, float *mean_out) {
    if (enc_kernels()) return -1;
    st_context *st = safetensors_open(vae_path); if (!st) return -1;
    const size_t F = sizeof(float);
    static const int ch[4] = {128, 256, 512, 512};
    int h = H, w = W, c = 3;
    void *x = vae_alloc((size_t)3*h*w*F); hipMemcpy(x, rgb, (size_t)3*h*w*F, hipMemcpyHostToDevice);
    { void *cw = upload_key(st, "encoder.conv_in.weight", NULL), *cb = upload_key(st, "encoder.conv_in.bias", NULL);
      void *y = vae_alloc((size_t)128*h*w*F); vae_conv3(r, y, x, cw, cb, 3, h, w, 128);
      vae_free(x); x = y; c = 128; hipFree(cw); hipFree(cb); }
    char pre[160];
    for (int b = 0; b < 4; b++) {
        for (int j = 0; j < 2; j++) {
            snprintf(pre, sizeof pre, "encoder.down_blocks.%d.resnets.%d", b, j);
            run_resblock(r, st, pre, c, ch[b], &x, h, w); c = ch[b];
        }
        if (b < 3) {
            snprintf(pre, sizeof pre, "encoder.down_blocks.%d.downsamplers.0.conv.weight", b); void *dw = upload_key(st, pre, NULL);
            snprintf(pre, sizeof pre, "encoder.down_blocks.%d.downsamplers.0.conv.bias", b); void *db = upload_key(st, pre, NULL);
            void *full = vae_alloc((size_t)c*h*w*F); vae_conv3(r, full, x, dw, db, c, h, w, c);
            void *y = vae_alloc((size_t)c*(h/2)*(w/2)*F); int ci = c, hi = h, wi = w;
            long tot = (long)c*(h/2)*(w/2); void *a[] = {&y, &full, &ci, &hi, &wi};
            hipModuleLaunchKernel(g_fn_sub, (unsigned)((tot+255)/256), 1, 1, 256, 1, 1, 0, NULL, a, NULL);
            vae_free(full); vae_free(x); x = y; h /= 2; w /= 2; hipFree(dw); hipFree(db);
        }
    }
    run_resblock(r, st, "encoder.mid_block.resnets.0", c, c, &x, h, w);
    { flux2_vae_attn at; memset(&at, 0, sizeof at); flux2_vae_load_attn(&at, st, "encoder.mid_block.attentions.0", c);
      vae_gpu_attn ga = upload_attn(&at); void *y = vae_alloc((size_t)c*h*w*F);
      vae_mid_attn_gpu(r, y, x, ga.nw, ga.nb, ga.qw, ga.qb, ga.kw, ga.kb, ga.vw, ga.vb, ga.ow, ga.ob, c, h, w, 32);
      vae_free(x); x = y;
      hipFree(ga.nw); hipFree(ga.nb); hipFree(ga.qw); hipFree(ga.qb); hipFree(ga.kw); hipFree(ga.kb);
      hipFree(ga.vw); hipFree(ga.vb); hipFree(ga.ow); hipFree(ga.ob);
      free(at.norm_w); free(at.norm_b); free(at.q_w); free(at.q_b); free(at.k_w); free(at.k_b);
      free(at.v_w); free(at.v_b); free(at.out_w); free(at.out_b); }
    run_resblock(r, st, "encoder.mid_block.resnets.1", c, c, &x, h, w);
    { void *nw = upload_key(st, "encoder.conv_norm_out.weight", NULL), *nb = upload_key(st, "encoder.conv_norm_out.bias", NULL);
      void *y = vae_alloc((size_t)c*h*w*F); vae_groupnorm_silu(r, y, x, nw, nb, c, h*w, 32, 1);
      vae_free(x); x = y; hipFree(nw); hipFree(nb);
      size_t n = 0; void *cw = upload_key(st, "encoder.conv_out.weight", &n), *cb = upload_key(st, "encoder.conv_out.bias", NULL);
      int co = (int)(n/((size_t)c*9));
      void *m = vae_alloc((size_t)co*h*w*F); vae_conv3(r, m, x, cw, cb, c, h, w, co);
      hipMemcpy(mean_out, m, (size_t)(co/2)*h*w*F, hipMemcpyDeviceToHost);  /* first half = mean */
      vae_free(m); vae_free(x); hipFree(cw); hipFree(cb); }
    hipError_t e = hipDeviceSynchronize();
    vae_pool_drain();
    safetensors_close(st);
    return e == hipSuccess ? 0 : -1;
}
