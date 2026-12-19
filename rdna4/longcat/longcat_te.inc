/* longcat_te.inc - Qwen2.5-VL-7B text encoder (vision tower + LM) for LongCat-Image-Edit. Included by
 * hip_longcat_runner.c, so it shares that file's kernels and linear paths (lin(): FP8/BF16/INT8 per tensor).
 *
 * The host (longcat_te.py) does everything index-shaped: tokenising, the image -> pixel_values patching,
 * the embedding lookup, M-RoPE / 2-D vision RoPE tables, window ids and the padding mask. The GPU does
 * the math.
 *
 * Window attention runs as a mask (key j visible to query i iff win[j] == win[i]), not HF's token reorder.
 * Attention is permutation-equivariant and the RoPE rows travel with their tokens, so the two match.
 */
#define TE_LAYERS 28
#define TE_DIM 3584
#define TE_FF 18944
#define TE_H 28
#define TE_HKV 4
#define TE_HD 128
#define VT_BLOCKS 32
#define VT_DIM 1280
#define VT_FF 3420
#define VT_H 16
#define VT_HD 80

enum { T_Q, T_K, T_V, T_O, T_G, T_U, T_D, T_N };
enum { V_QKV, V_PROJ, V_G, V_U, V_D, V_N };

struct lc_te {
    lc_lin lm[TE_LAYERS][T_N]; float *ln1[TE_LAYERS], *ln2[TE_LAYERS], *norm;
    lc_lin vt[VT_BLOCKS][V_N]; float *vn1[VT_BLOCKS], *vn2[VT_BLOCKS];
    lc_lin patch, m0, m2; float *ln_q;
};

static void free_lin(lc_lin *L) {
    hipFree(L->w); if (L->wscale) hipFree(L->wscale); if (L->bias) hipFree(L->bias); if (L->smooth) hipFree(L->smooth);
    memset(L, 0, sizeof *L);
}

void longcat_te_free(longcat_runner *r) {
    struct lc_te *t = r ? r->te : NULL; if (!t) return;
    for (int l = 0; l < TE_LAYERS; l++) { for (int j = 0; j < T_N; j++) free_lin(&t->lm[l][j]); hipFree(t->ln1[l]); hipFree(t->ln2[l]); }
    for (int b = 0; b < VT_BLOCKS; b++) { for (int j = 0; j < V_N; j++) free_lin(&t->vt[b][j]); hipFree(t->vn1[b]); hipFree(t->vn2[b]); }
    free_lin(&t->patch); free_lin(&t->m0); free_lin(&t->m2); hipFree(t->norm); hipFree(t->ln_q);
    free(t); r->te = NULL;
}

static int te_lin(st_context *st, const char *base, lc_lin *L) { int f = 0; return load_lin(st, base, L, &f); }
static float *te_vec(st_context *st, const char *k) { int i = need(st, k); return i < 0 ? NULL : up_f32_from(st, i); }

int longcat_te_load(longcat_runner *r, const char *path) {
    longcat_te_free(r);
    st_context *st = safetensors_open(path); if (!st) return -1;
    struct lc_te *t = calloc(1, sizeof *t); r->te = t;
    static const char *const lmn[T_N] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    static const char *const vtn[V_N] = {"attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    char b[256]; int rc = 0;
    for (int l = 0; l < TE_LAYERS && !rc; l++) {
        for (int j = 0; j < T_N && !rc; j++) { snprintf(b, sizeof b, "model.layers.%d.%s", l, lmn[j]); rc = te_lin(st, b, &t->lm[l][j]); }
        snprintf(b, sizeof b, "model.layers.%d.input_layernorm.weight", l); t->ln1[l] = te_vec(st, b);
        snprintf(b, sizeof b, "model.layers.%d.post_attention_layernorm.weight", l); t->ln2[l] = te_vec(st, b);
        if (!t->ln1[l] || !t->ln2[l]) rc = -1;
    }
    for (int v = 0; v < VT_BLOCKS && !rc; v++) {
        for (int j = 0; j < V_N && !rc; j++) { snprintf(b, sizeof b, "visual.blocks.%d.%s", v, vtn[j]); rc = te_lin(st, b, &t->vt[v][j]); }
        snprintf(b, sizeof b, "visual.blocks.%d.norm1.weight", v); t->vn1[v] = te_vec(st, b);
        snprintf(b, sizeof b, "visual.blocks.%d.norm2.weight", v); t->vn2[v] = te_vec(st, b);
        if (!t->vn1[v] || !t->vn2[v]) rc = -1;
    }
    if (!rc) rc = te_lin(st, "visual.patch_embed.proj", &t->patch) | te_lin(st, "visual.merger.mlp.0", &t->m0) |
                  te_lin(st, "visual.merger.mlp.2", &t->m2);
    if (!rc) { t->norm = te_vec(st, "model.norm.weight"); t->ln_q = te_vec(st, "visual.merger.ln_q.weight"); if (!t->norm || !t->ln_q) rc = -1; }
    safetensors_close(st);
    if (rc) { fprintf(stderr, "longcat: text encoder load failed (%s)\n", path); longcat_te_free(r); return -1; }
    if (r->verbose) { size_t fr, tot; hipMemGetInfo(&fr, &tot); fprintf(stderr, "longcat: Qwen2.5-VL loaded, %.2f/%.2f GB free\n", fr/1e9, tot/1e9); }
    return 0;
}

static void te_rms(longcat_runner *r, float *out, const float *x, const float *w, int M, int D) {
    float eps = 1e-6f; void *a[] = {&out, &x, &w, &D, &eps};
    hipModuleLaunchKernel(r->f_rmsnorm, (unsigned)M, 1, 1, 256, 1, 1, 0, NULL, a, NULL);
}
static void te_add(longcat_runner *r, float *x, const float *y, long n) { L1(r->f_add, (n+255)/256, 256, &x, &y, &n); }
static void te_rope(longcat_runner *r, float *x, const float *c, const float *s, int M, int H, int hd, int ld) {
    long n = (long)M*H*(hd/2); L1(r->f_rope_half, (n+255)/256, 256, &x, &c, &s, &M, &H, &hd, &ld);
}
static void te_attn(longcat_runner *r, float *O, const float *Q, const float *K, const float *V, int N, int H, int Hkv, int hd,
                    int ldq, int ldkv, int ldo, int causal, const int *kvalid, const int *win) {
    float sc = 1.0f/sqrtf((float)hd);
    void *a[] = {&O, &Q, &K, &V, &N, &H, &Hkv, &hd, &ldq, &ldkv, &ldo, &sc, &causal, &kvalid, &win};
    hipModuleLaunchKernel(r->f_attn, (unsigned)N, (unsigned)H, 1, 32, 1, 1, 0, NULL, a, NULL);
}

/* pix [n_patch, 1176] (processor order), cos/sin [n_patch, 80], win [n_patch] window id -> out [n_patch/4, 3584] */
int longcat_te_vision(longcat_runner *r, const float *pix, int n, const float *cos_, const float *sin_, const int *win, float *out) {
    struct lc_te *t = r->te; if (!t) return -1;
    size_t D = VT_DIM;
    float *x, *nb, *qkv, *att, *g, *u, *tmp, *cs, *sn, *dp; int *dw, *full = NULL;
    hipMalloc((void **)&x, n*D*4); hipMalloc((void **)&nb, n*D*4); hipMalloc((void **)&qkv, n*3*D*4);
    hipMalloc((void **)&att, n*D*4); hipMalloc((void **)&g, (size_t)n*VT_FF*4); hipMalloc((void **)&u, (size_t)n*VT_FF*4);
    hipMalloc((void **)&tmp, (size_t)(n/4)*5120*4);
    cs = up(cos_, (size_t)n*VT_HD*4); sn = up(sin_, (size_t)n*VT_HD*4); dw = up(win, (size_t)n*4); dp = up(pix, (size_t)n*1176*4);
    lin(r, x, dp, &t->patch, n, -1);
    for (int b = 0; b < VT_BLOCKS; b++) {
        lc_lin *W = t->vt[b]; int fullatt = (b == 7 || b == 15 || b == 23 || b == 31);
        te_rms(r, nb, x, t->vn1[b], n, VT_DIM);
        lin(r, qkv, nb, &W[V_QKV], n, -1);
        te_rope(r, qkv, cs, sn, n, VT_H, VT_HD, 3*VT_DIM);            /* q */
        te_rope(r, qkv + VT_DIM, cs, sn, n, VT_H, VT_HD, 3*VT_DIM);   /* k */
        te_attn(r, att, qkv, qkv + VT_DIM, qkv + 2*VT_DIM, n, VT_H, VT_H, VT_HD, 3*VT_DIM, 3*VT_DIM, VT_DIM, 0, NULL, fullatt ? full : dw);
        lin(r, nb, att, &W[V_PROJ], n, -1); te_add(r, x, nb, (long)n*D);
        te_rms(r, nb, x, t->vn2[b], n, VT_DIM);
        lin(r, g, nb, &W[V_G], n, -1); lin(r, u, nb, &W[V_U], n, -1);
        long ne = (long)n*VT_FF; L1(r->f_silu_mul, (ne+255)/256, 256, &g, &u, &ne);
        lin(r, nb, g, &W[V_D], n, -1); te_add(r, x, nb, (long)n*D);
    }
    /* merger: RMSNorm -> [n/4, 5120] (4 consecutive patches) -> Linear -> GELU(erf) -> Linear */
    te_rms(r, nb, x, t->ln_q, n, VT_DIM);
    lin(r, tmp, nb, &t->m0, n/4, -1);
    long ne = (long)(n/4)*5120; L1(r->f_gelu_erf, (ne+255)/256, 256, &tmp, &ne);
    float *o; hipMalloc((void **)&o, (size_t)(n/4)*TE_DIM*4);
    lin(r, o, tmp, &t->m2, n/4, -1);
    hipMemcpy(out, o, (size_t)(n/4)*TE_DIM*4, hipMemcpyDeviceToHost);
    hipError_t e = hipDeviceSynchronize();
    float *fr[] = {x, nb, qkv, att, g, u, tmp, cs, sn, dp, o};
    for (size_t i = 0; i < sizeof fr/sizeof fr[0]; i++) hipFree(fr[i]);
    hipFree(dw);
    return e == hipSuccess ? 0 : -1;
}

/* emb [n, 3584] input embeddings (image rows already substituted), cos/sin [n, 128] M-RoPE tables,
 * kvalid [n] attention mask -> out [n, 3584] = final-norm hidden states (HF hidden_states[-1]). */
int longcat_te_lm(longcat_runner *r, const float *emb, int n, const float *cos_, const float *sin_, const int *kvalid, float *out) {
    struct lc_te *t = r->te; if (!t) return -1;
    size_t D = TE_DIM, KV = TE_HKV*TE_HD;
    float *x, *nb, *q, *k, *v, *att, *g, *u, *cs, *sn; int *dk;
    hipMalloc((void **)&nb, n*D*4); hipMalloc((void **)&q, n*D*4); hipMalloc((void **)&k, n*KV*4); hipMalloc((void **)&v, n*KV*4);
    hipMalloc((void **)&att, n*D*4); hipMalloc((void **)&g, (size_t)n*TE_FF*4); hipMalloc((void **)&u, (size_t)n*TE_FF*4);
    x = up(emb, n*D*4); cs = up(cos_, (size_t)n*TE_HD*4); sn = up(sin_, (size_t)n*TE_HD*4); dk = up(kvalid, (size_t)n*4);
    if (!x || !g || !u) { fprintf(stderr, "longcat: OOM in text encoder\n"); return -1; }
    int nl = getenv("LONGCAT_TE_LAYERS") ? atoi(getenv("LONGCAT_TE_LAYERS")) : TE_LAYERS;
    for (int l = 0; l < nl; l++) {
        lc_lin *W = t->lm[l];
        te_rms(r, nb, x, t->ln1[l], n, TE_DIM);
        lin(r, q, nb, &W[T_Q], n, -1); lin(r, k, nb, &W[T_K], n, -1); lin(r, v, nb, &W[T_V], n, -1);
        te_rope(r, q, cs, sn, n, TE_H, TE_HD, TE_DIM); te_rope(r, k, cs, sn, n, TE_HKV, TE_HD, (int)KV);
        te_attn(r, att, q, k, v, n, TE_H, TE_HKV, TE_HD, TE_DIM, (int)KV, TE_DIM, 1, dk, NULL);
        lin(r, nb, att, &W[T_O], n, -1); te_add(r, x, nb, (long)n*D);
        te_rms(r, nb, x, t->ln2[l], n, TE_DIM);
        lin(r, g, nb, &W[T_G], n, -1); lin(r, u, nb, &W[T_U], n, -1);
        long ne = (long)n*TE_FF; L1(r->f_silu_mul, (ne+255)/256, 256, &g, &u, &ne);
        lin(r, nb, g, &W[T_D], n, -1); te_add(r, x, nb, (long)n*D);
    }
    te_rms(r, nb, x, t->norm, n, TE_DIM);
    hipMemcpy(out, nb, n*D*4, hipMemcpyDeviceToHost);
    hipError_t e = hipDeviceSynchronize();
    float *fr[] = {x, nb, q, k, v, att, g, u, cs, sn};
    for (size_t i = 0; i < sizeof fr/sizeof fr[0]; i++) hipFree(fr[i]);
    hipFree(dk);
    return e == hipSuccess ? 0 : -1;
}

/* debug: apply lc_rope_half to host rows x [M, ld] in place */
int longcat_debug_rope(longcat_runner *r, float *x, int M, int H, int hd, int ld, const float *c, const float *s) {
    float *dx = up(x, (size_t)M*ld*4), *dc = up(c, (size_t)M*hd*4), *ds = up(s, (size_t)M*hd*4);
    te_rope(r, dx, dc, ds, M, H, hd, ld);
    hipMemcpy(x, dx, (size_t)M*ld*4, hipMemcpyDeviceToHost); hipError_t e = hipDeviceSynchronize();
    hipFree(dx); hipFree(dc); hipFree(ds); return e == hipSuccess ? 0 : -1;
}
