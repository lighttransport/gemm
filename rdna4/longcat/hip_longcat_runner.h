/* hip_longcat_runner.h - native LongCat-Image DiT (RDNA4, no PyTorch). See hip_longcat_runner.c. */
#ifndef HIP_LONGCAT_RUNNER_H
#define HIP_LONGCAT_RUNNER_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct longcat_runner longcat_runner;
longcat_runner *longcat_init(int device, int verbose);
/* Quantized DiT from tools/longcat_quant.py (int8s/int8/fp8). */
int  longcat_load_dit(longcat_runner *r, const char *path);
/* PEFT adapter -> slot (B scaled by `scale` = alpha/r), or MARCUS align file -> slots slot..slot+n-1.
 * Returns the number of slots filled, <0 on error. */
int  longcat_load_lora(longcat_runner *r, int slot, const char *path, float scale);
/* One DiT forward for B batch elements with a shared joint attention over all B*(n_txt+n_img) tokens.
 *   slots[B]   LoRA slot per element (-1 = none); NULL = no LoRA
 *   img_in     [B, n_img, 64]  packed latents (target tokens then reference tokens)
 *   txt_in     [B, n_txt, 3584] prompt embeddings
 *   rope_cos/sin [n_txt+n_img, 128] (same positions for every element)
 *   mod_dbl [10,2,6,3072], mod_sgl [20,3,3072], mod_out [2,3072] host modulation (longcat_host.Modulation)
 *   out        [B, n_img, 64]
 *   dbg_blocks optional [30, B*(n_txt+n_img), 3072] residual stream after every block */
int  longcat_forward(longcat_runner *r, int B, const int *slots,
                     const float *img_in, int n_img, const float *txt_in, int n_txt,
                     const float *rope_cos, const float *rope_sin,
                     const float *mod_dbl, const float *mod_sgl, const float *mod_out,
                     float *out, float *dbg_blocks);
/* Qwen2.5-VL-7B text encoder (tools/pack_qwen25vl.py file). Host-side prep: longcat_te.py. */
int  longcat_te_load(longcat_runner *r, const char *path);
void longcat_te_free(longcat_runner *r);
/* pix [n, 1176], cos/sin [n, 80], win [n] -> out [n/4, 3584] */
int  longcat_te_vision(longcat_runner *r, const float *pix, int n, const float *cos_, const float *sin_, const int *win, float *out);
/* emb [n, 3584], cos/sin [n, 128] (M-RoPE), kvalid [n] -> out [n, 3584] final-norm hidden states */
int  longcat_te_lm(longcat_runner *r, const float *emb, int n, const float *cos_, const float *sin_, const int *kvalid, float *out);
void longcat_free(longcat_runner *r);
#ifdef __cplusplus
}
#endif
#endif
