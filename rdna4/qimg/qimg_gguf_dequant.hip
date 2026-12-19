/* GGUF weight dequant to BF16 for the streamed Qwen-Image DiT (HIPRTC module).
 * Native GGUF block layouts, row-major W[n_rows, n_cols] (n_cols = K, a multiple of the block size).
 * Q4_K / Q5_K / Q6_K: ported from rdna4/llm/hip_llm_runner.c (dequant_*_to_bf16); grid (n_rows, n_cols/256),
 * 256 threads, one element per thread. Q8_0 uses the unpadded 34-byte GGUF block (the LLM runner pads to 36).
 * BF16 rows (F16/BF16/F32 tensors are not handled here). */

typedef unsigned short bf16_raw;
typedef unsigned short half_raw;
__device__ __forceinline__ float half_to_float(half_raw h) {
    unsigned s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { int ee = -1; do { ee++; m <<= 1; } while (!(m & 0x400u)); m &= 0x3FFu; f = (s << 31) | ((unsigned)(127 - 15 - ee) << 23) | (m << 13); }
    } else if (e == 31) f = (s << 31) | 0x7F800000u | (m << 13);
    else f = (s << 31) | ((e + 112u) << 23) | (m << 13);
    return __uint_as_float(f);
}
__device__ __forceinline__ bf16_raw f32_to_bf16(float v) {
    unsigned u = __float_as_uint(v);
    return (bf16_raw)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

extern "C" __global__ void gg_q4_K_bf16(bf16_raw *dst, const unsigned char *mat, int n_rows, int n_cols) {
    int row = blockIdx.x, b = blockIdx.y;
    const unsigned char *bp = mat + (size_t)row * (n_cols / 256) * 144 + (size_t)b * 144;
    float d = half_to_float(*(const half_raw *)bp), dmin = half_to_float(*(const half_raw *)(bp + 2));
    const unsigned char *sc = bp + 4, *qs = bp + 16;
    int tid = threadIdx.x, sub = tid >> 5, idx = tid & 31, j = sub >> 1, is = sub;
    unsigned char sv, mv;
    if (is < 4) { sv = sc[is] & 63; mv = sc[is + 4] & 63; }
    else { sv = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); mv = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
    unsigned char q = qs[j * 32 + idx];
    int nib = (sub & 1) ? (q >> 4) : (q & 0xF);
    float val = d * (float)sv * (float)nib - dmin * (float)mv;
    dst[(size_t)row * n_cols + (size_t)b * 256 + j * 64 + ((sub & 1) ? 32 : 0) + idx] = f32_to_bf16(val);
}

extern "C" __global__ void gg_q5_K_bf16(bf16_raw *dst, const unsigned char *mat, int n_rows, int n_cols) {
    int row = blockIdx.x, b = blockIdx.y;
    const unsigned char *bp = mat + (size_t)row * (n_cols / 256) * 176 + (size_t)b * 176;
    float d = half_to_float(*(const half_raw *)bp), dmin = half_to_float(*(const half_raw *)(bp + 2));
    const unsigned char *sc = bp + 4, *qh = bp + 16, *qs = bp + 48;
    int tid = threadIdx.x, sub = tid >> 5, idx = tid & 31, j = sub >> 1, is = sub;
    unsigned char sv, mv;
    if (is < 4) { sv = sc[is] & 63; mv = sc[is + 4] & 63; }
    else { sv = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); mv = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
    int shift = (sub & 1) ? (2 * j + 1) : (2 * j);
    int hb = (qh[idx] >> shift) & 1;
    unsigned char q = qs[j * 32 + idx];
    int w = ((sub & 1) ? (q >> 4) : (q & 0xF)) | (hb << 4);
    float val = d * (float)sv * (float)w - dmin * (float)mv;
    dst[(size_t)row * n_cols + (size_t)b * 256 + j * 64 + ((sub & 1) ? 32 : 0) + idx] = f32_to_bf16(val);
}

extern "C" __global__ void gg_q6_K_bf16(bf16_raw *dst, const unsigned char *mat, int n_rows, int n_cols) {
    int row = blockIdx.x, b = blockIdx.y;
    const unsigned char *bp = mat + (size_t)row * (n_cols / 256) * 210 + (size_t)b * 210;
    float d = half_to_float(*(const half_raw *)(bp + 208));
    int tid = threadIdx.x, hf = tid >> 7, pos = tid & 127, qi = pos >> 5, l = pos & 31, is = l >> 4;
    int ql = bp[hf * 64 + ((qi & 1) ? (l + 32) : l)];
    int qhb = (bp[128 + hf * 32 + l] >> (qi * 2)) & 3;
    int q = (int)(((qi < 2) ? (ql & 0xF) : (ql >> 4)) | (qhb << 4)) - 32;
    int scale = (int)(signed char)bp[192 + hf * 8 + (is + qi * 2)];
    dst[(size_t)row * n_cols + (size_t)b * 256 + tid] = f32_to_bf16(d * (float)scale * (float)q);
}

/* Q8_0: [d f16][int8 qs[32]] = 34 bytes per 32 elements. Grid (n_rows, n_cols/256), 256 threads. */
extern "C" __global__ void gg_q8_0_bf16(bf16_raw *dst, const unsigned char *mat, int n_rows, int n_cols) {
    int row = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    if (c >= n_cols) return;
    const unsigned char *bp = mat + (size_t)row * (n_cols / 32) * 34 + (size_t)(c >> 5) * 34;
    float d = half_to_float((half_raw)(bp[0] | (bp[1] << 8)));
    dst[(size_t)row * n_cols + c] = f32_to_bf16(d * (float)(signed char)bp[2 + (c & 31)]);
}
