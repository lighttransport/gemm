/*
 * diffrt_rt.hip -- shared-library glue between PyTorch (ROCm) and the LightRT
 * HIP triangle kernel.
 *
 * The LightRT device-pointer API (lrt_hip_scene_trace_device & co.) lives in
 * lightrt_c_hip.hip without a public header and with a private lrt_hip_dbuffer
 * struct. Including the translation unit here gives this file access to those
 * structs so it can add the two features a torch caller needs:
 *   - wrapping an externally owned device pointer (torch tensor.data_ptr())
 *     as an lrt_hip_dbuffer without copies or ownership transfer;
 *   - running the trace kernels on the caller's (torch) HIP stream.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "lightrt_c_hip_device.h"
#include LIGHTRT_HIP_SOURCE


/* ---- fused-walk first step: the k_trace traversal as a __device__ function ---- */
template <unsigned W, unsigned STACK>
__device__ __forceinline__ void diffrt_trace_one(
    const uint32_t *__restrict__ nodes, const uint32_t *__restrict__ blocks,
    const uint32_t *__restrict__ rays, uint32_t *__restrict__ hits,
    uint32_t root, uint32_t ray_count,
    const float *__restrict__ wverts, uint32_t nwverts) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= ray_count) return;

    constexpr uint32_t node_stride = 8u * W;
    constexpr uint32_t block_stride = 10u * W;
    constexpr uint32_t prim_off = 9u * W;

    const size_t rb = (size_t)gid * 8u;
    float orgx = fu(rays[rb + 0u]), orgy = fu(rays[rb + 1u]),
          orgz = fu(rays[rb + 2u]);
    float tmin = fu(rays[rb + 3u]);
    float dirx = fu(rays[rb + 4u]), diry = fu(rays[rb + 5u]),
          dirz = fu(rays[rb + 6u]);
    float tmax = fu(rays[rb + 7u]);

    /* invd with the exact clamp from tri_ray_setup. */
    float invd[3];
    float dd[3] = {dirx, diry, dirz};
    for (int k = 0; k < 3; k++) {
        float d = dd[k];
        float inv = 1.0f / d;
        if (!(inv >= -LRT_HIP_INVD_MAX && inv <= LRT_HIP_INVD_MAX)) {
            float s = (d == 0.0f) ? 1.0f : d;
            inv = (s < 0.0f) ? -LRT_HIP_INVD_MAX : LRT_HIP_INVD_MAX;
        }
        invd[k] = inv;
    }
    const float invdx = invd[0], invdy = invd[1], invdz = invd[2];
    HP_SLAB_SINV(dd, invdx, invdy, invdz);

    float best_t = tmax;
    float best_u = 0.0f, best_v = 0.0f;
    uint32_t best_prim = LRT_HIP_NO_HIT;

    uint32_t stk_ref[STACK];
    float stk_tn[STACK];
    int sp = 0;
    stk_ref[0] = root;
    stk_tn[0] = tmin;
    sp = 1;

    while (sp > 0) {
        sp--;
        uint32_t ref = stk_ref[sp];
        float tnear_e = stk_tn[sp];
        if (tnear_e >= best_t) continue;

        if ((ref & LRT_HIP_LEAF_BIT) != 0u) {
            uint32_t blk0 = (ref & 0x7FFFFFFFu) >> 4u;
            uint32_t nblk = ref & 0xFu;
            for (uint32_t b = 0u; b < nblk; b++) {
                size_t bb = (size_t)(blk0 + b) * block_stride;
                for (uint32_t lane = 0u; lane < W; lane++) {
                    uint32_t prim = blocks[bb + prim_off + lane];
                    if (prim == LRT_HIP_NO_HIT) continue;
                    if (prim < nwverts) {
                        float tw, uw, vw;
                        if (hp_woop_lane(wverts, prim, orgx, orgy, orgz, dirx, diry, dirz,
                                         tmin, best_t, &tw, &uw, &vw)) {
                            best_t = tw; best_u = uw; best_v = vw; best_prim = prim;
                        }
                        continue;
                    }
                    float v0x = fu(blocks[bb + 0u * W + lane]);
                    float v0y = fu(blocks[bb + 1u * W + lane]);
                    float v0z = fu(blocks[bb + 2u * W + lane]);
                    float e1x = fu(blocks[bb + 3u * W + lane]);
                    float e1y = fu(blocks[bb + 4u * W + lane]);
                    float e1z = fu(blocks[bb + 5u * W + lane]);
                    float e2x = fu(blocks[bb + 6u * W + lane]);
                    float e2y = fu(blocks[bb + 7u * W + lane]);
                    float e2z = fu(blocks[bb + 8u * W + lane]);
                    float px = diry * e2z - dirz * e2y;
                    float py = dirz * e2x - dirx * e2z;
                    float pz = dirx * e2y - diry * e2x;
                    float det = e1x * px + e1y * py + e1z * pz;
                    if (!(det <= -1e-12f || det >= 1e-12f)) continue;
                    float inv_det = 1.0f / det;
                    float tvx = orgx - v0x;
                    float tvy = orgy - v0y;
                    float tvz = orgz - v0z;
                    float uu = (tvx * px + tvy * py + tvz * pz) * inv_det;
                    if (!(uu >= 0.0f && uu <= 1.0f)) continue;
                    float qx = tvy * e1z - tvz * e1y;
                    float qy = tvz * e1x - tvx * e1z;
                    float qz = tvx * e1y - tvy * e1x;
                    float vv = (dirx * qx + diry * qy + dirz * qz) * inv_det;
                    if (!(vv >= 0.0f && uu + vv <= 1.0f)) continue;
                    float tt = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                    if (!(tt >= tmin && tt < best_t)) continue;
                    best_t = tt;
                    best_u = uu;
                    best_v = vv;
                    best_prim = prim;
                }
            }
            continue;
        }

        /* Interior node. */
        size_t nb = (size_t)(ref & 0x7FFFFFFFu) * node_stride;
        uint32_t nchildren = nodes[nb + 7u * W];

        uint32_t hit_ref[8];
        float hit_tn[8];
        int nhit = 0;
        for (uint32_t i = 0u; i < nchildren; i++) {
            float lo_x = fu(nodes[nb + 0u * W + i]);
            float lo_y = fu(nodes[nb + 1u * W + i]);
            float lo_z = fu(nodes[nb + 2u * W + i]);
            float hi_x = fu(nodes[nb + 3u * W + i]);
            float hi_y = fu(nodes[nb + 4u * W + i]);
            float hi_z = fu(nodes[nb + 5u * W + i]);
            float tlx = (lo_x - orgx) * sinvx;
            float thx = (hi_x - orgx) * sinvx;
            float tly = (lo_y - orgy) * sinvy;
            float thy = (hi_y - orgy) * sinvy;
            float tlz = (lo_z - orgz) * sinvz;
            float thz = (hi_z - orgz) * sinvz;
            float tnx = HP_TN(tlx, thx), tfx = HP_MAX(tlx, thx);
            float tny = HP_TN(tly, thy), tfy = HP_MAX(tly, thy);
            float tnz = HP_TN(tlz, thz), tfz = HP_MAX(tlz, thz);
            float tnear = HP_MAX(HP_MAX(tnx, tny), HP_MAX(tnz, tmin));
            float tfar = HP_MIN(HP_MIN(tfx, tfy), HP_MIN(tfz, best_t));
#ifdef LRT_TRI_SLAB_INFLATE
            tfar *= 0x1.00000ap+0f; /* 1 + 10u, as the CPU slab (Robust/Slab) */
#endif
            if (tnear <= tfar) {
                int j = nhit++;
                while (j > 0 && hit_tn[j - 1] > tnear) {
                    hit_tn[j] = hit_tn[j - 1];
                    hit_ref[j] = hit_ref[j - 1];
                    j--;
                }
                hit_tn[j] = tnear;
                hit_ref[j] = nodes[nb + 6u * W + i];
            }
        }
        /* Stack would overflow (unreachable for scenes accepted by
         * trace_stack_for, which sizes STACK to the tree depth). Degrade
         * gracefully: stop and return the closest hit found so far rather than
         * resetting it to a miss. */
        if ((uint32_t)sp + (uint32_t)nhit > STACK) break;
        for (int i = nhit - 1; i >= 0; i--) {
            stk_ref[sp] = hit_ref[i];
            stk_tn[sp] = hit_tn[i];
            sp++;
        }
    }

    size_t hb = (size_t)gid * 4u;
    hits[hb + 0u] =
        __float_as_uint(best_prim != LRT_HIP_NO_HIT ? best_t : 0.0f);
    hits[hb + 1u] = __float_as_uint(best_u);
    hits[hb + 2u] = __float_as_uint(best_v);
    hits[hb + 3u] = best_prim;
}

template <unsigned W, unsigned STACK>
__launch_bounds__(64) __global__ void k_trace_one(
    const uint32_t *__restrict__ nodes, const uint32_t *__restrict__ blocks,
    const uint32_t *__restrict__ rays, uint32_t *__restrict__ hits,
    uint32_t root, uint32_t ray_count,
    const float *__restrict__ wverts, uint32_t nwverts) {
    diffrt_trace_one<W, STACK>(nodes, blocks, rays, hits, root, ray_count, wverts, nwverts);
}

extern "C" {

/* Wrap an external device pointer. The returned buffer does not own `dptr`;
 * release it with lrt_hip_dbuffer_unwrap (never lrt_hip_dbuffer_free). */
lrt_hip_dbuffer *lrt_hip_dbuffer_wrap(void *dptr, size_t bytes) {
    if (!dptr || bytes == 0) return NULL;
    lrt_hip_dbuffer *b = (lrt_hip_dbuffer *)calloc(1, sizeof(lrt_hip_dbuffer));
    if (!b) return NULL;
    b->ptr = dptr;
    b->size = bytes;
    return b;
}

void lrt_hip_dbuffer_unwrap(lrt_hip_dbuffer *b) { free(b); }

/* Point the wrapped pointer at a new tensor (same wrapper, no allocation). */
void lrt_hip_dbuffer_rewrap(lrt_hip_dbuffer *b, void *dptr, size_t bytes) {
    if (!b) return;
    b->ptr = dptr;
    b->size = bytes;
}

/* Replace the engine stream with the caller's stream (e.g. torch's current HIP stream). The caller
 * keeps the original stream (lrt_hip_engine_stream_) and must restore it before
 * lrt_hip_engine_destroy, which destroys whatever stream the engine holds. No global state: an
 * engine freed and re-created at the same address must not inherit a stale stream. */
int lrt_hip_engine_set_stream(lrt_hip_engine *e, void *stream) {
    if (!e || !stream) return -1;
    e->stream = (hipStream_t)stream;
    return 0;
}

int lrt_hip_engine_device(const lrt_hip_engine *e) { return e ? e->device : -1; }

const char *diffrt_rt_version(void) { return "diffrt_rt 0.1 (" __DATE__ ")"; }


int diffrt_trace_one_device(lrt_hip_engine *e, lrt_hip_scene *s,
                            const lrt_hip_dbuffer *rays, uint32_t n,
                            lrt_hip_dbuffer *hits, lrt_result *err) {
    if (!e || !s || !rays || !hits || n == 0 ||
        rays->size < (size_t)n * sizeof(lrt_ray) ||
        hits->size < (size_t)n * sizeof(lrt_hit)) {
        if (err) *err = LRT_RESULT_INVALID_ARGUMENT;
        return -1;
    }
    const uint32_t W = s->layout, S = s->stack, root = s->root;
    if (s->prim_kind != HIP_PRIM_TRI) { if (err) *err = LRT_RESULT_UNSUPPORTED; return -1; }
#define DIFFRT_LAUNCH_ONE(w, st)                                              \
    hipLaunchKernelGGL((k_trace_one<w, st>), dim3((n + 63u) / 64u), dim3(64), \
                       0, e->stream, s->d_nodes, s->d_blocks,                 \
                       (const uint32_t *)rays->ptr, (uint32_t *)hits->ptr,    \
                       root, n, s->d_wverts, s->nwverts)
    if (W == 4u) {
        if (S == 32u) DIFFRT_LAUNCH_ONE(4, 32);
        else if (S == 64u) DIFFRT_LAUNCH_ONE(4, 64);
        else if (S == 128u) DIFFRT_LAUNCH_ONE(4, 128);
        else DIFFRT_LAUNCH_ONE(4, 256);
    } else {
        if (S == 32u) DIFFRT_LAUNCH_ONE(8, 32);
        else if (S == 64u) DIFFRT_LAUNCH_ONE(8, 64);
        else if (S == 128u) DIFFRT_LAUNCH_ONE(8, 128);
        else DIFFRT_LAUNCH_ONE(8, 256);
    }
#undef DIFFRT_LAUNCH_ONE
    hipError_t hr = hipGetLastError();
    if (hr != hipSuccess) { if (err) *err = LRT_RESULT_NOT_BUILT; return -1; }
    if ((hr = hipStreamSynchronize(e->stream)) != hipSuccess) { if (err) *err = LRT_RESULT_NOT_BUILT; return -1; }
    if (err) *err = LRT_RESULT_OK;
    return 0;
}

} /* extern "C" */
