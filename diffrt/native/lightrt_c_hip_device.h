/*
 * lightrt_c_hip_device.h -- public declarations for the device-pointer API of
 * LightRT's HIP backend (defined in lightrt_c_hip.hip, which ships without a
 * header for these entry points) plus the diffrt additions from diffrt_rt.hip.
 *
 * Also back-fills enumerators/types that lightrt_c_hip.hip uses but the
 * committed lightrt_c_hip.h (76 lines) does not declare. Include this header
 * BEFORE lightrt_c_hip.h / lightrt_c_hip.hip.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef DIFFRT_LIGHTRT_C_HIP_DEVICE_H
#define DIFFRT_LIGHTRT_C_HIP_DEVICE_H

#include <stddef.h>
#include <stdint.h>
#include "lightrt_c.h"
#include "lightrt_c_tri.h"
#include "lightrt_c_hip.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Capability bits beyond lrt_hip_caps (header is behind the .hip source). */
#ifndef LRT_HIP_CAP_WMMA
#define LRT_HIP_CAP_WMMA (1u << 2)
#define LRT_HIP_CAP_INT8 (1u << 3)
#define LRT_HIP_CAP_INT4 (1u << 4)
#define LRT_HIP_CAP_FP8  (1u << 5)
#endif

typedef enum lrt_hip_trace_mode {
    LRT_HIP_TRACE_EXACT_FP32 = 0 /* only mode implemented */
} lrt_hip_trace_mode;

typedef struct lrt_hip_scene lrt_hip_scene;
typedef struct lrt_hip_dbuffer lrt_hip_dbuffer;

/* --- scenes (device resident) --- */
lrt_hip_scene *lrt_hip_scene_upload(lrt_hip_engine *e, const lrt_tri_scene *s, lrt_result *err);
void lrt_hip_scene_free(lrt_hip_engine *e, lrt_hip_scene *s);
int lrt_hip_scene_trace(lrt_hip_engine *e, lrt_hip_scene *s, const lrt_ray *rays, uint32_t n,
                        lrt_hit *out, lrt_result *err);
int lrt_hip_scene_occluded(lrt_hip_engine *e, lrt_hip_scene *s, const lrt_ray *rays, uint32_t n,
                           uint8_t *out, lrt_result *err);
int lrt_hip_scene_refit(lrt_hip_engine *e, lrt_hip_scene *s, const float *vertices, uint32_t ntris,
                        lrt_result *err);

/* --- device buffers --- */
lrt_hip_dbuffer *lrt_hip_dbuffer_alloc(lrt_hip_engine *e, size_t bytes, lrt_result *err);
void lrt_hip_dbuffer_free(lrt_hip_engine *e, lrt_hip_dbuffer *b);
void *lrt_hip_dbuffer_ptr(lrt_hip_dbuffer *b);
size_t lrt_hip_dbuffer_size(const lrt_hip_dbuffer *b);
int lrt_hip_dbuffer_upload(lrt_hip_engine *e, lrt_hip_dbuffer *b, const void *src, size_t bytes, lrt_result *err);
int lrt_hip_dbuffer_download(lrt_hip_engine *e, const lrt_hip_dbuffer *b, void *dst, size_t bytes, lrt_result *err);

/* --- device-pointer trace/refit (synchronize the engine stream on return) --- */
int lrt_hip_scene_trace_device(lrt_hip_engine *e, lrt_hip_scene *s, const lrt_hip_dbuffer *rays,
                               uint32_t n, lrt_hip_dbuffer *hits, lrt_result *err);
int lrt_hip_scene_trace_normals_device(lrt_hip_engine *e, lrt_hip_scene *s, const lrt_hip_dbuffer *rays,
                                       uint32_t n, lrt_hip_dbuffer *hits, lrt_hip_dbuffer *normals,
                                       lrt_result *err);
int lrt_hip_scene_occluded_device(lrt_hip_engine *e, lrt_hip_scene *s, const lrt_hip_dbuffer *rays,
                                  uint32_t n, lrt_hip_dbuffer *occluded, lrt_result *err);
int lrt_hip_scene_refit_device(lrt_hip_engine *e, lrt_hip_scene *s, const lrt_hip_dbuffer *vertices,
                               uint32_t ntris, lrt_result *err);
void *lrt_hip_engine_stream_(const lrt_hip_engine *e);

/* --- diffrt additions (diffrt_rt.hip) --- */
lrt_hip_dbuffer *lrt_hip_dbuffer_wrap(void *dptr, size_t bytes);   /* non-owning */
void lrt_hip_dbuffer_rewrap(lrt_hip_dbuffer *b, void *dptr, size_t bytes);
void lrt_hip_dbuffer_unwrap(lrt_hip_dbuffer *b);
int lrt_hip_engine_set_stream(lrt_hip_engine *e, void *hip_stream); /* non-NULL; restore the original before destroy */
int lrt_hip_engine_device(const lrt_hip_engine *e);
const char *diffrt_rt_version(void);

#ifdef __cplusplus
}
#endif
#endif
