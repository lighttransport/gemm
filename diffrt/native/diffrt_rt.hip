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

} /* extern "C" */
