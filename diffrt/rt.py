"""ctypes binding of libdiffrt_rt.so: LightRT triangle BVH (CPU build) + HIP trace on torch tensors.

Import torch before this module so both share one HIP runtime instance. All device
entry points synchronize the engine stream before returning, and `Scene.trace`
synchronizes torch's current stream before launching, so no explicit sync is needed
around calls from torch code.
"""
import ctypes as C
import os
from pathlib import Path

import numpy as np
import torch

_LIB = None
LIB_PATH = Path(__file__).parent / 'native' / 'libdiffrt_rt.so'

RAY_DTYPE = np.dtype([('org', np.float32, 3), ('tmin', np.float32), ('dir', np.float32, 3), ('tmax', np.float32)])
HIT_DTYPE = np.dtype([('t', np.float32), ('u', np.float32), ('v', np.float32), ('prim_id', np.uint32)])
NO_HIT = 0xFFFFFFFF
RESULT_NAMES = ['OK', 'INVALID_ARGUMENT', 'OUT_OF_MEMORY', 'CANCELED', 'NOT_BUILT',
                'TRAVERSAL_OVERFLOW', 'INVALID_BOUNDS', 'BUILD_LIMIT', 'UNSUPPORTED']
QUALITY = dict(fast=0, default=1, hq=2)
BATCH = dict(auto=0, coherent=1, incoherent=2)


class RtError(RuntimeError):
    pass


class _BuildOptions(C.Structure):
    _fields_ = [('quality', C.c_int), ('layout', C.c_int), ('max_leaf_size', C.c_uint), ('num_threads', C.c_uint)]


class _EngineOptions(C.Structure):
    _fields_ = [('device_index', C.c_int), ('flags', C.c_uint32)]


def lib():
    global _LIB
    if _LIB is None:
        if not LIB_PATH.is_file():
            raise RtError(f'{LIB_PATH} missing: run make -C diffrt/native')
        L = C.CDLL(str(LIB_PATH), mode=os.RTLD_GLOBAL)
        P = C.c_void_p
        sig = {
            'lrt_tri_scene_build_indexed': (P, [P, C.c_size_t, P, C.c_size_t, P, P]),
            'lrt_tri_scene_free': (None, [P]),
            'lrt_tri_scene_refit': (C.c_int, [P, P, C.c_size_t]),
            'lrt_tri_intersect1N': (None, [P, P, P, C.c_size_t, C.c_int]),
            'lrt_tri_occluded1N': (None, [P, P, P, C.c_size_t, C.c_int]),
            'lrt_hip_engine_create': (P, [P, P]),
            'lrt_hip_engine_destroy': (None, [P]),
            'lrt_hip_engine_device_name': (C.c_char_p, [P]),
            'lrt_hip_engine_last_error': (C.c_char_p, [P]),
            'lrt_hip_engine_device': (C.c_int, [P]),
            'lrt_hip_engine_set_stream': (C.c_int, [P, P]),
            'lrt_hip_engine_stream_': (P, [P]),
            'lrt_hip_scene_upload': (P, [P, P, P]),
            'lrt_hip_scene_free': (None, [P, P]),
            'lrt_hip_dbuffer_wrap': (P, [P, C.c_size_t]),
            'lrt_hip_dbuffer_rewrap': (None, [P, P, C.c_size_t]),
            'lrt_hip_dbuffer_unwrap': (None, [P]),
            'lrt_hip_scene_trace_device': (C.c_int, [P, P, P, C.c_uint32, P, P]),
            'lrt_hip_scene_occluded_device': (C.c_int, [P, P, P, C.c_uint32, P, P]),
            'lrt_hip_scene_refit_device': (C.c_int, [P, P, P, C.c_uint32, P]),
            'diffrt_trace_one_device': (C.c_int, [P, P, P, C.c_uint32, P, P]),
            'diffrt_sss_walk_device': (C.c_int, [P, P, P, P, P, P, P, P, P, P, P, C.c_uint32, C.c_uint32,
                                               C.c_float, C.c_uint32, C.c_uint64, P, P, P, P, P, P, P]),
            'diffrt_burley_probe_device': (C.c_int, [P, P, P, P, P, P, P, P, P, P, C.c_uint32, C.c_uint32,
                                                     C.c_uint32, P, P, P]),
            'diffrt_rt_version': (C.c_char_p, []),
        }
        for name, (res, args) in sig.items():
            fn = getattr(L, name, None)
            if fn is None and name in ('diffrt_trace_one_device', 'diffrt_sss_walk_device', 'diffrt_burley_probe_device'):  # optional newer entries
                continue
            fn.restype, fn.argtypes = res, args
        _LIB = L
    return _LIB


def _check(err, what, engine=None):
    if err.value != 0:
        name = RESULT_NAMES[err.value] if err.value < len(RESULT_NAMES) else err.value
        msg = lib().lrt_hip_engine_last_error(engine).decode() if engine else ''
        raise RtError(f'{what}: {name} {msg}'.strip())


def _dptr(t: torch.Tensor):
    assert t.is_cuda and t.is_contiguous(), 'device-contiguous tensor required'
    return C.c_void_p(t.data_ptr()), t.numel() * t.element_size()


class Engine:
    """One HIP engine (compiles the trace kernel at creation; reuse it)."""

    def __init__(self, device: int | None = None):
        L = lib()
        dev = torch.cuda.current_device() if device is None else device
        opts = _EngineOptions(dev, 0)
        err = C.c_int(0)
        self.ptr = L.lrt_hip_engine_create(C.byref(opts), C.byref(err))
        if not self.ptr:
            _check(err, 'lrt_hip_engine_create')
        self.device = L.lrt_hip_engine_device(self.ptr)
        if self.device != dev:
            raise RtError(f'engine device {self.device} != torch device {dev}')
        self.name = L.lrt_hip_engine_device_name(self.ptr).decode()
        self._wrap = [L.lrt_hip_dbuffer_wrap(C.c_void_p(16), 1) for _ in range(3)]
        self.torch_stream = None   # torch.cuda.Stream the engine kernels run on (None = engine's own stream)
        self._own_stream = L.lrt_hip_engine_stream_(self.ptr)   # restored before destroy (destroy frees it)

    def use_torch_stream(self, stream: torch.cuda.Stream | None = None):
        """Run LightRT kernels on torch's current (or given) stream."""
        stream = stream or torch.cuda.current_stream(self.device)
        if stream.cuda_stream == 0:          # torch's default (NULL) stream: keep the engine stream, sync explicitly
            self.restore_stream()
            return
        lib().lrt_hip_engine_set_stream(self.ptr, C.c_void_p(stream.cuda_stream))
        self.torch_stream = stream

    def restore_stream(self):
        lib().lrt_hip_engine_set_stream(self.ptr, C.c_void_p(self._own_stream))
        self.torch_stream = None

    def _sync_before_launch(self):
        """LightRT kernels run on their own stream unless use_torch_stream() was called: order them after torch work."""
        cur = torch.cuda.current_stream(self.device)
        if self.torch_stream is None or self.torch_stream.cuda_stream != cur.cuda_stream:
            cur.synchronize()

    def close(self):
        if getattr(self, 'ptr', None):
            L = lib()
            self.restore_stream()
            for w in self._wrap:
                L.lrt_hip_dbuffer_unwrap(w)
            L.lrt_hip_engine_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Scene:
    """Triangle scene: CPU BVH (`lrt_tri_scene_build_indexed`) plus a device copy for HIP tracing."""

    def __init__(self, engine: Engine | None, verts: np.ndarray, faces: np.ndarray, quality='default',
                 threads=0):
        L = lib()
        self.engine = engine
        self.verts = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
        self.faces = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
        opts = _BuildOptions(QUALITY[quality], 0, 0, threads)
        err = C.c_int(0)
        self.cpu = L.lrt_tri_scene_build_indexed(self.verts.ctypes.data_as(C.c_void_p), len(self.verts),
                                                 self.faces.ctypes.data_as(C.c_void_p), len(self.faces),
                                                 C.byref(opts), C.byref(err))
        if not self.cpu:
            _check(err, 'lrt_tri_scene_build_indexed')
        self.gpu = None
        if engine is not None:
            self.gpu = L.lrt_hip_scene_upload(engine.ptr, self.cpu, C.byref(err))
            if not self.gpu:
                _check(err, 'lrt_hip_scene_upload', engine.ptr)

    @classmethod
    def from_mesh(cls, engine, verts, faces, **kw):
        if isinstance(verts, torch.Tensor):
            verts = verts.detach().cpu().numpy()
        if isinstance(faces, torch.Tensor):
            faces = faces.detach().cpu().numpy()
        return cls(engine, verts, faces, **kw)

    @property
    def ntris(self):
        return len(self.faces)

    # ---- CPU reference paths -------------------------------------------------
    def trace_cpu(self, rays: np.ndarray, hint='auto') -> np.ndarray:
        rays = np.ascontiguousarray(rays).view(RAY_DTYPE).reshape(-1)
        hits = np.empty(len(rays), HIT_DTYPE)
        lib().lrt_tri_intersect1N(self.cpu, rays.ctypes.data_as(C.c_void_p), hits.ctypes.data_as(C.c_void_p),
                                  len(rays), BATCH[hint])
        return hits

    def occluded_cpu(self, rays: np.ndarray, hint='auto') -> np.ndarray:
        rays = np.ascontiguousarray(rays).view(RAY_DTYPE).reshape(-1)
        occ = np.empty(len(rays), np.uint8)
        lib().lrt_tri_occluded1N(self.cpu, rays.ctypes.data_as(C.c_void_p), occ.ctypes.data_as(C.c_void_p),
                                 len(rays), BATCH[hint])
        return occ.astype(bool)

    # ---- HIP device paths (torch tensors in, torch tensors out, no copies) ----
    def _device(self, fn, rays: torch.Tensor, out: torch.Tensor, what):
        assert self.gpu, 'scene has no device copy (engine=None)'
        L, e = lib(), self.engine
        assert rays.dtype == torch.float32 and rays.shape[-1] == 8, 'rays: (n,8) float32'
        n = rays.shape[0]
        e._sync_before_launch()
        p, b = _dptr(rays)
        L.lrt_hip_dbuffer_rewrap(e._wrap[0], p, b)
        p, b = _dptr(out)
        L.lrt_hip_dbuffer_rewrap(e._wrap[1], p, b)
        err = C.c_int(0)
        r = fn(e.ptr, self.gpu, e._wrap[0], n, e._wrap[1], C.byref(err))
        if r != 0:
            _check(err, what, e.ptr)
        return out

    def trace(self, rays: torch.Tensor) -> torch.Tensor:
        """rays (n,8) f32 [org, tmin, dir, tmax] -> hits (n,4) f32 viewed as {t,u,v,prim_id(bits)}."""
        rays = rays.contiguous()
        hits = torch.empty((rays.shape[0], 4), dtype=torch.float32, device=rays.device)
        return self._device(lib().lrt_hip_scene_trace_device, rays, hits, 'trace_device')

    def trace_one(self, rays: torch.Tensor) -> torch.Tensor:
        """Same as `trace`, but via the __device__ `diffrt_trace_one` traversal (fused-walk first step).
        Validated to be bit-identical to `trace` on the same rays."""
        fn = getattr(lib(), 'diffrt_trace_one_device', None)
        if fn is None:
            raise RuntimeError('libdiffrt_rt.so predates diffrt_trace_one_device; rebuild: make -C diffrt/native')
        rays = rays.contiguous()
        hits = torch.empty((rays.shape[0], 4), dtype=torch.float32, device=rays.device)
        return self._device(fn, rays, hits, 'diffrt_trace_one_device')

    def sss_walk_forward(self, pos, wdir, sigt, alpha, walk_mat, tri_mat, active, max_steps, g_aniso, seed,
                         store_steps=False):
        """Fused forward random-walk SSS: one kernel per walk, looping diffrt_trace_one on-device (no per-step host
        sync). Returns (logw (n,3), exited (n,) uint8, hits (n,4), rays (n,8), tts, state); with store_steps,
        tts/state are (max_steps,n) for a differentiable torch weight replay (else None). Forward only."""
        L, e = lib(), self.engine
        fn = getattr(L, 'diffrt_sss_walk_device', None)
        if fn is None or not self.gpu:
            raise RuntimeError('fused SSS walk unavailable in libdiffrt_rt.so; rebuild: make -C diffrt/native')
        n, dev = pos.shape[0], pos.device
        rays = torch.empty((n, 8), dtype=torch.float32, device=dev)
        hits = torch.empty((n, 4), dtype=torch.float32, device=dev)
        logw = torch.empty((n, 3), dtype=torch.float32, device=dev)
        exited = torch.empty((n,), dtype=torch.uint8, device=dev)
        tts = torch.zeros((max_steps, n), dtype=torch.float32, device=dev) if store_steps else None
        state = torch.zeros((max_steps, n), dtype=torch.uint8, device=dev) if store_steps else None
        # zero-initialised: steps after a walk's exit are never written, and the replay reduces over the whole
        # buffer (a stale 0*inf would poison the sum)
        lps = torch.zeros((max_steps, n), dtype=torch.float32, device=dev) if store_steps else None
        lpe = torch.zeros((max_steps, n), dtype=torch.float32, device=dev) if store_steps else None
        e._sync_before_launch()
        buffs = []

        def db(t):
            p, b = _dptr(t)
            d = L.lrt_hip_dbuffer_wrap(p, b)
            buffs.append(d)
            return d
        try:
            d_rays, d_hits = db(rays), db(hits)
            d_pos, d_wdir, d_sigt, d_alpha = db(pos), db(wdir), db(sigt), db(alpha)
            d_wm, d_tm = db(walk_mat), db(tri_mat)
            d_act = db(active) if active is not None else None
            d_lw, d_ex = db(logw), db(exited)
            d_tts = db(tts) if tts is not None else None
            d_state = db(state) if state is not None else None
            d_lps = db(lps) if lps is not None else None
            d_lpe = db(lpe) if lpe is not None else None
            err = C.c_int(0)
            r = fn(e.ptr, self.gpu, d_rays, d_hits, d_pos, d_wdir, d_sigt, d_alpha, d_wm, d_tm, d_act,
                   n, tri_mat.shape[0], float(g_aniso), int(max_steps), C.c_uint64(int(seed)),
                   d_lw, d_ex, d_tts, d_state, d_lps, d_lpe, C.byref(err))
            if r != 0:
                _check(err, 'diffrt_sss_walk_device', e.ptr)
        finally:
            for d in buffs:
                L.lrt_hip_dbuffer_unwrap(d)
        return logw, exited, hits, rays, tts, state, lps, lpe

    def burley_probe(self, start, dirn, remaining, walk_mat, tri_mat, active, max_hits):
        """Fused Burley probe (forward): the max_hits sequential probe traces run in one kernel; returns per-candidate
        hit records (n,max_hits,4) and ok flags (n,max_hits) for the torch pdf/weight/pick."""
        L, e = lib(), self.engine
        fn = getattr(L, 'diffrt_burley_probe_device', None)
        if fn is None or not self.gpu:
            raise RuntimeError('fused Burley probe unavailable in libdiffrt_rt.so; rebuild: make -C diffrt/native')
        n, dev = start.shape[0], start.device
        rays = torch.zeros((n, 8), dtype=torch.float32, device=dev)
        hits = torch.zeros((n, 4), dtype=torch.float32, device=dev)
        out_hits = torch.empty((n, max_hits, 4), dtype=torch.float32, device=dev)
        out_ok = torch.empty((n, max_hits), dtype=torch.uint8, device=dev)
        e._sync_before_launch()
        buffs = []

        def db(t):
            p, b = _dptr(t)
            d = L.lrt_hip_dbuffer_wrap(p, b)
            buffs.append(d)
            return d
        try:
            d_rays, d_hits = db(rays), db(hits)
            d_start, d_dirn, d_rem = db(start), db(dirn), db(remaining)
            d_wm, d_tm = db(walk_mat), db(tri_mat)
            d_act = db(active) if active is not None else None
            d_oh, d_ok = db(out_hits), db(out_ok)
            err = C.c_int(0)
            r = fn(e.ptr, self.gpu, d_rays, d_hits, d_start, d_dirn, d_rem, d_wm, d_tm, d_act,
                   n, tri_mat.shape[0], int(max_hits), d_oh, d_ok, C.byref(err))
            if r != 0:
                _check(err, 'diffrt_burley_probe_device', e.ptr)
        finally:
            for d in buffs:
                L.lrt_hip_dbuffer_unwrap(d)
        return out_hits, out_ok

    def occluded(self, rays: torch.Tensor) -> torch.Tensor:
        rays = rays.contiguous()
        occ = torch.empty((rays.shape[0],), dtype=torch.uint8, device=rays.device)
        return self._device(lib().lrt_hip_scene_occluded_device, rays, occ, 'occluded_device').bool()

    def refit(self, tri_verts: torch.Tensor):
        """tri_verts (ntris,9) f32 de-indexed triangle soup on the device (also refits the CPU BVH lazily: no)."""
        L, e = lib(), self.engine
        tri_verts = tri_verts.detach().contiguous()
        assert tri_verts.shape == (self.ntris, 9)
        e._sync_before_launch()
        p, b = _dptr(tri_verts)
        L.lrt_hip_dbuffer_rewrap(e._wrap[2], p, b)
        err = C.c_int(0)
        if L.lrt_hip_scene_refit_device(e.ptr, self.gpu, e._wrap[2], self.ntris, C.byref(err)) != 0:
            _check(err, 'refit_device', e.ptr)

    def refit_cpu(self, tri_verts: np.ndarray):
        tri_verts = np.ascontiguousarray(tri_verts, np.float32).reshape(-1)
        err = lib().lrt_tri_scene_refit(self.cpu, tri_verts.ctypes.data_as(C.c_void_p), self.ntris)
        if err != 0:
            raise RtError(f'refit_cpu: {RESULT_NAMES[err]}')

    def close(self):
        L = lib()
        if getattr(self, 'gpu', None):
            L.lrt_hip_scene_free(self.engine.ptr, self.gpu)
            self.gpu = None
        if getattr(self, 'cpu', None):
            L.lrt_tri_scene_free(self.cpu)
            self.cpu = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def unpack_hits(hits: torch.Tensor):
    """(n,4) f32 -> t, u, v (f32) and prim_id (int64; -1 for miss), plus a hit mask."""
    prim = hits[:, 3].view(torch.int32).long()
    miss = prim == -1
    return hits[:, 0], hits[:, 1], hits[:, 2], prim.masked_fill(miss, -1), ~miss


def make_rays(org: torch.Tensor, dir: torch.Tensor, tmin=0.0, tmax=float('inf')) -> torch.Tensor:
    """Pack (n,3) origins/directions into the (n,8) lrt_ray layout."""
    n = dir.shape[0]
    org = org.expand(n, 3) if org.dim() == 1 else org
    r = torch.empty((n, 8), dtype=torch.float32, device=dir.device)
    r[:, 0:3] = org
    r[:, 3] = tmin
    r[:, 4:7] = dir
    r[:, 7] = tmax if tmax != float('inf') else 3.0e38
    return r
