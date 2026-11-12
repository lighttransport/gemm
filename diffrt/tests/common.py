import math
import unittest

import numpy as np


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def has_lightrt():
    from diffrt import rt
    return rt.LIB_PATH.is_file()


def has_lightusd():
    try:
        from diffrt.scene_usd import import_lightusd, SPHERE_SCENE
        import_lightusd()
        return SPHERE_SCENE.is_file()
    except Exception:
        return False


gpu_test = unittest.skipUnless(has_gpu() and has_lightrt(), 'needs ROCm torch + libdiffrt_rt.so')
usd_test = unittest.skipUnless(has_lightusd(), 'needs LightUSD python checkout')


def uv_sphere(n=32, radius=1.0):
    th = np.linspace(0, math.pi, n)
    ph = np.linspace(0, 2 * math.pi, 2 * n, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing='ij')
    V = radius * np.stack([np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)], -1).reshape(-1, 3)
    idx = np.arange(n * 2 * n).reshape(n, 2 * n)
    F = []
    for i in range(n - 1):
        for j in range(2 * n):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, (j + 1) % (2 * n)], idx[i, (j + 1) % (2 * n)]
            F += [[a, b, c], [a, c, d]]
    return V.astype(np.float32), np.asarray(F, np.uint32)
