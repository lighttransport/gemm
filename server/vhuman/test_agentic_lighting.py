"""Stage 1 joint SH lighting: recovers known lighting on a synthetic sphere and beats per-view delighting."""
import tempfile
import unittest

import numpy as np

from .agentic.stages import lighting as LT
from .reconstruction.mv_delight import sh9


def scene(V=4, n=4000, seed=0, noise=.01, mono=False):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    uv = np.stack([np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) + .5, np.arccos(np.clip(p[:, 1], -1, 1)) / np.pi], 1)
    # Low-frequency albedo (varies with UV, not with normal-only functions of view).
    alb = np.stack([.5 + .15 * np.sin(2 * np.pi * uv[:, 0]), .35 + .1 * np.cos(np.pi * uv[:, 1]),
                    .3 + .05 * uv[:, 0]], 1)
    L = rng.normal(scale=.25, size=(V, 3, 9))
    L[:, :, 0] -= L[:, :, 0].mean(0)                       # gauge as in the fit
    L[:, :, 4:] *= .3
    if mono:   # one luminance lighting per view + per-view RGB gain
        L[:, 1:] = L[:, :1]
        L[:, :, 0] += rng.normal(scale=.1, size=(V, 3))
        L[:, :, 0] -= L[:, :, 0].mean(0)
    dirs = np.array([[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]])[:V]
    W = np.maximum(p @ dirs.T, 0).T ** 2 * (np.maximum(p @ dirs.T, 0).T > .25)
    C = np.stack([alb * np.exp(sh9(p) @ L[v].T) for v in range(V)]) * np.exp(rng.normal(scale=noise, size=(V, n, 3)))
    return C, W, p, uv, L, alb


class TestJointLighting(unittest.TestCase):
    def test_recovers_lighting_and_reduces_spread(self):
        C, W, p, uv, L, alb = scene()
        fit = LT.joint_fit(C, W, p, uv, grid=16, smooth=.1, mono=False, ridge=0)
        # Lighting differences between views are identifiable (the absolute SH is shared with the albedo).
        d_true = L[1:] - L[:1]
        d_est = fit['L'][1:] - fit['L'][:1]
        self.assertLess(np.abs(d_est - d_true)[..., :4].max(), .12)
        joint = LT.cross_view_spread(LT.delight_colors(C, fit, p), W)
        # Baseline: each view delit independently (constant albedo + its own SH), like mv_delight.
        indep = []
        for v in range(C.shape[0]):
            s = W[v] > .01
            A = sh9(p[s])
            out = np.ones_like(C[v])
            for c in range(3):
                l = np.linalg.lstsq(A, np.log(C[v, s, c]), rcond=None)[0]
                out[:, c] = C[v, :, c] / np.exp(sh9(p) @ l - l[0])
            indep.append(out)
        self.assertLess(joint, .5 * LT.cross_view_spread(np.stack(indep), W))

    def test_mono_lighting(self):
        C, W, p, uv, L, alb = scene(mono=True)
        fit = LT.joint_fit(C, W, p, uv, grid=16, smooth=.1, ridge=0)
        d_true = L[1:] - L[:1]
        d_est = fit['L'][1:] - fit['L'][:1]
        self.assertLess(np.abs(d_est - d_true)[..., :4].max(), .12)
        self.assertLess(LT.cross_view_spread(LT.delight_colors(C, fit, p), W), .02)

    def test_heldout_and_choose(self):
        C, W, p, uv, *_ = scene(n=1500)
        e = LT.heldout_error(C, W, p, uv, grid=12, smooth=.1)
        self.assertLess(e, .1)
        with tempfile.TemporaryDirectory() as d:
            kw, res = LT.choose(C, W, p, uv, d, iters=1, popsize=3)
            self.assertLessEqual(res['score'], e + .05)
            self.assertIn('grid', kw)


if __name__ == '__main__':
    unittest.main()
