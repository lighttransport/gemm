import unittest

import numpy as np

from server.vhuman.reconstruction.flat_guide import LUMA, apply_flat_guide, apply_wb, flat_gain, white_balance
from server.vhuman.reconstruction.reference import srgb_to_linear


class FlatGuideTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.flat = np.clip(150 + rng.normal(0, 6, (128, 128, 3)), 0, 255).astype(np.uint8)
        self.mask = np.ones((128, 128), bool)

    def test_identical_is_identity(self):
        g = flat_gain(self.flat, self.flat, self.mask)
        np.testing.assert_allclose(g, 1., atol=1e-5)

    def test_shadow_lifted_detail_kept(self):
        photo = self.flat.astype(np.float32)
        photo[40:90, 40:90] *= .6**(1/2.2)                # cast shadow: x.6 in linear light
        photo = photo.astype(np.uint8)
        out, g = apply_flat_guide(photo, self.flat, self.mask, sigma_frac=.02)
        self.assertGreater(g[65, 65], 1.4)
        self.assertLess(abs(g[5, 5] - 1), .05)
        inside = out[55:75, 55:75].astype(float).mean()
        self.assertLess(abs(inside - self.flat[55:75, 55:75].astype(float).mean()), 12)
        # photographed high frequency survives (not replaced by the flat image)
        self.assertGreater(np.corrcoef(out[55:75, 55:75, 1].ravel(), photo[55:75, 55:75, 1].ravel())[0, 1], .9)

    def test_lift_only(self):
        photo = (self.flat.astype(np.float32)*1.0).astype(np.uint8)
        darker_flat = (self.flat*.5).astype(np.uint8)
        darker_flat[:64] = self.flat[:64]
        g = flat_gain(photo, darker_flat, self.mask)
        self.assertGreaterEqual(g.min(), 1.)

    def test_silhouette_ramp(self):
        # uniformly dark (x.5 linear) region against a bright relight: the gain fades to 1 at the outer boundary
        mask = np.zeros((128, 128), bool); mask[:, :100] = True
        mask[60:64, 30:34] = False                         # interior hole (eye) does not start a ramp
        photo = (self.flat.astype(np.float32)*.5**(1/2.2)).astype(np.uint8)
        photo[:, :65] = self.flat[:, :65]
        g = flat_gain(photo, self.flat, mask, sigma_frac=.01, edge_frac=.1, neck_only=False)
        self.assertGreater(g[64, 85], 1.5)
        self.assertLess(g[64, 99], 1.1)
        g0 = flat_gain(photo, self.flat, mask, sigma_frac=.01, edge_frac=0)
        self.assertGreater(g0[64, 99], 1.5)


    def test_white_balance_removes_cast_keeps_luminance(self):
        skin = np.clip(np.array([200, 150, 125]) + np.random.default_rng(1).normal(0, 5, (128, 128, 3)), 0, 255).astype(np.uint8)
        photo = apply_wb(skin, [1.3, 1., .65])                       # tungsten cast
        wb = white_balance(photo, skin, self.mask, deadband=.05, max_log=.5)
        out = apply_wb(photo, wb)
        lin = lambda im: np.median(srgb_to_linear(im.astype(np.float32)/255).reshape(-1, 3), 0)
        a, b, c = lin(out), lin(skin), lin(photo)
        self.assertLess(abs(np.log(a[0]/a[1]) - np.log(b[0]/b[1])), .07)    # cast mostly removed (dead band remains)
        self.assertLess(abs(a@LUMA/(c@LUMA) - 1), .03)                       # not lightened / washed out

    def test_white_balance_dead_band(self):
        photo = self.flat
        drift = apply_wb(self.flat, [.97, 1., 1.06])                      # relight's own small chroma drift
        np.testing.assert_allclose(white_balance(photo, drift, self.mask, deadband=.08), 1., atol=1e-6)

    def test_white_balance_bounded(self):
        wb = white_balance(self.flat, apply_wb(self.flat, [3., 1., .3]), self.mask, deadband=0, max_log=.35)
        self.assertLess(np.abs(np.log(wb)).max(), .45)

    def test_guided_edge_less_halo(self):
        photo = self.flat.astype(np.float32)
        photo[:, 84:] *= .35**(1/2.2)                     # hard shadow edge, x.35 linear, needs > 2.5 gain
        photo = photo.astype(np.uint8)
        kw = dict(max_gain=4., sigma_frac=.05)
        blur = flat_gain(photo, self.flat, self.mask, guided_eps=0, **kw)
        edge = flat_gain(photo, self.flat, self.mask, guided_eps=.02, **kw)
        self.assertLess(edge[:, 78:83].mean(), blur[:, 78:83].mean()-.05)   # less halo on the lit side of the edge
        self.assertGreater(blur[:, 110:].mean(), 2.6)                        # above the old 2.5 cap

    def test_sh9_fit_mask(self):
        from server.vhuman.reconstruction.materials import estimate_sh9
        rng = np.random.default_rng(1)
        n = rng.normal(size=(4000, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True); n[:, 2] = abs(n[:, 2])
        rgb = np.full((4000, 3), 140.)
        rgb[:2000] *= .5                                      # half the texels darkened (a shadow SH cannot represent)
        conf = np.ones(4000)
        a_all, *_ = estimate_sh9(rgb, n, conf)
        a_fit, *_ = estimate_sh9(rgb, n, conf, fit_mask=np.arange(4000) >= 2000)
        self.assertLess(np.ptp(a_fit[2000:].mean(0)), np.ptp(a_all[2000:].mean(0)) + 1e-3)
        self.assertLess(np.abs(a_fit[2000:]-a_fit[2000:].mean(0)).max(), .02)   # unshadowed half: no spurious shading


    def test_gate_skin_judges_capped_guide_texels_unguided(self):
        # a deep shadow lifted by the guide just past the dark rule but at the cap goes to the prior refill, like without
        # the guide; a shadow the guide lifted fully (gain below the cap, lifted close to the face) is kept
        from server.vhuman.reconstruction.materials import gate_skin
        rng = np.random.default_rng(0)
        n = 600
        pts = np.c_[np.arange(n)*.01, np.zeros(n), np.zeros(n)]          # 1 cm apart: no dilation cross-talk
        skin = np.array([.5, .3, .2])
        fused = np.tile(skin, (n, 1))*rng.uniform(.9, 1.1, (n, 1))
        gain = np.ones(n)
        fused[:50] *= .1*3.6; gain[:50] = 3.6      # capped: unguided .1 x face, lifted .36
        fused[50:100] *= .1*3.; gain[50:100] = 3.  # under-lifted below .5 x face, gain < cap
        fused[100:150] *= .8; gain[100:150] = 3.   # unguided .27 (not dark), kept
        fused[150:200] *= .2*3.; gain[150:200] = 3.  # unguided .2 (dark), lifted .6 at gain < cap: kept
        measured = np.ones(n, bool); w = np.ones(n)
        old, _ = gate_skin(fused, w, measured, pts, edge_m=0)
        new, rep = gate_skin(fused, w, measured, pts, edge_m=0, guide=dict(gain=gain, cap=4.))
        self.assertTrue(old[:100].all())
        self.assertFalse(new[:100].any())
        self.assertTrue(new[100:].all())
        self.assertEqual(rep['guide_dark_seeds'], 100)


class QwenCompleteTest(unittest.TestCase):
    """reconstruction/qwen_complete.py: masked projection back with a fake editor (no GPU)."""

    def test_projection_only_touches_masked_texels(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from server.vhuman.reconstruction import qwen_complete as qc
        from server.vhuman.reconstruction.reference import Camera
        from server.vhuman.rig import bake
        # a 6 cm square facing +Z, two triangles, UV = xy
        v = np.array([[-.03, -.03, 0], [.03, -.03, 0], [.03, .03, 0], [-.03, .03, 0]], float)
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        tuv = (v[tri][..., :2]/.06 + .5)
        res = 64
        uv = tuv.reshape(-1, 2); ids, bary = bake.rasterize_uv(uv, np.arange(len(uv)).reshape(-1, 3), res)
        yy, xx = np.nonzero(ids >= 0); t, b = ids[yy, xx], bary[yy, xx]
        p = (v[tri[t]]*b[..., None]).sum(1)
        colors = np.full((len(p), 3), .2)
        measured = p[:, 0] < 0                      # left half photographed, right half fill
        cam = Camera(800., 128., 128., np.array([0, 0, .5]), np.eye(3))

        def editor(srcs, outs):
            Image.new('RGB', (128, 128), (200, 100, 50)).save(outs[0]); return [{}]
        with tempfile.TemporaryDirectory() as d:
            out, rep = qc.complete(v, tri, tuv, t, b, yy, xx, res, colors, measured, np.zeros(len(p), bool),
                                   np.zeros(len(p), bool), cam, Path(d), yaws=(0,), band=.01, size=128, editor=editor)
        self.assertEqual(rep['status'], 'applied')
        far = measured & (p[:, 0] < -.012)          # photographed, beyond the 10 mm band: byte-identical
        self.assertTrue(np.array_equal(out[far], colors[far]))
        fill = ~measured & (p[:, 0] > .005) & (np.abs(p).max(1) < .02)
        self.assertGreater(np.abs(out[fill] - colors[fill]).max(), .05)

    def test_disabled_by_default(self):
        import os
        from server.vhuman.reconstruction import qwen_complete as qc
        os.environ.pop('VHUMAN_QWEN_COMPLETE', None)
        self.assertFalse(qc.enabled())

if __name__ == '__main__':
    unittest.main()
