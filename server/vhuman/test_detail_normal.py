"""Sapiens detail -> GNM tangent space: conventions and high-pass (reconstruction/detail_normal.py)."""
import unittest

import numpy as np

from server.vhuman.reconstruction import detail_normal as dn
from server.vhuman.reconstruction.reference import Camera
from server.vhuman.rig.bake import rasterize_uv


def plane(n=17, size=.1):
    """z=0 square facing +z, uv = (x, y)/size + .5 (row = v follows +y)."""
    g = np.linspace(-size/2, size/2, n)
    x, y = np.meshgrid(g, g)
    v = np.stack([x.ravel(), y.ravel(), np.zeros(n*n)], 1)
    q = np.arange(n*n).reshape(n, n)
    a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()
    tri = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    uv = v[:, :2]/size+.5
    return v, tri, uv[tri]


class DetailNormalTest(unittest.TestCase):
    def setUp(self):
        self.v, self.tri, self.tuv = plane()
        self.cam = Camera(800., 256., 256., np.array([0., 0., .5]), np.eye(3))
        self.res = 64
        ids, bary = rasterize_uv(self.tuv.reshape(-1, 2), np.arange(len(self.tri)*3).reshape(-1, 3), self.res)
        self.yy, self.xx = np.nonzero(ids >= 0)
        self.t, self.b = ids[self.yy, self.xx], bary[self.yy, self.xx]

    def test_facing_network_normal_is_mesh_normal(self):
        world = dn.world_normals(np.array([[0., 0., 1.]]), self.cam)
        np.testing.assert_allclose(world, [[0., 0., 1.]], atol=1e-9)

    def test_tangent_signs(self):
        frames = np.repeat(np.eye(3)[None], 2, 0)            # T=+x, B_row=+y, N=+z
        loc = dn.tangent_xy(np.array([[.3, 0, 1.], [0, .3, 1.]]), frames)
        self.assertGreater(loc[0, 0], .2)                      # +U tilt -> red up
        self.assertLess(loc[1, 1], -.2)                        # +row tilt -> green down (Blender: green = +V up = -row)

    def test_flat_network_gives_zero_detail(self):
        net = np.zeros((512, 512, 3), np.float32); net[..., 2] = 1
        conf = np.ones(len(self.t))
        hp, w, rep = dn.detail(self.v, self.tri, self.tuv, self.t, self.b, self.yy, self.xx, self.res, self.cam, net, conf)
        self.assertGreater(rep['texels'], 1000)
        self.assertLess(np.abs(hp).max(), 1e-3)

    def test_ripple_survives_high_pass_and_constant_tilt_does_not(self):
        xs = (np.arange(512)-256.)
        tilt = .15*np.sin(2*np.pi*xs/12.)[None, :]+.2              # fine ripple + constant bias along image x
        net = np.zeros((512, 512, 3), np.float32); net[..., 0] = tilt; net[..., 2] = 1
        net /= np.linalg.norm(net, axis=-1, keepdims=True)
        conf = np.ones(len(self.t))
        hp, w, _ = dn.detail(self.v, self.tri, self.tuv, self.t, self.b, self.yy, self.xx, self.res, self.cam, net, conf,
                             sigma_mm=3.)
        m = w > 0
        self.assertLess(abs(hp[..., 0][m].mean()), .02)              # bias removed
        self.assertGreater(hp[..., 0][m].std(), .03)                 # ripple kept
        self.assertLess(hp[..., 1][m].std(), .02)

    def test_combine_prior_outside_detail_inside(self):
        prior = np.full((8, 8, 2), .1); det = np.full((8, 8, 2), -.2); w = np.zeros((8, 8)); w[:, 4:] = 1
        n = dn.combine(prior, det, w, feather=0)
        np.testing.assert_allclose(n[:, :4, :2], .1); np.testing.assert_allclose(n[:, 4:, :2], -.2)
        np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-6)


class PoreLayerTest(unittest.TestCase):
    """Synthetic MetaHuman pore layer (reconstruction/normal_prior.py fit_pores / PoreLayer)."""
    def test_fit_pores_keeps_band_and_spectrum(self):
        from server.vhuman.reconstruction.normal_prior import fit_pores
        rng = np.random.default_rng(0)
        prior = np.zeros((64, 64, 2), np.float32)
        maps = []
        for _ in range(4):
            n = np.zeros((64, 64, 3), np.float32)
            n[..., :2] = .05*rng.standard_normal((64, 64, 2))+.2          # white pores + a constant tilt (not a pore)
            maps.append((n, np.ones((64, 64), bool)))
        p = fit_pores(maps, prior, band=1.)
        self.assertLess(abs(p.mean()), 5e-3)                              # low frequency removed
        rms = np.sqrt((p**2).mean())
        self.assertGreater(rms, .02); self.assertLess(rms, .05)            # N exemplars / sqrt(N): one exemplar's level

    def test_pore_layer_downsample_and_normal_cap(self):
        import tempfile
        from server.vhuman.reconstruction.normal_prior import PoreLayer, to_normal
        x = np.zeros((8, 8, 2), np.float16); x[::2, ::2, 0] = .2
        with tempfile.TemporaryDirectory() as d:
            np.savez(f'{d}/p.npz', pores_xy=x, res=8, band_texels=1., n_exemplars=3)
            pl = PoreLayer(f'{d}/p.npz')
            np.testing.assert_allclose(pl.xy(4, gain=2.)[..., 0], .1, atol=1e-3)   # 2x2 area mean .05, x gain 2
            with self.assertRaises(ValueError):
                pl.xy(3)
        n = to_normal(np.array([[2., 0.]]))
        self.assertAlmostEqual(float(np.linalg.norm(n)), 1., places=5); self.assertGreater(n[0, 2], .3)


if __name__ == '__main__':
    unittest.main()
