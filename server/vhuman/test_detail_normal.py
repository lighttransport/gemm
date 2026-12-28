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


class SwapTest(unittest.TestCase):
    """Relief taken from the photo instead of the average map (detail_normal.relief / swap), on a 10 cm square at .4 mm per texel."""
    def setUp(self):
        self.v, self.tri, self.tuv = plane()
        self.cam = Camera(800., 256., 256., np.array([0., 0., .5]), np.eye(3))      # .625 mm per pixel
        self.res = 256
        ids, bary = rasterize_uv(self.tuv.reshape(-1, 2), np.arange(len(self.tri)*3).reshape(-1, 3), self.res)
        self.yy, self.xx = np.nonzero(ids >= 0)
        self.t, self.b = ids[self.yy, self.xx], bary[self.yy, self.xx]

    def relief(self, tilt_x=0., tilt_y=0., conf=None, **k):
        net = np.zeros((512, 512, 3), np.float32); net[..., 0] = tilt_x; net[..., 1] = tilt_y; net[..., 2] = np.sqrt(1-net[..., 0]**2-net[..., 1]**2)
        conf = np.ones(len(self.t)) if conf is None else conf
        return dn.relief(self.v, self.tri, self.tuv, self.t, self.b, self.yy, self.xx, self.res, self.cam, net, conf, **k)

    def test_photographed_relief_replaces_the_average_one(self):
        wave = np.arange(512)*.625/5.                                     # 5 mm ripple along x
        ripple = np.tile(.15*np.sin(2*np.pi*wave), (512, 1))
        xy, w, rep = self.relief(ripple, conf=(self.xx < 128).astype(float))
        self.assertAlmostEqual(rep['texel_mm'], .4, delta=.02)
        u = np.arange(self.res)*.4
        average = np.zeros((self.res, self.res, 2), np.float32)
        average[..., 0] = .1+.1*np.sin(2*np.pi*u/4.)[:, None]                 # its own ripple, along y, on a broad tilt
        n = dn.swap(average, xy, w, rep['texel_mm'])
        np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-6)
        left, right = np.s_[60:200, 30:100], np.s_[60:200, 150:230]
        np.testing.assert_allclose(n[right][..., :2], average[right], atol=1e-5)
        self.assertAlmostEqual(float(n[left][..., 0].mean()), .1, delta=.02)      # the broad tilt stays
        self.assertGreater(n[left][..., 0].mean(0).std(), .08)                     # the photo's ripple is in
        self.assertLess(n[left][..., 0].mean(1).std(), .02)                        # the average one is out

    def test_normals_of_another_part_of_the_head_are_left_out(self):
        turned = np.zeros((512, 512)); turned[:, 256:] = np.sin(np.radians(50))
        _, w, _ = self.relief(turned)
        self.assertGreater(w[100:150, 40:100].min(), .99)
        self.assertLess(w[100:150, 150:220].max(), .01)

    def test_edge_between_two_parts_is_left_out_except_on_the_lips(self):
        chin = np.zeros((512, 512)); chin[:, 256:] = np.sin(np.radians(-18)); chin[:, :256] = np.sin(np.radians(10))    # jaw over neck
        _, w, rep = self.relief(chin)
        self.assertGreater(rep['edge_texels'], 1000)
        self.assertLess(w[100:150, 125:131].max(), .01)
        self.assertGreater(w[100:150, 60:105].min(), .99)
        self.assertGreater(w[100:150, 150:200].min(), .99)
        _, w, _ = self.relief(chin, keep=np.ones(len(self.t), bool))
        self.assertGreater(w[100:150, 125:131].min(), .99)

    def test_deep_fold_stays_where_nothing_is_hidden(self):
        fold = np.zeros((512, 512)); fold[:, 256:] = np.sin(np.radians(-18)); fold[:, :256] = np.sin(np.radians(10))
        for hidden, near in ((self.xx < 0, False), (abs(self.xx-128) < 1, False), (abs(self.xx-150) < 10, True), (self.xx > 200, False)):
            _, w, _ = self.relief(fold, folds=np.ones(len(self.t), bool), hidden=hidden)               # nothing hidden; a strip as thin as a lid; a patch beside the edge; one far off
            (self.assertLess if near else self.assertGreater)(w[100:150, 125:131].mean(), .5)
        _, w, _ = self.relief(fold, folds=np.zeros(len(self.t), bool), hidden=self.xx < 0); self.assertLess(w[100:150, 125:131].max(), .01)     # nose, jaw

    def test_folds_are_on_the_face_not_on_nose_and_jaw(self):
        from server.vhuman.rig.gnm_model import GNMModel
        model = GNMModel(); ext = model.group('skin_exterior'); folds = dn.fold_vertices(); self.assertEqual(len(folds), int(ext.sum()))
        share = lambda name: folds[model.group(name)[ext]].mean()
        self.assertEqual(share('nose_region'), 0); self.assertGreater(share('forehead_region'), .99); self.assertGreater(share('left_orbital_region'), .95)
        points = model.data['template_vertex_positions'][ext]; self.assertFalse(folds[points[:, 1] < .15].any())

    def test_thin_lines_are_not_an_edge(self):
        lines = np.tile(np.where(np.arange(512) % 8 < 2, .35, -.1), (512, 1))            # 1.25 mm grooves every 5 mm
        _, w, rep = self.relief(lines)
        self.assertEqual(rep['edge_texels'], 0)
        self.assertGreater(w[60:200, 60:200].min(), .99)


class FoldHeightTest(unittest.TestCase):
    """Broad fold height integrated from photographed tangent slopes (detail_normal.fold_height)."""
    def setUp(self):
        self.res = 64
        yy, xx = np.mgrid[:self.res, :self.res]
        self.yy, self.xx = yy.ravel(), xx.ravel()
        self.pixels = np.stack([self.xx, self.yy], 1).astype(float)
        self.p = np.stack([self.xx*1e-3, self.yy*1e-3, np.zeros_like(self.xx)], 1)
        self.anchors = {'mouth_left': {'xy': [32., 32.]}, 'mouth_right': {'xy': [32., 32.]}}
        self.protect = np.zeros((self.res, self.res), bool)
        self.protect[32, 24:41] = True                  # lips inside the mouth-corner sphere

    def fold(self, xy, weight=None, **k):
        weight = np.ones((self.res, self.res), np.float32) if weight is None else weight
        return dn.fold_height(np.asarray(xy, np.float32), weight, self.pixels, self.p, self.yy, self.xx,
                              self.res, 1., anchors=self.anchors, chin_y=0., protect=self.protect, grid=64, **k)

    def test_flat_slopes_give_no_height(self):
        h, rep = self.fold(np.zeros((self.res, self.res, 2)))
        self.assertAlmostEqual(float(np.abs(h).max()), 0., places=7)
        self.assertEqual(rep['raw_peak_mm'], 0.)

    def test_broad_fold_is_bounded_and_protected_texels_stay_flat(self):
        y, x = np.mgrid[:self.res, :self.res]
        xy = np.zeros((self.res, self.res, 2), np.float32)
        xy[..., 0] = .25*np.sin(2*np.pi*x/16.)*np.exp(-((y-32)/8.)**2)
        h, rep = self.fold(xy)
        self.assertEqual(rep['status'], 'applied')
        peak = float(np.abs(h).max())
        self.assertLessEqual(peak, .002+1e-9)
        self.assertLess(abs(float(h[32, 32])), .3*abs(float(h[32, 16])))  # feathered guard, no crease on the lips
        self.assertGreater(float(np.abs(h[28:37, 10:22]).max()), 1e-4)
        self.assertAlmostEqual(float(np.abs(h[5, 5])), 0., places=6)

    def test_smooth_head_is_not_amplified(self):
        y, x = np.mgrid[:self.res, :self.res]
        xy = np.zeros((self.res, self.res, 2), np.float32)
        xy[..., 0] = .0005*np.sin(2*np.pi*x/16.)
        h, rep = self.fold(xy)
        self.assertEqual(rep['gain'], 1.)
        self.assertLess(float(np.abs(h).max()), .0005)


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
