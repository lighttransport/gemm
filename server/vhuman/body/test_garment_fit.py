"""Garment shaping on simple solids."""
import unittest

import numpy as np

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"garment fitting needs cv2 and scipy: {exc}")

from . import garment_back as gb
from . import garment_fit as gf
from .assemble import _project
from .garments import _Unproject

META = {"focal_px": 2000., "cam_t": [0., 0., 5.], "image": {"width": 400, "height": 600}}


def tube(rx, rz, height, n=48, m=40, top=0.):
    """Closed elliptic cylinder, wound outward."""
    a = np.arange(n) * 2 * np.pi / n
    y = np.linspace(-height / 2, height / 2, m) + top
    v = np.array([[rx * np.cos(t), h, rz * np.sin(t)] for h in y for t in a] + [[0, y[0], 0], [0, y[-1], 0]])
    f = []
    for i in range(m - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            f += [[p, p + n, q], [q, p + n, q + n]]
    low, high = n * m, n * m + 1
    f += [[low, j, (j + 1) % n] for j in range(n)]
    f += [[high, (m - 1) * n + (j + 1) % n, (m - 1) * n + j] for j in range(n)]
    return v, np.array(f)


class GarmentFitTest(unittest.TestCase):
    def setUp(self):
        self.body, self.faces = tube(.15, .10, 1.2)
        self.pixels = _project(self.body, META)

    def fit(self, garment, faces, gap=.012, mask=None):
        px = _project(garment, META)
        if mask is None:
            mask = np.isfinite(gf.depth_layers(px, faces, (600, 400))[0])
        return mask, gf.fit(garment, faces, mask, self.pixels, self.faces, gap, _Unproject(META))

    def test_unproject_inverts_the_camera(self):
        q = _project(self.body, META)
        np.testing.assert_allclose(_Unproject(META)(q[:, :2], q[:, 2]), self.body, atol=1e-9)

    def test_depth_layers_match_a_solid(self):
        front, back = gf.depth_layers(self.pixels, self.faces, (600, 400))
        self.assertAlmostEqual(front[300, 200], 4.9, delta=.002)
        self.assertAlmostEqual(back[300, 200], 5.1, delta=.002)
        self.assertTrue(np.isnan(front[300, 20]))

    def test_leaning_garment_is_put_around_the_body(self):
        shirt, faces = tube(.16, .11, .5)
        leaning = shirt.copy()
        leaning[:, 2] += .6 * leaning[:, 1]     # Pixal3D's typical depth error
        leaning = leaning * 1.7 + [3, -2, 1]     # and arbitrary units
        mask, _ = self.fit(shirt, faces)
        _, (placed, keep, _, report) = self.fit(leaning, faces, mask=mask)
        self.assertGreater(report["outline_iou"], .9)
        for z in (placed[:, 2].max(), -placed[:, 2].min()):
            self.assertAlmostEqual(z, .112, delta=.012)
        ring = placed[np.abs(placed[:, 1] - .15) < .02]
        self.assertAlmostEqual(ring[:, 2].mean(), 0, delta=.01)
        self.assertGreater(keep.mean(), .9)

    def test_thin_sheet_gets_a_front_and_a_back(self):
        sheet, faces = tube(.16, .004, .5)
        _, (placed, _, _, _) = self.fit(sheet, faces)
        self.assertGreater(placed[:, 2].max(), .095)
        self.assertLess(placed[:, 2].min(), -.095)

    def test_other_outline_is_rejected(self):
        shirt, faces = tube(.16, .11, .5)
        mask, _ = self.fit(shirt, faces)
        with self.assertRaisesRegex(ValueError, "proportions"):
            self.fit(shirt * [1, 2, 1], faces, mask=mask)

    def test_clear_body_and_clearance(self):
        from scipy.spatial import cKDTree
        from ..rig.common import vertex_normals
        inside, faces = tube(.148, .098, .5)
        normals = vertex_normals(self.body, self.faces)
        group = gf.weld(inside)
        moved, _ = gf.clear_body(inside, faces, group, self.body, normals, cKDTree(self.body), .012)
        side = np.abs(moved[:, 1]) < .2
        self.assertGreater(((moved[side, 0] / .15) ** 2 + (moved[side, 2] / .10) ** 2).min(), 1.05)
        self.assertGreater(gf.clearance("tweed coat"), gf.clearance("trousers"))
        self.assertGreater(gf.clearance("trousers"), gf.clearance("leather shoes"))


class GarmentBackTest(unittest.TestCase):
    def setUp(self):
        self.shape = (600, 400)
        body, self.faces = tube(.15, .10, 1.2, 160, 140)
        self.pixels = _project(body, META)
        self.front = self.pixels[self.faces][:, :, 2].mean(1) < 5

    def pattern(self, seed):
        """Brightness that depends on the picture position only, so equal seeds make a copied back."""
        noise = np.random.default_rng(seed).uniform(60, 180, (60, 40))
        c = self.pixels[self.faces].mean(1)
        return noise[np.clip(c[:, 1] / 10, 0, 59).astype(int), np.clip(c[:, 0] / 10, 0, 39).astype(int)]

    def test_copied_back_is_recognised(self):
        same, other = self.pattern(0), self.pattern(1)
        self.assertGreater(gb.judge(self.pixels, self.faces, same, self.shape)[0], .8)
        self.assertLess(gb.judge(self.pixels, self.faces, np.where(self.front, same, other), self.shape)[0], gb.MAX_COPIED)

    def test_patchy_back_is_recognised(self):
        x = self.pixels[self.faces][:, :, 0].mean(1)
        patchy = np.where(self.front | (x > 200), 160., 10.)
        self.assertGreater(gb.judge(self.pixels, self.faces, patchy, self.shape)[1], gb.MAX_UNEVEN)
        self.assertLess(gb.judge(self.pixels, self.faces, np.full(len(self.faces), 90.), self.shape)[1], .1)

    def test_open_coat_is_closed_behind(self):
        on_body = np.zeros(self.shape, bool)
        on_body[50:550, 120:280] = True
        coat = on_body.copy()
        coat[:, 180:220] = False
        coat[400:] = False
        self.assertTrue(gb.region(coat, on_body, True)[60:390, 120:280].all())
        self.assertFalse(gb.region(coat, on_body, True)[410:].any())
        self.assertFalse(gb.region(coat, on_body, False)[60:390, 185:215].any())

    def test_panel_lies_behind_and_faces_away(self):
        cover = np.zeros(self.shape, bool)
        cover[200:400, 150:250] = True
        points, faces, xy = gb.panel(cover, cover, np.full(self.shape, 5.), np.full(self.shape, .1), _Unproject(META), .0025)
        a, b, c = points[faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        self.assertLess(normals[:, 2].sum(), 0)
        depth = _project(points, META)[:, 2]
        inner = np.abs(xy - [200, 300]).max(1) < 20
        np.testing.assert_allclose(depth[inner], 5.1, atol=1e-6)
        self.assertLess(depth.min(), 5.03)

    def test_smooth_rim_moves_only_the_edge(self):
        n = 12
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        points = np.column_stack([x.ravel(), y.ravel(), np.zeros(n * n)]).astype(float)
        points[: n: 2, 1] -= .8
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        faces = np.concatenate([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)])
        out = gb.smooth_rim(points, faces, np.arange(n * n), 12)
        inside = (points[:, :2] > 0).all(1) & (points[:, :2] < n - 1).all(1)
        np.testing.assert_array_equal(out[inside], points[inside])
        self.assertLess(np.ptp(out[2:n - 2, 1]), .45)

    def test_cloth_between_arm_and_side_is_cut(self):
        side, f = tube(.12, .10, 1.2, 60, 60)
        arm = side * [.35, 1, .4] + [.17, 0, 0]          # 8 mm from the side
        body, faces = np.concatenate([side, arm]), np.concatenate([f, f + len(side)])
        bridge = np.array([[.118, 0, 0], [.130, 0, 0], [.118, .01, 0]])
        sleeve = np.array([[.210, 0, 0], [.212, .012, 0], [.209, 0, .012]])
        points = np.concatenate([bridge, sleeve])
        from scipy.spatial import cKDTree
        near = cKDTree(body).query(points)[1]
        self.assertEqual(gf.bridges(near, np.array([[0, 1, 2], [3, 4, 5]]), points, body, faces).tolist(), [True, False])

    def test_specks_are_dropped(self):
        faces = np.array([[0, i, i + 1] for i in range(1, 300)] + [[400, 401, 402]])
        keep = gb.main_pieces(faces, np.arange(403))
        self.assertTrue(keep[:-1].all())
        self.assertFalse(keep[-1])


if __name__ == "__main__":
    unittest.main()
