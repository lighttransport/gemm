"""Garment shaping on simple solids."""
import unittest

import numpy as np

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"garment fitting needs cv2 and scipy: {exc}")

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
        _, (placed, keep, report) = self.fit(leaning, faces, mask=mask)
        self.assertGreater(report["outline_iou"], .9)
        for z in (placed[:, 2].max(), -placed[:, 2].min()):
            self.assertAlmostEqual(z, .112, delta=.012)
        ring = placed[np.abs(placed[:, 1] - .15) < .02]
        self.assertAlmostEqual(ring[:, 2].mean(), 0, delta=.01)
        self.assertGreater(keep.mean(), .9)

    def test_thin_sheet_gets_a_front_and_a_back(self):
        sheet, faces = tube(.16, .004, .5)
        _, (placed, _, _) = self.fit(sheet, faces)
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


if __name__ == "__main__":
    unittest.main()
