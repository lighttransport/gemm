import unittest

import numpy as np
from scipy.spatial import cKDTree

from server.vhuman.agentic import ear_bench as B


def _sphere_cap(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3)); p /= np.linalg.norm(p, axis=1, keepdims=True)
    p = p[p[:, 2] > .3]*.02
    return p, p/np.linalg.norm(p, axis=1, keepdims=True)


class EarBenchMetricTest(unittest.TestCase):
    def test_truth_against_itself_is_zero(self):
        p, n = _sphere_cap()
        out = B.compare(dict(points=p, normals=n, samples=p), dict(points=p, normals=n))
        self.assertAlmostEqual(out['raw']['acc_mm'], 0, places=6)
        self.assertAlmostEqual(out['raw']['comp_mm'], 0, places=6)
        self.assertAlmostEqual(out['raw']['normal_deg_median'], 0, places=3)

    def test_shape_score_removes_rigid_offset(self):
        rng = np.random.default_rng(1)
        xy = rng.uniform(-.02, .02, (3000, 2))
        z = .004*np.sin(xy[:, 0]*300)+.003*np.cos(xy[:, 1]*220+xy[:, 0]*90)   # asymmetric folds: ICP is well posed
        p = np.c_[xy, z]; n = np.tile([0, 0, 1.], (len(p), 1))
        moved = p+[.003, -.002, .001]
        out = B.compare(dict(points=moved, normals=n, samples=moved), dict(points=p, normals=n))
        self.assertGreater(out['raw']['acc_mm'], 1.)
        self.assertLess(out['shape']['acc_mm'], .3)

    def test_icp_recovers_small_rotation(self):
        p, _ = _sphere_cap()
        a = np.radians(5); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        q = B.icp(p@R.T, cKDTree(p), p)
        self.assertLess(np.abs(q-p).max(), 1e-4)

    def test_surface_points_lie_on_triangle(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]); f = np.array([[0, 1, 2]])
        pts, nrm = B._surface_points(v, f, 500, np.random.default_rng(0))
        self.assertTrue((pts[:, 2] == 0).all() and (pts[:, :2] >= 0).all() and (pts[:, :2].sum(1) <= 1+1e-9).all())
        np.testing.assert_allclose(np.abs(nrm[:, 2]), 1)


if __name__ == '__main__':
    unittest.main()
