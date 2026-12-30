import unittest

import numpy as np

from .reconstruction.eye_periocular import contour, masks, reshape, style


class PeriocularTests(unittest.TestCase):
    def test_margin(self):
        rng = np.random.default_rng(28)
        p = rng.normal(size=(41, 24, 3))*.0001
        q = contour(p, 24, (.07, .26, .12)).reshape(p.shape)
        np.testing.assert_allclose(q.mean(1), p.mean(1), atol=1e-12)
        np.testing.assert_allclose(q[[0,-1]], p[[0,-1]], atol=1e-12)
        np.testing.assert_allclose(q[20].std(0)/p[20].std(0), [1.07, 1.26, 1.12])

    def test_crease_location(self):
        t = np.linspace(-1., 1., 33)
        rims = [(np.stack([32+14*t, -2+3*t*t, t], axis=1),
                 np.stack([32+14*t, 8-7*t*t, t], axis=1))]
        detail, folds = masks(rims, 800)
        self.assertTrue(np.isfinite(detail).all())
        self.assertLess(detail[:, :400, :3].max(), .05)
        self.assertLess(detail[..., :2].max(), .8)
        self.assertGreater(detail[..., 3].std(), .05)
        self.assertAlmostEqual(folds[:, 559, 0].argmax()/5-40, 13., delta=.31)
        self.assertAlmostEqual(folds[:, 559, 1].argmax()/5-40, -6.6, delta=.31)
        # Sampling a fitted rim in either direction gives the same fold.
        rev = [(rims[0][0][::-1], rims[0][1][::-1])]
        np.testing.assert_array_equal(masks(rev, 800)[1], folds)

    def test_pose_stability(self):
        rng = np.random.default_rng(223)
        points = rng.uniform(-.01, .01, size=(372, 10, 3))
        points[:, 1:] = points[:, :1]+np.linspace(.0004, .005, 9)[None, :, None]
        params = style(points)
        leader = params[0]
        np.testing.assert_array_equal(points[leader, 0, 0] > 0, points[:, 0, 0] > 0)
        np.testing.assert_array_equal(points[leader, 0, 1] > .003, points[:, 0, 1] > .003)
        result = reshape(points, params)
        np.testing.assert_array_equal(points[:, :2], result[:, :2])
        np.testing.assert_allclose(reshape(points+.003, params), result+.003, atol=1e-12)
        self.assertTrue((params[-1] > 0.).all())

    def test_fine_layer_binding(self):
        from .reconstruction.eye_periocular import fine_paths, fine_roots
        x = np.linspace(.022, .045, 100)
        p = np.zeros((100, 10, 3))
        p[:, :, 0] = x[:, None]
        p[:, :, 1] = .005
        p[:, :, 2] = np.linspace(-.026, -.020, 10)
        params = fine_roots(p)
        a, b, w = params[:3]
        self.assertGreater(len(a), 20)
        q = fine_paths(p, params)
        np.testing.assert_allclose(q[:, 0], p[a, 0]*(1-w[:, None])+p[b, 0]*w[:, None])
        np.testing.assert_allclose(fine_paths(p+.002, params), q+.002)
        self.assertTrue((q[:, -1, 2] < -.020).all())
