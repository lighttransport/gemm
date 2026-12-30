import unittest

import numpy as np

from .agentic.eye_tissue import iris_detail
from .reconstruction.eye_optical_detail import wetness


class OpticalDetailTests(unittest.TestCase):
    def test_profile_and_seam(self):
        layers = iris_detail(41, 96, 1024)
        self.assertTrue(np.isfinite(layers).all())
        self.assertTrue((layers >= 0).all() and (layers <= 1).all())
        np.testing.assert_allclose(layers.mean(axis=1), .5, atol=.001)
        self.assertLess(np.std(layers[:, -1]-layers[:, 0]), 2*np.std(np.diff(layers, axis=1)))
        self.assertGreater(layers[30:85].std(), .06)
        np.testing.assert_array_equal(layers[:18], .5)

    def test_per_eye_pattern(self):
        a = iris_detail(7919, 80, 256)
        np.testing.assert_array_equal(a, iris_detail(7919, 80, 256))
        self.assertGreater(abs(a-iris_detail(7920, 80, 256)).mean(), .04)

    def test_post_blink_response(self):
        for fps in (24, 30, 60):
            values = list(wetness([0., 1.]+[0.]*fps, fps))
            self.assertEqual(values[:2], [0., 1.])
            self.assertTrue((np.diff(values[1:]) < 0).all())
            self.assertAlmostEqual(values[-1], np.exp(-1/.53), places=6)
        self.assertEqual(list(wetness([-1., 2.], 24)), [0., 1.])
