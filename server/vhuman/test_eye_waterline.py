import unittest

import numpy as np

from .reconstruction.eye_waterline import margin_weights, relief, shelf


class WaterlineTests(unittest.TestCase):
    def test_section(self):
        angle = np.arange(24)*np.pi/12
        rings = np.zeros((101, 24, 3))
        rings[..., 0] = np.linspace(.045, .015, 101)[:, None]
        rings[..., 1] = .0003*np.cos(angle)
        rings[..., 2] = .01+.0003*np.sin(angle)
        weight = margin_weights(rings)
        refined = shelf(rings, weight).reshape(rings.shape)
        np.testing.assert_allclose(refined.mean(1), rings.mean(1), atol=1e-12)
        np.testing.assert_array_equal(refined[83:], rings[83:])
        np.testing.assert_array_equal(refined[0], rings[0])
        self.assertLess(refined[50, 0, 1], rings[50, 0, 1])
        self.assertGreater(np.linalg.norm(np.diff(refined, axis=1), axis=-1).min(), .00004)
        offset = np.array([.001, -.003, .0004])
        np.testing.assert_allclose(shelf(rings+offset, weight), shelf(rings, weight)+offset)

    def test_atlas(self):
        atlas = np.random.default_rng(32).random((81, 161, 4))
        calibrated = relief(atlas)
        self.assertTrue((calibrated >= atlas).all() and (calibrated <= 1).all())
        np.testing.assert_array_equal(calibrated[..., 2:], atlas[..., 2:])
        np.testing.assert_array_equal(calibrated[:, [0, -1]], atlas[:, [0, -1]])
        scale = (1-calibrated[..., 1])/(1-atlas[..., 1])
        self.assertTrue(.41 < scale[40, 131] < .44)
        self.assertGreater(scale[40, 80], .99)
        np.testing.assert_allclose(scale, scale[:, ::-1])
