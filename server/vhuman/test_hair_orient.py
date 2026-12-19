import unittest

import numpy as np

from .reconstruction import hair_orient as ho


def stripes(theta, size=96, period=4.):
    """Synthetic strands: stripes running along theta."""
    y, x = np.mgrid[:size, :size].astype(np.float32)
    across = -x * np.sin(theta) + y * np.cos(theta)
    return .5 + .5 * np.cos(2 * np.pi * across / period)


class HairOrientTest(unittest.TestCase):
    def test_recovers_stripe_angle(self):
        for deg in (0, 30, 60, 90, 135):
            t = np.radians(deg)
            theta, conf, _ = ho.orientation(stripes(t))
            inner = (slice(16, -16),) * 2
            self.assertLess(ho.angular_error(theta[inner], np.full_like(theta[inner], t)), 4., deg)
            self.assertGreater(conf[inner].mean(), 0)

    def test_undirected_error_wraps(self):
        self.assertAlmostEqual(ho.angular_error(np.array([.01]), np.array([np.pi - .01])), np.degrees(.02), 4)

    def test_noise_has_lower_confidence(self):
        rng = np.random.default_rng(0)
        _, c_s, _ = ho.orientation(stripes(.7))
        _, c_n, _ = ho.orientation(rng.random((96, 96)).astype(np.float32))
        self.assertGreater(np.median(c_s[16:-16, 16:-16]), 2 * np.median(c_n[16:-16, 16:-16]))

    def test_mask_and_visualize(self):
        m = np.zeros((96, 96), bool); m[20:70, 20:70] = True
        theta, conf, _ = ho.orientation(stripes(1.), mask=m)
        self.assertEqual(conf[~m].max(), 0)
        rgb = ho.visualize(theta, conf, m)
        self.assertEqual(rgb.shape, (96, 96, 3))


if __name__ == '__main__':
    unittest.main()
