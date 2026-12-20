import unittest

import numpy as np

from server.vhuman.reconstruction.flat_guide import apply_flat_guide, flat_gain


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


if __name__ == '__main__':
    unittest.main()
