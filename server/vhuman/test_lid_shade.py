import unittest

import numpy as np

from server.vhuman.reconstruction.eye_contact import lid_shade
from server.vhuman.reconstruction.skin_profile import default_overrides


class LidShadeTest(unittest.TestCase):
    def setUp(self):
        self.eye = np.zeros((120, 300), np.float32); self.eye[20:100, 30:270] = 1; self.depth = np.ones_like(self.eye); self.rgb = np.full((120, 300, 4), .5, np.float32)      # 10 pixels per mm

    def test_darker_under_the_upper_lid(self):
        out = lid_shade(self.rgb, self.eye, self.depth, 10000., strength=.6)[..., 0]
        self.assertLess(out[25, 150], out[95, 150]-1e-3); self.assertLess(out[22, 150], .25); self.assertAlmostEqual(float(out[75, 150]), .5, places=5); self.assertLess(out[75, 33], .3)

    def test_skin_alpha_and_input_stay(self):
        before = self.rgb.copy(); out = lid_shade(self.rgb, self.eye, self.depth, 10000.); np.testing.assert_array_equal(self.rgb, before); np.testing.assert_array_equal(out[self.eye == 0], before[self.eye == 0]); np.testing.assert_array_equal(out[..., 3], before[..., 3])

    def test_width_is_metric(self):
        near = lid_shade(self.rgb, self.eye, self.depth, 10000.)[..., 0]; far = lid_shade(self.rgb, self.eye, self.depth*2, 20000.)[..., 0]; np.testing.assert_allclose(near, far)

    def test_off_and_default(self):
        np.testing.assert_array_equal(lid_shade(self.rgb, self.eye, self.depth, 10000., strength=0.), self.rgb)
        self.assertEqual(default_overrides('full', [])['eye_lid_shade'], .4); self.assertEqual(default_overrides('full', [], dict(eye_lid_shade=0.))['eye_lid_shade'], 0.)
        with self.assertRaises(ValueError):
            lid_shade(self.rgb, self.eye, self.depth, 10000., strength=2.)


if __name__ == '__main__':
    unittest.main()
