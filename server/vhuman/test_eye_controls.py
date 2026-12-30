import unittest

import numpy as np

from server.vhuman.reconstruction.eye_controls import samples, weight_expression


class EyeControls(unittest.TestCase):
    def test_samples_and_range(self):
        for limit in (.8, .95):
            poses = samples(limit)
            self.assertEqual(poses[0], dict(yaw=0., pitch=0., blink=0.))
            curves = [compile(weight_expression(p, limit), '<driver>', 'eval') for p in poses]

            def weights(yaw, pitch, blink, dyaw=0., dpitch=0., dblink=0.):
                values = locals().copy()
                ops = dict(min=min, max=max, abs=abs)
                return np.array([eval(c, {'__builtins__': ops}, values) for c in curves])

            np.testing.assert_allclose([weights(**p) for p in poses], np.eye(27), atol=1e-12)
            w = weights(8., -10., limit/4, dyaw=-1., dpitch=2.)
            self.assertAlmostEqual(w.sum(), 1.)
            self.assertEqual(np.count_nonzero(w), 8)
            for name, expected in [('yaw', 7.), ('pitch', -8.), ('blink', limit/4)]:
                self.assertAlmostEqual(w@[p[name] for p in poses], expected)
            np.testing.assert_allclose(weights(17., -10., .5, 10., -8., .6), weights(20., -16., limit))

    def test_unsupported_blink_limits(self):
        for bad in (0., .49, 1.01, np.nan):
            with self.assertRaises(ValueError):
                samples(bad)
