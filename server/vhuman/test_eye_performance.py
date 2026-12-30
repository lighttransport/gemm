import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from server.vhuman.reconstruction.eye_performance import adapt, aim, performance


class Performance(unittest.TestCase):
    def test_lag_and_recovery(self):
        values = list(adapt([.25]*100+[4.]*100, 25))
        self.assertEqual(values[:5], [0.]*5)
        self.assertTrue(0 < values[5] < values[104] < .5)
        self.assertTrue(values[105] < values[104])
        self.assertAlmostEqual(values[-1], -.5, places=5)

    def test_optical_axis(self):
        axis = np.array([.05, -.15, .987])
        target = np.array([-.04, -.03, .32])
        yaw, pitch = aim(axis, target)
        actual = Rotation.from_euler('YX', [yaw, -pitch], degrees=True).apply(axis)
        np.testing.assert_allclose(actual/np.linalg.norm(actual), target/np.linalg.norm(target))

    def test_repeatable_fixation(self):
        eyes = {side: (np.array([x, 0., 0.]), np.array([0., 0., 1.]), np.eye(3))
                for side, x in [('left', .032), ('right', -.032)]}
        for fps in (24, 60):
            rows = list(performance(eyes, fps, .8))
            self.assertEqual(rows, list(performance(eyes, fps, .8)))
            self.assertEqual(len(rows), 8*fps)
            self.assertLess(rows[3*fps]['left_yaw'], 0.)
            self.assertGreater(rows[3*fps]['right_yaw'], 0.)
            self.assertEqual(rows[-1]['left_yaw'], 0.)
            self.assertTrue(all(0 <= r['blink'] <= .8 for r in rows))
            self.assertTrue(any(abs(r['yaw']) > .01 for r in rows))
