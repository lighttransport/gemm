import unittest

import numpy as np

from server.vhuman.agentic.eye_blink_probe import gaze_track, preserve_area
from server.vhuman.reconstruction.eye_contact import lid_falloff, upper_lining_enabled


class BlinkProbe(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0., 0., 0.], [.001, 0., 0.], [0., .001, 0.], [.001, .001, 0.]])
        self.faces = np.array([[0, 1, 2], [2, 1, 3]])

    def test_gaze_moves_only_both_eye_joints(self):
        np.testing.assert_array_equal(gaze_track(0.), 0.)
        for angle in (-12., 12.):
            expected = np.zeros((3, 4, 3))
            expected[1, 2:, 1] = np.radians(angle/2)
            expected[2, 2:, 1] = np.radians(angle)
            np.testing.assert_allclose(gaze_track(angle), expected)
        for bad in (np.nan, -36., 36.):
            with self.assertRaises(ValueError):
                gaze_track(bad)

    def test_unchanged_and_local_correction(self):
        neutral, info = preserve_area(self.rest, self.rest, self.faces)
        np.testing.assert_array_equal(neutral, self.rest)
        self.assertEqual(info['corrected_vertices'], 0)
        pose = self.rest.copy()
        pose[0, :2] = .00051
        before = pose.copy()
        fixed, info = preserve_area(self.rest, pose, self.faces)
        np.testing.assert_array_equal(pose, before)
        np.testing.assert_array_equal(fixed[3], pose[3])
        a, b, c = fixed[self.faces].transpose(1, 0, 2)
        ratios = np.cross(b-a, c-a)[:, 2]/1e-6
        self.assertGreaterEqual(ratios.min(), .06)
        self.assertAlmostEqual(ratios.min(), info['min_area_ratio'])

    def test_reject_invalid_or_large_corrections(self):
        with self.assertRaises(ValueError):
            preserve_area(self.rest, self.rest, np.array([[0, 0, 2]]))
        with self.assertRaises(ValueError):
            preserve_area(self.rest*100, -self.rest[:, [1, 0, 2]]*100, self.faces)


class LinedShade(unittest.TestCase):
    def test_requires_lining_and_upper_meniscus(self):
        controls = dict(eye_model_layered2=1., peri_meniscus=1.)
        self.assertTrue(upper_lining_enabled(controls))
        for key in ('eye_model_layered2', 'peri_meniscus', 'peri_lid_lining', 'peri_no_tearline'):
            self.assertFalse(upper_lining_enabled(dict(controls, **{key: float(key == 'peri_no_tearline')})))

    def test_local_monotone_release(self):
        mask = np.zeros((110, 110), np.float32)
        mask[10:100, 10:100] = 1.
        def ramp(lined, layered=True):
            return lid_falloff(mask, np.ones_like(mask), 10000., layered=layered, lined=lined)
        old, new = ramp(False), ramp(True)
        self.assertGreater(new[16, 50], old[16, 50])
        self.assertTrue(np.all(np.diff(new[10:65, 50]) >= -1e-6))
        np.testing.assert_array_equal(old[25:], new[25:])
        self.assertLess(new[10].max(), .002)  # first pixel centre is .05 mm inside
        np.testing.assert_array_equal(ramp(True, False), ramp(False, False))
