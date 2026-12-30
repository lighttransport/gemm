"""Pose-dependent inner lids and coverage-aware shade in layered portraits."""
import unittest

import numpy as np

from server.vhuman.reconstruction.eye_contact import lid_falloff, lid_shade
from server.vhuman.reconstruction.portrait_optics import lid_lining, lining_faces


class LidLining(unittest.TestCase):
    def test_blink_and_turn(self):
        rim = np.array([[-.014, .001, .004], [0., .004, .013], [.014, .001, .004]])
        closed = rim.copy()
        closed[1, 1] = -.003
        points = np.repeat([rim, closed], 8, axis=1)
        centre = np.zeros((2, 3))
        back = np.tile([0., 0., -1.], (2, 1))
        strip = lid_lining(points, centre, .012, back)
        np.testing.assert_allclose(strip[:, :3], [rim, closed])
        np.testing.assert_allclose(np.linalg.norm(strip[:, 3:], axis=-1), .01195)
        rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        shift = np.array([.2, -.1, .05])
        turned = lid_lining(points@rotation+shift, centre+shift, .012, back@rotation)
        np.testing.assert_allclose(turned, strip@rotation+shift, atol=1e-12)

    def test_return_inside_eye_and_aperture_winding(self):
        for upper in (True, False):
            for reverse in (True, False):
                rim = np.array([[-.003, .001, .013], [0., .001, .011], [.003, .001, .013]])
                if reverse:
                    rim = rim[::-1]
                if not upper:
                    rim[:, 1] *= -1
                strip = lid_lining(np.repeat(rim, 8, axis=0), np.zeros(3), .012, [0., 0., -1.])
                self.assertLess(np.linalg.norm(strip[4]-rim[1]), .000051)
                faces = lining_faces(3, (not reverse) == upper)
                a, b, c = strip[faces].transpose(1, 0, 2)
                normal = np.cross(b-a, c-a)
                self.assertTrue(np.all(normal[:, 1]*(-1 if upper else 1) > 0))


class UpperShade(unittest.TestCase):
    def test_profile_guard_requires_native_and_local_support(self):
        from server.vhuman.reconstruction.skin_profile import lid_profile_outliers
        eye = np.zeros((40, 40), np.float32)
        eye[15:25, 5:35] = 1.
        native = np.full((40, 40, 4), .2, np.float32)
        native[10, 18] = .01
        result = native.copy()
        result[10, 10] = -.01
        result[10, 18] = result[20, 20] = result[0, 10] = .01
        result[11:14, 23:26] = .01
        bad = lid_profile_outliers(result, native, eye, 1-eye, np.ones_like(eye), 4000.)
        self.assertTrue(bad[10, 10])
        self.assertFalse(bad[10, 18] or bad[20, 20] or bad[0, 10] or bad[12, 24])

    def test_fractional_boundary_and_overlap(self):
        mask = np.zeros((100, 90), np.float32)
        mask[11:90, 10:80] = 1.
        depth = np.ones_like(mask)
        def shade(coverage, layered):
            mask[10, 10:80] = coverage
            return lid_falloff(mask, depth, 10000., layered=layered)
        a, b = shade(.49, True), shade(.51, True)
        self.assertLess(abs(a[32, 45]-b[32, 45]), .001)
        self.assertGreater(a[23, 45], shade(.49, False)[23, 45])
        self.assertEqual(a[65, 45], 1.)
        self.assertEqual(a[10, 5], 0.)

    def test_metric_scale_and_untouched_skin(self):
        eye = np.zeros((100, 120), np.float32)
        eye[8:93, 15:105] = 1.
        eye[8, 15:105:2] = .3
        depth = np.ones_like(eye)
        rgb = np.ones((*eye.shape, 4), np.float32)
        a = lid_shade(rgb, eye, depth, 8000., layered=True)
        b = lid_shade(rgb, eye, depth*2, 16000., layered=True)
        np.testing.assert_allclose(a, b)
        np.testing.assert_array_equal(a[eye == 0], rgb[eye == 0])
        np.testing.assert_array_equal(a[..., 3], rgb[..., 3])
        self.assertLess(np.ptp(a[24, 40:80, 0]), .001)
