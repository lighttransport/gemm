"""Pupil motion in layered portrait assets, independent of Blender."""
import unittest

import numpy as np

from server.vhuman.agentic.eye_blink_probe import controls_to_pose
from server.vhuman.eye2.geometry import Dims, chamber, iris, pupil_cup
from server.vhuman.reconstruction.portrait_optics import apply_limbus, pupil_shape


class PupilMotion(unittest.TestCase):
    def test_ring_order_cup_and_chamber(self):
        for fraction in (.05, .15, .42, .55, .58):
            dims = Dims(.0146, .006, .0085, .0035, .006*fraction)
            cup = pupil_cup(dims, recessed=True)
            rear = chamber(dims, cup=cup).positions[:, 2].min()
            annulus = iris(dims, rings=96, cols=32)
            for width in (0., .16, .4):
                ring, _ = apply_limbus('iris', annulus.positions, vars(dims), width)
                backing, _ = apply_limbus('pupil_cup', cup.positions, vars(dims), width)
                radius = np.linalg.norm(ring[:, :2], axis=1)
                pupil = radius.min()
                last = 0.
                for amount in (-1., -.5, 0., .5, 1.):
                    moved = pupil_shape('iris', ring, dims.L, pupil, amount)
                    absorber = pupil_shape('pupil_cup', backing, dims.L, pupil, amount)
                    opening = np.linalg.norm(moved[:, :2], axis=1).reshape(96, -1)
                    rim = np.linalg.norm(absorber[:, :2], axis=1).max()
                    self.assertTrue(np.all(np.diff(opening, axis=0) > 0))
                    self.assertLess(last, opening.min())
                    self.assertLess(opening.min(), rim)
                    self.assertLess(rim, dims.L)
                    self.assertGreater(absorber[:, 2].min(), rear)
                    np.testing.assert_array_equal(moved[radius >= dims.L], ring[radius >= dims.L])
                    np.testing.assert_array_equal(moved[:, 2], ring[:, 2])
                    np.testing.assert_array_equal(absorber[:, 2], backing[:, 2])
                    if not amount:
                        np.testing.assert_array_equal(moved, ring)
                        np.testing.assert_array_equal(absorber, backing)
                    else:
                        # Relative Blender shape keys interpolate the endpoint geometry.
                        for name, before, after in [('iris', ring, moved), ('pupil_cup', backing, absorber)]:
                            target = pupil_shape(name, before, dims.L, pupil, np.sign(amount))
                            np.testing.assert_allclose(before+abs(amount)*(target-before), after, atol=1e-12)
                    last = opening.min()

    def test_controls_leave_gaze_and_closure_alone(self):
        pose = dict(yaw=10., pitch=-5., blink=.2)
        turns, blink = controls_to_pose(pose)
        actual, lids = controls_to_pose(dict(pose, pupil=-1., right=dict(pupil=.5)))
        np.testing.assert_array_equal(actual, turns)
        self.assertEqual(lids, blink)
        for bad in (-1.1, 1.01, np.nan, False):
            with self.assertRaises(ValueError):
                controls_to_pose(dict(left=dict(pupil=bad)))

    def test_invalid_geometry(self):
        points = np.array([[.001, 0., 0.]])
        for part, limit, pupil, amount in [('iris', .006, .006, 1.), ('iris', .006, .002, 2.),
                                           ('pupil_cup', .006, .002, 1.), ('shell', .006, .002, 0.)]:
            with self.assertRaises(ValueError):
                pupil_shape(part, points, limit, pupil, amount)
