import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from server.vhuman.eye2.geometry import Dims
from server.vhuman.reconstruction.eye_controls import samples
from server.vhuman.reconstruction.lid_collision import ShellContact
from server.vhuman.reconstruction.portrait_optics import shell_frame


class LidCollision(unittest.TestCase):
    def setUp(self):
        self.dims = Dims(.0146, .006, .0085, .0035, .0025)
        self.rest = np.array([[0., 0., .015], [.001, 0., .0165], [.011, 0., .015],
                              [0., 0., .0146], [0., 0., -.0146]])
        self.axis = np.array([0., 0., 1.])
        self.contact = ShellContact(self.rest, np.array([True, True, True, False, True]),
                                    np.zeros(3), self.dims.R, self.axis, self.dims)

    def test_fit_and_offset(self):
        centre = np.array([.03, .004, -.04])
        data = dict(left_sclera_positions=centre+.015*np.vstack([np.eye(3), -np.eye(3)]),
                    left_cornea_positions=[centre+.016*self.axis])
        c, radius, axis = shell_frame(data, 'left', dict(eye_offset_left_m=[.001, 0., 0.],
                                                        peri_eye_back=.002))
        np.testing.assert_allclose(c, centre+[.001, 0., -.002])
        np.testing.assert_allclose(axis, self.axis, atol=1e-12)
        self.assertAlmostEqual(radius, .015)

    def test_clearance_and_local_falloff(self):
        frame = self.rest.copy()
        result = self.contact.correct(frame, np.eye(3), np.zeros(3))
        self.assertLess(result['before_mm'], 0.)
        self.assertAlmostEqual(frame[0, 2], self.dims.apex_z+.00012, delta=1e-7)
        self.assertGreater(frame[1, 2], self.rest[1, 2])
        self.assertLess(frame[1, 2]-self.rest[1, 2], frame[0, 2]-self.rest[0, 2])
        np.testing.assert_array_equal(frame[:, :2], self.rest[:, :2])
        np.testing.assert_array_equal(frame[2:], self.rest[2:])

    def test_rotated_shell_and_translation(self):
        frame = self.rest.copy()
        rotation = Rotation.from_euler('y', 35., degrees=True).as_matrix()
        self.contact.correct(frame, rotation, np.zeros(3))
        np.testing.assert_array_equal(frame, self.rest)
        self.contact.correct(frame, np.eye(3), np.array([0., 0., .0005]))
        self.assertAlmostEqual(frame[0, 2], self.dims.apex_z+.00062, delta=1e-7)
        with self.assertRaisesRegex(ValueError, '3 mm'):
            self.contact.required(np.array([[0., 0., .010]]), self.axis)

    def test_intermediate_rotation(self):
        poses = samples(.95)
        frames = np.stack([self.rest]*len(poses))
        for frame, row in zip(frames, poses):
            rot = Rotation.from_euler('YX', [row['yaw'], -row['pitch']], degrees=True)
            self.contact.correct(frame, rot.as_matrix(), np.zeros(3))
        axis = Rotation.from_euler('y', 10., degrees=True).apply(self.axis)
        def midpoint():
            return self.contact.clearance((frames[0, 0]+frames[18, 0])/2, axis)
        before = midpoint()
        self.contact.grid_padding(frames, np.eye(3), poses, .95)
        self.assertGreaterEqual(midpoint(), .0001199)
        self.assertGreaterEqual(midpoint(), before)

    def test_intersection_between_vertices_rejected(self):
        from server.vhuman.reconstruction.lid_collision import audit_grid
        points = np.array([[-.005, 0., .015], [.005, 0., .015], [0., .005, .015]])
        contact = ShellContact(points, np.ones(3, bool), np.zeros(3),
                               self.dims.R, self.axis, self.dims)
        self.assertTrue((contact.clearance(points, self.axis) > 0.).all())
        poses = samples(.95)
        with self.assertRaisesRegex(ValueError, 'unsafe eye interpolation'):
            audit_grid(np.stack([points]*27), points, np.array([[0, 1, 2]]),
                       {2: contact}, np.eye(3), poses, .95)
