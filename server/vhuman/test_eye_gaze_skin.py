import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from server.vhuman.agentic.eye_blink_probe import controls_to_pose, load_motion
from server.vhuman.hair.lash import _flex
from server.vhuman.reconstruction.blink_prior import CONTOURS
from server.vhuman.reconstruction.gaze_skin import drive_frame, closure_from_lids
from server.vhuman.reconstruction.observations import sha256
from server.vhuman.rig.gnm_model import rotation_matrices


class GazeSkin(unittest.TestCase):
    def setUp(self):
        self.joints = np.zeros((4, 3))
        self.joints[2:, 0] = [.032, -.032]
        points = np.zeros((468, 3))
        for side, contour in CONTOURS.items():
            cx = .032 if side == 'left' else -.032
            for lid, height in [('upper', .005), ('lower', -.004)]:
                points[contour[lid]] = np.column_stack(
                    [np.linspace(-.015, .015, 9)+cx, [0.]+[height]*7+[0.], np.full(9, .012)])
        points[0] = [.032, .0092, .012]
        self.rest = np.vstack([points, points[0]])
        self.mask = np.arange(469) < 468
        self.attach = (np.arange(468)[:, None], np.ones((468, 1)))

    def drive(self, **controls):
        turns, blink = controls_to_pose(controls)
        return drive_frame(self.rest, self.rest, self.mask, self.attach, np.eye(3),
                           (self.joints, self.joints), turns, blink)[0]

    def test_angles(self):
        turns, blink = controls_to_pose(dict(pitch=20, yaw=-30, left=dict(blink=.5)))
        x, y, z = rotation_matrices(turns)[2, :, 2]
        np.testing.assert_allclose(np.degrees([np.arctan2(x, z), np.arcsin(y)]), [-30, 20])
        self.assertEqual(blink, dict(left=.5, right=0.))
        for row in (None, dict(pictch=2), dict(left=[]), dict(right=dict(blink=2)),
                    dict(yaw=36), dict(pitch=-27), dict(yaw=np.nan), dict(blink=True)):
            with self.assertRaises(ValueError):
                controls_to_pose(row)

    def test_lid_follow(self):
        np.testing.assert_array_equal(self.drive(), self.rest)
        up = self.drive(left=dict(pitch=16, yaw=10))
        delta = up-self.rest
        self.assertGreater(delta[386, 1], delta[374, 1])
        self.assertGreater(delta[374, 1], 0.)
        self.assertGreater(delta[386, 0], 0.)
        self.assertLess(self.drive(pitch=-18)[386, 1], self.rest[386, 1])
        np.testing.assert_array_equal(delta[[263, 362, 159, 145, -1]], 0.)
        half = self.drive(pitch=16, blink=.5)
        self.assertLess(half[386, 1], up[386, 1])
        np.testing.assert_array_equal(self.drive(pitch=16, blink=1.), self.drive(blink=1.))
        self.assertGreater(self.drive(blink=1.)[0, 2], self.rest[0, 2])

    def test_head_turn_and_closure(self):
        turns, _ = controls_to_pose(dict(pitch=10))
        turns[0, 1], turns[1, 0] = .31, -.22
        a, b = rotation_matrices(turns)[:2]
        r = a@b
        offset = np.array([.01, -.01, .09])
        posed = self.rest@r.T+offset
        joints = self.joints@r.T+offset
        moved, local, head, blink = drive_frame(self.rest, posed, self.mask, self.attach,
                                                np.eye(3), (self.joints, joints), turns)
        np.testing.assert_allclose(head, r)
        np.testing.assert_allclose(local, self.rest, atol=1e-15)
        np.testing.assert_allclose(moved, self.drive(pitch=10), atol=1e-15)
        shut = self.rest.copy()
        shut[CONTOURS['right']['upper']] = shut[CONTOURS['right']['lower']]
        self.assertEqual(closure_from_lids(self.rest, shut), dict(left=0., right=1.))

    def test_lash_lengths(self):
        rest = np.zeros((1, 10, 3))
        rest[0, :, 2] = np.arange(10)*.0005
        root = np.array([[.032, .004, .012]])
        bent = _flex(rest, root, np.array([-.4]), np.array([-.3]), np.array([.1]))
        np.testing.assert_array_equal(bent[:, 0], root)
        np.testing.assert_allclose(np.linalg.norm(np.diff(bent, axis=1), axis=2), .0005)
        self.assertGreater(bent[0, -1, 0], root[0, 0])
        self.assertLess(np.diff(bent[0, :, 1])[-1], np.diff(bent[0, :, 1])[0])

    def test_motion_validation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            geometry = path/'geometry.npz'
            geometry.write_bytes(b'portrait')
            np.savez(path/'motion.npz', vertices=self.rest[None], joints=self.joints[None],
                     rotations=np.zeros((1, 4, 3)), expression=np.zeros((1, 2)))
            meta = dict(candidate_geometry_sha256=sha256(geometry), motion_sha256=sha256(path/'motion.npz'),
                        frames=1, fps=24, skin_min_oriented_area_ratio=1.)
            for change in ({}, dict(gaze_skin=True), dict(frames=2), dict(motion_sha256=''),
                           dict(candidate_geometry_sha256='')):
                (path/'motion.json').write_text(json.dumps(dict(meta, **change)))
                if change:
                    with self.assertRaises(ValueError):
                        load_motion(path, geometry, len(self.rest), 2)
                else:
                    load_motion(path, geometry, len(self.rest), 2)
