import unittest

import numpy as np

from server.vhuman.reconstruction.offline_assets import follow_eye_sockets


class FollowEyeSocketsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.joints = np.array([[0, -.05, 0], [0, -.06, .02], [.032, 0, 0], [-.032, 0, 0]], float)
        # Skin points scattered around both sockets plus far-away points.
        around = [self.joints[j] + rng.normal(0, .01, (200, 3)) for j in (2, 3)]
        self.neutral = np.concatenate(around + [rng.normal(0, .1, (300, 3)) + [0, .2, 0]])

    def test_rigid_shift_moves_only_eye_joints(self):
        captured = self.neutral + [0, .011, -.06]
        joints, shift = follow_eye_sockets(self.joints, self.neutral, captured)
        np.testing.assert_allclose(joints[2:], self.joints[2:] + [0, .011, -.06], atol=1e-9)
        np.testing.assert_array_equal(joints[:2], self.joints[:2])
        self.assertEqual(sorted(shift), [2, 3])

    def test_identity_when_unchanged(self):
        joints, shift = follow_eye_sockets(self.joints, self.neutral[None], self.neutral)
        np.testing.assert_allclose(joints, self.joints)
        np.testing.assert_allclose(np.asarray(list(shift.values())), 0)

    def test_local_socket_motion_ignores_far_skin(self):
        captured = self.neutral.copy()
        captured[400:] += [0, 0, .05]   # only far skin moves
        joints, _ = follow_eye_sockets(self.joints, self.neutral, captured)
        np.testing.assert_allclose(joints, self.joints, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
