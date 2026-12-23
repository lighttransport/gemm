"""Posture correction on a small stand-in skeleton (no model assets needed)."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from . import posture

NAMES = ["mhr_" + n for n in ("c_spine0", "c_spine3", "c_neck", "c_head", "l_foot", "r_foot",
                               "l_uparm", "r_uparm", "l_wrist", "r_wrist")]


def skeleton(batch):
    """Flexion parameters 11/23/26/29 bend a chain; each arm has one rotation and three free offsets."""
    out = np.zeros((len(batch), len(NAMES), 8))
    out[..., 6:] = 1
    for s, p in zip(out, np.asarray(batch, float)):
        turn = lambda a: Rotation.from_rotvec([a, 0, 0])
        chest = turn(.64 * p[11] + p[23])
        neck, head = chest * turn(p[26]), chest * turn(p[26] + p[29])
        s[0, :3] = [0, 95, 0]
        s[1, :3] = s[0, :3] + chest.apply([0, 30, 0])
        s[2, :3] = s[1, :3] + chest.apply([0, 20, 0])
        s[3, :3] = s[2, :3] + neck.apply([0, 10, 0])
        for i, r in ((1, chest), (2, neck), (3, head)):
            s[i, 3:7] = r.as_quat()
        for foot, x in ((4, 10), (5, -10)):
            s[foot, :3] = [x, 5, 0]
        for arm, wrist, x, start in ((6, 8, 18, 43), (7, 9, -18, 33)):
            r = chest * Rotation.from_rotvec(p[start:start + 3])
            s[arm, :3] = s[2, :3] + chest.apply([x, 0, 0])
            s[wrist, :3] = s[arm, :3] + r.apply([0, -50 + 20 * p[start + 3], 0])
            s[arm, 3:7] = r.as_quat()
            s[wrist, 3:7] = (r * Rotation.from_rotvec(p[start + 4:start + 7])).as_quat()
    return out, NAMES


def stooped(chest=15., neck=18.1, head=18.2):
    p = np.zeros(204, np.float32)
    p[23], p[26], p[29] = np.radians([chest, neck - chest, head - neck])
    return p


class PostureTest(unittest.TestCase):
    def test_average_stoop_becomes_upright_and_hands_stay(self):
        p, report = posture.straighten(stooped(), skeleton)
        self.assertTrue(report["applied"])
        for name in posture.bias():
            self.assertAlmostEqual(report["pitch_after_deg"][name], 0, delta=.2)
        self.assertLess(report["hand_shift_mm"], 15)
        changed = np.flatnonzero(np.abs(p - stooped()) > 1e-6)
        self.assertTrue(set(changed) <= {11, 23, 26, 29, *range(33, 40), *range(43, 50)})

    def test_individual_posture_is_kept(self):
        _, report = posture.straighten(stooped(20, 24, 10), skeleton)
        self.assertAlmostEqual(report["pitch_after_deg"]["c_neck"], 5.9, delta=.2)
        self.assertAlmostEqual(report["pitch_after_deg"]["c_head"], -8.2, delta=.2)

    def test_other_poses_and_estimated_mode_are_untouched(self):
        for pose in (stooped(0, -5, -5), stooped(-25, -50, -80), stooped(60, 70, 70)):
            p, report = posture.straighten(pose, skeleton)
            np.testing.assert_array_equal(p, pose)
            self.assertIn("deliberate pose", report["reason"])
        p, report = posture.straighten(stooped(), None, "estimated")
        np.testing.assert_array_equal(p, stooped())
        self.assertFalse(report["applied"])
        self.assertTrue(posture.straighten(stooped(0, 0, 0), skeleton, "upright")[1]["applied"])
        with self.assertRaises(ValueError):
            posture.straighten(stooped(), skeleton, "straight")

    def test_longer_lens_needs_less_correction(self):
        ratio = posture.focal(832, 1248) / np.hypot(832, 1248)
        far, near = posture.bias(ratio), posture.bias()
        self.assertTrue(all(far[k] < near[k] for k in far))
        _, report = posture.straighten(stooped(*far.values()), skeleton, diagonals=ratio)
        self.assertAlmostEqual(report["pitch_after_deg"]["c_head"], 0, delta=.2)

    def test_repose_follows_the_bones(self):
        before = np.stack([np.eye(4)] * 2)
        after = before.copy()
        after[1, :3, :3] = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
        after[1, :3, 3] = [0, 0, 1]
        p = np.array([[1., 0, 0], [1, 0, 0]])
        v, n = posture.repose(p, p, np.array([[0, 1], [0, 1]]), np.array([[1., 0], [0, 1]]), before, after)
        np.testing.assert_allclose(v, [[1, 0, 0], [0, 1, 1]], atol=1e-12)
        np.testing.assert_allclose(n, [[1, 0, 0], [0, 1, 0]], atol=1e-12)

    def test_only_gnm_corrects_by_default(self):
        from . import model
        self.assertEqual({m.name: m.posture for m in model.MODELS.values()},
                         {"mhr": "estimated", "soma": "estimated", "gnm": "auto"})


if __name__ == "__main__":
    unittest.main()
