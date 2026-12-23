"""Eyelid shapes on an imported face model whose eye openings are not where the template's are."""
import unittest

import numpy as np

from .rig import expressions, native_lids

PROFILE = {True: (np.linspace(0, .012, 8), np.linspace(1, 0, 8)), False: (np.linspace(0, .010, 8), np.linspace(1, 0, 8))}


def face(n=24, rings=12, centre=(0., 0., 0.), radius=.0125):
    """A patch of a sphere around the eye with an almond opening; ring 0 is the margin."""
    a = 2 * np.pi * np.arange(n) / n
    rim = np.stack([.0115 * np.cos(a), np.where(np.sin(a) > 0, .0050, .0040) * np.sin(a)], 1)
    outward = np.stack([np.cos(a), np.sin(a)], 1)
    xy = np.concatenate([rim + k * .0012 * outward for k in range(rings)])
    z = np.sqrt(np.maximum((radius + .012) ** 2 - (xy ** 2).sum(1), 0)) - .012
    i, k = np.meshgrid(np.arange(n), np.arange(rings - 1))
    q = (k * n + i).ravel(), (k * n + (i + 1) % n).ravel(), ((k + 1) * n + (i + 1) % n).ravel(), ((k + 1) * n + i).ravel()
    tris = np.concatenate([np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)])
    return np.c_[xy, z] + centre, tris


class NativeLidsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        left, t = face(centre=(.032, 0, 0))
        right, _ = face(centre=(-.032, 0, 0))
        cls.pos, cls.tris = np.concatenate([left, right]), np.concatenate([t, t + len(left)])
        cls.eyes = [{"side": "left", "center": np.array([.032, .002, 0]), "rotation": np.eye(3)},
                    {"side": "right", "center": np.array([-.032, -.001, 0]), "rotation": np.eye(3)}]
        cls.shapes = native_lids.build(cls.pos, cls.tris, cls.eyes, {"left": PROFILE, "right": PROFILE})

    def gap(self, eye, weights):
        upper, lower = native_lids.margins(self.tris, self.pos, eye["center"])
        q = self.pos + sum(w * self.shapes[k] for k, w in weights.items())
        self.assertEqual(len(upper), len(lower))
        return np.linalg.norm(q[upper] - q[lower], axis=1).max()

    def test_blink_closes_both_eyes_in_every_gaze(self):
        for eye, s in zip(self.eyes, ("Left", "Right")):
            self.assertGreater(self.gap(eye, {}), .008)
            blink = {"eyeBlink" + s: 1.}
            self.assertLess(self.gap(eye, blink), 1e-6)
            for name in ("lookDown", "lookUp", "squint"):
                shape = "eye" + name[0].upper() + name[1:] + s
                with self.subTest(side=s, shape=shape):
                    self.assertLess(self.gap(eye, {**blink, shape: 1., f"corr_blink_{name}_{s[0]}": 1.}), 1e-6)

    def test_half_blink_is_half_open(self):
        for eye, s in zip(self.eyes, ("Left", "Right")):
            self.assertAlmostEqual(self.gap(eye, {"eyeBlink" + s: .5}) / self.gap(eye, {}), .5, delta=.02)

    def test_wide_opens_and_other_eye_is_still(self):
        self.assertGreater(self.gap(self.eyes[0], {"eyeWideLeft": 1.}), self.gap(self.eyes[0], {}) + .001)
        self.assertEqual(np.abs(self.shapes["eyeBlinkLeft"][len(self.pos) // 2:]).max(), 0.)

    def test_far_skin_does_not_move(self):
        ring = np.arange(11 * 24, 12 * 24)
        self.assertLess(np.abs(self.shapes["eyeBlinkLeft"][ring]).max(), 2e-4)

    def test_no_opening_is_an_error(self):
        with self.assertRaises(ValueError):
            native_lids.margins(self.tris, self.pos, np.array([0., .2, 0.]))

    def test_every_lid_corrective_is_in_the_rig(self):
        from .rig.rigdef import CORRECTIVES
        names = {c[0] for c in CORRECTIVES}
        self.assertTrue({k for k in self.shapes if k.startswith("corr_")} <= names)



class MouthCornerTest(unittest.TestCase):
    def test_uneven_motion_is_smoothed_at_the_corners_only(self):
        from .face_assets import asset_path
        from .rig import face_models
        try:
            available = asset_path("gnm").is_file()
        except (FileNotFoundError, RuntimeError):
            available = False
        if not available:
            self.skipTest("GNM head is not installed")
        src = face_models.load("gnm_v3")
        pos = src.vertices.astype(np.float64)
        noise = np.random.default_rng(0).normal(0, .002, pos.shape)
        out = face_models._smooth_mouth_corners(src, pos, {"a": noise}, 1.)["a"]
        seam = face_models.native_mouth_curves(src, pos)[0]
        distance = np.minimum(*(np.linalg.norm(pos - c, axis=1) for c in (seam[0], seam[-1])))
        self.assertLess(out[distance < .005].std(), .4 * noise[distance < .005].std())
        np.testing.assert_allclose(out[distance > .015], noise[distance > .015], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
