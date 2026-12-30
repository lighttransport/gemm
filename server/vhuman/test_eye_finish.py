import unittest
import numpy as np

from .reconstruction.eye_finish import meniscus, stroma
from .reconstruction.eye_groom import bundle, lash_groups
from .reconstruction.eye_skin_detail import crease_map
from .reconstruction.eye_evidence import brow_field
from .reconstruction.eye_motion_detail import motion


class EyeFinishTests(unittest.TestCase):
    def test_wet_rim_anchors(self):
        rings = np.random.default_rng(29).normal(size=(33, 8, 3))*.0001
        for upper in [False, True]:
            q = meniscus(rings, upper).reshape(rings.shape)
            np.testing.assert_allclose(q.mean(1), rings.mean(1), atol=1e-9)
            np.testing.assert_allclose(q[[0,-1]], rings[[0,-1]], atol=1e-9)

    def test_stroma_edges(self):
        a, r = np.meshgrid(np.linspace(0, 2*np.pi, 361), np.linspace(.002, .006, 32))
        xyz = np.stack([r*np.cos(a), r*np.sin(a), np.zeros_like(r)], -1)
        delta, color = stroma(xyz.reshape(-1, 3), np.zeros(3), np.array([0., 0., 1.]))
        np.testing.assert_allclose(delta.reshape(xyz.shape)[[0,-1]], 0., atol=1e-10)
        np.testing.assert_allclose(color.reshape(xyz.shape)[:,0], color.reshape(xyz.shape)[:,-1])
        self.assertLess(abs(delta).max(), .00009)

    def test_lash_bundles(self):
        paths = np.random.default_rng(817).uniform(-.015, .015, (120, 10, 3))
        group, top = lash_groups(paths)
        np.testing.assert_array_equal(top, top[group])
        np.testing.assert_array_equal(np.sign(paths[:,0,0]), np.sign(paths[group,0,0]))
        moved = bundle(paths, group, top)
        np.testing.assert_array_equal(paths[:,0], moved[:,0])
        self.assertLessEqual(np.linalg.norm(paths-moved, axis=2).max(), .000621)

    def test_no_hair_in_flat_patch(self):
        self.assertFalse(brow_field(np.ones((32, 32, 3)))[0].any())

    def test_creases_local(self):
        image = crease_map([[-.032, .005, -.04], [.032, .005, -.04]], 512)
        self.assertTrue((image[:, :, :3].max((0, 1)) > .8).all())
        self.assertLess(image[0, :, :3].max(), .01)

    def test_motion(self):
        for fps in (24, 30, 60):
            seq = list(motion([0., 0., .4], fps, fps*4))
            np.testing.assert_allclose(seq[0][0], seq[-1][0], atol=1e-8)
            right = [v['blink']+v['right_blink'] for _, v in seq]
            self.assertGreaterEqual(min(right), 0.)
            self.assertAlmostEqual(max(right), .95)
            self.assertTrue(any(v['right_blink'] != 0. for _, v in seq))
            self.assertLess(min(v['pupil'] for _, v in seq), 0.)
            self.assertGreater(max(v['pupil'] for _, v in seq), 0.)

    def test_full_closure(self):
        seq = list(motion([0., 0., .4], 24, 96, 1.))
        self.assertEqual(max(v['blink'] for _, v in seq), 1.)
        self.assertEqual(max(v['blink']+v['right_blink'] for _, v in seq), 1.)

    def test_partial_aperture_recovery(self):
        from .agentic.eye_recheck import recover
        old = [[0, 0, 2], [35, 0, 1]]
        candidate = [[0, 0, 5], [40, -4, 20], [80, 0, 6]]
        report = dict(source='network', agrees_with_tracker=.65)
        ring = np.array([[0, 0], [100, 0]])
        self.assertTrue(recover(old, candidate, report, ring))
        self.assertFalse(recover(candidate, old, report, ring))
        self.assertFalse(recover(old, candidate, dict(report, agrees_with_tracker=.4), ring))

    def test_capture_offsets(self):
        from .agentic.eye_capture import controls
        from .reconstruction.eye_take import samples
        from .native_landmarks import BLENDSHAPES
        rows = [dict.fromkeys(BLENDSHAPES, 0.) for _ in range(5)]
        for r in rows:
            r['eyeBlinkRight'] = .9
        track = controls(rows)
        values = samples(track, 12)
        np.testing.assert_allclose(values['blink']+values['right_blink'], .855)
        np.testing.assert_allclose(values['blink']+values['left_blink'], 0.)
        with self.assertRaises(ValueError):
            samples([{'x': 1}, {'x': np.nan}], 3)

    def test_photometric_limits(self):
        from .reconstruction.eye_calibrate import proposal
        gain = proposal(np.array([1., .1, 0.]), np.array([0., .1, 1.]))
        self.assertTrue((gain >= np.exp(-.275)).all())
        self.assertTrue((gain <= np.exp(.275)).all())
