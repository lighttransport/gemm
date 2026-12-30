import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from server.vhuman.agentic import eye_appearance as appearance, eye_observation as obs, eye_region, reconstruct
from server.vhuman.eye import params
from server.vhuman.hair import lash
from server.vhuman.test_eye_bench import almond
from server.vhuman.test_hair_strands import eyes
from server.vhuman.test_pupil import eye


class Observations(unittest.TestCase):
    def test_visible_boundaries_with_glint_and_wrong_seed(self):
        photo, ring = eye(.35)
        mask = cv2.fillPoly(np.zeros(photo.shape[:2], np.uint8), [np.int32(ring)], 1)
        measured = obs.observe((photo/255.)**2, mask > 0, [58.5, 40.5, 16])
        np.testing.assert_allclose(measured['circle'], [60, 40, 17], atol=.8)
        self.assertAlmostEqual(measured['pupil_ratio'], .35, delta=.05)
        self.assertEqual(len(measured['lamps']), 1)

    def test_no_visible_boundary(self):
        photo, _ = eye(.4)
        for mask, im in ((np.zeros(photo.shape[:2], bool), photo), (np.ones(photo.shape[:2], bool), photo*0)):
            self.assertIn('reason', obs.observe(im, mask, [60, 40, 17]))

    def test_physical_pupil_is_smaller(self):
        ratios = np.array([appearance.physical_ratio(r, params.defaults()) for r in (.2, .35, .5)])
        self.assertTrue(np.all(np.diff(ratios) > 0))
        np.testing.assert_allclose(ratios, np.array([.2, .35, .5])/1.13, atol=.015)

    def test_bounded_colour(self):
        self.assertIsNone(appearance.profile_gain([.4, .3, None, .5, .4, .2]))
        gain = np.array(appearance.profile_gain([.1, .1, .18, .9, .6, .5]))
        self.assertTrue(np.all((gain >= .8) & (gain <= 1.22)))


class EyeRegion(unittest.TestCase):
    def test_lid_guard_and_hair_exclusion(self):
        ring = almond(100, 100, 110, 38)
        image = np.full((200, 200, 3), .6, np.float32)
        image[73:75, 68:132] = .3
        height, confidence = eye_region.relief_patch(image, ring)
        self.assertGreater(confidence.max(), .3)
        self.assertLess(height.min(), -1e-5)
        self.assertGreaterEqual(height.min(), -.000076)
        self.assertEqual(height[82:116, 94:106].max(), 0.)
        self.assertFalse(eye_region.relief_patch(image, ring, hair=np.ones((200, 200)))[0].any())

    def test_normal_integration_and_sign(self):
        y, x = np.indices((96, 96))
        z = np.sin(2*np.pi*x/24)+np.cos(2*np.pi*y/24)
        dy, dx = np.gradient(z)
        normal = np.stack([-dx, dy, np.ones_like(z)], -1)
        result = eye_region.normal_height(normal, 3.)
        self.assertGreater(np.corrcoef(z.ravel(), result.ravel())[0, 1], .97)
        self.assertFalse(eye_region.normal_height(normal*0, 3.).any())

    def test_lash_fallback_and_reproducibility(self):
        v, t = eyes()
        a = lash.lashes(v, t)
        empty = lash.lashes(v, t, evidence={'left': {'upper': [None]*5}})
        np.testing.assert_array_equal(a.local, empty.local)
        evidence = {'left': {'upper': [dict(length=.9, density=.8, width=.9, angle=5)]*5}}
        b = lash.lashes(v, t, evidence=evidence)
        self.assertLess(len(b), len(a))
        np.testing.assert_array_equal(b.local, lash.lashes(v, t, evidence=evidence).local)
        self.assertTrue(np.isfinite(b.width).all())
        self.assertFalse(any(eye_region.lash_segments(np.ones((128, 128), np.float32), almond(64, 64, 100, 34), True)))

    def test_resume_flags(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(reconstruct, 'geometry', return_value={}), \
                mock.patch('server.vhuman.reconstruction.framing.prepare', return_value={'front': 'x', 'full': 'x'}), \
                mock.patch.object(reconstruct.observations, 'sha256', return_value='0'), \
                mock.patch.dict(os.environ, {'VHUMAN_FOLD_HEIGHT': '0'}):
            for flag in ('eye-appearance-v2', 'periocular-detail', 'eye-hair-v2', 'portrait-eye2', 'eye-illumination'):
                root = Path(d)/flag
                args = ['--front', 'x', '--out', str(root), '--stage', 'geometry', '--no-ear-prior']
                reconstruct.main(args+['--'+flag])
                self.assertTrue(json.loads((root/'config.json').read_text())[flag.replace('-', '_')])
                reconstruct.main(args+['--resume', '--'+flag])
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    reconstruct.main(args+['--resume'])


class StudyTests(unittest.TestCase):
    def test_only_common_measurements_are_compared(self):
        from server.vhuman.agentic.eye_study import summarize
        row = lambda error: dict(overlap=.8, visible={'pupil_error': error} if error is not None else {})
        result = summarize([(dict(left=row(.3), right=row(.1)), dict(left=row(None), right=row(.02)))])
        self.assertEqual(result['pupil_error']['coverage'], [2, 1])
        self.assertEqual(result['pupil_error']['paired'], 1)
        self.assertAlmostEqual(result['pupil_error']['median_change'], -.08)
        self.assertEqual(result['iris_lab']['paired'], 0)

    def test_extra_glints_do_not_match_twice(self):
        lamp = lambda x: dict(xy=[x, .1], peak=1., area=.02)
        errors = obs.lamp_errors(dict(lamps=[lamp(.1)]), dict(lamps=[lamp(.13), lamp(.11), lamp(.9)]))
        self.assertEqual(errors['extra'], 2)
        self.assertAlmostEqual(errors['matched'][0]['offset'], .01)

    def test_brow_only_inside_confident_parse(self):
        from server.vhuman.hair.face import brow_fallback
        photo = np.full((128, 128, 3), .45, np.float32)
        photo[32:34] = .1
        parsed = np.zeros((128, 128))
        parsed[:, 30:80] = .9
        colour, alpha = brow_fallback(photo, parsed)
        self.assertGreater(alpha[32, 40], .3)
        self.assertFalse(alpha[:, :30].any())
        self.assertTrue(np.all(np.isfinite(colour)))

    def test_conditioned_blink_attachment(self):
        from server.vhuman.hair import strands
        v, t = eyes()
        evidence = {'left': {'upper': [dict(length=1.1, density=1.2, width=1.1, angle=5)]*5}}
        s = lash.lashes(v, t, evidence=evidence)
        moving = v.copy()
        edge = lash.openings(v, t)[1, 'upper']
        moving[edge, 1] -= .006*np.sin(np.linspace(0, np.pi, len(edge)))
        q, blink = strands.pose(s, v), lash.pose(s, moving, v, t)
        upper = (q[:, 0, 0] > 0) & (q[:, -1, 1] > q[:, 0, 1])
        self.assertLess(np.median((blink-q)[upper, -1, 1]), -.002)
        np.testing.assert_allclose(strands.lengths(blink), strands.lengths(q), rtol=1e-6)

    def test_plate_priority_and_low_confidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'eyes').mkdir()
            (root/'eyes/iris_left.npz').touch()
            doc = dict(eye_param_overrides={}, optical_source='closeup_0.npz', plate='iris_plate.npz',
                       iris_colour=dict(linear=[.1]*3, eyes=dict(left=dict(linear=[.11]*3))))
            (root/'eyes.json').write_text(json.dumps(doc))
            found = dict(left=dict(circle=[0, 0, 20], support=.6), right=dict(reason='occluded'))
            result = appearance.apply(root, root, dict(eye_params=params.defaults()), found)
            self.assertNotIn('plate', result['sides']['left'])
            self.assertEqual(result['sides']['right']['reason'], 'occluded')
            self.assertNotIn('physical_pupil', result)

    def test_white_gain_reaches_renderer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/'eyes.json'
            doc = dict(eye_param_overrides=dict(sclera=dict(vascularity_coverage=.3, tint=[1.]*3)),
                       white_colour=dict(linear=[.4]*3),
                       iris_colour=dict(light=[1.]*3, linear=[.1]*3, eyes=dict(left=dict(linear=[.1]*3))))
            found = dict(left=dict(circle=[0, 0, 20], support=.6, bright_white=[.18]*3))
            for illumination in (None, dict(left=dict(level=.3), right=dict(level=.32))):
                path.write_text(json.dumps(doc))
                result = appearance.apply(root, root, dict(eye_params=params.defaults()), found, illumination=illumination)
                saved = json.loads(path.read_text())
                controls = saved['eye_param_overrides']['sclera']
                self.assertLess(result['white_gain'], 1.)
                self.assertEqual(controls['tint'], saved['white_colour']['tint'])
                self.assertTrue(controls['use_custom_tint'])
                self.assertEqual(controls['vascularity_coverage'], .3)
