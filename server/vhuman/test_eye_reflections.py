import unittest

import numpy as np

from server.vhuman.agentic.eye_illumination import reflection_shapes
from server.vhuman.agentic.eye_observation import boundary
from server.vhuman.reconstruction.portrait_optics import reflection_fallback


class Reflections(unittest.TestCase):
    @staticmethod
    def lamp(angle=0.):
        return dict(direction=np.array([np.sin(angle), 0., np.cos(angle)]), pixels=5,
                    half_u=6., half_v=3., angle=11., radiance=np.array([5., 8., 9.]))

    def test_only_bilateral_shapes(self):
        first, second = self.lamp(), self.lamp(.12)
        single = reflection_shapes([[first, second]])
        self.assertEqual([v['eyes'] for v in single], [1, 1])
        pair = reflection_shapes([[first, second], [self.lamp(.02)]])
        self.assertEqual([v['eyes'] for v in pair], [2, 1])
        np.testing.assert_allclose(pair[0]['direction'], self.lamp(.01)['direction'])
        np.testing.assert_allclose(pair[0]['energy'], first['radiance']*4*np.radians(6)*np.radians(3))
        self.assertNotIn('energy', pair[1])

    def test_require_matching_eye_source(self):
        shapes = reflection_shapes([[self.lamp()], [self.lamp()]])
        lamps = [dict(direction=[0, 0, 1], source='eyes')]
        fitted = dict(sha256='source', lamps=shapes)
        hdr = dict(sha256='source')
        self.assertEqual(reflection_fallback(lamps, fitted, hdr), shapes)
        self.assertFalse(reflection_fallback(lamps, fitted, dict(sha256='other')))
        self.assertFalse(reflection_fallback([dict(lamps[0], source='skin')], fitted, hdr))
        self.assertFalse(reflection_fallback([dict(lamps[0], direction=[1, 0, 0])], fitted, hdr))
        legacy = dict(fitted, lamps=[dict(direction=[0, 0, 1], eyes=2)])
        self.assertFalse(reflection_fallback(lamps, legacy, hdr))


class SoftPupil(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.indices((160, 160))+.5
        self.r = np.hypot(self.x-80, self.y-80)/60
        self.mask = self.y > 71
        self.seed = [80., 80., 60.]

    def test_soft_step_with_glare_and_upper_lid(self):
        for ratio in (.22, .36, .49):
            gray = .12+.075*np.clip(.5+(self.r-ratio)/.1, 0., 1.)
            gray[np.hypot(self.x-94, self.y-76) < 4] = 1.
            result = boundary(np.float32(gray), self.mask, self.seed, pupil=True)
            self.assertTrue(result['soft_edge'])
            self.assertAlmostEqual(result['circle'][2]/60, ratio, delta=.02)

    def test_gradient_and_one_sided_edges(self):
        gray = np.float32(.12+.46*self.r)
        self.assertIsNone(boundary(gray, self.mask, self.seed, pupil=True))
        gray = np.float32(.12+.075*np.clip(.5+(self.r-.3)/.1, 0., 1.))
        self.assertIsNone(boundary(gray, self.x > 80, self.seed, pupil=True))
