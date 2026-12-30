import unittest

import numpy as np

from server.vhuman.agentic.eye_shade import colour_check, fit, source_camera, strength


class EyeShade(unittest.TestCase):
    def setUp(self):
        self.white = np.arange(200) < 100
        self.iris = ~self.white
        self.shade = np.where(self.white, .75, .08)
        self.photo = np.full(200, .25)
        self.render = self.photo.copy()

    def fit(self):
        return strength(self.photo, self.render, self.shade, self.white, self.iris, .4, 24)

    def test_bright_and_dark_sides(self):
        for target in (.25, .55):
            self.render[:] = self.photo*(1-.4*self.shade)/(1-target*self.shade)
            self.render[:20] = 2.
            self.assertAlmostEqual(self.fit()['strength'], target, delta=.02)

    def test_respect_iris_and_limit(self):
        self.render[self.white] = .6
        self.assertAlmostEqual(self.fit()['strength'], .6)
        self.shade[self.iris] = .9
        self.assertEqual(self.fit()['strength'], .4)

    def test_missing_support(self):
        self.assertEqual(self.fit()['strength'], .4)
        self.render[:90] = 1.
        self.assertEqual(self.fit()['reason'], 'insufficient shared sclera')
        self.render[:] = .45
        self.render[self.iris] = 0.
        self.assertEqual(self.fit()['reason'], 'insufficient iris support')

    def test_reject_relight_motion_or_parallax(self):
        scene = dict(camera=dict(origin=[0, 0, 1]), optical_eyes=dict(
            personalization=dict(appearance_v2=dict(light_sha256='source'))))
        camera = dict(size=[512, 512], origin=[0, 0, 1], focal_px=1600.)
        hdr = dict(sha256='source', strength=1., rotation_deg=0., up='y')
        request = dict(lighting='hdri', exposure=0., hdri=hdr, explicit_camera=camera)
        self.assertEqual(source_camera(request, scene)['cx'], 256)
        for change in (dict(motion='clip'), dict(lighting='studio'), dict(hdri=dict(hdr, rotation_deg=20)),
                       dict(hdri=dict(hdr, sha256='other')), dict(hdri=dict(hdr, strength=.5)),
                       dict(explicit_camera=dict(camera, origin=[.1, 0, 1]))):
            with self.assertRaises(ValueError):
                source_camera(dict(request, **change), scene)

    def test_colour_guard(self):
        target = dict(iris=[.07, .11, .16], white=[.3]*3)
        prior = dict(target, white=[.18]*3)
        self.assertTrue(colour_check(target, prior, target)[0])
        self.assertFalse(colour_check(target, prior, dict(target, iris=[.16, .11, .07]))[0])
        self.assertFalse(colour_check(target, prior, dict(target, white=None))[0])
        self.assertFalse(colour_check(target, prior, prior)[0])

    def test_unseparated_aperture_keeps_original(self):
        beauty = np.ones((32, 32, 4))
        passes = dict(eye_mask=np.ones((32, 32, 3)), Position=np.ones((32, 32, 3)))
        metadata = dict(camera_origin=[0., 0., 0.], camera_forward=[0., 0., 1.])
        report, changes, image = fit({}, {}, None, None, beauty, passes, metadata, {}, self.fail)
        self.assertIn('reason', report)
        self.assertEqual(changes, {})
        self.assertIs(image, beauty)
