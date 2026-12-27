import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.vhuman.agentic import lid_shade_fit as fit, photo_light, portrait_detail
from server.vhuman.reconstruction.eye_contact import eye_side_masks, lid_falloff, lid_shade
from server.vhuman.reconstruction.skin_profile import preflight


class LidShadeFitTest(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 120, 300
        self.eye = np.zeros((self.h, self.w), np.float32)
        self.eye[20:100, 30:130] = 1
        self.eye[20:100, 170:270] = 1
        self.depth = np.ones_like(self.eye)
        self.focal = 15./fit.IRIS_R_M                                   # iris radius 15 px = 6 mm

    def test_recovers_a_known_shade_from_the_photo(self):
        free = lid_falloff(self.eye, self.depth, self.focal)
        for want in (.2, .6, .8):
            yy, xx = np.indices(self.eye.shape)
            light = 1 + .15*(xx-150)/150                                # smooth horizontal drift
            luma = .5*light*(1 - want*(1-free))
            got, n, spread = fit.fit_strength(luma, free, self.eye > .5, 80, 60, 15)
            self.assertIsNotNone(got)
            self.assertAlmostEqual(got, want, delta=.04)
            self.assertGreater(n, 200)
            self.assertGreater(spread, .05)

    def test_a_bright_reflection_over_a_shadowed_white_is_not_fitted(self):
        free = lid_falloff(self.eye, self.depth, self.focal)
        luma = .05*(1 - .8*(1-free))
        luma[25:50, 40:120] = .8                                        # a broad reflection, not a lid gradient
        self.assertIsNone(fit.fit_strength(luma, free, self.eye > .5, 80, 60, 15)[0])

    def test_only_a_clear_excess_strengthens_the_usual_shade(self):
        self.assertEqual(fit.strength_from(None), fit.DEFAULT)
        self.assertEqual(fit.strength_from(.3), fit.DEFAULT)
        self.assertEqual(fit.strength_from(fit.LEAST), fit.DEFAULT)
        a, b = fit.strength_from(.65), fit.strength_from(.9)
        self.assertGreater(a, fit.DEFAULT); self.assertGreater(b, a)
        self.assertLessEqual(b, fit.HIGH)

    def test_opening_mask_and_estimate_use_the_fitted_lid_curves(self):
        # Two eye openings with different lid shading; left (larger x) is stronger.
        report = {'right': dict(box=(0, 0, 140), aperture=np.column_stack([np.arange(30, 131, 5), np.full(21, 20.), np.full(21, 100.)])),
                  'left': dict(box=(160, 0, 140), aperture=np.column_stack([np.arange(10, 111, 5), np.full(21, 20.), np.full(21, 100.)]))}
        mask = fit.opening_mask(report['right']['aperture'], report['right']['box'], (self.h, self.w))
        self.assertTrue(mask[60, 80]); self.assertFalse(mask[60, 150])
        free = lid_falloff(self.eye, self.depth, self.focal)
        yy, xx = np.indices((self.h, self.w))
        luma = .5*(1 - np.where(xx < 150, .2, .8)*(1-free))
        srgb = np.clip(255*(1.055*np.maximum(luma, 1e-5)**(1/2.4)-.055), 0, 255)
        photo = np.repeat(srgb[..., None], 3, axis=2).astype(np.uint8)
        eyes = [dict(side='right', center=(80, 60), radius=15), dict(side='left', center=(220, 60), radius=15)]
        got = fit.estimate(photo, eyes, report)
        self.assertEqual(got['right'], fit.DEFAULT)
        self.assertGreater(got['left'], fit.DEFAULT)

    def test_ring_fallback_works_in_photo_pixels(self):
        ring = np.array([[40, 30], [120, 30], [120, 90], [40, 90]], float)
        mask = fit.ring_mask(ring, (self.h, self.w))
        self.assertTrue(mask[60, 80]); self.assertFalse(mask[60, 200])
        free = lid_falloff(mask.astype(np.float32), np.ones_like(mask), self.focal)
        yy, xx = np.indices(mask.shape)
        luma = .5*(1 - .8*(1-free))
        got, n, spread = fit.fit_strength(luma, free, mask, 80, 60, 15)
        self.assertIsNotNone(got); self.assertAlmostEqual(got, .8, delta=.04)

    def test_side_masks_and_per_side_shade(self):
        sides = eye_side_masks(self.eye, self.depth)
        self.assertIsNotNone(sides)
        self.assertTrue(sides['left'][60, 220]); self.assertFalse(sides['left'][60, 80])
        self.assertTrue(sides['right'][60, 80]); self.assertFalse(sides['right'][60, 220])
        self.assertIsNone(eye_side_masks(self.eye*0+self.eye*(np.indices(self.eye.shape)[1] < 150), self.depth))
        rgb = np.full((self.h, self.w, 4), .5, np.float32)
        out = lid_shade(rgb, self.eye*sides['left'], self.depth, self.focal, strength=.6)
        out = lid_shade(out, self.eye*sides['right'], self.depth, self.focal, strength=.2)
        self.assertLess(out[25, 220, 0], out[25, 80, 0])
        self.assertEqual(out[60, 0, 0], .5)                              # skin stays
        request = dict(quality='full', ablate=[], material_overrides=dict(skin_lighting_profile=1., eye_lid_shade_left=.5, eye_lid_shade_right=.2))
        preflight(request)
        with self.assertRaises(ValueError):
            preflight(dict(request, material_overrides=dict(skin_lighting_profile=1., eye_lid_shade_left=2.)))

    def test_eye_depth_passes_the_photo_lid_shade_to_overrides(self):
        with tempfile.TemporaryDirectory() as t:
            root, out = Path(t)/'root', Path(t)/'out'
            (root/'scene').mkdir(parents=True); (root/'eyes').mkdir(); (root/'placement').mkdir()
            (root/'assets/optical').mkdir(parents=True); out.mkdir()
            (root/'scene/scene.json').write_text(json.dumps(dict(camera=dict(focal=1000., cx=500., cy=500., origin=[0, 0, 0], rotation=np.eye(3).tolist()))))
            np.savez(root/'scene/scene_assets.npz')
            (root/'eyes/report.json').write_text(json.dumps(dict(left={}, right={})))
            (root/'assets/optical/eyes.json').write_text(json.dumps(dict(lid_shade=dict(left=.62, right=.52))))
            (root/'placement/report.json').write_text(json.dumps(dict(material_overrides=dict())))
            result = portrait_detail.eye_depth(root, out)
            self.assertLessEqual(result['material_overrides']['eye_lid_shade_left'], fit.HIGH)
            self.assertGreater(result['material_overrides']['eye_lid_shade_left'], fit.DEFAULT)
            (root/'placement/report.json').write_text(json.dumps(dict(material_overrides=result['material_overrides'])))
            self.assertEqual(photo_light.eye_options(root)['material_overrides']['eye_lid_shade_right'], .52)


if __name__ == '__main__':
    unittest.main()
