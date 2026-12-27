import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.vhuman.agentic import white_colour as wc
from server.vhuman.eye import params as schema


class WhiteColourTest(unittest.TestCase):
    def test_baked_white_has_the_wanted_colour(self):
        """Whatever tint and veins the eye had before; other settings stay."""
        params = schema.validate({})
        for tint, veins in (([1., 1., 1.], .2), ([.8, .7, .6], .6)):
            with tempfile.TemporaryDirectory() as d:
                (Path(d)/'eyes.json').write_text(json.dumps(dict(eye_param_overrides=dict(sclera=dict(use_custom_tint=True, tint=tint, vascularity_intensity=veins), iris=dict(global_saturation=.5)))))
                wc.apply(d, params); kept = json.loads((Path(d)/'eyes.json').read_text())['eye_param_overrides']
            self.assertEqual(kept['iris'], dict(global_saturation=.5)); self.assertEqual(kept['sclera']['vascularity_intensity'], veins)
            new = json.loads(json.dumps(params)); new['sclera'].update(kept['sclera']); np.testing.assert_allclose(wc.visible(new), wc.USUAL, rtol=.05)

    def test_white_is_less_red_than_skin(self):
        self.assertLess(wc.USUAL[0]/wc.USUAL[1], 1.3); self.assertGreater(wc.USUAL.min(), .3)

    def test_hue_follows_the_photo_and_brightness_does_not(self):
        hue = lambda v: v[0]/v[1]
        for level in (.15, .4):
            pink = wc.personal([level*np.array([1.5, 1., .9])]); self.assertAlmostEqual(pink@wc.LUMA, wc.USUAL@wc.LUMA); self.assertTrue(hue(wc.USUAL) < hue(pink) < 1.5)
        self.assertAlmostEqual(hue(wc.personal([np.array([.9, .2, .1])])), wc.REDDEST)                  # skin caught by mistake
        blue = wc.personal([np.array([.2, .25, .35])]); self.assertAlmostEqual(hue(blue), 1.); self.assertAlmostEqual(blue[2]/blue[1], wc.BLUEST)
        for nothing in ([], [None], [np.array([.05, .02, .02])]):                                        # hidden or in deep shade
            np.testing.assert_array_equal(wc.personal(nothing), wc.USUAL)

    def test_the_bright_part_of_the_white_counts(self):
        ''' A white eye with a red shaded half in yellow light: the colour of the light and of the shade stay out.'''
        light = np.array([1., .8, .5]); y, x = np.indices((80, 160)); base = np.where(x[..., None] < 40, [.2, .1, .08], [.5, .45, .42])*light; base[np.hypot(x-80, y-40) < 18] = .02
        code = lambda v: np.uint8(np.round(255*np.where(v <= .0031308, 12.92*v, 1.055*np.maximum(v, 1e-9)**(1/2.4)-.055))); a = np.linspace(0, 2*np.pi, 16, endpoint=False)
        ring = np.stack([80+60*np.cos(a), 40+22*np.sin(a)], 1); np.testing.assert_allclose(wc.clean(code(base), ring, (80, 40, 18), light), [.5, .45, .42], rtol=.05)


if __name__ == '__main__':
    unittest.main()
