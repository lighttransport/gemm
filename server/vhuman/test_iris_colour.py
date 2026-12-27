import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from server.vhuman.agentic import eye_bench, iris_colour as ic
from server.vhuman.eye import iris, params as P
from server.vhuman.test_eye_bench import almond

BROWN, WHITE = np.array([.09, .045, .02]), np.array([ic.WHITE]*3); SHOWN = BROWN*(ic.DEPTH+ic.VEIL/(BROWN@ic.LUMA))            # base colours, and what a render shows of the iris


def eye_photo(light, shade=1.):
    """uint8 photo of one eye with a brown iris, the eye white and a highlight, in coloured light."""
    y, x = np.mgrid[:200, :300]+.5; im = np.full((200, 300, 3), .3); ring = almond(150, 100, 110, 50); inside = np.hypot(x-150, y-100) < 20; mask = eye_bench.fill(ring, 300)[:200]
    im[mask] = WHITE; im[mask & inside] = SHOWN; im = im*light*shade; im[95:98, 146:149] = 1; v = np.clip(im, 0, 1); return np.uint8(np.where(v <= .0031308, v*12.92, 1.055*v**(1/2.4)-.055)*255+.5), ring


class IrisColourTest(unittest.TestCase):
    def test_colour_does_not_depend_on_the_light(self):
        """The same eye in orange, blue and dim light has the same base colour."""
        for light in ([1, 1, 1], [1.3, 1., .6], [.7, 1., 1.4], [.4, .4, .4]):
            photo, ring = eye_photo(np.array(light, float)); got = ic.seen(photo, ring, (150, 100, 20)); np.testing.assert_allclose(ic.base_colour(got['iris'], got['white'], light), BROWN, rtol=.15, err_msg=str(light))

    def test_two_witnesses_of_the_brightness(self):
        """Shade between the lids fools the light, a dark eye white fools the eye white: each error counts half (in the logarithm), and the hue stays."""
        one = np.ones(3); base = lambda shown: shown*(1-ic.VEIL/(shown@ic.LUMA))/ic.DEPTH; shade = ic.base_colour(SHOWN*.25, WHITE*.25, one); red = ic.base_colour(SHOWN, WHITE*.25, one)
        np.testing.assert_allclose(shade, base(SHOWN*.5), rtol=.01); np.testing.assert_allclose(red, base(SHOWN*2), rtol=.01); np.testing.assert_allclose(ic.base_colour(SHOWN*.25, WHITE*.25), BROWN, rtol=.01)
        blue = np.array([.1, .15, .22]); cap = ic.base_colour(blue, WHITE*.001, one); self.assertAlmostEqual(cap@ic.LUMA, ic.HIGHEST); np.testing.assert_allclose(cap/cap[1], blue/blue[1], rtol=.02)

    def test_texture_gets_the_wanted_colour(self):
        """Dark, light, brown, green and blue irises: the baked texture has the measured colour."""
        base = P.validate({})
        for want in ([.012, .006, .004], [.05, .022, .009], [.09, .1, .05], [.1, .15, .22], [.2, .2, .2], [.3, .3, .28]):
            p = copy.deepcopy(base); p['iris'].update(ic.controls(want, p)); got = ic.median(iris.build(P.validate(p), 256), p); np.testing.assert_allclose(got, want, rtol=.12, atol=.0015)

    def test_apply_writes_the_overrides(self):
        """The colour lands in eyes.json beside the other overrides; an eye that cannot be measured changes nothing."""
        photo, ring = eye_photo(np.ones(3)); eyes = [dict(side='left', center=[150, 100], radius=20)]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(eye_bench, 'rings_of', return_value=dict(left=ring)):
            f = Path(d)/'eyes.json'; f.write_text(json.dumps(dict(eye_param_overrides=dict(sclera=dict(vascularity_intensity=.4))))); ic.apply(d, photo, eyes, P.validate({})); got = json.loads(f.read_text())
            self.assertEqual(got['eye_param_overrides']['sclera'], dict(vascularity_intensity=.4)); self.assertIn('global_tint', got['eye_param_overrides']['iris']); np.testing.assert_allclose(got['iris_colour']['linear'], BROWN, rtol=.15)
            self.assertEqual(got['cornea_shadow'], 0)
            before = f.read_text(); self.assertIsNone(ic.apply(d, np.zeros_like(photo), eyes, P.validate({}))); self.assertEqual(f.read_text(), before)

    def test_eye_options_carries_the_fitted_cornea_model(self):
        """A head fitted for a clear cornea renders with cornea_shadow=0; an explicit override still wins."""
        from server.vhuman.agentic import photo_light
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'placement').mkdir(); (root/'assets/optical').mkdir(parents=True)
            (root/'placement/report.json').write_text(json.dumps(dict(material_overrides=dict(eye_lid_shade=.4))))
            (root/'assets/optical/eyes.json').write_text(json.dumps(dict(cornea_shadow=0.)))
            self.assertEqual(photo_light.eye_options(root)['material_overrides']['cornea_shadow'], 0.)
            (root/'placement/report.json').write_text(json.dumps(dict(material_overrides=dict(cornea_shadow=1.))))
            self.assertEqual(photo_light.eye_options(root)['material_overrides']['cornea_shadow'], 1.)


if __name__ == '__main__':
    unittest.main()
