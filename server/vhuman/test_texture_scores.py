"""Texture scores: absolute skin tone and fine detail against a reference image, and brightness of a bake dump."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
    from server.vhuman.agentic import portrait_metrics, uika_appearance as app
except ImportError:
    cv2 = None


def srgb8(x):
    x = np.clip(x, 0, 1); y = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
    return (y*255+.5).astype(np.uint8)


@unittest.skipIf(cv2 is None, 'needs cv2 and scipy')
class TextureScores(unittest.TestCase):
    def test_tone_scores_see_brightness_and_colour(self):
        ref = np.broadcast_to(np.array([.20, .11, .08]), (64, 64, 3)); mask = np.ones((64, 64), bool)
        same = app.tone_scores(srgb8(ref), srgb8(ref), mask)
        self.assertAlmostEqual(same['lum'], 1, places=6); self.assertLess(same['de_abs'], 1e-6)
        bright = app.tone_scores(srgb8(ref), srgb8(ref*2), mask)
        self.assertAlmostEqual(bright['lum'], 2, delta=.05); self.assertLess(bright['rg'], .03)
        grey = app.tone_scores(srgb8(ref), srgb8(ref*[.8, 1, 1]), mask)
        self.assertAlmostEqual(grey['rg'], -np.log(.8), delta=.03)

    def test_fine_scores_find_shifted_detail_and_its_contrast(self):
        rng = np.random.default_rng(0); n = 256
        detail = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.2); detail /= detail.std()
        other = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.2); other /= other.std()
        image = lambda d, k: .15*np.exp(k*d)[..., None]*np.array([1.3, .9, .8])
        ref, mask = image(detail, .05), np.ones((n, n), bool)
        hit = app.fine_scores(ref, image(np.roll(detail, (2, -1), (0, 1)), .10), mask, .5)
        self.assertGreater(hit['fine_r'], .97); self.assertAlmostEqual(hit['fine_c'], 2, delta=.1)
        self.assertLess(app.fine_scores(ref, image(other, .05), mask, .5)['fine_r'], .15)

    def test_bake_brightness_is_placed_among_metahuman_tones(self):
        r = 128; yy, xx = (x.ravel() for x in np.mgrid[8:120, 8:120]); measured = xx < 80
        prior = np.full((r, r, 3), np.log(.14))
        with tempfile.TemporaryDirectory() as t:
            got = []
            for level in (.139, .47):
                np.savez(Path(t)/'complete.npz', res=r, yy=yy, xx=xx, points=np.stack([xx, yy, 0*xx], -1)*1e-3, measured=measured,
                         completed=np.full((len(yy), 3), level, np.float32))
                got.append(portrait_metrics.measure(t, prior=prior))
        self.assertAlmostEqual(got[0]['lum'], .139, places=4); self.assertAlmostEqual(got[0]['tone'], 50, delta=.5)
        self.assertEqual(got[1]['tone'], 100)


if __name__ == '__main__':
    unittest.main()
