"""Light of one photo: lamps mirrored in the eyes, light on the skin."""
import unittest
import numpy as np
from server.vhuman.lighting import envmap, eyes, fit


def turn(a, b):
    return float(np.degrees(np.arccos(np.clip(a@b, -1, 1))))


class LightingTest(unittest.TestCase):
    focal, centre, rotation = 3000., (256, 256), np.eye(3)

    def eye(self, lamp, px=30.):
        """An iris in the middle of the picture that mirrors a lamp of 6 degrees radius, and its corneal ball."""
        focal = self.focal; xy = np.array([256., 256.]); ball = eyes.cornea(xy, px, [0, 0, 1], focal, self.centre, self.rotation)
        yy, xx = np.mgrid[:512, :512]; out, cos = eyes.mirror(np.stack([xx+.5, yy+.5], -1), ball, focal, self.centre, self.rotation)
        lit = np.nan_to_num(out@lamp, nan=-1) > np.cos(np.radians(6)); image = np.full((512, 512, 3), .02); image[lit] += 40*eyes.fresnel(cos)[lit][:, None]
        return image, ball, xy

    def test_lamp_is_found_in_the_eye(self):
        lamp = np.array([.35, .3, .9]); lamp /= np.linalg.norm(lamp); image, ball, xy = self.eye(lamp)
        found = eyes.catchlights(image, ball, xy, 30., self.focal, self.centre, self.rotation)
        self.assertEqual(len(found), 1); self.assertLess(turn(found[0]['direction'], lamp), 3); self.assertGreater(found[0]['clipped'], .9)
        np.testing.assert_allclose(found[0]['radiance'], 40, rtol=.25)

    def test_no_lamp_in_a_plain_iris(self):
        image, ball, xy = self.eye(np.array([0, 0, -1.])); self.assertEqual(eyes.catchlights(image, ball, xy, 30., self.focal, self.centre, self.rotation), [])

    def test_lamp_of_both_eyes_is_one(self):
        a = dict(direction=np.array([0, 0, 1.]), spread=2., solid_angle=.1, radiance=np.ones(3), flux=1., clipped=0.); b = dict(a, direction=np.array([0, .1, .995])); c = dict(a, direction=np.array([1., 0, 0]), flux=.2)
        out = eyes.merge([[a, c], [b]]); self.assertEqual([v['eyes'] for v in out], [2, 1])

    def test_skin_shows_lamp_and_even_light(self):
        n = fit.sphere(900); n = n[n[:, 2] > .1]; lamp = np.array([.6, .4, .69]); lamp /= np.linalg.norm(lamp)
        shade = (np.maximum(n@lamp, 0)+.2)[:, None]*np.array([1., .8, .6]); w = np.ones(len(n)); d, share = fit.main_light(shade, n, w)
        self.assertLess(turn(d, lamp), 2); self.assertAlmostEqual(share, 1/1.2, delta=.05)
        r = fit.light(shade, n, w); self.assertLess(turn(r['lamps'][0]['direction'], lamp), 2); self.assertGreaterEqual(r['energy'].min(), 0)
        again = np.clip(n@r['directions'].T, 0, None)@r['energy']/np.pi; self.assertLess(np.abs(again/shade-1).mean(), .08)      # brightness and colour come back

    def test_lamp_that_only_one_eye_shows_must_agree_with_the_skin(self):
        n = fit.sphere(900); n = n[n[:, 2] > .1]; shade = np.maximum(n@np.array([0, 0, 1.]), 0)[:, None]*np.ones(3)+.05
        wrong = dict(direction=np.array([1., 0, 0]), eyes=1); right = dict(direction=np.array([.1, 0, .995]), eyes=1)
        self.assertEqual([v['source'] for v in fit.light(shade, n, np.ones(len(n)), [wrong])['lamps']], ['skin'])
        self.assertEqual([v['source'] for v in fit.light(shade, n, np.ones(len(n)), [right])['lamps']], ['eyes'])


    def test_map_keeps_the_light_and_stands_upright(self):
        """The map lights a surface like the fit it was built from, and Blender's lookup, turned by hdri_up='y', reads each direction back."""
        n = fit.sphere(300); n = n[n[:, 2] > .1]; lamp = np.array([-.5, .6, .62]); lamp /= np.linalg.norm(lamp); shade = (np.maximum(n@lamp, 0)+.3)[:, None]*np.array([1., .9, .7])
        r = fit.light(shade, n, np.ones(len(n))); image = envmap.build(r, height=128); np.testing.assert_allclose(np.median(envmap.irradiance(image, n)/np.pi/shade, 0), 1, atol=.06)
        d, area = envmap.directions(64); self.assertAlmostEqual(area.sum(), 4*np.pi, places=2); x, y, z = d[..., 0], -d[..., 2], d[..., 1]          # mapping node: +90 degrees about X
        np.testing.assert_allclose(-np.arctan2(y, x)/(2*np.pi)+.5, np.broadcast_to((np.arange(128)+.5)/128, x.shape), atol=1e-6)                    # Blender: u, v of a direction
        np.testing.assert_allclose(np.arctan2(z, np.hypot(x, y))/np.pi+.5, 1-np.broadcast_to(((np.arange(64)+.5)/64)[:, None], x.shape), atol=1e-6)

    def test_iris_is_found_beside_its_guess(self):
        image = np.full((300, 300, 3), .5); yy, xx = np.mgrid[:300, :300]; image[np.hypot(xx+.5-160, yy+.5-141) < 30] = .03; image[:125] = .3        # a lid over the top
        xy, width, jump = eyes.find_iris(image, np.array([150., 150.]), 58.); self.assertLess(np.hypot(*(xy-[160, 141])), 2); self.assertAlmostEqual(width, 60, delta=3); self.assertGreater(jump, .5)


if __name__ == '__main__':
    unittest.main()
