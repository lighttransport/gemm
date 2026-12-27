"""Light of one photo: lamps mirrored in the eyes, light on the skin."""
import unittest
import numpy as np
from server.vhuman.lighting import envmap, estimate, eyes, fit, shadows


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
        self.assertGreaterEqual(found[0]['half_u'], found[0]['half_v']); self.assertGreater(found[0]['half_u'], 2)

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

    def test_lamp_of_both_eyes_keeps_half_its_brightness(self):
        """A second lamp the skin fit would leave out gets the light its mirror image proves, in its colour, and the skin is still explained."""
        n = fit.sphere(900); n = n[n[:, 2] > .1]; key, second = np.array([-.7, .2, .69]), np.array([.6, .1, .79]); key /= np.linalg.norm(key); second /= np.linalg.norm(second)
        shade = (4*np.maximum(n@key, 0)+1*np.maximum(n@second, 0)+.3)[:, None]*np.ones(3)/np.pi; lamp = dict(direction=second, eyes=2, flux=1., radiance=np.array([10., 10., 10.]))
        r = fit.light(shade, n, np.ones(len(n)), [lamp]); mine = next(v for v in r['lamps'] if v['source'] == 'eyes'); self.assertGreaterEqual(mine['energy'].mean(), .5-1e-9)
        again = np.clip(n@r['directions'].T, 0, None)@r['energy']/np.pi; self.assertLess(np.median(abs(again/shade-1)), .05)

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

    def test_skin_colour_errors_do_not_colour_the_light(self):
        """White light on skin whose colour is wrong by a smooth 15 %: the light stays near white. A real blue lamp keeps its colour."""
        n = fit.sphere(900); n = n[n[:, 2] > .1]; lamp = np.array([-.5, .3, .81]); lamp /= np.linalg.norm(lamp); shade = (2*np.maximum(n@lamp, 0)+.5)[:, None]*np.ones(3); w = np.ones(len(n)); wrong = np.exp(.15*np.stack([np.sin(4*n[:, 0]), np.sin(5*n[:, 1]), np.cos(4*n[:, 1])], -1))
        e = fit.light(shade*wrong, n, w)['energy']; e = e[e.sum(1) > .002*e.sum()]; self.assertLess(np.quantile(e.max(1)/np.maximum(e.min(1), 1e-9), .9), 2.)
        blue = np.array([.5, .8, 1.5]); r = fit.light(np.maximum(n@lamp, 0)[:, None]*blue*2+.5, n, w); mine = r['lamps'][0]['energy']; self.assertGreater(mine[2]/mine[0], 1.8)

    def test_two_halves_of_a_window_have_one_colour(self):
        """Lamps 18 degrees apart: skin errors cannot make one pink and the other cyan. A far lamp still differs."""
        n = fit.sphere(900); n = n[n[:, 2] > .1]; at = lambda a: np.array([np.sin(np.radians(a)), .2, np.cos(np.radians(a))])/np.hypot(1, .2); near, wide, far = at(50), at(68), at(-45); cos = lambda p: np.maximum(n@p, 0)[:, None]
        shade = (cos(near)+cos(wide)+cos(far)*np.array([.6, .9, 1.5])+.2)*np.exp(.1*np.sin(6*n[:, :1])*np.array([1, 0, -1.])); r = fit.light(shade, n, np.ones(len(n)), [dict(direction=p, eyes=2) for p in (near, wide, far)])
        tone = lambda p: next(v['energy']/v['energy'].mean() for v in r['lamps'] if np.allclose(v['direction'], p)); np.testing.assert_allclose(tone(near), tone(wide), atol=1e-6); self.assertGreater(tone(far)[2]/tone(far)[0], 1.4)

    def scene(self):
        """A face-sized dome with a ridge like a nose: (vertices, triangles, points, normals)."""
        g = np.linspace(-1, 1, 121); x, y = np.meshgrid(g, g); z = .07*np.sqrt(np.clip(1.6-x**2-y**2*.6, 0, None))+.03*np.exp(-(x/.12)**2-(y/.3)**2); v = np.stack([.08*x, .1*y, z], -1); i = np.arange(121*121).reshape(121, 121); a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
        f = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]); n = np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0)); n /= np.linalg.norm(n, axis=-1, keepdims=True); pick = np.s_[4:-4:4, 4:-4:4]
        return v.reshape(-1, 3), f, v[pick].reshape(-1, 3), n[pick].reshape(-1, 3)

    def test_head_casts_shadows_on_itself(self):
        v, f, p, n = self.scene(); seen = shadows.watcher(v, f, p, n); self.assertGreater(seen(np.array([[0, 0, 1.]])).mean(), .99); side = np.array([[.85, 0, .53]]); lit = seen(side)[:, 0]; near = lambda x: (abs(p[:, 0]-x) < .004) & (abs(p[:, 1]) < .015)
        self.assertLess(lit[near(-.016)].mean(), .2); self.assertGreater(lit[near(.03)].mean(), .9)

    def test_shadow_edges_tell_the_size_of_the_lamp(self):
        v, f, p, n = self.scene(); seen = shadows.watcher(v, f, p, n); lamp = np.array([.6, .35, .72]); lamp /= np.linalg.norm(lamp); w = np.ones(len(p)); widths = []
        for width in (1.5, 14.):
            q = fit.around(lamp, width, 64); shade = ((np.clip(n@q.T, 0, None)*seen(q)).mean(1)+.12)[:, None]*np.ones(3); at, found, _ = fit.place(shade, n, w, seen); widths.append(found); self.assertLess(turn(at, lamp), 6)
        self.assertLessEqual(widths[0], 4); self.assertGreaterEqual(widths[1], 8)

    def test_view_is_found_in_the_original(self):
        import cv2
        rng = np.random.default_rng(1); full = cv2.resize(rng.random((60, 80, 3)).astype(np.float32), (1600, 1200), interpolation=cv2.INTER_CUBIC).clip(0, 1); view = cv2.resize(full[200:1000, 500:1300], (512, 512), interpolation=cv2.INTER_AREA)
        m = estimate.place(view, full); np.testing.assert_allclose(m@[256, 256, 1], [900, 600], atol=2); self.assertAlmostEqual(float(np.hypot(*m[:, 0])), 800/512, places=2)
        with self.assertRaises(ValueError):
            estimate.place(view, np.full((900, 900, 3), .5, np.float32))

    def test_saved_light_is_read_back(self):
        import json, tempfile, cv2
        from pathlib import Path
        n = fit.sphere(500); n = n[n[:, 2] > .1]; r = fit.light((np.maximum(n[:, 2], 0)+.2)[:, None]*np.ones(3), n, np.ones(len(n))); image = envmap.build(r, height=32)
        with tempfile.TemporaryDirectory() as d:
            r['eye_lamps'] = [dict(direction=[0., 0., 1.], half_u=10., half_v=5., angle=20., energy=[2., 1., 1.])]
            f = envmap.save(d, image, r, report=dict(eyes=[])); np.testing.assert_allclose(cv2.imread(str(f), cv2.IMREAD_UNCHANGED)[..., ::-1], image, atol=.02*image.max())
            saved = json.loads((Path(d)/'light.json').read_text()); self.assertEqual(saved['up'], 'y'); self.assertEqual(saved['eye_lamps'], r['eye_lamps'])

    def test_light_stage_tells_why_there_is_none(self):
        """The reconstruction goes on without a light: no learned skin colour, or too little bare skin."""
        import tempfile
        from pathlib import Path
        from unittest import mock
        from server.vhuman.agentic import photo_light
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); r = photo_light.build(d, 'photo.png', None, d); self.assertIsNone(r['light']); self.assertIn('--skin-prior', r['reason'])
            for f in ('learned_colour_0.png', 'learned_normals_0.npz'):
                (d/f).touch()
            with mock.patch.object(estimate, 'estimate', side_effect=ValueError('too little bare skin')):
                self.assertEqual(photo_light.build(d, 'photo.png', None, d)['reason'], 'too little bare skin')
            self.assertFalse((d/'light.hdr').exists())

    def test_photo_sheet_has_both_pictures(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from server.vhuman.agentic import photo_light
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); Image.new('RGB', (64, 64), 'red').save(d/'a.png'); Image.new('RGBA', (32, 32), (0, 0, 255, 255)).save(d/'b.png'); photo_light.compare(d/'a.png', d/'b.png', d/'c.png', side=100)
            im = Image.open(d/'c.png').convert('RGB'); self.assertEqual((im.getpixel((50, 80)), im.getpixel((158, 80))), ((255, 0, 0), (0, 0, 255)))

    def test_iris_is_found_beside_its_guess(self):
        image = np.full((300, 300, 3), .5); yy, xx = np.mgrid[:300, :300]; image[np.hypot(xx+.5-160, yy+.5-141) < 30] = .03; image[:125] = .3        # a lid over the top
        xy, width, jump = eyes.find_iris(image, np.array([150., 150.]), 58.); self.assertLess(np.hypot(*(xy-[160, 141])), 2); self.assertAlmostEqual(width, 60, delta=3); self.assertGreater(jump, .5)


if __name__ == '__main__':
    unittest.main()
