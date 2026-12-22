"""Portrait framing at full resolution and the overall skin tone (numpy + Pillow only)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from server.vhuman.reconstruction import framing, skin_tone
from server.vhuman.reconstruction.reference import Camera


class Framing(unittest.TestCase):
    def landmarks(self, cx=1000, top=600, chin=1000, turn=0):
        p = np.zeros((478, 2)); p[10] = cx, top; p[152] = cx, chin; p[234] = cx-160, 800; p[454] = cx+160, 800; p[1] = cx+turn, 830
        return p

    def test_crop_is_square_and_leaves_room_for_the_head(self):
        left, top, side = framing.crop_box(self.landmarks(), (3000, 4000))
        self.assertAlmostEqual(side, 1.3*400/framing.HEAD_FRACTION, delta=1)
        self.assertAlmostEqual(left+side/2, 1000, delta=1)
        self.assertLess(top, 600-.2*400); self.assertGreater(top+side, 1000+.4*400)
        turned = framing.crop_box(self.landmarks(turn=60), (3000, 4000))
        self.assertLess(turned[0], left)                       # nose to the right: the head reaches further left

    def test_small_square_input_is_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            Image.new('RGB', (1024, 1024)).save(f'{t}/a.png')
            r = framing.prepare(f'{t}/a.png', f'{t}/out')
            self.assertEqual((r['front'], r['full']), (f'{t}/a.png', None)); self.assertFalse(Path(t, 'out').exists())

    def test_cut_pads_outside_the_photo(self):
        im = Image.fromarray(np.full((100, 80, 3), 90, np.uint8))
        out = np.asarray(framing.cut(im, (-20, -10, 130))); self.assertEqual(out.shape, (130, 130, 3))
        self.assertLessEqual(np.abs(out.astype(int)-90).max(), 1)

    def test_enlarged_view_keeps_corrections_and_geometry(self):
        rng = np.random.default_rng(0); big = np.uint8(rng.integers(40, 200, (256, 256, 3)))
        with tempfile.TemporaryDirectory() as t:
            Image.fromarray(big).save(f'{t}/full.png')
            small = Image.fromarray(np.full((128, 128, 3), 100, np.uint8)); small.save(f'{t}/ref.png')
            lit = Image.fromarray(np.full((128, 128, 3), 137, np.uint8)); lit.save(f'{t}/lit.png')                 # the relight doubled the light
            m = np.zeros((128, 128), np.uint8); m[:, 64:] = 255; Image.fromarray(m).save(f'{t}/m.png'); np.save(f'{t}/g.npy', np.full((128, 128), 2., np.float32))
            lips = np.zeros((128, 128), np.uint8); lips[40:60, 30:90] = 128; lips[60:80, 30:90] = 255; Image.fromarray(lips).save(f'{t}/lips.png')
            view = dict(image_path=f'{t}/lit.png', exclusion_mask_path=f'{t}/m.png', flat_gain_path=f'{t}/g.npy', lip_mask_path=f'{t}/lips.png')
            cam = Camera(500., 64., 64., np.zeros(3), np.eye(3))
            v, c = framing.enlarge_view(view, cam, f'{t}/full.png', f'{t}/ref.png', t, 0)
            got = np.asarray(Image.open(v['image_path']).convert('RGB'), float)/255; want = big/255.
            f = lambda x: np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)
            ratio = f(got)/f(want); k = (f(np.array(137/255.))+.004)/(f(np.array(100/255.))+.004)
            use = f(want)*k < .95; np.testing.assert_allclose(ratio[use], k, rtol=.04)
            mask = np.asarray(Image.open(v['exclusion_mask_path'])); self.assertEqual(mask.shape, (256, 256)); self.assertEqual((mask[:, 126].max(), mask[:, 129].min()), (0, 255))
            np.testing.assert_array_equal(np.asarray(Image.open(v['lip_mask_path'])), np.repeat(np.repeat(lips, 2, 0), 2, 1))    # upper and lower lip stay apart
            self.assertEqual(np.load(v['flat_gain_path']).shape, (256, 256)); self.assertEqual(c.focal, 1000.)
            point = np.array([[.01, .02, -1.]]); np.testing.assert_allclose(c.project(point)[0], 2*cam.project(point)[0])
            self.assertEqual(view['image_path'], f'{t}/lit.png')              # the caller's view is not modified


class Tone(unittest.TestCase):
    def test_limit_is_identity_below_the_knee_and_bounded(self):
        y = np.linspace(0, 1, 200); f = skin_tone.limit(y)
        np.testing.assert_allclose(f[y <= skin_tone.KNEE], y[y <= skin_tone.KNEE])
        self.assertTrue((np.diff(f) >= 0).all()); self.assertLess(f.max(), skin_tone.CEILING)

    def test_apply(self):
        rng = np.random.default_rng(0); base = np.array([.40, .24, .18])*rng.uniform(.9, 1.1, (500, 1)); face = np.arange(500) < 300
        same, report = skin_tone.apply(base, face, 'auto'); self.assertIs(same, base); self.assertAlmostEqual(report['gain'][0], 1)
        bright, report = skin_tone.apply(base*1.8, face, 'auto')
        self.assertLess(report['luminance_after'], skin_tone.CEILING); np.testing.assert_allclose(bright[:, 0]/bright[:, 1], base[:, 0]/base[:, 1])
        dark, report = skin_tone.apply(base, face, '.05'); self.assertAlmostEqual(report['luminance_after'], .05, places=6)
        red, _ = skin_tone.apply(base, face, '#804020'); np.testing.assert_allclose(np.median(red[face], 0), skin_tone.parse('#804020'), rtol=1e-6)
        self.assertIsNone(skin_tone.apply(base, face, 'none')[1])
        for bad in ('#12', '2', 'x'):
            with self.assertRaises(ValueError):
                skin_tone.parse(bad)


class LargeAtlasTest(unittest.TestCase):
    def flat(self, n, seed=0):
        """n x n texels over 40 mm of flat skin: left half photographed (darker, pored), right half filled."""
        yy, xx = np.mgrid[0:n, 0:n]; p = np.stack([(xx.ravel()+.5)*.04/n, (yy.ravel()+.5)*.04/n, np.zeros(n*n)], 1)
        side = p[:, 0] < .02; colour = np.where(side[:, None], .30, .42)*np.array([1., .7, .55])
        waves = .05*np.sin(p[:, 0]*2*np.pi/.0021)*np.sin(p[:, 1]*2*np.pi/.0021)                  # 2 mm pattern: the same skin at any atlas size
        return p, np.tile([0., 0., 1.], (n*n, 1)), colour*np.exp(np.where(side, waves, 0.))[:, None], side

    def test_a_finer_atlas_gives_the_same_light(self):
        from server.vhuman.reconstruction.materials import estimate_sh9
        rng = np.random.default_rng(0); n = rng.normal(size=(3000, 3))*[.35, .35, 0]+[0, 0, 1]; n /= np.linalg.norm(n, axis=1, keepdims=True)      # a front view
        rgb = 255*np.clip(.45+.35*(n @ [.4, .7, .3])[:, None]*[1., .9, .8]+rng.normal(0, .03, (3000, 1)), .1, .95)
        four = lambda x: np.repeat(x, 4, 0); light = lambda x, y, **k: np.array(estimate_sh9(x, y, np.ones(len(x)), **k)[1]['coefficients'])
        want = light(rgb, n); np.testing.assert_allclose(light(four(rgb), four(n), density=4.), want, atol=1e-6)
        self.assertGreater(np.abs(light(four(rgb), four(n))-want).max(), .02)                        # what the fixed ridge did
        np.testing.assert_array_equal(light(rgb, n, density=.25), want)                              # atlases below 1024 stay as they were

    def test_a_finer_atlas_gives_the_same_low_frequencies(self):
        from server.vhuman.reconstruction.ear_texture import surface_lowpass, thin
        from server.vhuman.reconstruction.skin_prior import match_border_lf, synthesize_detail
        self.assertEqual(len(thin(1000, 1.)), 1000); self.assertAlmostEqual(len(thin(100000, 4.))/25000, 1, delta=.03)
        small = lambda x, n: x.reshape(n//2, 2, n//2, 2, -1).mean((1, 3)).reshape(n*n//4, -1)
        p1, n1, c1, s1 = self.flat(80); p2, n2, c2, s2 = self.flat(160)
        want = match_border_lf(p1, n1, c1, s1, ~s1)[0]
        err = lambda density: np.abs(small(match_border_lf(p2, n2, c2, s2, ~s2, density=density)[0], 160)-want).mean()
        self.assertLess(err(4.), err(1.)/3); self.assertLess(err(4.), 2e-3)       # what is left is the noise of a random share of neighbours
        std = lambda *a, **k: synthesize_detail(*a, np.ones(len(a[0])), ~a[3], **k)[1]['obs_hf_std']
        at1, at2, old = std(p1, n1, c1, s1), std(p2, n2, c2, s2, density=4.), std(p2, n2, c2, s2)
        self.assertLess(abs(at2/at1-1), .5*abs(old/at1-1))                        # without thinning the short window misses part of the 2 mm pattern
        low = surface_lowpass(p1, c1, .0012, k=32); np.testing.assert_array_equal(low, surface_lowpass(p1, c1, .0012, k=32, density=1.))

    """The priors are stored at 1024 px; a 2048 px atlas must get them enlarged, not an error or a silent gap."""

    def test_normal_prior_at_twice_its_size(self):
        from server.vhuman.reconstruction.normal_prior import NormalPrior, PoreLayer
        rng = np.random.default_rng(0); yy, xx = np.mgrid[:32, :32]/32.; mask = yy > .25
        xy = np.stack([.2*np.sin(5*xx), .1*np.cos(4*yy)], -1).astype(np.float32)
        with tempfile.TemporaryDirectory() as t:
            np.savez(f'{t}/n.npz', res=32, mask=mask, mean_xy=xy, detail_xy=xy, lf_xy=xy*0, convention='test')
            np.savez(f'{t}/p.npz', res=32, pores_xy=xy, band_texels=1., n_exemplars=2)
            prior = NormalPrior(f'{t}/n.npz'); big = prior.xy(64); self.assertEqual(big.shape, (64, 64, 2))
            back = big.reshape(32, 2, 32, 2, 2).mean((1, 3)); inside = yy > .35
            self.assertLess(float(np.abs(back-prior.xy(32))[inside].max()), .01); self.assertEqual(float(np.abs(big[:14]).max()), 0.)
            self.assertEqual(PoreLayer(f'{t}/p.npz').xy(64).shape, (64, 64, 2))
            for wrong in (48, 20):
                with self.assertRaises(ValueError):
                    prior.xy(wrong)

    def test_cavity_at_twice_the_prior_size(self):
        from types import SimpleNamespace
        from server.vhuman.reconstruction.materials import predict_cavity
        cavity = np.zeros((32, 32), np.float32); cavity[10:20, 10:20] = .5; flat = np.full((64, 64, 3), (128, 128, 255), np.uint8)
        out, _ = predict_cavity(SimpleNamespace(res=32, cavity_mean=cavity), flat, np.ones((64, 64), bool), 64)
        self.assertEqual(out.shape, (64, 64)); self.assertAlmostEqual(float(out[30, 30]), .5, 2); self.assertAlmostEqual(float(out[5, 5]), 0., 2)


if __name__ == '__main__':
    unittest.main()
