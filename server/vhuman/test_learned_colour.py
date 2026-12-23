"""Estimator hook of the bake: view swap, weight lookup. No GPU: the estimator call is replaced."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from server.vhuman.reconstruction import learned_colour


class LearnedColourTest(unittest.TestCase):
    def test_shirt_the_estimator_doubts_is_no_skin(self):
        """A black shirt under the neck reads as half skin: it stays out, the neck above it stays in."""
        m = np.zeros((200, 200, 3), np.uint8); m[:120, 40:160, 2] = 248; m[120:, 40:160, 2] = 160; none = np.zeros((200, 200), np.uint8)
        out = learned_colour.no_skin(Image.fromarray(m), none, none, .3)
        self.assertTrue(out[130:, 60:140].all()); self.assertFalse(out[:110, 60:140].any())

    def test_warm_skin_does_not_turn_orange(self):
        """The lift takes blue out only down to the least blue found beside white cloth; skin already there keeps its hue."""
        from server.vhuman.reconstruction import learned_tone as lt
        fit = dict(slope=.41, offset=.59*np.log(.25), range=[.04, .25], hue=[0., -.3], least_blue=.48); masks = np.zeros((40, 40, 3), np.float32); masks[..., 2] = 1
        for blue, low, high in ((.46, .46, .46), (.50, .48, .48), (.75, .485, .70)):
            c = np.array([2.6, 1., blue], np.float32); rgb = np.tile(c*.06/(c @ lt.LUM), (40, 40, 1)); out, _ = lt.corrected(rgb, masks, fit); got = out[0, 0, 2]/out[0, 0, 1]
            self.assertGreater(got, low-1e-3); self.assertLess(got, high+1e-3); self.assertAlmostEqual(out[0, 0, 0]/out[0, 0, 1], 2.6, places=3)

    def test_red_edge_of_the_mouth_is_no_lip_colour(self):
        """A bright red inner edge takes the lip's own colour; lips that only get a little redder inwards stay as they are."""
        from server.vhuman.reconstruction.openings import unstained
        lip = np.zeros((120, 200), np.uint8); lip[20:50, 20:180] = 128; lip[70:100, 20:180] = 255; hole = np.zeros(lip.shape, bool); hole[50:70, 20:180] = True
        im = np.full((120, 200, 3), (150, 110, 90), np.float32); im[lip > 0] = (125, 85, 80)
        for edge, changed in (((200, 60, 45), True), ((135, 82, 78), False)):
            part = im.copy(); part[38:50, 20:180] = edge; part[70:82, 20:180] = edge; out = unstained(part, lip, hole, .3)
            for y in (43, 76):
                np.testing.assert_allclose(out[y, 100], (125, 85, 80) if changed else edge, atol=2)
            np.testing.assert_allclose(out[27, 100], (125, 85, 80), atol=1); np.testing.assert_allclose(out[8, 100], (150, 110, 90), atol=1)

    def test_the_view_uses_the_tone_beside_the_weights(self):
        """learned_views finds tone_fit.json beside the weights, and the picture the bake reads has the new brightness."""
        import json, os
        from server.vhuman.reconstruction import learned_tone as lt
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); Image.fromarray(np.full((32, 32, 3), 120, np.uint8)).save(t/'photo.png'); (t/'run').mkdir()
            (t/'run'/lt.TONE).write_text(json.dumps(dict(slope=.41, offset=.59*np.log(.25), range=[.04, .25])))
            def fake(image, out, weights, **kw):
                out = Path(out); out.mkdir(parents=True, exist_ok=True); m = np.zeros((32, 32, 3), np.uint8); m[..., 2] = 255; files = {}
                for k, a in dict(albedo=np.full((32, 32, 3), 80, np.uint8), masks=m).items():
                    files[k] = out/f'photo_{k}.png'; Image.fromarray(a).save(files[k])
                return files
            got = {}
            for on in '01':
                with mock.patch.object(learned_colour, 'estimate', fake), mock.patch.dict(os.environ, VHUMAN_LEARNED_TONE=on):
                    views, report = learned_colour.learned_views([dict(size=[32, 32], image_path=str(t/'photo.png'))], t/on, t/'run'/'average.safetensors')
                got[on] = np.asarray(Image.open(views[0]['image_path']))[16, 16].mean()
            self.assertAlmostEqual(got['0'], 80, delta=1); self.assertGreater(got['1'], 100); self.assertEqual(report['tone']['status'], 'applied')

    def test_dark_skin_gets_the_brightness_of_the_fit(self):
        """The face moves as a whole to the fitted tone: a mole keeps its contrast, the backdrop its colour; light skin moves less."""
        from server.vhuman.reconstruction import learned_tone as lt
        fit = dict(slope=.6, offset=np.log(.25)*.4, range=[.04, .4], hue=[0., -.3]); masks = np.zeros((40, 40, 3), np.float32); masks[5:35, 5:35, 2] = 1
        for tone in (.06, .25):
            rgb = np.full((40, 40, 3), .3, np.float32); rgb[5:35, 5:35] = np.array([2.4, .75, .4])*tone/(np.array([2.4, .75, .4]) @ lt.LUM); rgb[20, 20] *= .5
            out, done = lt.corrected(rgb, masks, fit); want = float(np.exp(fit['offset']+.6*np.log(tone)))
            self.assertAlmostEqual(float(out[10, 10] @ lt.LUM), want, places=3); self.assertAlmostEqual(done['luminance'], want, places=3)
            np.testing.assert_allclose(out[20, 20]/out[10, 10], .5, atol=.01); np.testing.assert_allclose(out[0, 0], .3)
            hue = lambda im, k: im[10, 10, k]/im[10, 10, 1]
            self.assertAlmostEqual(hue(out, 0), hue(rgb, 0), places=3); self.assertAlmostEqual(hue(out, 2), hue(rgb, 2)*(want/tone)**-.3, places=3)

    def test_view_gets_the_estimate_and_keeps_its_masks(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); photo = np.full((32, 32, 4), 255, np.uint8); photo[:8, :, 3] = 0; Image.fromarray(photo).save(t/'photo.png')
            def fake(image, out, weights, **kw):
                out = Path(out); out.mkdir(parents=True)
                colour = np.zeros((32, 32, 3), np.uint8); colour[:] = (150, 100, 80); normal = np.zeros((32, 32, 3), np.uint8); normal[:] = (128, 128, 255)
                files = {}
                for k, a in dict(albedo=colour, normal=normal, masks=np.zeros((32, 32, 3), np.uint8)).items():
                    files[k] = out/f'photo_{k}.png'; Image.fromarray(a).save(files[k])
                return files
            view = dict(size=[32, 32], image_path=str(t/'photo.png'), exclusion_mask_path='x.png', flat_gain_path='g.npy', relight_path='r.png', flat_max_gain=4.)
            other = dict(size=[32, 32], image_path='side.png')
            with mock.patch.object(learned_colour, 'estimate', fake):
                views, report = learned_colour.learned_views([view, other], t, 'w')
            new = views[0]; im = np.asarray(Image.open(new['image_path']))
            self.assertEqual(im.shape, (32, 32, 4)); np.testing.assert_array_equal(im[20, 20], (150, 100, 80, 255)); self.assertEqual(im[0, 0, 3], 0)
            self.assertEqual(new['exclusion_mask_path'], 'x.png'); self.assertFalse({'flat_gain_path', 'relight_path', 'flat_max_gain'} & set(new))
            n = np.load(new['normals_path'])['normals']; self.assertEqual(n.shape, (32, 32, 3)); self.assertGreater(n[..., 2].min(), .99)
            self.assertIs(views[1], other); self.assertIn('flat_gain_path', view); self.assertEqual(report['status'], 'applied')

    def test_fine_detail_comes_back_on_bare_skin_only(self):
        """The estimate is too soft; with fitted weights beside the model the photo's detail returns, but not where hair is."""
        import json
        from server.vhuman.skin_estimator import detail
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); rng = np.random.default_rng(0); n = 160; dots = np.clip(150+14*rng.standard_normal((n, n, 1)), 0, 255)*[1., .7, .6]
            Image.fromarray(np.uint8(dots)).save(t/'photo.png'); flat = np.zeros((n, n, 3), np.uint8); flat[:] = (150, 105, 90); Image.fromarray(flat).save(t/'a.png')
            masks = np.zeros((n, n, 3), np.uint8); masks[..., 2] = 255; masks[:, :60, 0] = 255; Image.fromarray(masks).save(t/'m.png')      # a beard on the left
            weights = np.zeros((3, 3, 6)); weights[0, 0, 3] = .5; mix = dict(bands_mm=detail.BANDS, weights=weights.tolist(), gain=np.ones((3, 3)).tolist(), limits=[1., 1., 1.])
            run = t/'run/step_000500'; run.mkdir(parents=True); self.assertIsNone(learned_colour.detail_mix(run))
            (run/detail.NAME).write_text(json.dumps(mix)); self.assertEqual(learned_colour.detail_mix(t/'run')['limits'], [1., 1., 1.]); self.assertIsNotNone(learned_colour.detail_mix(run))
            view = dict(image_path=str(t/'photo.png')); maps = dict(albedo=t/'a.png', masks=t/'m.png')
            got = lambda **k: np.asarray(Image.open(learned_colour.attach([view], t, maps, **k)[0]['image_path']), float)
            np.testing.assert_array_equal(got(), flat); out = got(px_mm=.4, mix=mix)
            np.testing.assert_array_equal(out[:, :60], flat[:, :60]); self.assertGreater(out[:, 80:, 1].std(), 2.); self.assertLess(abs(out[:, 80:, 1].mean()-105), 1.5)
            with mock.patch.dict('os.environ', VHUMAN_LEARNED_DETAIL='0'):
                self.assertIsNone(learned_colour.detail_mix(run))

    def test_lids_and_lips_reach_into_the_openings(self):
        """Eye white and teeth are never baked: their pixels take the colour of the lid or lip next to them, and count as skin or lip."""
        from .reconstruction.materials import LIP_LOWER, LIP_UPPER
        from .reconstruction.pipeline import EYE_OPENING, HAIR_BAND, MOUTH_OPENING, face_openings
        h, w = 300, 200; colour = np.zeros((h, w, 3), np.uint8); colour[:] = (150, 100, 80); colour[60:70, 60:110] = (110, 70, 60)       # a darker lower lid
        labels = np.ones((h, w), np.uint8); labels[40:60, 60:110] = 4; labels[180:200, 50:150] = 12; labels[200:220, 50:150] = 11; labels[220:240, 50:150] = 13
        colour[180:200, 50:150] = (120, 60, 60); colour[220:240, 50:150] = (160, 70, 70); colour[np.isin(labels, (4, 11))] = 235              # eye white, teeth
        lips = np.zeros((h, w), np.uint8); lips[labels == 12] = LIP_UPPER; lips[labels == 13] = LIP_LOWER
        rim = np.zeros((h, w), bool); rim[192:228, 45:155] = True; rim &= labels != 11; openings = face_openings(labels, np.ones((h, w)), rim)
        excluded = np.isin(labels, (4, 11)) | rim; excluded[:20] = True; normal = np.zeros((h, w, 3), np.uint8); normal[:] = (128, 128, 255); normal[openings == EYE_OPENING] = (255, 128, 128)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); save = lambda n, a: (Image.fromarray(a).save(t/n), str(t/n))[1]
            view = dict(image_path=save('photo.png', colour), exclusion_mask_path=save('e.png', np.uint8(excluded)*255), lip_mask_path=save('l.png', lips), openings_mask_path=save('o.png', openings))
            maps = dict(albedo=save('a.png', colour), normal=save('n.png', normal))
            new = learned_colour.attach([view], t, maps, px_mm=.4)[0]; read = lambda k: np.asarray(Image.open(new[k])).astype(int); out, left, parts = read('image_path'), read('exclusion_mask_path'), read('lip_mask_path')
            np.testing.assert_allclose(out[42, 85], (150, 100, 80), atol=6); np.testing.assert_allclose(out[58, 85], (110, 70, 60), atol=9)        # upper and lower lid
            np.testing.assert_array_equal(out[204, 100], (120, 60, 60)); np.testing.assert_array_equal(out[216, 100], (160, 70, 70)); self.assertLess(out[30:70, 50:120].max(), 160)
            stained = colour.copy(); stained[196:200, 50:150] = stained[220:224, 50:150] = (220, 30, 20); maps['albedo'] = save('s.png', stained)                 # red only at the inner edge of the lips
            red = np.asarray(Image.open(learned_colour.attach([view], t, maps, px_mm=.4)[0]['image_path'])).astype(int); maps['albedo'] = str(t/'a.png')
            np.testing.assert_allclose(red[208, 100], (120, 60, 60), atol=6); np.testing.assert_allclose(red[211, 100], (160, 70, 70), atol=6)
            self.assertEqual((parts[204, 100], parts[216, 100]), (LIP_UPPER, LIP_LOWER)); self.assertTrue((left[:20] == 255).all()); self.assertEqual(left[20:].max(), 0)
            n = np.load(new['normals_path'])['normals']; self.assertEqual(float(np.abs(n[50, 85]).max()), 0.); self.assertGreater(n[100, 85, 2], .99); np.testing.assert_array_equal(out[100:170], colour[100:170])
            with mock.patch.dict('os.environ', VHUMAN_COVER_OPENINGS='0'):
                old = learned_colour.attach([view], t, maps, px_mm=.4)[0]; np.testing.assert_array_equal(np.asarray(Image.open(old['exclusion_mask_path'])) > 0, excluded)
                np.testing.assert_array_equal(np.asarray(Image.open(old['image_path'])), colour)
            labels[:] = 1; self.assertEqual(face_openings(labels, np.ones((h, w))).max(), 0); self.assertNotEqual(EYE_OPENING, MOUTH_OPENING)
            band = np.zeros((h, w), bool); band[20:, :12] = True; marks = face_openings(labels, np.ones((h, w)), None, band); self.assertEqual(set(np.unique(marks)), {0, HAIR_BAND})
            view['openings_mask_path'] = save('o2.png', marks); view['exclusion_mask_path'] = save('e2.png', np.uint8(band | (np.arange(h) < 20)[:, None])*255)
            for name, left in (('VHUMAN_OTHER', 20*w), ('VHUMAN_MASK_BOUNDARY', 20*w+(h-20)*12)):                                       # skin beside hair is used, unless the rule is set
                with mock.patch.dict('os.environ', {name: '1'}):
                    got = learned_colour.attach([view], t, maps, px_mm=.4)[0]; self.assertEqual(int((np.asarray(Image.open(got['exclusion_mask_path'])) > 0).sum()), left)

    def test_no_facial_hair_on_a_collar(self):
        """The dark line along a collar looks like hair; hair fades out over the last 8 mm before clothes, the other masks stay."""
        from server.vhuman.reconstruction.pipeline import CLOTH, face_openings
        labels = np.ones((60, 60), np.uint8); labels[40:] = 16; openings = face_openings(labels, np.ones((60, 60), np.float32))
        self.assertEqual(set(np.unique(openings)), {0, CLOTH})
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); save = lambda name, a: (Image.fromarray(np.uint8(a)).save(t/name), str(t/name))[1]
            view = dict(image_path=save('photo.png', np.full((60, 60, 3), 120)), openings_mask_path=save('openings.png', openings))
            maps = dict(albedo=save('albedo.png', np.full((60, 60, 3), 90)), masks=save('masks.png', np.full((60, 60, 3), (200, 50, 255))))
            got = np.asarray(Image.open(learned_colour.attach([view], t, maps, px_mm=.5)[0]['hair_masks_path'])).astype(int)
            np.testing.assert_array_equal(got[..., 1:], np.full((60, 60, 2), (50, 255)))
            self.assertEqual(got[36:, :, 0].max(), 0); self.assertEqual(got[:24, :, 0].min(), 200); self.assertTrue(60 < got[30, 30, 0] < 140)
            self.assertEqual(learned_colour.attach([view], t, maps)[0]['hair_masks_path'], maps['masks'])      # size on the face unknown: as estimated

    def test_smeared_border_is_no_skin_and_lips_grow_no_hair(self):
        """Pixels the estimator calls background are left out, eyes and lips are not judged; the hair mask is empty on the lips."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); save = lambda n, x: (Image.fromarray(np.uint8(x)).save(t/n), str(t/n))[1]
            masks = np.zeros((120, 120, 3)); masks[:80, :, 2] = 255; masks[..., 0] = 200; masks[30:36, 40:80, 2] = 0; masks[55:62, 40:80, 2] = 0       # head above row 80, holes at eyes and lips
            openings = np.zeros((120, 120)); openings[30:36, 40:80] = 80; lips = np.zeros((120, 120)); lips[55:62, 40:80] = 255
            view = dict(image_path=save('p.png', np.full((120, 120, 3), 120)), exclusion_mask_path=save('e.png', np.zeros((120, 120))),
                        lip_mask_path=save('l.png', lips), openings_mask_path=save('o.png', openings))
            maps = dict(albedo=save('a.png', np.full((120, 120, 3), 90)), masks=save('m.png', masks))
            new = learned_colour.attach([view], t, maps, px_mm=.5)[0]; left = np.asarray(Image.open(new['exclusion_mask_path'])) > 0
            self.assertTrue(left[78:].all()); self.assertFalse(left[:74].any())
            hair = np.asarray(Image.open(new['hair_masks_path']))[..., 0]
            self.assertEqual(int(hair[55:62, 40:80].max()), 0); self.assertEqual(int(hair[10, 10]), 200)
            with mock.patch.dict('os.environ', VHUMAN_LEARNED_SKIN='0'):
                off = learned_colour.attach([view], t, maps, px_mm=.5)[0]; self.assertFalse((np.asarray(Image.open(off['exclusion_mask_path'])) > 0).any())

    def test_weight_lookup(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); run = t/'run/step_000500'; run.mkdir(parents=True); (run/'lora.safetensors').write_bytes(b'x')
            self.assertIsNone(learned_colour.weights_path('none')); self.assertEqual(learned_colour.weights_path(str(t/'run')), (t/'run').resolve())
            self.assertEqual(learned_colour.weights_path(str(run)), run.resolve())
            with self.assertRaises(ValueError):
                learned_colour.weights_path(str(t/'missing'))
            with mock.patch('server.vhuman.skin_estimator.MODELS', t/'none_installed'):
                self.assertIsNone(learned_colour.weights_path('auto'))


class OutlineGuardTests(unittest.TestCase):
    def test_outline_and_surfaces_behind_an_edge(self):
        """The estimator's pixels mix both sides of an outline (varas: background on the cheek, filippetti: nose shade beside the nose)."""
        from .reconstruction.materials import outline_guard
        depth = np.full((60, 80), 1.); depth[:, :10] = np.inf                       # background, then a cheek at 1 m
        depth[20:40, 40:50] = .985                                                  # a nose 15 mm in front of it
        x = np.arange(80); w = outline_guard(depth, x, np.full(80, 30), 6.)
        self.assertTrue((w[10:12] == 0).all() and (w[16:30] == 1).all())            # head outline: 0 beside it, 1 from 6 pixels on
        self.assertTrue((w[40:50] == 1).all())                                      # the nose itself is untouched
        self.assertTrue((w[[38, 39, 50, 51]] == 0).all() and (w[57:] == 1).all())   # cheek right behind its edge
        self.assertTrue((np.diff(w[50:58]) >= 0).all())
        flat = outline_guard(np.full((60, 80), 1.), x, np.full(80, 30), 6.)
        self.assertTrue((flat == 1).all())                                          # the image border is no outline
        photo = np.zeros((60, 80), bool); photo[:, :14] = True; photo[28:33, 60:66] = True      # background wider than the mesh says; an eye
        w = outline_guard(depth, x, np.full(80, 30), 6., excluded=photo)
        self.assertTrue((w[14:16] == 0).all() and (w[20:30] == 1).all() and (w[57:75] == 1).all())


if __name__ == '__main__':
    unittest.main()
