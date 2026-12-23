"""Facial-hair layer: strand coverage from photo + clean skin, compositing, previews."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from server.vhuman.reconstruction import facial_hair as fh


def face(size=192, hair=(.03, .02, .015), light=True, density=2.):
    """A flat skin patch under a side light with a beard of single strands on the lower half."""
    rng = np.random.default_rng(0); yy, xx = np.mgrid[:size, :size]/size
    skin = np.ones((size, size, 3))*[.42, .26, .18]; skin *= (1+.08*np.sin(9*xx)*np.sin(7*yy))[..., None]
    alpha = np.zeros((size, size))
    for _ in range(int(density*size)):
        x, y = rng.integers(8, size-8), rng.integers(int(.6*size), size-14)
        for k in range(10):
            alpha[y+k, min(max(x+k//4, 0), size-1)] = 1.
    shade = (.35+.9*xx)[..., None]*[1.05, 1., .9] if light else np.ones((size, size, 1))
    mask = fh.blur(alpha, 3)                                        # what the estimator returns: soft coverage
    return skin, alpha, mask, np.clip((skin*(1-alpha[..., None])+np.asarray(hair)*alpha[..., None])*shade, 0, 1), shade


class FacialHairTest(unittest.TestCase):
    def test_full_beard_does_not_land_on_the_neck(self):
        """Hair on the neck goes when the beard above it is full, and stays when it is stubble."""
        below = np.r_[np.zeros(400), np.linspace(0, .05, 200)]; lower = (np.arange(600) < 400).astype(float); seen = np.ones(600)
        for density, kept in ((.9, 0.), (.35, 1.)):
            w, share = fh.hanging(np.full(600, density), seen, below, lower)
            self.assertAlmostEqual(share, density, places=3); np.testing.assert_allclose(w[:430], 1); np.testing.assert_allclose(w[below > .023], kept)
        w, _ = fh.hanging(np.full(600, .9), seen*0, below, lower); np.testing.assert_allclose(w, 1)      # lower face not seen: nothing is known

    def test_jaw_line_of_the_head(self):
        """The chin is lower face, the neck lies below it, the forehead neither."""
        from server.vhuman.rig.gnm_model import GNMModel
        m = GNMModel(); ext = m.group('skin_exterior'); y = m.data['template_vertex_positions'][ext][:, 1]; below, lower = fh.jaw_line()
        self.assertEqual(len(below), ext.sum()); chin = m.group('chin_region')[ext]; self.assertGreater(lower[chin].mean(), .5); self.assertEqual(below[chin].max(), 0)
        self.assertGreater(below[y < np.percentile(y, 5)].min(), .03); self.assertEqual(below[m.group('forehead_region')[ext]].max(), 0); self.assertEqual(lower[m.group('forehead_region')[ext]].max(), 0)

    def test_badly_seen_brow_comes_from_the_other_side(self):
        """An eyebrow seen much worse than the other one is dropped as a whole; two that are seen alike both stay."""
        left, right = np.zeros(600), np.zeros(600); left[:200] = 1; right[200:400] = 1; seen = np.full(600, .9); seen[60:200] = 0
        w, sight = fh.hidden_brow(seen, (left, right)); self.assertLess(sight[0], .4); self.assertEqual(w[:200].max(), 0); self.assertEqual(w[200:].min(), 1)
        for s in (np.r_[np.full(200, .75), np.full(400, .9)], np.zeros(600)):       # nearly alike; none seen
            np.testing.assert_allclose(fh.hidden_brow(s, (left, right))[0], 1)

    def test_brow_areas_lie_left_and_right(self):
        from server.vhuman.rig.gnm_model import GNMModel
        m = GNMModel(); x = m.data['template_vertex_positions'][m.group('skin_exterior')][:, 0]; a, b = fh.brow_area()
        self.assertLess(x[a > .9].mean()*x[b > .9].mean(), 0); self.assertAlmostEqual(a.sum()/b.sum(), 1, places=1); self.assertEqual((np.minimum(a, b) > .5).sum(), 0)

    def test_near_black_hair_is_not_red(self):
        """Dark brown hair in a deep shadow whose green and blue fell to zero stays a hair colour."""
        h = w = 96; skin = np.broadcast_to([.32, .17, .11], (h, w, 3)).copy(); photo = skin*.5; mask = np.zeros((h, w)); mask[40:56, 20:76] = .9
        photo[40:56, 20:76] = [.010, .0, .0]
        colour, alpha = fh.matte(photo, skin, mask, sigma=4.); there = alpha > .5
        self.assertGreater(there.sum(), 200); c = colour[there].mean(0); self.assertLess(c[0]/max(c@fh.LUM, 1e-6), 2.3); self.assertGreater(c[1], 0)

    def test_a_full_beard_keeps_its_depth_and_a_natural_colour(self):
        """The skin between the strands of a dense beard lies in the hair's own shadow: it must not come out as light skin."""
        rng = np.random.default_rng(2); n = 320; skin = np.ones((n, n, 3))*[.42, .24, .16]; hair = np.array([.03, .022, .016])
        inside = np.zeros((n, n)); inside[170:290, 60:260] = 1; strand = (cv2.GaussianBlur(rng.normal(0, 1, (n, n)), (0, 0), 1) > -.07)*inside
        light = 1-.8*cv2.GaussianBlur(inside, (0, 0), 3); photo = np.where(strand[..., None] > 0, hair, skin*light[..., None])
        mask = cv2.GaussianBlur(strand, (0, 0), 6); core = np.zeros((n, n), bool); core[195:265, 90:230] = True
        look = lambda: (lambda c, a: (c, skin*(1-a[..., None])+c*a[..., None]))(*fh.matte(photo, skin, mask))
        level = lambda x: float((x@fh.LUM)[core].mean()); colour, dressed = look()
        self.assertLess(level(dressed), 1.35*level(photo)); self.assertTrue((colour[core][:, 0] >= colour[core][:, 2]-1e-6).all())
        with mock.patch.object(fh, 'full_beard', lambda cover, sigma: np.zeros_like(cover)):
            self.assertGreater(level(look()[1]), 1.6*level(photo))            # what it looked like without the rule

    def test_strands_are_found_under_uneven_light(self):
        for hair in ((.03, .02, .015), (.85, .84, .8)):                       # dark, and a white beard
            skin, truth, mask, photo, shade = face(hair=hair)
            colour, alpha = fh.matte(photo, skin, mask)
            zone = mask > .1; on, off = (truth > 0) & zone, (truth == 0) & zone
            self.assertGreater(float(alpha[on].mean()), .8); self.assertLess(float(alpha[off].mean()), .08)
            self.assertLess(float(alpha[:80].max()), 1e-6)                # nothing outside the mask
            back = (skin*(1-alpha[..., None])+colour*alpha[..., None])*shade
            before = np.abs(skin*shade-photo)[zone].mean(); after = np.abs(back-photo)[zone].mean()
            self.assertLess(after, .3*before)                                   # skin + layer shows the photo again

    def test_no_hair_gives_an_empty_layer(self):
        skin, _, mask, _, shade = face()
        self.assertLess(float(fh.matte(skin*shade, skin, mask)[1].max()), .05)
        self.assertEqual(float(fh.matte(skin*shade, skin, np.zeros_like(mask))[1].max()), 0.)

    def test_wide_blur_equals_the_exact_one(self):
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(0); x = np.zeros((500, 430)); x[120:330, 90:300] = 1; x *= 1+.3*rng.normal(size=x.shape)
        for sigma in (2., 7., 12., 33., 70.):
            np.testing.assert_allclose(fh.blur(x, sigma), gaussian_filter(x, sigma, mode='nearest'), atol=.008)
        self.assertEqual(fh.blur(np.dstack([x, x, x]), 33.).shape, (500, 430, 3))

    def test_composite_and_switch(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); base = np.full((8, 8, 3), 180, np.uint8); layer = np.zeros((8, 8, 4), np.uint8); layer[2:4] = (20, 15, 10, 255); layer[5] = (20, 15, 10, 128)
            Image.fromarray(base).save(t/'skin_basecolor.png')
            np.testing.assert_array_equal(np.asarray(fh.preview_colour(t)), base)          # no layer: the map itself
            Image.fromarray(layer).save(t/fh.NAME); out = np.asarray(fh.preview_colour(t))
            np.testing.assert_array_equal(out[2, 0], (20, 15, 10)); np.testing.assert_array_equal(out[0], base[0])
            self.assertTrue(120 < out[5, 0, 0] < 150)                              # half coverage mixes in linear light
            np.testing.assert_array_equal(np.asarray(fh.preview_colour(t, False)), base)
            with mock.patch.dict(os.environ, VHUMAN_FACIAL_HAIR='0'):
                np.testing.assert_array_equal(np.asarray(fh.preview_colour(t)), base)
            with self.assertRaises(ValueError):
                fh.composite(base[:4], layer)

    def test_scalp_hair_counts_only_where_it_outweighs_the_beard(self):
        seen = lambda facial, scalp, head=1.: float(fh.face_seen(*map(np.float32, (facial, scalp, head))))
        self.assertEqual(seen(.9, .2), 1.); self.assertEqual(seen(0., 0.), 1.)                     # a dense beard, bare skin
        self.assertEqual(seen(.04, .9), 0.); self.assertEqual(seen(.9, 0., 0.), 0.)                # head hair, cloth
        self.assertTrue(.2 < seen(.3, .5) < .5)                                                    # a sideburn running into the head hair

    def test_hair_takes_the_shine_of_the_skin(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); orm = np.full((8, 8, 3), (255, 100, 0), np.uint8); specular = np.full((8, 8), 120, np.uint8)
            Image.fromarray(orm).save(t/'skin_orm.png'); Image.fromarray(specular).save(t/'skin_specular.png'); Image.fromarray(orm).save(t/'skin_normal.png')
            np.testing.assert_array_equal(np.asarray(fh.preview_map(t, 'orm')), orm)          # no layer: the map itself
            layer = np.zeros((8, 8, 4), np.uint8); layer[2:4] = (20, 15, 10, 255); Image.fromarray(layer).save(t/fh.NAME)
            got, dull = np.asarray(fh.preview_map(t, 'orm')).astype(int), np.asarray(fh.preview_map(t, 'specular')).astype(int)
            self.assertEqual(got[2, 0].tolist(), [255, round(fh.ROUGH*255), 0]); self.assertEqual(got[0, 0].tolist(), [255, 100, 0])
            self.assertEqual((dull[2, 0], dull[0, 0]), (round(120*fh.GLOSS), 120)); np.testing.assert_array_equal(np.asarray(fh.preview_map(t, 'normal')), orm)
            np.testing.assert_array_equal(np.asarray(fh.preview_map(t, 'orm', False)), orm)

    def test_coverage_follows_the_mask_under_hard_light(self):
        skin, truth, mask, _, _ = face(density=1.2); shade = np.where(np.arange(192) < 96, 1., .06)[None, :, None]*np.ones((192, 1, 1))      # a shadow edge through the beard
        photo = np.clip((skin*(1-truth[..., None])+.02*truth[..., None])*fh.blur(np.repeat(shade, 3, -1), 1.5), 0, 1)
        _, alpha = fh.matte(photo, skin, mask); zone = mask > .05
        for side in (np.s_[:, :90], np.s_[:, 104:]):
            self.assertAlmostEqual(float(alpha[side][zone[side]].mean()), float(truth[side][zone[side]].mean()), delta=.05)
            self.assertGreater(np.corrcoef(alpha[side][zone[side]], truth[side][zone[side]])[0, 1], .75)

    def test_lids_are_left_out_and_brows_kept(self):
        from server.vhuman.rig.gnm_model import GNMModel
        model = GNMModel(); skin = model.group('skin_exterior'); w = fh.off_lids(); at = lambda g: w[model.group(g)[skin]]
        self.assertEqual(len(w), int(skin.sum())); self.assertEqual(float(at('eye_sockets').max()), 0.)
        self.assertGreater(float(at('left_brow_region').min()), .95); self.assertEqual(float(at('chin_region').min()), 1.); self.assertLess(float(at('left_orbital_region').mean()), .4)

    def test_unseen_side_is_mirrored(self):
        colour = np.zeros((32, 64, 3)); colour[:] = (.1, .05, .02); alpha = np.zeros((32, 64)); alpha[10:20, 40:50] = 1.
        seen = np.zeros((32, 64)); seen[:, 28:] = 1.
        c, a = fh.mirrored(colour, alpha, seen, feather=1.)
        self.assertGreater(a[15, 63-45], .95); self.assertGreater(a[15, 45], .95); self.assertLess(a[15, 5], .05)
        both = np.ones((32, 64)); np.testing.assert_allclose(fh.mirrored(colour, alpha, both, feather=1.)[1], alpha, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
