"""Clothes that no garment claims, and the hem of a coat's plain back."""
import unittest

import numpy as np

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"garments need cv2 and scipy: {exc}")

from . import garment_back as gb
from . import garment_extra as ge
from . import garment_fit as gf
from .assemble import _project
from .garment_shell import Limbs
from .test_garment_fit import META, tube


class ExtraTest(unittest.TestCase):
    def setUp(self):
        self.v, self.f = tube(.15, .10, 1.2, 64, 80)
        n = len(self.v)
        zero = np.zeros(n)
        self.head = np.where(self.v[:, 1] > .5, 1., 0)
        self.limbs = Limbs(zero, zero, zero, zero, np.ones(n), self.head, zero, zero)
        self.q = _project(self.v, META)
        person = np.isfinite(gf.depth_layers(self.q, self.f, (600, 400))[0])
        self.image = np.zeros((600, 400, 4), np.uint8)
        self.image[person] = (60, 60, 60, 255)
        self.metres = float(np.median(self.q[:, 2])) / META["focal_px"]
        x = np.arange(400)
        self.apron = person & (np.abs(x - 200) < 20)
        self.image[self.apron, :3] = 220
        self.coat = person & ~self.apron

    def build(self, tops=None, legwear=None, limbs=None):
        return ge.build(self.v, self.f, self.q, limbs or self.limbs, self.image, self.coat if tops is None else tops,
                        np.zeros_like(self.coat) if legwear is None else legwear, self.metres, .01)

    def test_open_front_gets_a_sheet_with_the_picture_on_it(self):
        p, n, uv, f, ids, texture = self.build()
        self.assertTrue((self.v[ids, 2] > 0).all())             # front only
        away = np.einsum("ij,ij->i", p - self.v[ids], gf.welded_normals(self.v, self.f, gf.weld(self.v))[ids])
        self.assertGreater(away.min(), .001)
        self.assertLess(away.max(), .013)
        at = np.minimum((uv * texture.shape[1::-1]).astype(int), np.array(texture.shape[1::-1]) - 1)
        colour = texture[at[:, 1], at[:, 0]]
        middle = np.abs(self.v[ids, 0]) < .02
        self.assertTrue((colour[middle & (self.v[ids, 1] < .4), 3] == 255).all())
        # It goes on below the coat in its own colour, not the coat's.
        np.testing.assert_allclose(colour[colour[:, 3] > 0][:, :3], 220, atol=4)

    def test_it_ends_at_trousers(self):
        legs = np.zeros_like(self.coat)
        legs[400:] = self.image[400:, :, 3] > 0
        texture = self.build(self.coat & ~legs, legs)[5]
        rows = np.flatnonzero((texture[..., 3] > 0).any(1))
        top = int(np.floor(self.q[self.build(self.coat & ~legs, legs)[4], 1].min())) - 1
        self.assertAlmostEqual(rows[-1] + top, 400, delta=8)

    def test_nothing_for_a_closed_coat_or_a_misplaced_hand(self):
        self.assertIsNone(self.build(self.coat | self.apron))
        x, y = self.v[:, 0], self.v[:, 1]
        arm = ((x > .02) & (y > -.12) & (y < .12)).astype(float)
        limbs = Limbs(**{**self.limbs.__dict__, "arm": arm})
        hand = np.zeros_like(self.coat)
        hand[260:340, 180:205] = True                           # beside the estimated arm
        self.assertIsNone(self.build((self.image[..., 3] > 0) & ~hand, limbs=limbs))


class HemTest(unittest.TestCase):
    def test_back_hangs_level_with_the_lowest_tail(self):
        trunk, arms, cover = (np.zeros((600, 400), bool) for _ in range(3))
        trunk[100:350, 140:260] = True
        trunk[350:560, 140:190] = trunk[350:560, 210:260] = True
        cover[100:300, 140:260] = True
        cover[300:420, 225:260] = True                          # one tail
        arms[150:480, 262:290] = True
        out = gb.level_hem(cover, trunk, arms, .003)
        self.assertTrue(out[310:415, 145:255].all())            # between the legs too
        self.assertFalse(out[425:].any())
        sleeve = cover.copy()
        sleeve[300:480, 262:290] = True                         # a sleeve that hangs lower does not count
        self.assertFalse(gb.level_hem(sleeve, trunk, arms, .003)[425:, :250].any())

    def test_level_coat_stays(self):
        trunk, cover = np.zeros((600, 400), bool), np.zeros((600, 400), bool)
        trunk[100:560, 140:260] = True
        cover[100:300, 140:260] = True
        np.testing.assert_array_equal(gb.level_hem(cover, trunk, np.zeros_like(cover), .003), cover)


class DefaultTest(unittest.TestCase):
    def test_sheet_is_off_unless_asked_for(self):
        import inspect

        from .assemble import assemble
        from .garments import import_garments
        for f in (assemble, import_garments):
            self.assertIs(inspect.signature(f).parameters["clothes_sheet"].default, False)


class MatteTest(unittest.TestCase):
    def test_shiny_cloth_is_roughened_and_matte_cloth_is_kept(self):
        import io
        from PIL import Image
        from .garments import CLOTH_ROUGHNESS, _matte
        orm = np.zeros((4, 4, 3), np.uint8)
        orm[:2, :, 1], orm[2:, :, 1] = 60, 220
        buffer = io.BytesIO()
        Image.fromarray(orm).save(buffer, "PNG")
        mat = {"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 1}, "roughnessFactor": .5}}
        out = np.asarray(Image.open(io.BytesIO(_matte(mat, {1: buffer.getvalue()})[1])))
        self.assertEqual(out[0, 0, 1], round(CLOTH_ROUGHNESS * 255))
        self.assertEqual(out[3, 0, 1], 220)
        self.assertEqual(mat["pbrMetallicRoughness"]["roughnessFactor"], 1.)


if __name__ == "__main__":
    unittest.main()
