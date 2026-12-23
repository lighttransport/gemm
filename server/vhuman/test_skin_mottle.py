"""reconstruction.skin_mottle: natural 1-18 mm variation on filled skin."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .reconstruction.skin_mottle import STEP, SkinMottle, SurfaceBand


class SkinMottleTests(unittest.TestCase):
    S, RES = 96, 192                                                                       # bank and texture atlas of a flat, 12 cm wide skin

    def setUp(self):
        s, r = self.S, self.RES; g = np.random.default_rng(0)
        field = lambda n: np.stack([gaussian_filter(g.normal(size=(s, s)), 2.) for _ in range(3)], -1)*n/gaussian_filter(g.normal(size=(s, s)), 2.).std()
        cy, cx = [a.ravel()*.12/s for a in np.mgrid[0:s, 0:s]]; band = SurfaceBand(np.c_[cx, cy, 0*cx])                  # as skin_mottle_fit stores them
        own = np.stack([band(field(v).reshape(-1, 3)) for v in (.01, .04, .12)])
        self.folder = tempfile.TemporaryDirectory(); path = Path(self.folder.name)/'skin_mottle_v1.npz'
        np.savez(path, res=s, mask=np.ones((s, s), bool), own=np.clip(np.round(own/STEP), -127, 127).astype(np.int8), mean=np.zeros((s*s, 3), np.int8),
                 tone=np.log(np.full((3, 3), .3, np.float32)))
        self.bank = SkinMottle.beside(Path(self.folder.name)/'skin_prior_v2.npz')
        self.yy, self.xx = [a.ravel() for a in np.mgrid[0:r, 0:r]]; h = .12/r; self.points = np.c_[self.xx*h, self.yy*h, 0*self.xx]
        self.seen = self.xx < r//2; big = self.enlarged(field(.04))
        self.colors = .3*np.exp(np.where(self.seen[:, None], big, 0.))

    def enlarged(self, field):
        import cv2
        return cv2.resize(field.astype(np.float32), (self.RES, self.RES), interpolation=cv2.INTER_LINEAR).reshape(-1, 3)

    def tearDown(self):
        self.folder.cleanup()

    def spread(self, colors, where):
        band = SurfaceBand(self.points[where])(np.log(colors[where])); return float(np.sqrt((band**2).mean()))

    def test_fill_varies_like_the_photographed_skin(self):
        out, rep = self.bank.add(self.points, self.colors, self.seen, np.ones(len(self.seen)), self.yy, self.xx, self.RES)
        np.testing.assert_array_equal(out[self.seen], self.colors[self.seen])
        self.assertEqual(rep['skin'], 1)                                                    # the one as mottled as the photographed half
        inner = self.xx > self.RES//2 + 20
        self.assertLess(self.spread(self.colors, inner), 1e-6)
        self.assertGreater(self.spread(out, inner), .7*self.spread(self.colors, self.seen)); self.assertLess(self.spread(out, inner), 1.3*self.spread(self.colors, self.seen))

    def test_starts_gently_at_the_photo_border(self):
        out, _ = self.bank.add(self.points, self.colors, self.seen, np.ones(len(self.seen)), self.yy, self.xx, self.RES)
        first = self.xx == self.RES//2
        self.assertLess(np.abs(np.log(out[first]) - np.log(self.colors[first])).max(), .02)

    def test_skin_that_varies_enough_already_is_kept(self):
        rough = self.colors.copy(); g = np.random.default_rng(4); s = self.S
        more = np.stack([gaussian_filter(g.normal(size=(s, s)), 2.) for _ in range(3)], -1); more *= .06/more.std()
        rough[~self.seen] = (.3*np.exp(self.enlarged(more)))[~self.seen]
        out, _ = self.bank.add(self.points, rough, self.seen, np.ones(len(self.seen)), self.yy, self.xx, self.RES)
        change = np.abs(np.log(out) - np.log(rough))[~self.seen]
        self.assertLess(np.median(change), .004)

    def test_without_a_bank(self):
        self.assertIsNone(SkinMottle.beside('/nonexistent/skin_prior_v2.npz'))


if __name__ == '__main__':
    unittest.main()
