"""Stage 2 compositing: MRF labels, seam leveling, gradient-domain photo protection."""
import unittest

import numpy as np

from .agentic.stages import face_texture as FT


def plane(n=40):
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    pts = np.stack([x.ravel() * .1, y.ravel() * .1, np.zeros(n * n)], 1)
    tex = .4 + .1 * np.sin(40 * x.ravel())[:, None] * np.array([1, .8, .6])
    return pts, tex, x.ravel(), y.ravel()


class TestFaceTexture(unittest.TestCase):
    def test_photo_gradients_kept_and_seam_removed(self):
        pts, tex, x, y = plane()
        e = FT.knn_graph(pts, k=4)
        photo_mask = x < .5
        photo = tex.copy()
        gen = tex * 1.3 + .05                                  # generated: wrong level, same detail
        naive = np.where(photo_mask[:, None], photo, gen)
        out, corr, band = FT.composite(photo, photo_mask, gen, np.ones(len(pts)), pts, e, band_mm=20, max_correction=1)
        inner = photo_mask[e[:, 0]] & photo_mask[e[:, 1]]
        g_in = photo[e[inner, 0]] - photo[e[inner, 1]]
        g_out = out[e[inner, 0]] - out[e[inner, 1]]
        err = np.abs(g_out - g_in).max(1)
        in_band = band[e[inner, 0]] | band[e[inner, 1]]
        # The level correction is a smooth ramp that decays into the photo: its per-edge slope stays far below the
        # photo's own detail gradients, and it shrinks away from the band.
        self.assertLess(err[~in_band].max(), .15 * np.abs(g_in).max())
        self.assertLess(err[~in_band].mean(), err[in_band].mean())
        cross = photo_mask[e[:, 0]] != photo_mask[e[:, 1]]
        s_naive = FT.seam_energy(naive, e, cross)['mean']
        s_out = FT.seam_energy(out, e, cross)['mean']
        self.assertLess(s_out, .3 * s_naive)
        far = x < .2                                           # away from the band the photo barely moves
        self.assertLess(corr[far].max(), .05)
        exact, _, _ = FT.composite(photo, photo_mask, gen, np.ones(len(pts)), pts, e, byte_exact=True)
        self.assertTrue(np.array_equal(exact[photo_mask], photo[photo_mask]))

    def test_mrf_and_leveling(self):
        pts, tex, x, y = plane(30)
        e = FT.knn_graph(pts, k=4)
        rng = np.random.default_rng(0)
        V = 2
        colors = np.stack([tex, tex * 1.2])
        w = np.stack([1 - x + .2 * rng.random(len(x)), x + .2 * rng.random(len(x))])
        lab0 = w.argmax(0)
        lab = FT.view_labels(colors, w, e, smooth=1.0)
        flips = lambda l: int((l[e[:, 0]] != l[e[:, 1]]).sum())
        self.assertLess(flips(lab), flips(lab0))
        cross = lab[e[:, 0]] != lab[e[:, 1]]
        raw = FT.gather(colors, lab)
        lev, g = FT.level_seams(colors, lab, e)
        self.assertLess(FT.seam_energy(lev, e, cross)['mean'], .5 * FT.seam_energy(raw, e, cross)['mean'])


if __name__ == '__main__':
    unittest.main()
