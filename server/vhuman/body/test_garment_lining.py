"""Cloth and colour of unseen garment parts, on simple solids."""
import unittest

import numpy as np

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"garment lining needs cv2 and scipy: {exc}")

from . import garment_fit as gf
from . import garment_lining as gl
from .assemble import _project
from .test_garment_fit import META, tube


class LiningTest(unittest.TestCase):
    def setUp(self):
        self.body, self.faces = tube(.15, .10, 1.2, 64, 80)
        self.front = self.body[:, 2] > 0
        self.base = np.full((len(self.body), 3), 80.)

    def test_colour_continues_and_settles(self):
        known = self.front & (np.abs(self.body[:, 1]) < .5)
        out = gl.spread(self.body, self.faces, known, np.where(self.body[:, :1] > 0, 1., -1.))[:, 0]
        level = np.abs(self.body[:, 1]) < .3
        beside = level & ~self.front & (self.body[:, 2] > -.02)
        self.assertGreater(out[beside & (self.body[:, 0] > 0)].min(), .5)
        self.assertLess(out[beside & (self.body[:, 0] < 0)].max(), -.5)
        behind = level & (self.body[:, 2] < -.095)
        self.assertLess(np.abs(out[behind]).max(), .3)
        np.testing.assert_allclose(out[known], np.where(self.body[known, 0] > 0, 1, -1), atol=1e-9)
        self.assertLessEqual(np.abs(out).max(), 1 + 1e-9)

    def test_no_jump_at_the_edge_of_the_photographed_cloth(self):
        near = np.arange(len(self.body))
        tris = self.faces[self.front[self.faces].all(1)]
        colours = np.repeat(np.where(self.body[tris].mean(1)[:, :1] > 0, 160., 20.), 3, 1)
        tint, known = gl.tones(self.body, self.faces, near, tris, colours, self.base)
        colour = (self.base + gl.SOFT) * np.exp(tint) - gl.SOFT
        edges = np.sort(self.faces[:, :2], 1)
        across = edges[known[edges[:, 0]] != known[edges[:, 1]]]
        across = across[(np.abs(self.body[across][:, :, 1]) < .5).all(1)]
        self.assertGreater(len(across), 20)
        jump = np.abs(np.log((colour[across[:, 0], 0] + 8) / (colour[across[:, 1], 0] + 8)))
        self.assertLess(np.median(jump), .15)       # a flat back would jump by .65 and 1.1
        back = (self.body[:, 2] < -.095) & (np.abs(self.body[:, 1]) < .4)
        np.testing.assert_allclose(colour[back], 80, atol=30)

    def test_texture_is_shaded_in_place(self):
        x, y = np.meshgrid(np.linspace(.02, .98, 30), np.linspace(.02, .98, 30))
        uv = np.column_stack([x.ravel(), y.ravel()])
        ratio = np.repeat(np.where(uv[:, :1] > .5, np.log(2), 0), 3, 1)
        out = gl.shade(np.full((120, 100, 3), 72, np.uint8), uv, ratio, 4)
        self.assertLess(np.abs(out[:, :25].astype(int) - 72).max(), 3)
        self.assertLess(np.abs(out[:, 75:].astype(int) - 152).max(), 3)

    def test_picture_rules_out_only_what_it_shows(self):
        # A coat with an open front, and an arm that covers a part of its left side.
        arm, arm_faces = tube(.03, .02, .3)
        points = np.concatenate([self.body, arm + [.09, 0, .16]])
        faces = np.concatenate([self.faces, arm_faces + len(self.body)])
        limb = np.r_[np.zeros(len(self.body)), np.ones(len(arm))]
        q = _project(points, META)
        person = np.isfinite(gf.depth_layers(q, faces, (600, 400))[0])
        mask = np.isfinite(gf.depth_layers(q, self.faces, (600, 400))[0])
        sleeve = np.isfinite(gf.depth_layers(q, arm_faces + len(self.body), (600, 400))[0])
        mask &= ~sleeve
        mask[:, 180:215] = False        # the shirt
        normal = gf.welded_normals(points, faces, gf.weld(points))
        out, beside = (x[:len(self.body)] for x in gl.ruled_out(q, faces, normal[:, 2], limb, mask, person, .0025))
        x, y, z = self.body.T
        self.assertTrue(out[(np.abs(x) < .02) & (z > .09) & (np.abs(y) < .4)].all())
        self.assertFalse(out[z < 0].any())
        self.assertTrue(beside[(np.abs(x - .13) < .01) & (z > 0) & (np.abs(y) < .1)].all())
        self.assertFalse(beside[x < 0].any())
        self.assertFalse(out[(np.abs(x - .09) < .02) & (z > 0) & (np.abs(y) < .12)].any())

    def test_hem_follows_the_cloth(self):
        cloth = self.body.copy()
        cloth = cloth[cloth[:, 1] > np.where(cloth[:, 0] > 0, -.1, .2)]
        hem = gl.Hem(cloth)
        self.assertAlmostEqual(hem(np.array([[.15, 0, 0]]))[0], -.1, delta=.03)
        self.assertAlmostEqual(hem(np.array([[-.15, 0, 0]]))[0], .2, delta=.03)

    def test_hole_is_closed_below_the_coat(self):
        level = np.abs(self.body[:, 1]) < .4
        hole = (self.body[:, 0] > .10) & (np.abs(self.body[:, 1]) < .15)
        self.assertIsNone(gl.build(self.body, self.faces, level, np.ones(len(level), bool), .018,
                                   np.zeros_like(self.body), self.base))
        p, n, uv, f, ids, texture = gl.build(self.body, self.faces, level, ~hole, .018, np.zeros_like(self.body), self.base)
        self.assertTrue(np.isin(np.flatnonzero(hole), ids).all())
        self.assertFalse((self.body[ids, 0] < 0).any())         # only the surroundings of the hole
        away = np.einsum("ij,ij->i", p - self.body[ids], gf.welded_normals(self.body, self.faces, gf.weld(self.body))[ids])
        self.assertGreater(away.min(), .0175)
        self.assertLess(away.max(), .022)
        at = np.minimum((uv * texture.shape[1::-1]).astype(int), np.array(texture.shape[1::-1]) - 1)
        self.assertLess(np.abs(texture[at[:, 1], at[:, 0]].astype(int) - 80).max(), 3)


if __name__ == "__main__":
    unittest.main()
