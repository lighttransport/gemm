import unittest

import numpy as np

from .reconstruction.eye_portrait_detail import pores, tips, undercoat


class PortraitDetailTests(unittest.TestCase):
    def test_brow_morph(self):
        rng = np.random.default_rng(0)
        rest = rng.normal(size=(12, 6, 4, 3))*.001
        pose = rest+rng.normal(size=(12, 1, 1, 3))*.0008
        neutral = undercoat(rest, rest)
        lifted = undercoat(pose, rest)
        np.testing.assert_allclose(undercoat(.3*rest+.7*pose, rest), .3*neutral+.7*lifted)
        np.testing.assert_allclose(undercoat(rest+.002, rest), neutral+.002)
        self.assertLess(neutral.std(axis=2).mean(), rest.std(axis=2).mean())

    def test_lash_lengths(self):
        paths = np.random.default_rng(2).normal(size=(90, 10, 3)).cumsum(1)*.0005
        curled = tips(paths, 412)
        np.testing.assert_array_equal(curled[:, :2], paths[:, :2])
        np.testing.assert_allclose(np.linalg.norm(np.diff(paths, axis=1), axis=2),
                                   np.linalg.norm(np.diff(curled, axis=1), axis=2))
        np.testing.assert_array_equal(curled, tips(paths, 412))
        self.assertGreater(np.std(curled[:, -1]-paths[:, -1]), .00005)

    def test_pore_field(self):
        field = pores(512)
        np.testing.assert_array_equal(field, pores(512))
        self.assertTrue(0 <= field.min() < .4 < .5 < field.max() <= 1)
        self.assertEqual(field.shape, (256, 512))
