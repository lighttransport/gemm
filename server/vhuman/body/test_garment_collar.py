import unittest

import numpy as np

from . import garment_collar as gc


def body():
    """A neck of 6 cm radius on a flat shoulder plate 30 cm across; (vertices, neck share)."""
    angle = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    rings = [(.06, y) for y in np.linspace(1.45, 1.55, 11)] + [(r, 1.45) for r in np.linspace(.07, .15, 9)]
    v = np.array([[r * np.sin(a), y, r * np.cos(a)] for r, y in rings for a in angle])
    share = np.clip((v[:, 1] - 1.45) / .02 + .5 - (np.hypot(v[:, 0], v[:, 2]) - .06) * 100, 0, 1)
    return v, share


def coat(front=True):
    """Cloth standing around the neck; open in front (+z) when not ``front``."""
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    if not front:
        angle = angle[np.abs(angle - np.pi) < 2]
    return np.array([[.08 * np.sin(a), y, .08 * np.cos(a)] for y in (1.44, 1.47, 1.50) for a in angle])


class CollarTest(unittest.TestCase):
    def setUp(self):
        self.vertices, share = body()
        self.line = gc.neckline(self.vertices, share)

    def test_neckline_is_the_base_of_the_neck(self):
        centre, radius, height = self.line
        np.testing.assert_allclose(centre, 0, atol=.005)
        np.testing.assert_allclose(radius, .06, atol=.006)
        np.testing.assert_allclose(height, 1.45, atol=.012)

    def test_only_what_stands_up_near_the_neck_is_replaced(self):
        points = np.array([[0, 1.48, .08], [0, 1.40, .08], [0, 1.48, .20]])
        self.assertEqual(gc.replaced(points, self.line).tolist(), [True, False, False])

    def test_band_stands_around_a_closed_neck(self):
        positions, faces = gc.band(self.vertices, self.line, coat(), .008)
        angle = np.arctan2(positions[:, 0], positions[:, 2])
        self.assertLess(np.diff(np.sort(angle)).max(), .1)
        self.assertGreater(positions[:, 1].max(), 1.47)
        self.assertEqual(faces.max(), len(positions) - 1)

    def test_band_stays_open_where_the_coat_is(self):
        positions, _ = gc.band(self.vertices, self.line, coat(front=False), .008)
        self.assertLess(positions[:, 2].min(), -.05)                         # the cloth is at the back, -z
        self.assertFalse((np.abs(np.arctan2(positions[:, 0], positions[:, 2])) < .9).any())

    def test_no_band_without_cloth_at_the_neck(self):
        self.assertIsNone(gc.band(self.vertices, self.line, coat() - [0, .3, 0], .008))


if __name__ == "__main__":
    unittest.main()
