"""Dark patches of a face texture: unseen skin, one-sided shadow and a collar under the chin."""
import unittest

import numpy as np

try:
    import scipy  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"face tone needs scipy: {exc}")

from .face_tone import clean

N = 41
SKIN = 180


def face():
    """A square patch 20 cm wide facing +z, with its atlas the same way up (row 0 = bottom)."""
    s = np.linspace(0, 1, N)
    u, v = np.meshgrid(s, s)
    uv = np.column_stack([u.ravel(), v.ravel()])
    positions = np.column_stack([(uv - .5) * .2, np.full(N * N, .1)])
    i = np.arange(N * N).reshape(N, N)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
    triangles = np.stack([np.stack([a, b, d], -1), np.stack([a, d, c], -1)], -2).reshape(-1, 3)
    return positions, uv, triangles


def image(value, size=256):
    return np.full((size, size, 3), value, np.uint8)


class CleanTest(unittest.TestCase):
    def test_unseen_skin_takes_the_skin_tone(self):
        texture, confidence = image(SKIN), image(255)[..., 0]
        texture[:, 200:], confidence[:, 200:] = 40, 0
        out, report = clean(texture, confidence, *face(), res=256)
        self.assertEqual(report["status"], "cleaned")
        self.assertLess(abs(int(out[128, 230, 0]) - SKIN), 3)
        self.assertLess(abs(int(out[128, 60, 0]) - SKIN), 2)

    def test_shadowed_side_is_lifted_and_a_small_dark_mark_stays(self):
        texture, confidence = image(SKIN), image(255)[..., 0]
        texture[:, 128:] = 110
        texture[126:130, 62:66] = 30
        out, _ = clean(texture, confidence, *face(), res=256)
        self.assertGreater(int(out[60, 200, 0]), 155)
        self.assertLess(abs(int(out[60, 60, 0]) - SKIN), 3)
        self.assertLess(int(out[128, 64, 0]), 60)

    def test_collar_below_the_chin_is_replaced(self):
        positions, uv, triangles = face()
        # Below y = -5 cm the surface steps back, as a neck does behind a chin.
        positions[positions[:, 1] < -.05, 2] -= .05
        texture, confidence = image(SKIN), image(255)[..., 0]
        texture[:40] = 20
        out, _ = clean(texture, confidence, positions, uv, triangles, res=256, mouth=.0)
        self.assertLess(abs(int(out[10, 128, 0]) - SKIN), 3)

    def test_a_face_hardly_seen_is_left_alone(self):
        texture = image(90)
        out, report = clean(texture, image(0)[..., 0], *face(), res=128)
        self.assertEqual(report["status"], "skipped")
        np.testing.assert_array_equal(out, texture)


if __name__ == "__main__":
    unittest.main()
