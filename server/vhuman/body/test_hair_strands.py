"""Strands on a simple head."""
import unittest

import numpy as np

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"hair strands need cv2 and scipy: {exc}")

from . import hair_shell as hs
from . import hair_strands as ht

R, H = .10, .02


def project(p):
    """A camera 2 m in front of the head (+z), 400 pixels wide."""
    d = 2 - p[:, 2]
    return np.column_stack([200 + 2000 * p[:, 0] / d, 200 - 2000 * p[:, 1] / d, d])


class HairStrandsTest(unittest.TestCase):
    def setUp(self):
        n = hs.SIZE
        frame = hs.Frame(np.zeros(3), np.array([[1., 0, 0], [0, 0, 1], [0, 1, 0]]), np.eye(3), np.zeros(3))
        grid = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).astype(float)
        ray = frame.directions(grid)
        up = ray[..., 1]
        self.scalp = hs.Scalp(np.zeros(3), ray, np.full((n, n), R), np.full((n, n), H), (up > .2) * 1.,
                              np.clip(ray[..., 2] * 2, 0, 1), np.eye(3), np.zeros(3))
        self.mask = np.zeros((400, 400), bool)
        self.mask[80:180, 100:300] = True

    def lines(self, angle):
        y, x = np.mgrid[:400, :400]
        wave = np.sin((-x * np.sin(angle) + y * np.cos(angle)) * 2 * np.pi / 8)
        return np.repeat((128 + 90 * wave)[..., None], 3, 2).astype(np.uint8)

    def test_strands_stay_between_scalp_and_shell(self):
        step, _ = ht.directions(self.scalp, np.full((400, 400, 3), 90, np.uint8), self.mask, project)
        points, xy = ht.grow(self.scalp, step, count=1500)
        r = np.linalg.norm(points, axis=-1)
        self.assertGreater(len(points), 1200)    # short ones at the long hairline of this head are dropped
        self.assertGreater(r.min(), R)
        self.assertLess(r.max(), R + H)
        self.assertLess(np.abs(r[:, 0] - R).max(), .001)    # rooted on the scalp
        edge = np.arcsin(np.clip((points / r[..., None])[..., 1].min(), -1, 1))
        self.assertGreater(edge, np.arcsin(.2) - .06)       # and not growing over the face
        length = np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(1)
        self.assertLess(length.max(), .10)

    def test_strands_follow_the_lines_in_the_photo(self):
        for angle in (.4, 2.4):
            step, report = ht.directions(self.scalp, self.lines(angle), self.mask, project)
            self.assertGreater(report["directions_from_photo"], .3)
            self.assertLess(report["direction_error_deg"], 8)
            points, _ = ht.grow(self.scalp, step, count=3000)
            q = project(points.reshape(-1, 3)).reshape(-1, ht.POINTS, 3)
            middle = q[:, ht.POINTS // 2]
            use = (points[:, 3, 2] > .06) & (np.abs(middle[:, 0] - 200) < 60) & (middle[:, 1] > 100) & (middle[:, 1] < 165)
            self.assertGreater(use.sum(), 50)
            d = q[use, 5, :2] - q[use, 3, :2]
            turn = np.abs((np.arctan2(d[:, 1], d[:, 0]) - angle + np.pi / 2) % np.pi - np.pi / 2)
            self.assertLess(np.degrees(np.median(turn)), 12)

    def test_plain_photo_gives_the_usual_flow_without_a_parting(self):
        step, report = ht.directions(self.scalp, np.full((400, 400, 3), 90, np.uint8), self.mask, project)
        self.assertEqual(report["directions_from_photo"], 0)
        points, _ = ht.grow(self.scalp, step, count=2000)
        d = points[:, -1] - points[:, 0]
        behind = points[:, 0, 2] < -.08
        self.assertGreater((d[behind, 1] < 0).mean(), .95)      # down at the back of the head
        front = (points[:, 0, 1] > .085) & (points[:, 0, 2] > .02)
        self.assertGreater((d[front, 2] < 0).mean(), .95)       # away from the forehead
        self.assertGreater((d[front, 0] > 0).mean(), .95)       # all to one side

    def test_ribbons_and_usd(self):
        step, _ = ht.directions(self.scalp, np.full((400, 400, 3), 90, np.uint8), self.mask, project)
        points, xy = ht.grow(self.scalp, step, count=300)
        positions, normals, faces, flat = ht.ribbons(points, xy, self.scalp.centre)
        n = len(points)
        self.assertEqual(positions.shape, (n * ht.POINTS * 2, 3))
        self.assertEqual(faces.shape, (n * (ht.POINTS - 1) * 2, 3))
        np.testing.assert_allclose(positions.reshape(n, ht.POINTS, 2, 3).mean(2), points, atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
        self.assertGreater((normals * positions).sum(1).min(), 0)
        self.assertEqual(flat.shape, (len(positions), 2))
        text = ht.usda(points, np.full((n, 3), .2))
        self.assertIn('def BasisCurves "Hair"', text)
        counts = text.split("curveVertexCounts = [")[1].split("]")[0].split(",")
        self.assertEqual(sum(map(int, counts)), n * ht.POINTS)

    def test_shell_below_the_strands(self):
        uv = np.array([[.5, .5], [.4, .6]])
        shell = self.scalp.centre + hs._bilinear(self.scalp.ray, uv * hs.SIZE - .5) * (R + H)
        low = np.linalg.norm(self.scalp.sink(shell, uv, .5), axis=1)
        np.testing.assert_allclose(low, R + H / 2, atol=1e-4)
        texture = np.zeros((64, 64, 4), np.uint8)
        texture[16:48, 16:48] = 255
        alpha = ht.under_texture(texture, 3)[..., 3]
        self.assertEqual(alpha[17, 30], 0)
        self.assertEqual(alpha[30, 30], 255)


if __name__ == "__main__":
    unittest.main()
