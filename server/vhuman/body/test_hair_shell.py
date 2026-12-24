"""Hair shell on a synthetic head: closed, on the scalp, away from the ears, following photo and source shape."""
import math
import unittest

import numpy as np
from PIL import Image

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
    from ..head.camera import PixalCamera
    from . import hair_shell as hs
    from .test_garment_fit import ball
except ImportError:
    hs = None

R = .10
FOCAL = 2000.


def project(p):
    """Camera 2 m in front of the face, 400 x 400 pixels."""
    depth = 2 - p[:, 2]
    return np.column_stack([200 + FOCAL * p[:, 0] / depth, 200 - FOCAL * p[:, 1] / depth, depth])


@unittest.skipIf(hs is None, "needs OpenCV and SciPy")
class HairShellTest(unittest.TestCase):
    def setUp(self):
        skull, f = ball((0, 0, 0), R, 80)
        ear, g = ball((0, 0, 0), .018, 16)
        n = len(skull)
        self.head = np.concatenate([skull, ear + [R, -.02, 0], ear + [-R, -.02, 0]])
        self.faces = np.concatenate([f, g + n, g + n + len(ear)])
        self.ear_faces = self.faces[:, 0] >= n
        self.frame = hs.Frame.from_landmarks(np.array([R, -.02, 0]), np.array([-R, -.02, 0]), np.array([0, -.02, .09]))
        self.hair, self.hair_faces = ball((0, 0, 0), R + .015, 80)
        y, x = np.mgrid[:400, :400]
        person = np.hypot(x - 200, y - 200) < 115
        self.photo = np.zeros((400, 400, 4), np.uint8)
        self.photo[person] = (200, 160, 140, 255)
        self.mask = person & (y < 150)
        self.photo[self.mask, :3] = (60, 40, 20)

    def build(self, mask=None):
        return hs.build(self.frame, self.head, self.faces, self.ear_faces, self.hair, self.hair_faces, self.photo,
                        self.mask if mask is None else mask, project, FOCAL, np.array([0, 0, 1.]))

    def opaque(self, uv, faces, texture):
        c = (uv[faces].mean(1) * hs.TEXTURE).astype(int)
        return texture[c[:, 1], c[:, 0], 3] > 127

    def test_map_and_direction_are_inverse(self):
        p = self.frame.centre + np.random.default_rng(1).normal(size=(200, 3)) * .05
        flat = self.frame.flatten(p)
        np.testing.assert_allclose(self.frame.centre + self.frame.directions(flat[:, :2]) * flat[:, 2:], p, atol=1e-9)

    def test_shell_follows_the_source_and_leaves_ears_and_face_free(self):
        v, f, uv, texture, report, _ = self.build()
        f = f[self.opaque(uv, f, texture)]
        used = v[np.unique(f)]
        distance = np.linalg.norm(used, axis=1)
        self.assertGreater(distance.min(), R - .0005)
        self.assertAlmostEqual(np.median(distance[used[:, 1] > .06]), R + .015, delta=.002)
        self.assertGreater(np.linalg.norm(used - [R, -.02, 0], axis=1).min(), .015)
        self.assertFalse(((used[:, 2] > .07) & (used[:, 1] < .03)).any())          # the face
        self.assertTrue(((used[:, 2] < -.08) & (used[:, 1] < .02)).any())          # the back, which the photo hides
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        self.assertGreater(((n * v[f].mean(1)).sum(1) > 0).mean(), .99)
        self.assertGreater(report["area_cm2"], 200)

    def test_colour_comes_from_the_hair_everywhere(self):
        _, _, _, texture, _, _ = self.build()
        rgb = texture[texture[..., 3] > 200][:, :3].astype(float)
        np.testing.assert_allclose(np.median(rgb, 0), (60, 40, 20), atol=8)
        self.assertLess((rgb[:, 2] > 90).mean(), .01)                               # no skin

    def test_outline_is_scored(self):
        v, f, uv, texture, _, _ = self.build()
        score = lambda mask: hs.outline_iou(v, f, uv, texture, self.head, self.faces, mask, project)
        self.assertGreater(score(self.mask), .8)
        self.assertLess(score(self.mask[::-1]), .2)

    def test_long_hair_is_recognised(self):
        self.assertFalse(hs.too_long(self.mask, project, self.frame))
        y = np.mgrid[:400, :400][0]
        self.assertTrue(hs.too_long(self.mask | ((y > 250) & (y < 330)), project, self.frame))

    def test_too_little_hair_is_refused(self):
        with self.assertRaises(ValueError):
            self.build(np.zeros_like(self.mask))

    def test_outline_follows_the_photo_where_the_source_is_too_flat(self):
        y, x = np.mgrid[:400, :400]
        person = np.hypot(x - 200, y - 200) < 122       # hair 7 pixels, or 7 mm, higher than the source has it
        self.photo[person, 3] = 255
        taller = person & (y < 150)
        v, f, uv, texture, _, _ = self.build(taller)
        f = f[self.opaque(uv, f, texture)]
        top = lambda points, faces: np.flatnonzero(
            np.isfinite(hs.depth_layers(project(points), faces, (400, 400))[0])[:, 200])[0]
        self.assertAlmostEqual(top(v, f), np.flatnonzero(taller[:, 200])[0], delta=1.5)
        self.assertGreater(top(self.hair, self.hair_faces), top(v, f) + 3)

    def test_tidy_removes_nicks_and_crumbs(self):
        clean = np.zeros((200, 200), bool)
        clean[60:, 40:160] = True
        rough = clean.copy()
        rough[60:70, 80:84] = False
        rough[20:24, 100:104] = True
        out = hs.tidy(rough, 6)
        self.assertLess((out ^ clean).sum(), 60)
        self.assertTrue(out[64, 82])
        self.assertFalse(out[22, 102])

    def test_source_is_moved_onto_the_face_through_a_crop(self):
        person = np.isfinite(hs.depth_layers(project(self.head), self.faces, (400, 400))[0])
        picture = np.zeros((400, 400, 4), np.uint8)
        picture[person] = 255
        # The head as Pixal3D would return it: in its own units and seen by its own camera.
        camera = PixalCamera.from_portrait(Image.fromarray(picture), math.radians(20))
        z = self.head[:, 2] * 4
        away = (camera.distance - z)[:, None] / camera.focal
        middle = np.array([camera.left, camera.top]) + camera.side / 2
        source = np.column_stack([(project(self.head)[:, :2] - middle) * away * [1, -1], z])

        def unproject(xy, d):
            return np.column_stack([(xy[:, 0] - 200) * d / FOCAL, (200 - xy[:, 1]) * d / FOCAL, 2 - d])
        unproject.focal = FOCAL
        crop = hs.Crop((80., 70., 200.), 600, project, unproject)
        pixels = crop.project(self.head)
        np.testing.assert_allclose(crop(pixels[:, :2], pixels[:, 2]), self.head, atol=1e-9)
        y = np.mgrid[:600, :600][0]
        face = np.isfinite(hs.depth_layers(pixels, self.faces, (600, 600))[0]) & (y > 250) & (y < 420)
        placed, report = hs.place(crop.shift(hs.in_picture(source, picture)), self.faces, pixels, self.faces, face, crop)
        self.assertLess(report["face_depth_error_m"], .002)
        self.assertLess(np.median(np.linalg.norm(placed - self.head, axis=1)), .012)
        seen = crop.project(placed)[:, :2]
        self.assertLess(np.abs(seen - pixels[:, :2]).max(), 1.)


if __name__ == "__main__":
    unittest.main()
