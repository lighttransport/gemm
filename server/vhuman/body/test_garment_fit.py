"""Garment shaping on simple solids."""
import unittest
from unittest import mock

import numpy as np

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"garment fitting needs cv2 and scipy: {exc}")

from . import garment_back as gb
from . import garment_fit as gf
from . import garment_shell as gs
from . import garments
from .assemble import _project
from .garments import _Unproject

META = {"focal_px": 2000., "cam_t": [0., 0., 5.], "image": {"width": 400, "height": 600}}


def tube(rx, rz, height, n=48, m=40, top=0.):
    """Closed elliptic cylinder, wound outward."""
    a = np.arange(n) * 2 * np.pi / n
    y = np.linspace(-height / 2, height / 2, m) + top
    v = np.array([[rx * np.cos(t), h, rz * np.sin(t)] for h in y for t in a] + [[0, y[0], 0], [0, y[-1], 0]])
    f = []
    for i in range(m - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            f += [[p, p + n, q], [q, p + n, q + n]]
    low, high = n * m, n * m + 1
    f += [[low, j, (j + 1) % n] for j in range(n)]
    f += [[high, (m - 1) * n + (j + 1) % n, (m - 1) * n + j] for j in range(n)]
    return v, np.array(f)


def ball(centre, radius, n=40):
    """Closed sphere with outward faces."""
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n, endpoint=False), indexing="ij")
    v = np.stack([np.sin(a) * np.sin(b), np.cos(a), np.sin(a) * np.cos(b)], -1).reshape(-1, 3) * radius + centre
    i, k = np.meshgrid(np.arange(n - 1), np.arange(n), indexing="ij")
    p, q, r, s = i * n + k, (i + 1) * n + k, (i + 1) * n + (k + 1) % n, i * n + (k + 1) % n
    return v, np.concatenate([np.stack([p, q, r], -1), np.stack([p, r, s], -1)]).reshape(-1, 3)


class GarmentFitTest(unittest.TestCase):
    def setUp(self):
        self.body, self.faces = tube(.15, .10, 1.2)
        self.pixels = _project(self.body, META)

    def fit(self, garment, faces, gap=.012, mask=None, own=None):
        px = _project(garment, META)
        if own is None:
            own = px * [1, 1, META["focal_px"] / META["cam_t"][2]]  # depth in pixels
        if mask is None:
            mask = np.isfinite(gf.depth_layers(px, faces, (600, 400))[0])
        return mask, gf.fit(garment, own, faces, mask, self.pixels, self.faces, gap, _Unproject(META))

    def test_unproject_inverts_the_camera(self):
        q = _project(self.body, META)
        np.testing.assert_allclose(_Unproject(META)(q[:, :2], q[:, 2]), self.body, atol=1e-9)

    def test_depth_layers_match_a_solid(self):
        front, back = gf.depth_layers(self.pixels, self.faces, (600, 400))
        self.assertAlmostEqual(front[300, 200], 4.9, delta=.002)
        self.assertAlmostEqual(back[300, 200], 5.1, delta=.002)
        self.assertTrue(np.isnan(front[300, 20]))

    def test_leaning_garment_is_put_around_the_body(self):
        shirt, faces = tube(.16, .11, .5)
        leaning = shirt.copy()
        leaning[:, 2] += .6 * leaning[:, 1]     # Pixal3D's typical depth error
        mask, _ = self.fit(shirt, faces)
        own = _project(shirt, META)
        own[:, 2] = (5 - leaning[:, 2]) * 400
        _, (placed, keep, _, report) = self.fit(leaning * 1.7 + [3, -2, 1], faces, mask=mask, own=own)  # arbitrary units
        self.assertGreater(report["outline_iou"], .9)
        for z in (placed[:, 2].max(), -placed[:, 2].min()):
            self.assertAlmostEqual(z, .112, delta=.012)
        ring = placed[np.abs(placed[:, 1] - .15) < .02]
        self.assertAlmostEqual(ring[:, 2].mean(), 0, delta=.01)
        self.assertGreater(keep.mean(), .9)

    def test_thin_sheet_gets_a_front_and_a_back(self):
        sheet, faces = tube(.16, .004, .5)
        _, (placed, _, _, _) = self.fit(sheet, faces)
        self.assertGreater(placed[:, 2].max(), .095)
        self.assertLess(placed[:, 2].min(), -.095)

    def test_other_outline_is_rejected(self):
        shirt, faces = tube(.16, .11, .5)
        mask, _ = self.fit(shirt, faces)
        with self.assertRaisesRegex(ValueError, "outline"):
            self.fit(shirt * [1, 2, 1], faces, mask=mask)

    def test_mesh_is_seen_by_the_camera_pixal3d_assumed(self):
        """The bounding box of what was drawn does not say where the camera pointed; the picture's does."""
        picture = np.zeros((600, 400, 4), np.uint8)
        picture[200:400, 100:300, 3] = 255
        own = gf.in_picture(np.array([[0., 0, 0], [0, 0, .1], [.1, 0, 0], [0, .1, 0]]), picture)
        np.testing.assert_allclose(own[0, :2], [200, 300], atol=1.5)
        self.assertLess(own[1, 2], own[0, 2])       # towards the viewer
        self.assertGreater(own[2, 0], own[0, 0] + 5)  # right
        self.assertLess(own[3, 1], own[0, 1] - 5)     # up

    def test_clear_body_and_clearance(self):
        from scipy.spatial import cKDTree
        from ..rig.common import vertex_normals
        inside, faces = tube(.148, .098, .5)
        normals = vertex_normals(self.body, self.faces)
        group = gf.weld(inside)
        moved, _ = gf.clear_body(inside, faces, group, self.body, normals, cKDTree(self.body), .012)
        side = np.abs(moved[:, 1]) < .2
        self.assertGreater(((moved[side, 0] / .15) ** 2 + (moved[side, 2] / .10) ** 2).min(), 1.05)
        self.assertGreater(gf.clearance("tweed coat"), gf.clearance("trousers"))
        self.assertGreater(gf.clearance("trousers"), gf.clearance("leather shoes"))


class GarmentBackTest(unittest.TestCase):
    def setUp(self):
        self.shape = (600, 400)
        body, self.faces = tube(.15, .10, 1.2, 160, 140)
        self.pixels = _project(body, META)
        self.front = self.pixels[self.faces][:, :, 2].mean(1) < 5

    def pattern(self, seed):
        """Brightness that depends on the picture position only, so equal seeds make a copied back."""
        noise = np.random.default_rng(seed).uniform(60, 180, (60, 40))
        c = self.pixels[self.faces].mean(1)
        return noise[np.clip(c[:, 1] / 10, 0, 59).astype(int), np.clip(c[:, 0] / 10, 0, 39).astype(int)]

    def test_copied_back_is_recognised(self):
        same, other = self.pattern(0), self.pattern(1)
        self.assertGreater(gb.judge(self.pixels, self.faces, same, self.shape)[0], .8)
        self.assertLess(gb.judge(self.pixels, self.faces, np.where(self.front, same, other), self.shape)[0], gb.MAX_COPIED)

    def test_patchy_back_is_recognised(self):
        x = self.pixels[self.faces][:, :, 0].mean(1)
        patchy = np.where(self.front | (x > 200), 160., 10.)
        self.assertGreater(gb.judge(self.pixels, self.faces, patchy, self.shape)[1], gb.MAX_UNEVEN)
        self.assertLess(gb.judge(self.pixels, self.faces, np.full(len(self.faces), 90.), self.shape)[1], .1)

    def test_coat_gets_a_plain_back_unless_the_checks_are_asked_for(self):
        # A coat whose back passes every check, as Pixal3D's patchy one on a real photo did.
        x = self.pixels[self.faces][:, :, 0].mean(1)
        light = np.where(self.front, self.pattern(0), 90. + .1 * x)
        mask = np.zeros(self.shape, bool)
        mask[50:550, 120:280] = True
        layout = {"own": self.pixels, "xy": self.pixels[:, :2], "side": (self.pixels[:, 2] > 5).astype(float),
                  "on_body": mask, "metres": .0025, "middle": np.full(self.shape, 5.), "reach": np.full(self.shape, .1)}
        image = np.full((*self.shape, 3), 90, np.uint8)
        backs = {}
        with mock.patch.object(garments, "_face_luminance", return_value=light), \
                mock.patch.object(gb, "judge", return_value=(.11, .35)), \
                mock.patch.object(gb, "MAX_HOLE", 1.1):
            for plain in (False, True):
                backs[plain] = garments._new_back(None, self.faces, None, np.ones(len(self.faces), bool), layout, mask,
                                                  image, _Unproject(META), True, None, plain)
        self.assertIsNone(backs[False][0])
        self.assertEqual(backs[False][2]["back"], "pixal3d")
        self.assertIsNotNone(backs[True][0])
        self.assertEqual(backs[True][2]["back"], "plain cloth")

    def test_open_coat_is_closed_behind(self):
        on_body = np.zeros(self.shape, bool)
        on_body[50:550, 120:280] = True
        coat = on_body.copy()
        coat[:, 180:220] = False
        coat[400:] = False
        self.assertTrue(gb.region(coat, on_body, True)[60:390, 120:280].all())
        self.assertFalse(gb.region(coat, on_body, True)[410:].any())
        self.assertFalse(gb.region(coat, on_body, False)[60:390, 185:215].any())

    def test_panel_lies_behind_and_faces_away(self):
        cover = np.zeros(self.shape, bool)
        cover[200:400, 150:250] = True
        points, faces, xy = gb.panel(cover, cover, np.full(self.shape, 5.), np.full(self.shape, .1), _Unproject(META), .0025)
        a, b, c = points[faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        self.assertLess(normals[:, 2].sum(), 0)
        depth = _project(points, META)[:, 2]
        inner = np.abs(xy - [200, 300]).max(1) < 20
        np.testing.assert_allclose(depth[inner], 5.1, atol=1e-6)
        self.assertLess(depth.min(), 5.03)

    def test_smooth_rim_moves_only_the_edge(self):
        n = 12
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        points = np.column_stack([x.ravel(), y.ravel(), np.zeros(n * n)]).astype(float)
        points[: n: 2, 1] -= .8
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        faces = np.concatenate([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)])
        out = gb.smooth_rim(points, faces, np.arange(n * n), 12)
        inside = (points[:, :2] > 0).all(1) & (points[:, :2] < n - 1).all(1)
        np.testing.assert_array_equal(out[inside], points[inside])
        self.assertLess(np.ptp(out[2:n - 2, 1]), .45)

    def test_cloth_between_arm_and_side_is_cut(self):
        side, f = tube(.12, .10, 1.2, 60, 60)
        arm = side * [.35, 1, .4] + [.17, 0, 0]          # 8 mm from the side
        body, faces = np.concatenate([side, arm]), np.concatenate([f, f + len(side)])
        bridge = np.array([[.118, 0, 0], [.130, 0, 0], [.118, .01, 0]])
        sleeve = np.array([[.210, 0, 0], [.212, .012, 0], [.209, 0, .012]])
        points = np.concatenate([bridge, sleeve])
        from scipy.spatial import cKDTree
        near = cKDTree(body).query(points)[1]
        self.assertEqual(gf.bridges(near, np.array([[0, 1, 2], [3, 4, 5]]), points, body, faces).tolist(), [True, False])

    def test_ragged_edge_is_straightened(self):
        n = 30
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        points = np.column_stack([x.ravel(), y.ravel(), np.zeros(n * n)]).astype(float)
        points[: n, 1] -= .6 * (np.arange(n) % 2)          # sawtooth along one side
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        faces = np.concatenate([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)])
        out = gb.even_rim(points, faces, np.arange(n * n))
        self.assertLess(np.ptp(out[10:n - 10, 1]), .1)          # away from the corners, which round off
        inner = (points[:, :2] > 4).all(1) & (points[:, :2] < n - 5).all(1)
        np.testing.assert_array_equal(out[inner], points[inner])

    def test_folded_spot_is_relaxed(self):
        n = 9
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        points = np.column_stack([x.ravel(), y.ravel(), np.zeros(n * n)]).astype(float)
        points[4 * n + 4] = [6.5, 4, 1]                         # one vertex pushed past its neighbours
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        faces = np.concatenate([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)])
        out = gb.unfold(points, faces, np.arange(n * n))
        normals = np.cross(out[faces[:, 1]] - out[faces[:, 0]], out[faces[:, 2]] - out[faces[:, 0]])
        self.assertTrue((normals[:, 2] > 0).all())
        np.testing.assert_array_equal(out[0], points[0])

    def test_teeth_are_removed(self):
        strip = [[0, 1, 4], [1, 5, 4], [1, 2, 5], [2, 6, 5], [2, 3, 6], [3, 7, 6]]
        faces = np.array(strip + [[5, 4, 8]])                   # one triangle sticking out
        self.assertFalse(gb.ears(faces, np.arange(9), rounds=1)[-1])

    def test_specks_are_dropped(self):
        faces = np.array([[0, i, i + 1] for i in range(1, 300)] + [[400, 401, 402]])
        keep = gb.main_pieces(faces, np.arange(403))
        self.assertTrue(keep[:-1].all())
        self.assertFalse(keep[-1])


class HangingClothTest(unittest.TestCase):
    def test_cloth_hangs_straight_below_what_sticks_out(self):
        back = np.full((400, 200), np.nan)
        back[50:350, 60:140] = 5.1
        back[100:140, 60:140] = 5.2
        out = gf.hang(back, .0025)
        self.assertGreater(out[250, 100], 5.15)      # 11 cm of drop at a slope of .12 loses 3 cm
        self.assertLess(out[340, 100], out[200, 100])
        self.assertTrue((out[160:340, 70:130] >= back[160:340, 70:130]).all())

    def test_cloth_between_the_legs_follows_both(self):
        y = np.linspace(-.5, .5, 30)
        legs = np.concatenate([np.column_stack([np.full(30, x), y, np.zeros(30)]) for x in (-.1, .1)])
        left = np.repeat([1., 0.], 30)
        joints = np.repeat([[1, 0, 0, 0], [2, 0, 0, 0]], 30, axis=0)
        weights = np.tile([1., 0, 0, 0], (60, 1))
        points = np.array([[-.12, 0, 0], [0, 0, 0], [.12, 0, 0]])
        near = np.array([14, 14, 44])
        j, w = gf.share_legs(points, legs, near, left, 1 - left, joints, weights)
        share = lambda i, joint: w[i][j[i] == joint].sum()
        self.assertGreater(share(0, 1), .95)
        self.assertAlmostEqual(share(1, 1), .5, delta=.02)
        self.assertGreater(share(2, 2), .95)
        np.testing.assert_allclose(w.sum(1), 1)

    def test_exposed_body_is_measured(self):
        body, faces = tube(.15, .10, 1.2)
        shirt, shirt_faces = tube(.17, .12, 1.2)
        claimed = np.abs(body[:, 1]) < .4
        centre = shirt[shirt_faces].mean(1)
        self.assertLess(gf.exposed(body, faces, claimed, shirt, shirt_faces), .05)
        half = gf.exposed(body, faces, claimed, shirt, shirt_faces[centre[:, 2] > 0])
        self.assertAlmostEqual(half, .5, delta=.12)

    def test_closed_patch_fills_slits_but_not_the_rest(self):
        body, faces = tube(.15, .10, 1.2)
        y = body[:, 1]
        covered = (np.abs(y) < .3) & (np.abs(y) > .025)
        patch = gf.closed_patch(body, faces, covered)
        self.assertTrue(patch[np.abs(y) < .3].all())
        self.assertFalse(patch[np.abs(y) > .38].any())

    def test_collar_covers_shoulders_only(self):
        cover = np.zeros((300, 200), bool)
        cover[100:250, 40:160] = True
        shoulders = np.zeros_like(cover)
        shoulders[80:290, 50:150] = True
        out = gb.raise_collar(cover, shoulders, .0025)
        self.assertTrue(out[80:100, 50:150].all())
        self.assertFalse(out[:80].any())
        self.assertFalse(out[250:].any())


class TrouserTest(unittest.TestCase):
    NAMES = ["hips", "left_leg", "right_leg", "left_foot", "right_foot", "head"]

    def body(self):
        """Two legs, one 25 cm in front of the other, on small feet."""
        parts, faces, joints = [], [], []
        for x, z, j in ((-.07, .125, 1), (.07, -.125, 2)):
            v, f = tube(.06, .06, 1.0, 32, 60)
            v, f = v[:-2], f[(f < len(v) - 2).all(1)]        # open ends
            faces.append(f + sum(map(len, parts)))
            joints.append(np.where(v[:, 1] < -.44, j + 2, np.where(v[:, 1] > .42, 0, j)))
            parts.append(v + [x, 0, z])
        joints = np.concatenate(joints)
        return (np.concatenate(parts), np.concatenate(faces),
                np.column_stack([joints, np.zeros((len(joints), 3), int)]), np.tile([1., 0, 0, 0], (len(joints), 1)))

    def test_joint_names_of_all_body_models(self):
        cases = {"gnm_left_leg": "left_leg", "gnm_right_knee_twist_1": "right_leg", "gnm_left_foot": "foot",
                 "mhr_l_upleg": "left_leg", "mhr_r_lowleg_twist1_proc": "right_leg", "mhr_l_ball": "foot",
                 "mhr_r_uparm": "arm", "mhr_l_index1": "arm", "LeftShin": "left_leg", "RightForeArm": "arm",
                 "RightToeBase": "foot", "gnm_hips": "hips", "mhr_c_neck": "head"}
        names = list(cases)
        joints = np.column_stack([np.arange(len(names)), np.zeros((len(names), 3), int)])
        limbs = gs.Limbs.from_names(names, joints, np.tile([1., 0, 0, 0], (len(names), 1)))
        for i, (name, want) in enumerate(cases.items()):
            got = {k for k in ("left_leg", "right_leg", "foot", "arm", "hips", "head") if getattr(limbs, k)[i] > .5}
            self.assertEqual(got, {want}, name)

    def test_legs_stay_apart_and_closed(self):
        v, f, j, w = self.body()
        project = lambda p: _project(p, META)
        mask = np.isfinite(gf.depth_layers(project(v), f, (600, 400))[0])
        mask[:, 226:232] = False        # something in front, such as a sword, cuts the cloth in two
        image = np.full((600, 400, 4), 120, np.uint8)
        parts, report = gs.build(v, f, j, w, gs.Limbs.from_names(self.NAMES, j, w), mask, image, project, .0025, .012)
        cloth = np.concatenate([p[1] for p in parts])
        faces = np.concatenate([p[4] + i * len(parts[0][1]) for i, p in enumerate(parts)])
        used = cloth[np.unique(faces)]
        # Every point lies close to one of the legs: no sheet joins them.
        reach = np.minimum(*(np.hypot(used[:, 0] - x, used[:, 2] - z) for x, z in ((-.07, .125), (.07, -.125))))
        self.assertLess(reach.max(), .06 + .012 + gs.MAX_LOOSE + .01)
        self.assertGreater(reach.min(), .055)
        self.assertLess(used[:, 1].min(), -.40)
        claimed = (np.abs(v[:, 1]) < .35)
        self.assertLess(gf.exposed(v, f, claimed, cloth, faces), .02)
        self.assertGreater(report["outline_covered"], .9)
        np.testing.assert_allclose(parts[0][6].sum(1), 1, atol=1e-6)

    def test_trousers_end_under_the_coat(self):
        coat = np.zeros((200, 60), bool)
        coat[20:100, 10:30] = True
        coat[20:140, 30:50] = True          # a hem that is lower on one side
        coat[60:80, 15:20] = False          # a hole in the mask is still coat
        left = gs.below_coat(coat, .0025)
        self.assertFalse(left[70, 17])
        self.assertFalse(left[94, 15])
        self.assertTrue(left[100, 15])
        self.assertFalse(left[100, 40])
        self.assertTrue(left[:, 5].all())

    def test_hidden_hands_are_skin_and_slits_are_cloth(self):
        from .assemble import _clothed_colours
        names = ["hips", "head", "l_hand", "r_hand"]
        parts = [ball((0, 0, 0), .2), ball((0, .5, 0), .12), ball((.4, 0, 0), .06), ball((-.4, 0, 0), .06)]
        v = np.concatenate([p[0] for p in parts])
        f = np.concatenate([p[1] + sum(len(q[0]) for q in parts[:i]) for i, p in enumerate(parts)])
        owner = np.repeat(np.arange(4), [len(p[0]) for p in parts])
        j = np.zeros((len(v), 4), np.uint16)
        j[:, 0] = owner
        w = np.zeros((len(v), 4))
        w[:, 0] = 1
        pixels = _project(v, META)
        image = np.zeros((600, 400, 4), np.uint8)
        cloth = np.isfinite(gf.depth_layers(pixels, parts[0][1], (600, 400))[0])
        for i, value in ((0, 60), (1, 200), (2, 180)):      # the right hand is not in the picture
            shape = np.isfinite(gf.depth_layers(pixels, f[(owner[f] == i).all(1)], (600, 400))[0])
            image[shape] = (value, value, value, 255)
        under = (owner == 0) | (owner == 3), np.full((len(v), 3), 60.), cloth
        colours, (visible, covered, darkest), report = _clothed_colours(
            np.zeros((len(v), 3), np.float32), under, v, f, j, w, names, image, META, True)
        self.assertEqual(report, {"left": "same hand", "right": "other hand"})
        np.testing.assert_allclose(colours[owner == 3], 180, atol=1)
        np.testing.assert_allclose(colours[owner == 0], 60, atol=1)
        self.assertTrue(covered[(owner[f] == 0).all(1)].all())
        self.assertFalse(covered[(owner[f] == 3).all(1)].any())
        self.assertGreater(darkest[(owner[f] == 3).all(1)].min(), 60)
        self.assertLess(visible.mean(), .8)

    def test_rim_is_the_covered_edge(self):
        from .assemble import _rim_faces
        n = 20                                                  # a strip, covered on its right half
        faces = np.array([[i, i + 1, i + 2] for i in range(n)])
        covered = np.arange(n) >= 10
        rim = _rim_faces(faces, covered)
        self.assertTrue(rim[10:12].all())
        self.assertFalse(rim[:10].any())
        self.assertFalse(rim[15:].any())

    def test_only_legged_garments_use_it(self):
        self.assertTrue(gs.is_legged("dark wool trousers"))
        self.assertFalse(gs.is_legged("skirt"))
        self.assertFalse(gs.is_legged(""))


if __name__ == "__main__":
    unittest.main()
