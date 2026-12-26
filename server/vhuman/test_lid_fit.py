import unittest

import numpy as np

from server.vhuman.reconstruction import lid_fit as lf
from server.vhuman.reconstruction.reference import Camera

CENTRE = np.array([.032, 0., 0.]); CAMERA = Camera(3000., 512., 512., np.array([0., 0., 2.]), np.eye(3))


def head(low=-.003, high=.003):
    """A sheet of skin over an eyeball, with an almond-shaped hole."""
    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 80, endpoint=False), np.linspace(0, 1, 30)); s = np.sin(u); h = np.where(s > 0, high, -low); x = .012*np.cos(u)*(1+1.6*v); y = s*(h*np.abs(s)**.5+v*.022)
    z = np.sqrt(np.maximum(.0155**2-x**2-y**2, 0)); p = np.stack([x, y, z], -1).reshape(-1, 3)+CENTRE; i = np.arange(80); f = [np.stack([a*80+i, a*80+(i+1) % 80, (a+1)*80+i], -1) for a in range(29)]+[np.stack([a*80+(i+1) % 80, (a+1)*80+(i+1) % 80, (a+1)*80+i], -1) for a in range(29)]
    return p, np.concatenate(f)


class LidFitTest(unittest.TestCase):
    def test_lids_reach_the_traced_line(self):
        """Wider, narrower and shifted openings; the rest of the face and the distance to the eyeball stay."""
        points, faces = head(); skin = np.ones(len(points), bool)
        for low, high in ((-.005, .005), (-.0015, .002), (-.002, .0055)):
            goal, _ = head(low, high); corner = lambda i: CAMERA.project(goal[None, i])[0][0]; box = lf.box_of(np.stack([corner(0), corner(40)]), .4); target = lf.opening(goal, faces, CAMERA, box); got, report = lf.fit_eye(points, faces, skin, CENTRE, CAMERA, target, box)
            self.assertTrue(report['accepted']); self.assertGreater(report['after'], .93, report); self.assertEqual(report['flipped'], 0); edge = np.linalg.norm(points-points[:80].mean(0), axis=1) > .035
            np.testing.assert_array_equal(got[edge], points[edge]); front = points[:80]; np.testing.assert_allclose(np.linalg.norm(got[:80]-CENTRE, axis=1), np.linalg.norm(front-CENTRE, axis=1), atol=5e-4)

    def test_same_opening_moves_nothing(self):
        points, faces = head(); box = lf.box_of(CAMERA.project(points[[0, 40]])[0], .4); target = lf.opening(points, faces, CAMERA, box); got, _ = lf.fit_eye(points, faces, np.ones(len(points), bool), CENTRE, CAMERA, target, box)
        self.assertLess(np.abs(got-points).max(), 2e-4)

    def test_zero_shift_keeps_the_points(self):
        points, _ = head(); np.testing.assert_allclose(lf.slide(points, CENTRE, CAMERA, np.zeros((len(points), 2))), points, atol=1e-9)

    def test_outline_comes_back_to_its_place(self):
        """Crop, network and way back, for both eyes. The stand-in network returns the tracker's opening that it was given."""
        import tempfile
        from unittest import mock
        import torch
        from server.vhuman.reconstruction import lid_line

        class Echo(torch.nn.Module):
            def forward(self, x):
                return x[:, 3]*4
        a = np.arange(9)/8; upper = np.stack([a*60, -14*np.sin(np.pi*a)], -1); lower = np.stack([a[7:0:-1]*60, 9*np.sin(np.pi*a[7:0:-1])], -1); ring = np.concatenate([upper, lower]); rings = dict(right=ring+[90., 120.], left=ring*[-1, 1]+[300., 118.]); photo = np.random.default_rng(0).integers(0, 255, (256, 400, 3), np.uint8)
        with tempfile.NamedTemporaryFile(suffix='.pt') as f, mock.patch.object(lid_line, 'network', Echo):
            torch.save({}, f.name); got = lid_line.openings(photo, rings, f.name)
        for side, (mask, box, how) in got.items():
            self.assertEqual(how['source'], 'network'); self.assertGreater(lf.overlap(mask, lf.fill(rings[side], box)), .93, side)
        self.assertEqual(lid_line.openings(photo, rings)['left'][2]['source'], 'tracker')

    def test_smooth_line_drops_a_notch(self):
        from server.vhuman.reconstruction.lid_line import smooth
        y, x = np.mgrid[:240, :480]; u = (x-60)/360; clean = (u > 0) & (u < 1) & (y > 120-80*np.sin(np.pi*np.clip(u, 0, 1))) & (y < 120+50*np.sin(np.pi*np.clip(u, 0, 1))); ring = np.zeros((16, 2)); ring[8] = [360, 0]
        self.assertGreater(lf.overlap(smooth(clean, ring), clean), .95); cut = clean.copy(); cut[125:, 200:216] = False
        self.assertGreater(lf.overlap(smooth(cut, ring), clean), .94)

    def test_head_keeps_its_neutral_shape_and_its_eyeballs(self):
        """Blinks start from the neutral head, eyeballs hang on the skin around them: neither may follow the lids."""
        from unittest import mock
        from server.vhuman.reconstruction import lid_line
        from server.vhuman.reconstruction.offline_assets import follow_eye_sockets
        points, faces = head(); goal, _ = head(-.005, .005); n = len(points); mirror = np.array([-1, 1, 1]); full = np.concatenate([points, points*mirror]).astype(np.float32); faces = np.concatenate([faces, faces+n]); neutral = full.copy(); kept = neutral.copy()
        joints = np.array([[0., 0, 0], [0, 0, 0], CENTRE, CENTRE*mirror]); traced = {}
        for side, m in (('left', np.ones(3)), ('right', mirror)):
            box = lf.box_of(CAMERA.project((goal*m)[[0, 40]])[0], .4); traced[side] = lf.opening(goal*m, faces[:len(faces)//2], CAMERA, box), box, {}
        with mock.patch('server.vhuman.agentic.eye_bench.rings_of', return_value={}), mock.patch.object(lid_line, 'openings', return_value=traced):
            new, report = lf.fit_head(full, neutral, joints, faces, np.arange(2*n), CAMERA, None)
        self.assertTrue(report['applied']); self.assertTrue(all(e['after'] > .93 for e in report['eyes'].values()), report); np.testing.assert_array_equal(neutral, kept); self.assertEqual(new.dtype, full.dtype)
        np.testing.assert_allclose(follow_eye_sockets(joints, neutral, new-(new-full))[0], follow_eye_sockets(joints, neutral, full)[0], atol=1e-6)

    def test_lid_does_not_slide_along_its_line(self):
        """The traced opening reaches further to the nose than the head's: the middle of the lid must not wander there round by round."""
        points, faces = head(); goal = points.copy(); goal[:, 0] = np.where(points[:, 0] < CENTRE[0], CENTRE[0]+(points[:, 0]-CENTRE[0])*1.35, points[:, 0]); goal[:, 2] = np.sqrt(np.maximum(.0155**2-(goal[:, 0]-CENTRE[0])**2-goal[:, 1]**2, 0))
        box = lf.box_of(CAMERA.project(goal[[0, 40]])[0], .4); target = lf.opening(goal, faces, CAMERA, box); got, report = lf.fit_eye(points, faces, np.ones(len(points), bool), CENTRE, CAMERA, target, box); middle = np.r_[15:26, 55:66]
        self.assertLess(np.abs(got-points)[middle, 0].max(), .0015, report)

    def test_lining_follows_the_lid(self):
        """The skin inside the lids is joined to their edge: it must neither stay behind nor cover the opened eye."""
        points, faces = head(); n = len(points); inner = CENTRE+(points[:80]-CENTRE)*.93; i = np.arange(80); more = np.concatenate([np.stack([i, (i+1) % 80, n+i], -1), np.stack([(i+1) % 80, n+(i+1) % 80, n+i], -1)]); both = np.concatenate([points, inner]); outer = np.arange(n+80) < n
        goal, _ = head(-.005, .005); box = lf.box_of(CAMERA.project(goal[[0, 40]])[0], .4); target = lf.opening(goal, faces, CAMERA, box); got, report = lf.fit_eye(both, np.concatenate([faces, more]), outer, CENTRE, CAMERA, target, box, lining=~outer)
        self.assertGreater(report['after'], .9, report); before, after = (np.linalg.norm(p[:80]-p[n:], axis=1) for p in (both, got)); self.assertLess(np.abs(after-before).max(), .0012)

    def test_pipeline_reads_its_switches(self):
        """An import inside run() would make the module's name unusable in the lines before it, where the lid switch is read."""
        from server.vhuman.reconstruction import pipeline
        code = pipeline.run.__code__; self.assertEqual({'os', 'json', 'np', 'Image', 'Path'} & set(code.co_varnames+code.co_cellvars), set())


if __name__ == '__main__':
    unittest.main()
