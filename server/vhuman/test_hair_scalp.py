"""Scalp strands on a made-up spherical head; nothing comes from a MetaHuman asset."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.vhuman.hair import scalp, strands

R = .09


def sphere(radius=R, rows=60, columns=80):
    el = np.linspace(-np.pi/2, np.pi/2, rows); az = np.linspace(-np.pi, np.pi, columns, endpoint=False)
    e, a = np.meshgrid(el, az, indexing='ij')
    v = radius*np.stack([np.cos(e)*np.sin(a), np.sin(e), np.cos(e)*np.cos(a)], -1).reshape(-1, 3)
    i = (np.arange(rows-1)[:, None]*columns+np.arange(columns)).ravel(); j = (np.arange(rows-1)[:, None]*columns+(np.arange(columns)+1) % columns).ravel()
    t = np.concatenate([np.stack([i, j, j+columns], 1), np.stack([i, j+columns, i+columns], 1)])
    area = np.linalg.norm(np.cross(v[t[:, 1]]-v[t[:, 0]], v[t[:, 2]]-v[t[:, 0]]), axis=1)
    return v, t[area > 1e-12]


def cap(thick=.02):
    """Outer surface of a hair cap over the upper part of the sphere."""
    v, t = sphere(R+thick); p = scalp.surface_samples(v, t, 60000)[0]
    return p[(p[:, 1] > -.02) & ~((p[:, 2] > .05) & (p[:, 1] < .05))]


class Frame:
    centre = np.zeros(3); ears = np.zeros(3); level = np.eye(3)


class ScalpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.t = sphere()
        cls.made, cls.report = scalp.from_shape(cls.v, cls.t, Frame(), cap(), length=.05, count=300)

    def test_strands_stay_outside_the_skin_and_inside_the_shape(self):
        radius = np.linalg.norm(self.made, axis=-1)
        self.assertGreater(radius.min(), R-.003)
        self.assertLess(radius[:, 1:].max(), R+.035)

    def test_length_limits_the_strands(self):
        length = strands.lengths(self.made)
        self.assertLessEqual(length.max(), .05+1e-6)
        self.assertGreater(np.median(length), .025)
        self.assertEqual(self.made.shape, (300, scalp.POINTS, 3))
        self.assertFalse(self.report['length_estimated'])

    def test_hidden_back_of_the_head_gets_hair(self):
        self.assertGreater((self.made[:, 0, 2] < -.04).sum(), 30)

    def test_strands_bind_to_the_head_and_follow_it(self):
        bound = strands.bind(self.made, self.v, self.t, kind='scalp')
        np.testing.assert_allclose(strands.pose(bound, self.v+[.1, 0, 0]), self.made+[.1, 0, 0], atol=1e-6)

    def test_length_model_recovers_a_known_law(self):
        rng = np.random.default_rng(0)
        rows = [dict(h50=a, h90=b, drop=c, length=2*a**.2*b**.3*c**.5) for a, b, c in rng.uniform(.01, .2, (12, 3))]
        model = scalp.fit_length(rows)
        self.assertAlmostEqual(scalp.estimate_length(rows[0], model), float(np.clip(rows[0]['length'], *scalp.LENGTH_RANGE)), places=6)
        with self.assertRaises(ValueError):
            scalp.estimate_length(rows[0], dict(model, features=['h50']))
        with self.assertRaises(ValueError):
            scalp.fit_length(rows[:3])

    def test_a_parting_is_refused_for_long_hair(self):
        with self.assertRaisesRegex(ValueError, 'short hair'):
            scalp.from_shape(self.v, self.t, Frame(), cap(), length=scalp.PART_LONGEST+.01, count=10, part='left')

    def test_a_length_or_a_model_is_needed(self):
        with self.assertRaises(ValueError):
            scalp.from_shape(self.v, self.t, Frame(), cap(), count=10)


class RootAreaTest(unittest.TestCase):
    def test_the_photo_decides_where_it_shows_the_scalp(self):
        class Plane:                       # a flat scalp of three samples
            q = np.array([[0., 0, 0], [.02, 0, 0], [.04, 0, 0]]); n = np.tile([0., 1, 0], (3, 1))
            out = np.zeros((2, 2, 2)); inside = np.zeros((2, 2, 2), bool)
            def centres(self): return np.tile([0., 0, 0], (8, 1))
            def at(self, p): return (np.zeros(len(p), int),)*3
        shown = np.array([True, True, False]); hair = np.array([True, False, False])
        _, allowed = scalp.root_area(Plane(), np.zeros((2, 2, 2), bool), np.ones(3, bool), shown, hair, np.array([[1., 0, 0]]))
        self.assertEqual(allowed.tolist(), [True, False, True])

        far = Plane(); far.q = np.array([[0., 0, 0], [.01, 0, 0], [.2, 0, 0]])      # the third sample is a shoulder
        prior = np.array([True, False, False])
        _, allowed = scalp.root_area(far, np.ones((2, 2, 2), bool), prior, np.ones(3, bool), np.ones(3, bool), np.array([[1., 0, 0]]))
        self.assertEqual(allowed.tolist(), [True, True, False])


class MirrorTest(unittest.TestCase):
    def test_hidden_skin_takes_the_other_side(self):
        local = np.array([[.07, 0, 0], [-.07, 0, 0], [0, .1, -.1]])
        shown, hair = scalp.mirrored(local, np.array([True, False, False]), np.array([True, False, False]))
        self.assertEqual(shown.tolist(), [True, True, False])
        self.assertEqual(hair.tolist(), [True, True, False])


class CombedTest(unittest.TestCase):
    def test_parted_hair_runs_away_from_the_parting(self):
        points = np.array([[0., .1, 0.], [.05, .1, 0.], [.08, 0., 0.]])
        normals = np.array([[0., 1., 0.], [0., 1., 0.], [1., 0., 0.]])
        flow = scalp.combed(points, normals, scalp.PARTS['left'], 0.)
        self.assertLess(flow[0, 0], 0)                     # over the top, toward the person's right
        self.assertGreater(flow[1, 0], 0)                  # beyond the parting it falls to the left
        self.assertTrue(flow[2, 1] < 0 and flow[2, 2] < 0)  # the side is combed down and back
        np.testing.assert_allclose((flow*normals).sum(1), 0, atol=1e-9)

    def test_top_hair_at_the_parting_runs_back(self):
        points = np.array([[scalp.PART_AT, .1, 0.], [scalp.PART_AT+3*scalp.BRIDGE, .1, 0.]])
        flow = scalp.combed(points, np.array([[0., 1., 0.]]*2), scalp.PARTS['left'], 0.)
        self.assertLess(flow[0, 2], -.9)                   # at the parting it covers the gap going back
        self.assertGreater(flow[1, 0], abs(flow[1, 2]))    # well beyond it, it still falls to the side


class InputsTest(unittest.TestCase):
    def test_missing_inputs_are_made_once(self):
        calls = []
        make = lambda what: lambda source, out: (calls.append(what), out.write_bytes(what.encode()))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder); (folder/'portrait.png').write_bytes(b'face')
            run = lambda **kw: scalp.inputs(folder, folder/'work', matte=make('cutout'), reconstruct=make('mesh'), **kw)
            mesh, cutout = run()
            self.assertEqual((mesh, cutout), run())
            self.assertEqual(calls, ['cutout', 'mesh'])
            (folder/'portrait.png').write_bytes(b'another face')
            self.assertNotEqual(cutout, run()[1])                    # a changed portrait is cut out again
            with self.assertRaises(ValueError):
                run(mesh=mesh)

    def test_a_failed_step_leaves_nothing_to_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder); (folder/'portrait.png').write_bytes(b'face')
            with self.assertRaisesRegex(RuntimeError, 'nothing was written'):
                scalp.inputs(folder, folder/'work', matte=lambda source, out: None)
            self.assertEqual(list((folder/'work').iterdir()), [])


class NapeTest(unittest.TestCase):
    def test_hair_thins_and_shortens_towards_the_lower_edge(self):
        share, length = scalp.nape_taper(np.array([scalp.NAPE, scalp.NAPE+.015, .05]))
        self.assertTrue((np.diff(share) > 0).all() and (np.diff(length) > 0).all())
        self.assertEqual((share[-1], length[-1]), (1., 1.))
        self.assertGreater(share[0], 0)


class ColourTest(unittest.TestCase):
    def test_dark_and_light_hairs_stay_mixed_and_the_gain_scales_them(self):
        import json
        from PIL import Image
        from server.vhuman.hair import face
        size = 256
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            photo = np.where((np.indices((size, size)).sum(0) % 2)[..., None], 160, 40).astype(np.uint8).repeat(3, -1)
            Image.fromarray(photo).save(folder/'view_0.png')
            Image.fromarray(np.full((size, size, 3), 255, np.uint8)).save(folder/'learned_hair_0.png')
            camera = dict(focal=600, cx=size/2, cy=size/2, origin=[0, 0, 1], rotation=np.eye(3).tolist())
            (folder/'manifest.json').write_text(json.dumps(dict(geometry=dict(fitted_cameras=[camera]))))
            roots = np.random.default_rng(0).uniform(-.05, .05, (300, 3))
            points = roots[:, None]+np.linspace(0, .01, 5)[None, :, None]
            made = type('S', (), dict(observed=np.arange(300) < 200, __len__=lambda self: 300))()
            pose = strands.pose; strands.pose = lambda s, full: points
            try:
                one, two = (face._scalp_colours(folder, made, roots, gain) for gain in (1., 2.))
            finally:
                strands.pose = pose
        values = np.unique(one.round(3))
        self.assertEqual(len(values), 2)                               # both hair shades survive, nothing in between
        np.testing.assert_allclose(two, np.minimum(one*2, .8))


class StrayRootTest(unittest.TestCase):
    def test_a_few_roots_apart_are_dropped_and_a_patch_is_kept(self):
        grid = lambda x, n: np.stack(np.meshgrid(np.arange(n)*.002+x, np.arange(n)*.002, [0.]), -1).reshape(-1, 3)
        roots = np.concatenate([grid(0, 10), grid(.05, 3), grid(.1, 2)])       # 100 roots, a patch of 9, a stray 4
        keep = scalp.joined(roots)
        self.assertEqual((keep[:109].all(), keep[109:].any()), (True, False))


class CoverTest(unittest.TestCase):
    def test_short_strands_get_more_hairs_and_a_parting_ends_at_the_back(self):
        from server.vhuman.hair import face
        lengths = np.array([.01, .02, .025, .05])
        made = type('S', (), {})()
        pose = strands.pose; strands.pose = lambda s, full: np.linspace(0, 1, 5)[None, :, None]*lengths[:, None, None]*np.array([0., 1., 0.])
        try:
            counts = face.cover(made, None)
        finally:
            strands.pose = pose
        self.assertEqual(counts.tolist(), [16, 10, 8, 8])
        behind = np.array([[0., .6, -.8]]*2); points = np.array([[.05, 0, 0], [-.05, 0, 0]])
        flow = scalp.combed(points, behind, 1., 0.)
        np.testing.assert_allclose(flow[0], flow[1], atol=1e-9)      # both sides of the line lie the same way


if __name__ == '__main__':
    unittest.main()
