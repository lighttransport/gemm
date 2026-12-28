"""Strand hair: reading a groom asset, the bound format, growing a brow. Everything here is made up; nothing comes from a MetaHuman asset."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.vhuman.hair import beard, face, groom_asset, lash, measure, strands
from server.vhuman.hair.grow import brow, patch, taper


def text(name):
    return struct.pack('<i', len(name)+1)+name.encode()+b'\0'


def array(name, kind, values):
    v = np.asarray(values); v = v.reshape(len(v), -1); size = v.dtype.itemsize*v.shape[1]
    return text(name)+struct.pack('<7i', kind, 1, len(v), 1, 1, size, len(v))+v.tobytes()+bytes(size+4)


def description(points, counts, guides):
    """The bytes Unreal writes for a groom: point arrays, then strand arrays, the last one of names."""
    p = np.asarray(points, '<f4'); c = np.asarray(counts, '<i4')
    return (struct.pack('<2i', len(p), len(c))+struct.pack('<2i', len(p), 2)+array('position', 1, p)+array('groom_width', 3, np.full(len(p), .007, '<f4'))
            + struct.pack('<2i', len(c), 3)+array('vertexcount', 4, c)+array('groom_guide', 4, np.asarray(guides, '<i4'))+text('groom_basis_type')+struct.pack('<5i', 6, 1, len(c), 1, 1))


def stored(raw):
    """An uncompressed block as in a .uasset."""
    return groom_asset.MAGIC+bytes(4)+bytes([0, 0, 0, 18])+struct.pack('>IQQ', 1, len(raw), len(raw))+bytes(groom_asset.HEADER-32)+raw


def dome(n=60, reach=.05, bulge=6.):
    """A gently curved piece of skin that faces +z."""
    x, y = np.meshgrid(np.linspace(-reach, reach, n), np.linspace(-reach, reach, n)); v = np.stack([x, y, -bulge*(x*x+y*y)], -1).reshape(-1, 3)
    a = (np.arange(n-1)[:, None]*n+np.arange(n-1)).ravel(); return v, np.concatenate([np.stack([a, a+1, a+n+1], 1), np.stack([a, a+n+1, a+n], 1)])


def eyes(n=121, reach=.06):
    """A flat face with two almond holes where the eyes are."""
    x, y = np.meshgrid(np.linspace(-reach, reach, n), np.linspace(-reach/2, reach/2, n)); v = np.stack([x, y, np.zeros_like(x)], -1).reshape(-1, 3)
    a = (np.arange(n-1)[:, None]*n+np.arange(n-1)).ravel(); t = np.concatenate([np.stack([a, a+1, a+n+1], 1), np.stack([a, a+n+1, a+n], 1)])
    c = v[t].mean(1); hole = ((np.abs(c[:, 0])-.032)/.012)**2+(c[:, 1]/.005)**2 < 1
    return v, t[~hole]


class LashTest(unittest.TestCase):
    def test_lashes_line_the_openings_and_follow_a_blink(self):
        v, t = eyes(); v[:, 2] = .9*v[:, 1]; out = lash.lashes(v, t); q = strands.pose(out, v)
        self.assertEqual(len(out), 2*(120+70)); self.assertFalse(out.observed.any())
        root, tip = q[:, 0], q[:, -1]
        self.assertLess(float(np.abs(root[:, 1]).max()), .0065); self.assertTrue((tip[:, 2] > root[:, 2]).all())          # on the lid edge, pointing out of the face
        upper = root[:, 1] > 0
        self.assertGreater(float(np.median((tip-root)[upper, 1])), 0); self.assertLess(float(np.median((tip-root)[~upper, 1])), 0)
        self.assertLess(float(np.abs(tip-root)[:, 0].max()), .007)         # clumps are neighbours: no tip is dragged along the lid
        lid = lash.openings(v, t)[1, 'upper']; shut = v.copy(); shut[lid, 1] -= .004
        moved = strands.pose(out, shut)[:, 0, 1]-root[:, 1]; left = upper & (root[:, 0] > 0)
        self.assertLess(float(moved[left].mean()), -.002); self.assertLess(float(np.abs(moved[root[:, 0] < 0]).max()), 1e-6)

    def test_lashes_stay_off_the_eye_and_the_lid(self):
        v, t = eyes(); over = np.clip(np.abs(v[:, 0])-.032, 0, None); v[:, 1] -= .7*over; v[:, 2] = .9*v[:, 1]           # lids sloping down to the outer corners
        balls = [(np.array([x, 0, -.0125]), .012) for x in (.032, -.032)]; q = strands.pose(lash.lashes(v, t, eyes=balls), v)
        upper = lash.lashes(v, t).local[..., 0].shape[0]; self.assertEqual(len(q), upper)
        for k in range(4):              # upper, lower of each eye, in the order they are made
            start = sum((120, 70)[j % 2] for j in range(k)); part = q[start:start+(120, 70)[k % 2]]; rise = part[:, -1, 1]-part[:, 0, 1]
            self.assertTrue((rise > 0).all() if k % 2 == 0 else (rise < 0).all(), (k, rise.min(), rise.max()))
        self.assertGreater(float(strands.height(q[:, 1:], v, t).min()), -2e-4)
        for c, r in balls:
            self.assertGreater(float(np.linalg.norm(q[:, 1:]-c, axis=-1).min()), r)

    def test_blink_turns_every_upper_lash_down(self):
        v, t = eyes(); s = lash.lashes(v, t); rings = lash.openings(v, t); shut = v.copy()
        for side in (1, -1):
            lid = rings[side, 'upper']; shut[lid, 1] -= .006*np.sin(np.linspace(0, np.pi, len(lid)))
        q0, q = strands.pose(s, v), lash.pose(s, shut, v, t); np.testing.assert_allclose(lash.pose(s, v, v, t), q0, atol=2e-3)
        upper = q0[:, -1, 1] > q0[:, 0, 1]; drop = (q[:, -1]-q[:, 0])[:, 1]-(q0[:, -1]-q0[:, 0])[:, 1]
        self.assertTrue((drop[upper] <= 1e-9).all()); self.assertLess(float(np.median(drop[upper])), -.002)
        np.testing.assert_allclose(strands.lengths(q), strands.lengths(q0), rtol=1e-6)

    def test_a_head_without_eye_openings_is_refused(self):
        with self.assertRaises(ValueError):
            lash.lashes(*dome())


class FaceTest(unittest.TestCase):
    def test_head_pose_is_recovered(self):
        rng = np.random.default_rng(2); p = rng.normal(0, .05, (60, 3)); a = .4; R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        got, t = face.rigid(p, p@R.T+[.01, -.02, .03]); np.testing.assert_allclose(got, R, atol=1e-9); np.testing.assert_allclose(t, [.01, -.02, .03], atol=1e-9)


class ThickenTest(unittest.TestCase):
    def test_neighbours_keep_the_shape_and_stay_near_the_root(self):
        v, triangles = dome()
        root = v[triangles[100]].mean(0)
        points = root+np.linspace(0, .03, 5)[None, :, None]*np.array([0, 0, 1.])
        s = strands.bind(points, v, triangles, kind='scalp')
        many = face.thicken(s, children=8, spread=.003)
        made = strands.pose(many, v)
        self.assertEqual(made.shape, (8, 5, 3))
        np.testing.assert_allclose(made[0], points[0], atol=1e-9)               # the grown strand itself stays
        self.assertLessEqual(np.linalg.norm(made[:, 0]-points[0, 0], axis=1).max(), .003+1e-9)
        ratio = strands.lengths(made)/strands.lengths(points)[0]
        self.assertTrue(((ratio > .84) & (ratio < 1.06)).all())


class UndercoatTest(unittest.TestCase):
    def test_paint_follows_the_roots_and_fades(self):
        points = np.array([[0., 0, 0], [.004, 0, 0], [.02, 0, 0]])
        weight = face.undercoat(points, np.array([[0., 0, 0]]))
        self.assertEqual(weight[0], 1)
        self.assertTrue(0 < weight[1] < 1)
        self.assertEqual(weight[2], 0)


class GroomAssetTest(unittest.TestCase):
    points = [[0, 0, 0], [0, 0, 1], [0, 0, 2], [5, 0, 0], [5, 3, 0]]

    def test_reads_strands_in_metres_and_our_axes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'a.uasset'; path.write_bytes(b'header'+stored(description(self.points, [3, 2], [0, 1]))+b'tail'); g = groom_asset.parse(groom_asset.first_block(path), 'a')
        self.assertEqual(len(g), 2); self.assertEqual(g.guide.tolist(), [False, True])
        np.testing.assert_allclose(g.points[2], [0, .02, 0], atol=1e-7); np.testing.assert_allclose(g.points[4], [.05, 0, .03], atol=1e-7)      # Unreal's z is up, its y is ahead
        np.testing.assert_allclose(g.lengths(), [.02, .03], atol=1e-7); np.testing.assert_allclose(g.width, 7e-5, atol=1e-9)
        np.testing.assert_allclose(g.subset([1]).points, g.points[3:])

    def test_rejects_counts_that_do_not_add_up(self):
        with self.assertRaises(ValueError):
            groom_asset.parse(description(self.points, [3, 3], [0, 0]))
        with self.assertRaises(ValueError):
            groom_asset.unpack(b'not a block'+bytes(80))

    def test_installed_groom(self):
        if not (groom_asset.OODLE.is_file() and groom_asset.styles('Eyebrows')):
            self.skipTest('no MetaHuman grooms on this PC')
        g = groom_asset.load(next(iter(groom_asset.styles('Eyebrows')))); self.assertEqual(g.count.sum(), len(g.points)); self.assertTrue(np.isfinite(g.points).all())


class StrandsTest(unittest.TestCase):
    def setUp(self):
        self.v, self.f = dome(); rng = np.random.default_rng(0); root = np.column_stack([rng.uniform(-.03, .03, (40, 2)), np.zeros(40)]); root[:, 2] = -6*(root[:, :2]**2).sum(1)
        self.p = root[:, None]+np.linspace(0, 1, 6)[:, None]*np.array([.006, .002, .002])

    def test_bind_pose_and_file(self):
        s = strands.bind(self.p, self.v, self.f); np.testing.assert_allclose(strands.pose(s, self.v), self.p, atol=1e-9)
        with tempfile.TemporaryDirectory() as d:
            s.save(Path(d)/'s.npz'); again = strands.load(Path(d)/'s.npz')
        np.testing.assert_allclose(strands.pose(again, self.v), self.p, atol=1e-7); self.assertEqual(again.source, strands.OWN)

    def test_strands_follow_the_head(self):
        s = strands.bind(self.p, self.v, self.f); a = .7; turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); move = np.array([.1, -.2, .3])
        np.testing.assert_allclose(strands.pose(s, self.v@turn.T+move), self.p@turn.T+move, atol=1e-9)
        bent = self.v.copy(); bent[:, 2] += .004*np.sin(60*bent[:, 0]); q = strands.pose(s, bent)       # a raised brow: roots stay on the skin, lengths stay
        self.assertLess(abs(strands.height(q[:, 0], bent, self.f)).max(), 5e-5); np.testing.assert_allclose(strands.lengths(q), strands.lengths(self.p), rtol=1e-9)

    def test_resample_keeps_ends(self):
        points = np.concatenate([self.p[0], self.p[1][:3], self.p[2]]); q = strands.resample(points, np.array([0, 6, 9]), np.array([6, 3, 6]), 9)
        np.testing.assert_allclose(q[1, 0], self.p[1][0]); np.testing.assert_allclose(q[1, -1], self.p[1][2]); np.testing.assert_allclose(q[2, -1], self.p[2][-1])
        self.assertLess(np.ptp(np.linalg.norm(np.diff(q[0], axis=0), axis=1)), 1e-9)


class GrowTest(unittest.TestCase):
    def test_brow_from_its_own_coverage(self):
        """Hairs that all run 20 degrees upward and outward on a dome: the photo alone must give their direction, area and clean skin."""
        v, f = dome(); v = v+[.03, 0, 0]; rng = np.random.default_rng(1); n = 320; root = np.column_stack([rng.uniform(.012, .046, n), rng.uniform(-.004, .003, n)]); t = np.linspace(0, 1, 10)
        xy = root[:, None]+t[:, None]*.007*np.array([np.cos(np.radians(20)), np.sin(np.radians(20))]); z = -6*((xy[..., 0]-.03)**2+xy[..., 1]**2)+6e-4*np.sin(np.pi*t*.8)
        true = np.concatenate([xy, z[..., None]], -1); width = taper(np.ones(n), 10); cam, size = measure.look(np.array([.03, 0, 0]), 0)
        p = patch(cam, v, f, np.array([.03, 0, 0]), (.030, .014)); photo = measure.picture(true, width, cam, size, .2); out, report = brow(p, p.cut(photo), v, f, 1); made = strands.pose(out, v); r = measure.compare(true, width, made, out.width, v, f, yaws=(0,))
        self.assertLess(r['direction_deg'], 15, r); self.assertGreater(r['overlap_0'], .7, r); self.assertEqual(r['inside_made'], 0, r); self.assertTrue(20 < len(out) <= 1400)

        less, _ = brow(p, p.cut(photo), v, f, 1, amount=.4); self.assertLess(len(less), .7*len(out))

    def test_no_brow(self):
        v, f = dome(); cam, _ = measure.look(np.zeros(3), 0); p = patch(cam, v, f, np.zeros(3), (.02, .01)); out, report = brow(p, np.zeros(p.size[::-1]), v, f, 1)
        self.assertIsNone(out); self.assertEqual(report['status'], 'no eyebrow in the photo')


class BeardTest(unittest.TestCase):
    def grow(self, alpha, **more):
        # a flat face in the x-y plane facing +z, mouth at y = 0, the layer spread over it
        n = 21; x, y = np.meshgrid(np.linspace(-.05, .05, n), np.linspace(-.05, .03, n)); v = np.stack([x, y, 0*x], -1).reshape(-1, 3)
        i = np.arange(n*n).reshape(n, n); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); uv = ((v[:, :2]+.05)/.1)[tri]
        lips = (np.flatnonzero((np.abs(v[:, 0]) < .02) & (np.abs(v[:, 1]-.005) < .003)), np.flatnonzero((np.abs(v[:, 0]) < .02) & (np.abs(v[:, 1]+.005) < .003)))
        layer = np.zeros((64, 64, 4), np.uint8); layer[..., :3] = 90; layer[..., 3] = alpha
        return v, beard.grow(layer, v, tri, uv, lips, many=40000, **more)

    def test_dense_hair_grows_down_and_stays_on_the_skin(self):
        v, (s, weight, report) = self.grow(200); p = strands.pose(s, v)
        self.assertGreater(len(s), 500); self.assertGreater((p[:, -1, 1] < p[:, 0, 1]).mean(), .9); self.assertGreaterEqual(p[..., 2].min(), -1e-9)
        self.assertGreater(weight.max(), .9); self.assertEqual(sum(len(t) for t in beard.tones(s)), len(s))

    def test_hairs_differ_in_length_and_are_not_straight(self):
        v, (s, _, _) = self.grow(200); p = strands.pose(s, v); run = strands.lengths(p); chord = np.linalg.norm(p[:, -1]-p[:, 0], axis=1)
        self.assertGreater(np.std(run)/run.mean(), .2); self.assertGreater(np.median(run/chord), 1.02); self.assertLess(np.median(run/chord), 1.5)

    def test_hairs_take_the_colours_of_the_photo(self):
        pool = np.array([[.02, .01, .01], [.5, .5, .5]]); _, (s, _, _) = self.grow(200, palette=(None, pool))
        light = np.isclose(s.colour[:, 0], .5); self.assertGreater(light.mean(), .2); self.assertLess(light.mean(), .6)

    def test_thin_stubble_stays_in_the_texture(self):
        _, (s, weight, _) = self.grow(30)
        self.assertIsNone(s); self.assertEqual(weight.max(), 0)


if __name__ == '__main__':
    unittest.main()
