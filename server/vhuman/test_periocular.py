"""Metric contact-field invariants, independent of Blender and external assets."""
import unittest
import numpy as np
from .reconstruction.periocular import distance_to_segments, build_contact_atlas, lid_fields, upper_lid_stretch


class ContactDistanceTests(unittest.TestCase):
    def test_segments_and_endpoints(self):
        np.testing.assert_allclose(distance_to_segments([[.5,1,0],[2,0,0]], [[0,0,0],[1,0,0]]), [1,1])

    def test_rigid_motion_and_duplicate_points(self):
        p=np.array([[.5,.2,0],[1,1,0]])
        line=np.array([[0,0,0],[0,0,0],[1,0,0]])
        rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        np.testing.assert_allclose(distance_to_segments(p,line),
                                  distance_to_segments(p@rotation+3,line@rotation+3))

    def test_invalid_geometry(self):
        for path in ([[0,0,0]], [[0,0,0],[float('nan'),0,0]]):
            with self.assertRaises(ValueError):
                distance_to_segments([[0,0,0]],path)


class LidStretchTests(unittest.TestCase):
    def setUp(self):
        self.path = np.array([[-.012, 0., 0.], [.012, 0., 0.]])
        self.rest = np.array([[-.002, .001, 0.], [.002, .001, 0.], [0., .004, 0.]])
        self.triangles = np.array([[0, 1, 2]])

    def weights(self, rest, posed):
        return upper_lid_stretch(rest, posed, self.triangles, [self.path])

    def test_rigid_turn_and_compression_do_not_activate_filter(self):
        turn = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        for scale in (.7, 1., 1.05):
            np.testing.assert_array_equal(self.weights(self.rest, scale*self.rest@turn+.05), 0.)

    def test_expansion_is_local_and_saturates(self):
        mid = self.weights(self.rest, self.rest*[1., 1.5, 1.])
        self.assertTrue(np.all((mid > 0.) & (mid < 1.)))
        np.testing.assert_array_equal(self.weights(self.rest, self.rest*[1., 2., 1.]), 1.)
        for offset in ([0., -.006, 0.], [0., .013, 0.], [.04, 0., 0.]):
            np.testing.assert_array_equal(self.weights(self.rest+offset, self.rest*2+offset), 0.)

    def test_area_weighting_and_unused_vertices(self):
        rest = np.vstack((self.rest, self.rest[-1], [0., .002, 0.]))
        posed = rest.copy()
        posed[2, 1] += .003
        triangles = np.array([[0, 1, 2], [0, 1, 3]])
        w = upper_lid_stretch(rest, posed, triangles, [self.path])
        self.assertTrue(0. < w[0] == w[1] < w[2])
        np.testing.assert_array_equal(w[3:], 0.)


class LidFieldTests(unittest.TestCase):
    def setUp(self):
        self.upper = np.array([[-.0145, .004, 0.], [.0145, .004, 0.]])
        self.lower = self.upper*[1., -1., 1.]
        self.rest = np.array([[0., .009, 0.], [0., -.007, 0.], [0., .004, 0.],
                              [.018, .009, 0.], [0., .009, -.02], [.001, .008, 0.]])
        self.faces = np.array([[0, 2, 3], [1, 2, 3]])

    def test_signed_fold_coordinates_and_bounds(self):
        data = lid_fields(self.rest, self.faces, [(self.upper, self.lower)])
        self.assertGreater(data['lid_phase_mm'][0], 4.)
        self.assertLess(data['lid_phase_mm'][1], -2.)
        np.testing.assert_allclose(data['lid_fold_mask'][:2], 1.)
        np.testing.assert_array_equal(data['lid_fold_mask'][2:5], 0.)
        for key, values in lid_fields(self.rest, self.faces, [(self.upper[::-1], self.lower[::-1])]).items():
            np.testing.assert_array_equal(values, data[key])
        with self.assertRaises(ValueError):
            lid_fields(self.rest, self.faces, [(self.upper*0., self.lower)])

    def test_mean_area_matches_stretch_reference(self):
        data = lid_fields(self.rest, self.faces, [(self.upper, self.lower)])
        posed = self.rest.copy()
        posed[0, 1] += .003
        area = lid_fields(posed, self.faces, [(self.upper, self.lower)])['lid_bind_area']
        self.assertEqual(area[-1], 0.)
        self.assertAlmostEqual(area[2], .5*(area[0]+area[1]), places=10)
        ratio = area/np.maximum(data['lid_bind_area'], 1e-15)
        t = np.clip((ratio-1.12)/.85, 0., 1.)
        actual = t*t*(3.-2.*t)*data['lid_stretch_mask']
        expected = upper_lid_stretch(self.rest, posed, self.faces, [self.upper])
        np.testing.assert_allclose(actual, expected, atol=1e-6)


class ContactAtlasTests(unittest.TestCase):
    def test_metric_texel_centres_and_cache_invalidation(self):
        import tempfile
        from pathlib import Path
        root = Path(__file__).resolve().parents[2] / 'tmp'
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            base = Path(tmp)
            points = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [.01, .01, 0]])
            tri = np.array([[0, 1, 2], [1, 3, 2]])
            uv = points[:, :2] / .01
            lower = np.array([[0, .005, 0], [.01, .005, 0]])
            upper = lower + [0, .003, 0]
            def save():
                np.savez(base / 'scene_assets.npz', skin_positions=points, skin_triangles=tri, skin_uvs=uv[tri],
                         left_tearline_positions=np.repeat(lower[:, None], 8, axis=1).reshape(-1, 3),
                         left_tearline_upper_positions=np.repeat(upper[:, None], 8, axis=1).reshape(-1, 3))
            save()
            path = build_contact_atlas(base, 32)
            with np.load(path) as z:
                expected = np.abs((np.arange(32) + .5) / 32 * .01 - .005)
                np.testing.assert_allclose(z['lower_distance_m'], np.broadcast_to(expected[:, None], (32, 32)), atol=1e-8)
                before = z['lower_distance_m'].copy()
            stamp = path.stat().st_mtime_ns
            build_contact_atlas(base, 32)
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            lower += [0, .001, 0]; save(); build_contact_atlas(base, 32)
            with np.load(path) as z:
                self.assertGreater(float(np.abs(z['lower_distance_m'] - before).max()), .0009)

    def test_mirrored_uv_charts_share_metric_distance(self):
        import tempfile
        from pathlib import Path
        root = Path(__file__).resolve().parents[2] / 'tmp'
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            base = Path(tmp)
            points = np.array([[0,0,0],[.01,0,0],[0,.01,0],[.01,.01,0]])
            tri = np.array([[0,1,2],[1,3,2]])
            uv = points[:, :2] / .01
            left = uv[tri].copy(); left[..., 0] *= .5
            right = uv[tri].copy(); right[..., 0] = 1 - .5 * right[..., 0]
            lower = np.array([[.003,0,0],[.003,.01,0]])
            upper = lower + [.005,0,0]
            np.savez(base/'scene_assets.npz', skin_positions=points, skin_triangles=np.tile(tri,(2,1)),
                     skin_uvs=np.concatenate((left,right)),
                     left_tearline_positions=np.repeat(lower[:,None],8,axis=1).reshape(-1,3),
                     left_tearline_upper_positions=np.repeat(upper[:,None],8,axis=1).reshape(-1,3))
            with np.load(build_contact_atlas(base, 64)) as atlas:
                for name in atlas.files:
                    np.testing.assert_allclose(atlas[name][:,:32], atlas[name][:,32:][:,::-1], atol=1e-8)


class NativePreservationProfileTests(unittest.TestCase):
    def test_ear_and_face_clusters_with_eye_exclusion(self):
        from .reconstruction.periocular import native_preservation_profile
        cluster=np.array([[0,0,0],[.01,0,0],[0,.01,0],[.01,.01,0]])
        points=np.concatenate((cluster,cluster+[1,0,0]))
        data=dict(skin_positions=points,skin_native_ids=np.arange(8))
        excluded=np.array([1,1,1,1,0,0,0,0])
        surface=np.array([[[.005,.005,0],[1.005,.005,0],[1.005,.005,0]]])
        result=native_preservation_profile(data,excluded,surface,np.array([[1,1,0]]))
        np.testing.assert_array_equal(result,[[0,1,0]])
