import unittest

import numpy as np

from server.vhuman.agentic import ear_eval as E
from server.vhuman.reconstruction.reference import Camera


def camera(yaw):
    a = np.deg2rad(yaw)
    origin = np.array([np.sin(a), .05, np.cos(a)])*.9
    z = origin/np.linalg.norm(origin)              # renderer looks along -z
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
    return Camera(4000., 640., 1000., origin, np.stack([x, np.cross(z, x), z]), 4100., 3.)


class EarEvalTest(unittest.TestCase):
    def test_projection_matrix_matches_camera(self):
        cam = camera(30)
        p = np.random.default_rng(0).normal(scale=.05, size=(20, 3))
        xy, _ = cam.project(p)
        h = np.c_[p, np.ones(len(p))]@E._P(cam).T
        np.testing.assert_allclose(h[:, :2]/h[:, 2:], xy, atol=1e-6)

    def test_triangulate_recovers_points(self):
        cams = [camera(y) for y in (-30, 0, 25)]
        p = np.random.default_rng(1).normal(scale=.05, size=(15, 3))
        xys = np.array([c.project(p)[0] for c in cams])
        xys[0, 3] = np.nan                         # missing in one view is fine
        np.testing.assert_allclose(E.triangulate(cams, xys), p, atol=1e-7)

    def test_transform_and_raster(self):
        reg = dict(scale=2., rotation=np.eye(3).tolist(), translation=[0, 0, .1])
        np.testing.assert_allclose(E.transform([[1, 0, 0]], reg), [[2, 0, .1]])
        cam = camera(0)
        tri = np.array([[0, 1, 2]])
        pts = np.array([[-.05, -.05, 0], [.05, -.05, 0], [0, .05, 0]])
        ids = E.raster(cam, pts, tri, (2000, 1280))
        self.assertGreater((ids == 0).sum(), 1000)
        self.assertEqual(ids[0, 0], -1)


if __name__ == '__main__':
    unittest.main()


class CalibratedArgsTest(unittest.TestCase):
    def check(self, *extra):
        import contextlib, io, tempfile
        from server.vhuman.agentic import reconstruct
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                reconstruct.main(['--front', 'x.png', '--out', d, *extra])

    def test_masks_and_bake_need_fixture(self):
        self.check('--ear-masks', 'm', '--no-ear-prior')
        self.check('--ear-bake')
        self.check('--ear-prior', '--ear-bake')

    def parsed(self, *extra, gmr=True):
        import tempfile
        from unittest import mock
        from server.vhuman.agentic import reconstruct
        with tempfile.TemporaryDirectory() as d, mock.patch.object(reconstruct, 'execute') as ex, \
                mock.patch('server.vhuman.reconstruction.gmr_predict.available', return_value=gmr), \
                mock.patch.object(reconstruct.observations, 'sha256', return_value='0'):
            reconstruct.main(['--front', 'x.png', '--out', d+'/o', *extra])
        return ex.call_args[0][0]

    def test_portrait_defaults_to_gmr_and_prior_ear(self):
        a = self.parsed()
        self.assertEqual((a.head_init, a.ear_prior), ('gmr', True))
        self.assertEqual(self.parsed(gmr=False).head_init, 'surface')
        a = self.parsed('--ear-calibrated', 'f.json')
        self.assertEqual((a.head_init, a.ear_prior), ('surface', False))
        self.assertFalse(self.parsed('--no-ear-prior').ear_prior)

    def test_fixture_excludes_other_ear_inputs(self):
        self.check('--ear-calibrated', 'f.json', '--ear-views', 'v.json')

    def test_resume_records_lid_fit(self):
        import json, os, tempfile
        from pathlib import Path
        from unittest import mock
        from server.vhuman.agentic import reconstruct
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(reconstruct, 'geometry', return_value={'views': [], 'candidate': 'c'}), \
                mock.patch('server.vhuman.reconstruction.framing.prepare', return_value={'front': 'x.png', 'full': 'x.png'}), \
                mock.patch.object(reconstruct.observations, 'sha256', return_value='0'):
            def run(out, *extra, lid=None):
                with mock.patch.dict(os.environ, {} if lid is None else {'VHUMAN_LID_FIT': lid}):
                    if lid is None:
                        os.environ.pop('VHUMAN_LID_FIT', None)
                    reconstruct.main(['--front', 'x.png', '--out', out, '--no-ear-prior', '--stage', 'geometry', *extra])
                return json.loads((Path(out)/'config.json').read_text())
            plain, fitted = d+'/plain', d+'/fitted'
            self.assertNotIn('lid_fit', run(plain))
            self.assertNotIn('lid_fit', run(plain, '--resume'))          # existing work dirs still resume
            self.assertIs(run(fitted, lid='1').get('lid_fit'), True)
            self.assertIs(run(fitted, '--resume', lid='1').get('lid_fit'), True)
            for args, lid in (((fitted, '--resume'), '0'), ((plain, '--resume'), '1')):
                with self.assertRaisesRegex(ValueError, 'resume configuration or input mismatch'):
                    run(*args, lid=lid)

    def test_resume_records_fold_height(self):
        import json, os, tempfile
        from pathlib import Path
        from unittest import mock
        from server.vhuman.agentic import reconstruct
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(reconstruct, 'geometry', return_value={'views': [], 'candidate': 'c'}), \
                mock.patch('server.vhuman.reconstruction.framing.prepare', return_value={'front': 'x.png', 'full': 'x.png'}), \
                mock.patch.object(reconstruct.observations, 'sha256', return_value='0'):
            def run(out, *extra, fold=None):
                with mock.patch.dict(os.environ, {} if fold is None else {'VHUMAN_FOLD_HEIGHT': fold}):
                    if fold is None:
                        os.environ.pop('VHUMAN_FOLD_HEIGHT', None)
                    reconstruct.main(['--front', 'x.png', '--out', out, '--no-ear-prior', '--stage', 'geometry', *extra])
                return json.loads((Path(out)/'config.json').read_text())
            plain, folded = d+'/plain', d+'/folded'
            self.assertNotIn('fold_height', run(plain))
            self.assertNotIn('fold_height', run(plain, '--resume'))
            self.assertIs(run(folded, fold='1').get('fold_height'), True)
            self.assertIs(run(folded, '--resume', fold='1').get('fold_height'), True)
            for args, fold in (((folded, '--resume'), '0'), ((plain, '--resume'), '1')):
                with self.assertRaisesRegex(ValueError, 'resume configuration or input mismatch'):
                    run(*args, fold=fold)


class EarMasksTest(unittest.TestCase):
    def test_sam3_cache_cleanup_and_pick(self):
        import tempfile
        from pathlib import Path
        m = np.zeros((2, 40, 64), bool)
        m[0, 5:15, 5:15] = True; m[0, 0, 60] = True          # ear + stray speck
        m[0, 9, 9] = False                                     # hole
        m[1, 25:35, 40:50] = True
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d)/'cam.npz', masks=np.packbits(m, axis=-1), shape=np.array(m.shape),
                     scores=np.array([.9, .8]), boxes=np.zeros((2, 4)))
            src = E.EarMasks(None, d)
            pick, kind = src.pick({'camera_id': 'cam'}, None, np.array([10., 10.]))
            self.assertEqual(kind, 'sam3')
            self.assertEqual(pick.sum(), 100)                  # speck removed, hole filled
            pick, _ = src.pick({'camera_id': 'cam'}, None, np.array([45., 30.]))
            self.assertTrue(pick[30, 45])


class NormalMapTest(unittest.TestCase):
    def test_sapiens_frame_to_world(self):
        """A normal pointing at the camera (OpenGL +z) must map to the world direction toward the camera centre."""
        import tempfile
        from pathlib import Path
        from scipy.spatial.transform import Rotation
        from server.vhuman.agentic.ear_place import _normal_map
        from server.vhuman.reconstruction.reference import Camera
        R = Rotation.from_euler('xyz', [10, 40, -5], degrees=True).as_matrix()
        cam = Camera(1000., 32., 24., np.array([.3, .1, .5]), R)
        n = np.zeros((8, 6, 3), np.float16); n[..., 2] = 1
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d)/'c.npz', normals=n, box=np.array([10, 20, 16, 28]))
            m, origin = _normal_map(Path(d)/'c.npz', cam, 1.)
        toward = -(np.diag([1., -1., -1.])@R)[2]          # OpenCV forward is +z; toward the camera is -z
        self.assertTrue(np.allclose(m[:, 4, 3].numpy(), toward, atol=1e-5))
        self.assertEqual(origin.tolist(), [10., 20.])

    def test_normals_flag_needs_fixture(self):
        CalibratedArgsTest().check('--ear-normals', 'n')


class DelightTest(unittest.TestCase):
    def test_removes_fold_band_keeps_fine_and_chroma(self):
        from server.vhuman.agentic.ear_place import _delight
        res = 256
        y, x = np.mgrid[:res, :res].astype(float)
        fold = .6*np.sin(2*np.pi*x/48)               # fold-scale shading (period ~ 48 px)
        fine = .1*np.sin(2*np.pi*(x+y)/4)            # pore-scale texture
        L = np.exp(-2+fold+fine)
        chroma = np.array([1.2, 1., .7])
        valid = np.ones((res, res), bool)
        colour = (L[valid][:, None]*chroma)
        out, _ = _delight(colour, valid, np.ones(valid.sum()), np.ones(valid.sum(), np.float32), res)
        lo = np.log(out@np.array([.2126, .7152, .0722])).reshape(res, res)
        lo = lo-lo.mean()
        inner = np.s_[32:-32, 32:-32]
        proj = lambda img, basis: float((img[inner]*basis[inner]).sum()/(basis[inner]**2).sum())
        self.assertLess(abs(proj(lo, np.sin(2*np.pi*x/48))), .15)       # fold band mostly gone (was .6)
        self.assertGreater(proj(lo, np.sin(2*np.pi*(x+y)/4)), .07)       # fine detail kept (was .1)
        ratio = out/out.sum(1, keepdims=True)
        self.assertTrue(np.allclose(ratio, chroma/chroma.sum(), atol=1e-6))


class PriorOnlyArgsTest(unittest.TestCase):
    def test_prior_excludes_side_inputs(self):
        CalibratedArgsTest().check('--ear-prior', '--ear-calibrated', 'f.json')
        CalibratedArgsTest().check('--ear-prior', '--ear-views', 'v.json')
