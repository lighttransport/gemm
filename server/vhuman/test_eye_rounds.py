import unittest

import numpy as np

from .reconstruction.eye_clearance import Sweep
from .reconstruction.eye_macro import tissue
from .reconstruction.eye_progression import muscle, tail


class Rounds(unittest.TestCase):
    def test_atlas(self):
        data = np.random.default_rng(22).random((32, 128, 4)).astype(np.float32)
        iris = tissue(data, True)
        self.assertGreater(iris[..., 0].std(), data[..., 0].std())
        vessel = tissue(data, False)
        self.assertLess(vessel[..., 0].std(), data[..., 0].std())
        np.testing.assert_allclose(vessel[:, 0], tissue(np.roll(data, 9, 1), False)[:, 9])
        np.testing.assert_array_equal(iris[..., 3], data[..., 3])

    def test_sweep(self):
        shell = Sweep(np.array([0., np.pi]), np.array([1., 1.]))
        a = np.array([[-2., 0., 0.]])
        b = -a
        self.assertGreater(shell.unresolved(a, b, np.zeros(1)), 0)
        offset = [0., 1.1, 0.]
        self.assertEqual(shell.unresolved(a+offset, b+offset, np.zeros(1)), 0)
        self.assertGreater(shell.unresolved(a+offset, b+offset, np.array([.12])), 0)

    def test_corrective(self):
        cloud = np.array([[0., .008, .012], [0., -.008, .012], [0., .011, -.01]])
        ring, slide, brow = muscle(cloud, np.zeros(3))
        self.assertLess(ring[0, 1], 0.)
        self.assertGreater(ring[1, 1], 0.)
        self.assertGreater(slide[0, 1], 0.)
        np.testing.assert_array_equal(np.stack([ring, slide, brow])[:, 2], 0.)

    def test_tail(self):
        track = np.array([tail(t) for t in np.linspace(0., 2., 49)])
        self.assertTrue((track >= 0).all() and (track <= 1).all())
        np.testing.assert_allclose(track[[0, -1]], 0.)
        self.assertEqual(track[:, 1].max(), 1.)

class EvidenceTests(unittest.TestCase):
    def test_aperture_consensus(self):
        from .agentic.eye_identity_fit import narrow_opening
        a = np.zeros((80, 80), bool)
        a[32:38, 10:70] = True
        b = a.copy()
        b[38, 18:68] = True
        b[10, 38] = True
        mask = narrow_opening(a, b, 60)
        self.assertTrue(mask[38, 25])
        self.assertFalse(mask[10, 38])
        np.testing.assert_array_equal(narrow_opening(a, ~a, 60), a)

    def test_unseen_iris(self):
        from .agentic.eye_identity_fit import polar
        gray = np.full((64, 64), .25, np.float32)
        gray[:, 33:] = .95
        seen = np.zeros_like(gray, bool)
        seen[:, 32:] = True
        detail, coverage = polar(gray, seen, (32, 32, 20))
        self.assertEqual(coverage, 0.)
        self.assertFalse(detail.any())
        detail, coverage = polar(gray, ~seen, (32, 32, 20))
        self.assertTrue(.35 < coverage < .5)
        self.assertFalse(detail[:, :60].any())


class PortableTest(unittest.TestCase):
    def test_roundtrip(self):
        import json
        import tempfile
        from pathlib import Path
        try:
            from .agentic.eye_usd import export, verify
        except ModuleNotFoundError as error:
            if error.name == 'pxr':
                self.skipTest('USD unavailable')
            raise
        with tempfile.TemporaryDirectory(dir='.') as temp:
            root = Path(temp)
            names = ['eye2_left_shell', 'skin', 'lash']
            (root/'index.json').write_text(json.dumps(dict(frames=2, fps=24, shapes=['lid motion'], sizes=dict.fromkeys(names, 3))))
            np.savez(root/'morphs.npz', **{'lid motion': np.eye(3, dtype='f')*.01})
            for name in names[:2]:
                np.savez(root/(name+'.npz'), counts=np.array([3], np.int32), indices=np.arange(3, dtype=np.int32),
                         opacity=np.ones(3, np.float32))
            np.savez(root/'lash.npz', counts=np.array([3], np.int32), widths=np.ones(3, np.float32)*.001)
            for f in (1, 2):
                poses = np.repeat(np.eye(4)[None], 3, axis=0)
                poses[1, 0, 3] = f*.02
                tri = np.eye(3, dtype=np.float32)
                np.savez(root/f'{f:04d}.npz', joints=poses, lens=45., sensor=36., camera=np.eye(4),
                         eye2_left_shell=tri+poses[1, :3, 3], skin=tri*f, lash=tri,
                         morph_weights=np.array([f/2], 'f'))
            output = root/'test.usdc'
            export(root, output)
            self.assertLess(verify(root, output)['max_error_mm'], .01)
