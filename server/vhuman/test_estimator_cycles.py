"""Cycles room images for the skin estimator: who may appear in them, repeatable plans, painted marks, packing."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import cv2
    import OpenEXR
    from server.vhuman.metahuman import estimator_cycles as ec
except ImportError:
    ec = None


@unittest.skipIf(ec is None, 'needs cv2 and OpenEXR')
class EstimatorCyclesTest(unittest.TestCase):
    def fake_v1(self, t):
        root = Path(t); ids = [f'mh_{i:06d}' for i in range(8)]
        (root/'sampling.json').write_text(json.dumps(dict(held_out_ids=ids[:2], held_out_texture_indices=[7], render_ids=ids[:7])))
        for i, sid in enumerate(ids):
            (root/'samples'/sid/'renders').mkdir(parents=True); (root/'samples'/sid/'params.json').write_text(json.dumps(dict(skin=dict(face_texture_index=[1, 2, 7, 3, 4, 5, 6, 8][i]))))
            if i != 3:
                (root/'samples'/sid/'renders/front__studio.exr').write_bytes(b'x')
        return root, ids

    def test_held_out_heads_and_textures_never_appear(self):
        with tempfile.TemporaryDirectory() as t:
            root, ids = self.fake_v1(t)
            with mock.patch.object(ec, 'V1', root):
                self.assertEqual(ec.heads(), [ids[4], ids[5], ids[6]])      # not held out (0, 1), not wearing texture 7 (2), has a front render (not 3), rendered (not 7)

    def test_plan_is_a_function_of_seed_and_index(self):
        rooms = [Path(f'/r/{i}.hdr') for i in range(9)]; faces = dict(a=np.zeros(4), b=np.ones(4))
        a = [ec.plan(k, ['x', 'y'], rooms, faces) for k in range(40)]; b = [ec.plan(k, ['x', 'y'], rooms, faces) for k in range(20, 40)]
        self.assertEqual(a[20:], b); views = [v for p in a for v in p['views']]
        self.assertTrue(all(len({v['hdri'] for v in p['views']}) == ec.VIEWS for p in a)); self.assertEqual(len({v['hdri'] for v in views}), 9)
        self.assertTrue(all(abs(v['yaw']) <= 70 for v in views)); self.assertLessEqual(max(p['strength'] for p in a), .8)
        self.assertTrue(any(p['expression'] is None for p in a) and any(p['expression'] for p in a))

    def test_marks_only_darken_and_stay_small(self):
        base = np.full((512, 512, 3), .6, np.float32); changed = []
        for seed in range(12):
            out, done = ec.paint_marks(base, np.random.default_rng(seed)); self.assertEqual(out.shape, base.shape)
            self.assertLessEqual(float(out.max()), .6001); self.assertGreater(float(out.min()), .1); changed.append(float((out < .59).any(-1).mean())); self.assertEqual(set(done), {'moles', 'spots', 'freckles'})
        self.assertGreater(max(changed), 0); self.assertLess(max(changed), .1)

    def test_packed_render_reads_back(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); r = t/'render'; r.mkdir(); n = 32; a = np.zeros((n, n), np.float16); a[8:24, 8:24] = 1; a[7, 8:24] = .5
            colour = np.float16([.4, .2, .1]); half = lambda x: np.ascontiguousarray(x.astype(np.float16)); world = np.array([0., .6, .8])
            OpenEXR.File({}, dict(R=half(a*.3), G=half(a*.2), B=half(a*.1), A=half(a))).write(str(r/'beauty.exr'))
            names = {f'albedo.{c}': half(a*colour[i]) for i, c in enumerate('RGB')}
            names.update({f'normal.{c}': half(a*world[i]) for i, c in enumerate('XYZ')}); names['skin.V'] = half(a)
            OpenEXR.File({}, names).write(str(r/'truth.exr'))
            turn = np.array([[1, 0, 0], [0, .8, -.6], [0, .6, .8]]); (r/'render_result.json').write_text(json.dumps(dict(camera=dict(rotation=turn.tolist()))))
            d = t/'look'; d.mkdir(); camera = ec.pack(r, d, 'c02'); np.testing.assert_allclose(camera['rotation'], turn)
            from server.vhuman.skin_estimator.data import read_exr
            albedo, normal = read_exr(d/'c02_albedo.exr'), read_exr(d/'c02_normal.exr'); m = cv2.imread(str(d/'c02_masks.png'), cv2.IMREAD_UNCHANGED)
            np.testing.assert_allclose(albedo[7, 10], colour, atol=2e-3)                     # colour of the covered part, not thinned at the edge
            np.testing.assert_allclose(normal[12, 12], turn @ world, atol=2e-3); self.assertEqual(m[12, 12].tolist(), [0, 0, 255, 255])
            np.testing.assert_allclose(read_exr(d/'c02_L00.exr')[12, 12], [.3, .2, .1], atol=2e-3)


if __name__ == '__main__':
    unittest.main()
