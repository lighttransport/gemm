import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .agentic.uika_geometry_setup import extract
from .reconstruction.uika_gnm import map_identity


class TestGeometryOnly(unittest.TestCase):
    def test_extract_skips_renderer(self):
        root = Path(__file__).resolve().parents[2]/'tmp'
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as work:
            src, dst = Path(work)/'all', Path(work)/'selected'
            keys = ['encoder.x', 'renderer.flame_model.v_template', 'gs_decoder.y']
            table = {k: dict(data_offsets=[i*4, i*4+4], dtype='F32', shape=[1])
                     for i, k in enumerate(keys)}
            header = json.dumps(table).encode()
            src.write_bytes(len(header).to_bytes(8, 'little')+header+b'keepdropalso')
            self.assertEqual(extract(src, dst), 2)
            raw = dst.read_bytes()
            n = int.from_bytes(raw[:8], 'little')
            self.assertEqual(raw[8+n:], b'keepalso')
            self.assertEqual(json.loads(raw[8:8+n])['gs_decoder.y']['data_offsets'], [4, 8])
            self.assertNotIn(b'renderer', raw)

            # With the remote path the excluded payload must never even be requested.
            source = src.read_bytes()
            with patch('server.vhuman.agentic.uika_geometry_setup.remote_read',
                       side_effect=lambda lo, hi: source[lo:hi]) as read:
                self.assertEqual(extract(None, dst), 2)
                self.assertEqual(dst.read_bytes(), raw)
                gap = len(source)-8
                for lo, hi in (call.args for call in read.call_args_list):
                    self.assertTrue(hi <= gap or lo >= gap+4)

    def test_visible_update(self):
        x, y = np.meshgrid(np.arange(15), np.arange(15))
        ids = np.arange(x.size).reshape(x.shape)
        a = ids[:-1, :-1].ravel()
        f = np.vstack([np.column_stack([a, a+1, a+15]), np.column_stack([a+1, a+15, a+16])])
        basis = np.zeros((65, x.size, 3))
        basis[0, :, 0] = .001*(x.ravel()-7)
        data = dict(vertex_identity_basis=basis, triangles=f, vertex_group_names=['skin_exterior'],
                    vertex_groups=np.ones((1, x.size)))
        field = np.zeros((512, 512, 4), np.float32)
        field[:, :, 3] = .9
        field[y+10, x+10, 0] = basis[0, :, 0].reshape(x.shape)
        obs = dict(field=field, uv=np.full((512, 512, 2), .5),
                   xy=np.column_stack([x.ravel()+10, y.ravel()+10]), depth=np.ones(x.size))
        seed = np.zeros(65)
        seed[-1] = .25
        mapped, report = map_identity(data, obs, seed)
        self.assertEqual(report['vertices'], x.size)
        self.assertTrue(0 < mapped[0] < 1)
        np.testing.assert_array_equal(mapped[1:], seed[1:])
        field[:, :, 3] = 0
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            map_identity(data, obs, seed)


class TestDifferentialMapping(unittest.TestCase):
    def test_edge_differences_ignore_constant_bias(self):
        from .reconstruction.uika_gnm import edge_rows
        data = dict(triangles=np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]]))
        keep = np.array([True, True, True, True, False])
        rng = np.random.default_rng(0)
        target = rng.normal(size=(4, 3))
        confidence = np.ones(4)
        edges, delta, weight = edge_rows(data, keep, target, confidence)
        _, shifted, _ = edge_rows(data, keep, target+[.01, -.02, .005], confidence)
        self.assertFalse((edges == 4).any())
        self.assertEqual(len(edges), 5)
        np.testing.assert_allclose(delta, shifted)
        np.testing.assert_allclose(weight, 1)
