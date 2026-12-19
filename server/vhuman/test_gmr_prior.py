import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.vhuman.reconstruction import gmr_predict as G


class GMRPriorTest(unittest.TestCase):
    def write(self, d, **over):
        doc = dict(schema='vhuman.gmr.v1', identity=[5.]+[0.]*252, expression=[0.]*383, model=dict(sha256='x'))
        doc.update(over)
        p = Path(d)/'gmr.json'; p.write_text(json.dumps(doc)); return p

    def test_load_clips_to_solver_range(self):
        with tempfile.TemporaryDirectory() as d:
            prior = G.load_prior(self.write(d))
        self.assertEqual(prior['identity'].shape, (253,))
        self.assertEqual(float(prior['identity'][0]), 3.)

    def test_rejects_wrong_dimensions(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                G.load_prior(self.write(d, identity=[0.]*10))

    def test_box_and_intrinsics(self):
        view = dict(anchors={f'mp_{i}': dict(xy=[10+i, 20+2*i]) for i in range(40)})
        self.assertEqual(G.face_box(view), [10, 20, 49, 98])
        K = G.intrinsics(dict(focal=100., cx=5., cy=6., focal_y=None))
        self.assertEqual(K, [[100., 0., 5.], [0., 100., 6.], [0., 0., 1.]])
        with self.assertRaises(ValueError):
            G.face_box(dict(anchors={}))


if __name__ == '__main__':
    unittest.main()


class TestPriorExpressionAnchor(unittest.TestCase):
    def test_default_freezes_learned_expression(self):
        import os
        from unittest.mock import patch
        from .reconstruction.fitting import prior_anchor
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('VHUMAN_PRIOR_EXPRESSION_ANCHOR', None)
            self.assertEqual(prior_anchor(None), 0.)
            self.assertEqual(prior_anchor(dict(identity=[0], expression=[0])), float('inf'))
            self.assertEqual(prior_anchor(dict(expression_anchor=0.)), 0.)
            os.environ['VHUMAN_PRIOR_EXPRESSION_ANCHOR'] = '10'
            self.assertEqual(prior_anchor(dict()), 10.)
