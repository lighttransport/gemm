"""Stage 4a: the sclera search recovers known procedural colour parameters from rendered statistics."""
import unittest

import numpy as np

from .agentic.loop import run_stage
from .agentic.spec import StageSpec
from .agentic.stages import eyeball as EB


class ScleraRecovery(unittest.TestCase):
    def test_recovers_chroma_and_spread(self):
        truth = dict(tint_a=4., tint_b=7., vascularity_intensity=.8, vascularity_coverage=.3)
        probe = EB.ScleraObjective(np.array([70., 0, 0, 0]), 12., res=256)
        lab = probe.render(truth)
        target = EB.photo_stats(lab)
        ob = EB.ScleraObjective(target, 12., res=256)
        spec = StageSpec.from_json(EB.spec_json())
        import tempfile
        with tempfile.TemporaryDirectory(dir='tmp') as d:
            res = run_stage(spec, d, ob.render, ob.metric, iters=20, popsize=12, seed=1)
        self.assertLess(ob.metric(ob.render(res['values'])), .5)
        self.assertAlmostEqual(res['values']['tint_b'], truth['tint_b'], delta=2.)
        self.assertAlmostEqual(res['values']['tint_a'], truth['tint_a'], delta=2.)


if __name__ == '__main__':
    unittest.main()
