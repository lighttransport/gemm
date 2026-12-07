"""Agentic harness: parameter bounds, stage freezing, CMA-ES, keep-best, resume, gate retry cap, judge, VRAM guard."""
import json
import tempfile
import unittest

import numpy as np

from .agentic import gate, judge, propose, spec as S
from .agentic.loop import run_stage
from .agentic.vram import VramGuard

SPEC = {'stage': 'ears', 'params': [
    {'name': 'helix', 'lo': -1, 'hi': 1, 'default': 0, 'region': 'ear'},
    {'name': 'lobe', 'lo': 0, 'hi': 2, 'default': 1, 'region': 'ear'},
    {'name': 'n', 'type': 'int', 'lo': 0, 'hi': 5, 'default': 2}]}


class TestSpec(unittest.TestCase):
    def test_bounds_and_ownership(self):
        sp = S.StageSpec.from_json(SPEC)
        v = sp.validate({'helix': 9, 'n': 3.6})
        self.assertEqual(v['helix'], 1.0)
        self.assertEqual(v['n'], 4)
        with self.assertRaises(KeyError):
            sp.validate({'eyelid_crease': 1})
        u = sp.to_unit(sp.defaults())
        self.assertTrue(np.allclose(sp.from_unit(u)['lobe'], 1.0))

    def test_freeze(self):
        sp = S.StageSpec.from_json({**SPEC, 'frozen': {'face': 'abc'}})
        S.check_frozen(sp, {'face': 'abc'})
        with self.assertRaises(RuntimeError):
            S.check_frozen(sp, {'face': 'xyz'})


class TestOptim(unittest.TestCase):
    def test_cma_converges(self):
        es = propose.CMAES(np.full(3, .5), sigma=.3, seed=1)
        t = np.array([.2, .8, .6])
        for _ in range(60):
            xs = es.ask()
            es.tell(xs, ((xs - t) ** 2).sum(1))
        self.assertLess(np.abs(es.m - t).max(), .02)

    def test_vlm_edit_is_bounded(self):
        sp = S.StageSpec.from_json(SPEC)
        v, why = propose.parse_vlm_edit(sp, 'ok {"edit": {"helix": 5, "bogus": 1}, "reason": "rim too flat"}',
                                        sp.defaults())
        self.assertEqual(v['helix'], 1.0)
        self.assertNotIn('bogus', v)
        self.assertEqual(propose.parse_vlm_edit(sp, 'no idea', sp.defaults())[0], None)


class TestLoop(unittest.TestCase):
    def _run(self, d, **kw):
        sp = S.StageSpec.from_json(SPEC)
        calls = []

        def render(v):
            calls.append(v)
            return np.array([v['helix'], v['lobe']])
        res = run_stage(sp, d, render, lambda im: float(((im - [.3, 1.5]) ** 2).sum()), iters=8, seed=0, **kw)
        return res, calls

    def test_keep_best_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            res, calls = self._run(d)
            recs = [json.loads(l) for l in open(f'{d}/agent_log.jsonl')]
            scores = [r['score'] for r in recs if r['kind'] == 'eval']
            self.assertEqual(res['score'], min(scores))       # best, not last
            self.assertLess(res['score'], .01)
            _, calls2 = self._run(d)                           # resume: nothing re-rendered
            self.assertEqual(len(calls2), 0)

    def test_gate_rejects_and_tournament(self):
        with tempfile.TemporaryDirectory() as d:
            ask = lambda im, q: 'Yes' if im[0] > .9 else 'No'          # "broken" when helix > .9
            d2 = lambda im: ((im - [.3, 1.5]) ** 2).sum()
            pair = lambda t, a, b, q: 'A' if d2(a) < d2(b) else 'B'
            res, _ = self._run(d, ask=ask, ask_pair=pair, target='ref')
            self.assertTrue(res['values']['helix'] <= .9)
            self.assertTrue(res['vlm_agrees_with_metric'])
            self.assertEqual(res['vlm_consistency'], 1.0)


class TestGateJudge(unittest.TestCase):
    def test_retry_cap_then_fallback(self):
        n = []
        img, att, ok = gate.gated_generate(lambda a: n.append(a) or 'img', lambda im, q: 'Yes', cap=3,
                                           fallback=lambda: 'prior')
        self.assertEqual((img, att, ok, len(n)), ('prior', 3, False, 3))
        img, att, ok = gate.gated_generate(lambda a: a, lambda im, q: 'Yes' if im < 2 else 'No', cap=8)
        self.assertEqual((img, att, ok), (2, 2, True))

    def test_inconsistent_answers_dropped(self):
        always_a = lambda t, a, b, q: 'A'          # position bias -> inconsistent
        wins, cons = judge.tournament(always_a, 't', [1, 2, 3], 'q')
        self.assertEqual(wins.sum(), 0)
        self.assertEqual(cons, 0.0)


class TestVram(unittest.TestCase):
    def test_guard(self):
        with VramGuard('s', budget_gb=12, interval=.01, sampler=lambda: 5.0) as g:
            pass
        self.assertEqual(g.record()['peak_vram_gb'], 5.0)
        with self.assertRaises(RuntimeError):
            with VramGuard('s', budget_gb=12, interval=.01, sampler=lambda: 13.0):
                pass
        with VramGuard('s', sampler=lambda: None) as g:   # no GPU tooling: peak unknown, no failure
            pass
        self.assertIsNone(g.peak)


if __name__ == '__main__':
    unittest.main()
