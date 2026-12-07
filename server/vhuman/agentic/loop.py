"""Stage loop: propose -> render (forward only) -> gate -> metric -> keep-best; VLM tournament among the top-k.

Resumable: every evaluation is appended to <out>/agent_log.jsonl; on restart, already-evaluated parameter vectors
are replayed from the log instead of re-rendered. The result is the best candidate, never the last one.
"""
import json
import time
from pathlib import Path

import numpy as np

from .gate import run_gate
from .judge import tournament
from .propose import CMAES, parse_vlm_edit, random_proposals, vlm_edit_prompt


def _key(values):
    return json.dumps(values, sort_keys=True, default=str)


class StageLog:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / 'agent_log.jsonl'
        self.evals = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue   # torn last line after a crash
                if r.get('kind') == 'eval':
                    self.evals[_key(r['values'])] = r

    def __call__(self, kind, **kw):
        rec = {'kind': kind, 't': round(time.time(), 3), **kw}
        with self.path.open('a') as f:
            f.write(json.dumps(rec, default=str) + '\n')
        if kind == 'eval':
            self.evals[_key(kw['values'])] = rec
        return rec


def run_stage(spec, out_dir, render, metric, *, target=None, iters=6, popsize=None, sigma=0.2, seed=0,
              ask=None, gate_questions=None, ask_pair=None, question=None, topk=4, vlm_edit=None,
              vlm_every=0, save=None, init=None):
    """render(values) -> image; metric(image) -> float (lower is better); save(image, path) optional.
    ask(image, q) -> text enables the gate; ask_pair(target, a, b, q) -> text enables the tournament;
    vlm_edit(target, image, prompt) -> text adds one VLM proposal every vlm_every generations."""
    log = StageLog(out_dir)
    base = spec.validate(init or {})
    log('start', stage=spec.stage, spec=spec.to_json(), seed=seed)

    def evaluate(values, source):
        k = _key(values)
        if k in log.evals:
            return log.evals[k]
        t0 = time.time()
        img = render(values)
        passed, answers = (True, [])
        if ask is not None:
            kw = {'questions': gate_questions} if gate_questions else {}
            passed, answers = run_gate(img, ask, **kw)
        score = float(metric(img)) if passed else float('inf')
        idx = len(log.evals)
        path = None
        if save is not None and passed:
            path = str(log.dir / f'cand_{idx:04d}.png')
            save(img, path)
        return log('eval', idx=idx, source=source, values=values, score=score, passed=passed,
                   gate=answers, image=path, seconds=round(time.time() - t0, 3))

    evaluate(base, 'init')
    if spec.continuous:
        es = CMAES(spec.to_unit(base), sigma=sigma, popsize=popsize, seed=seed)
        for g in range(iters):
            xs = es.ask()
            recs = [evaluate(spec.from_unit(x, base), f'cma{g}') for x in xs]
            fs = np.array([r['score'] for r in recs])
            ok = np.isfinite(fs)
            fs[~ok] = (fs[ok].max() * 2 + 1) if ok.any() else 1e9   # gate rejects rank last
            es.tell(xs, fs)
            if vlm_edit and vlm_every and (g + 1) % vlm_every == 0 and target is not None:
                best = min(log.evals.values(), key=lambda r: r['score'])
                text = vlm_edit(target, render(best['values']), vlm_edit_prompt(spec, best['values']))
                vals, reason = parse_vlm_edit(spec, text, best['values'])
                log('vlm_edit', ok=vals is not None, reason=reason)
                if vals is not None:
                    evaluate(vals, 'vlm')
    else:
        for v in random_proposals(spec, iters * (popsize or 4), seed):
            evaluate(spec.validate(v), 'random')

    ranked = sorted((r for r in log.evals.values() if np.isfinite(r['score'])), key=lambda r: r['score'])
    if not ranked:
        log('fallback', reason='no candidate passed the gate')
        return {'values': spec.defaults(), 'score': None, 'fallback': True}
    winner, agree, consistency = ranked[0], True, None
    if ask_pair is not None and target is not None and len(ranked) > 1:
        top = ranked[:topk]
        imgs = [render(r['values']) for r in top]
        wins, consistency = tournament(ask_pair, target, imgs, question or 'Which image matches the reference better? Answer A or B.',
                                       seed=seed, log=log)
        # Most wins; ties broken by the numeric metric (top is already metric-sorted).
        w = int(np.argmax(wins))
        winner, agree = top[w], w == 0
    result = {'values': winner['values'], 'score': winner['score'], 'idx': winner['idx'],
              'metric_best_idx': ranked[0]['idx'], 'vlm_agrees_with_metric': agree,
              'vlm_consistency': consistency, 'n_evals': len(log.evals), 'fallback': False}
    log('result', **result)
    (log.dir / 'best.json').write_text(json.dumps(result, indent=1, default=str))
    return result
