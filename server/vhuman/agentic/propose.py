"""Proposal sources: a small numpy CMA-ES (no pycma dependency), random search, VLM JSON edits, retrieval."""
import json
import re

import numpy as np


class CMAES:
    """Standard (mu/mu_w, lambda) CMA-ES on [0,1]^n (Hansen 2016 tutorial defaults). Minimizes."""

    def __init__(self, x0, sigma=0.2, popsize=None, seed=0):
        self.n = n = len(x0)
        self.rng = np.random.default_rng(seed)
        self.lam = popsize or 4 + int(3 * np.log(max(n, 1)))
        self.mu = self.lam // 2
        w = np.log(self.mu + .5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.m = np.asarray(x0, float).copy()
        self.sigma = sigma
        self.C = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.gen = 0

    def ask(self):
        vals, B = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(vals, 1e-20))
        z = self.rng.standard_normal((self.lam, self.n))
        y = z @ (B * D).T
        # Repair to the box by clipping; tell() uses the repaired points.
        return np.clip(self.m + self.sigma * y, 0, 1)

    def tell(self, xs, fs):
        xs = np.asarray(xs)
        idx = np.argsort(fs)[:self.mu]
        y = (xs[idx] - self.m) / self.sigma
        yw = self.w @ y
        self.m = self.m + self.sigma * yw
        vals, B = np.linalg.eigh(self.C)
        invsqrt = B @ np.diag(1 / np.sqrt(np.maximum(vals, 1e-20))) @ B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * invsqrt @ yw
        self.gen += 1
        hs = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) < (1.4 + 2 / (self.n + 1)) * self.chin
        self.pc = (1 - self.cc) * self.pc + hs * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (self.w[:, None, None] * np.einsum('ki,kj->kij', y, y)).sum(0)
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc)
                  + (1 - hs) * self.cc * (2 - self.cc) * self.C) + self.cmu * rank_mu)
        self.C = (self.C + self.C.T) / 2
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.sigma = float(np.clip(self.sigma, 1e-6, 1.0))


def random_proposals(spec, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        v = spec.from_unit(rng.random(len(spec.continuous)))
        for p in spec.params:
            if p.type == 'choice':
                v[p.name] = p.choices[rng.integers(len(p.choices))]
        out.append(v)
    return out


VLM_EDIT_PROMPT = (
    'You adjust parameters of a 3D head reconstruction. Left: target crop. Right: current render.\n'
    'Parameters (name, type, bounds, current value):\n{table}\n'
    'Return ONLY JSON: {{"edit": {{"<name>": <value>, ...}}, "reason": "<one line>"}}. Change at most 3 parameters.')


def vlm_edit_prompt(spec, current):
    rows = [f'- {p.name} ({p.type}, {list(p.choices) if p.type == "choice" else [p.lo, p.hi]}, region {p.region}): '
            f'{current[p.name]}' for p in spec.params]
    return VLM_EDIT_PROMPT.format(table='\n'.join(rows))


def parse_vlm_edit(spec, text, current, max_changes=3):
    """Parse a VLM JSON edit; unknown names are dropped, values clamped, at most max_changes kept."""
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None, 'no json'
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, 'bad json'
    edit = {k: v for k, v in (data.get('edit') or {}).items() if k in spec.names}
    edit = dict(list(edit.items())[:max_changes])
    if not edit:
        return None, 'empty edit'
    try:
        return spec.validate(edit, base=current), str(data.get('reason', ''))[:200]
    except (TypeError, ValueError) as e:
        return None, f'invalid: {e}'


def retrieve(library, attrs, k=1):
    """Nearest template entries by attribute distance; library: list of {'attrs': {...}, 'values': {...}}."""
    def dist(e):
        return sum((float(e['attrs'].get(a, 0)) - float(v)) ** 2 for a, v in attrs.items())
    return [e['values'] for e in sorted(library, key=dist)[:k]]
