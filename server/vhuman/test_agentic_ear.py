"""Stage 3 ear shape refit: CMA-ES recovers a known ear placement from side silhouettes on a synthetic head."""
import tempfile
import unittest

import numpy as np

from .agentic.loop import run_stage
from .agentic.spec import StageSpec
from .agentic.stages import ear_shape as ES


def head(n=40):
    u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing='ij')
    p = np.stack([np.sin(u) * np.cos(v), np.cos(u), np.sin(u) * np.sin(v)], -1).reshape(-1, 3) * [.08, .11, .1]
    tri = []
    for i in range(n - 1):
        for j in range(2 * n):
            a, b, c, d = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n), (i + 1) * 2 * n + j, (i + 1) * 2 * n + (j + 1) % (2 * n)
            tri += [[a, c, b], [b, c, d]]
    # Ear flaps: a small grid on each side at x = +-.08, sticking out laterally from a root column.
    pts, ear = [p], [np.zeros(len(p), bool)]
    k = len(p)
    for s in (1, -1):
        g = np.stack(np.meshgrid(np.linspace(0, .012, 6), np.linspace(-.03, .03, 12), indexing='ij'), -1).reshape(-1, 2)
        e = np.stack([s * (.079 + g[:, 0]), g[:, 1], -.01 - .02 * g[:, 0] / .012 + 0 * g[:, 1]], 1)
        pts.append(e)
        ear.append(np.ones(len(e), bool))
        for i in range(5):
            for j in range(11):
                a, b, c, d = k + i * 12 + j, k + i * 12 + j + 1, k + (i + 1) * 12 + j, k + (i + 1) * 12 + j + 1
                tri += [[a, c, b], [b, c, d]] if s > 0 else [[a, b, c], [b, d, c]]
        k += len(e)
    # Connect ear root rows to the nearest head vertices so the root is detected (shared triangles).
    P = np.concatenate(pts)
    E = np.concatenate(ear)
    from scipy.spatial import cKDTree
    t = cKDTree(P[:len(p)])
    for base in (len(p), len(p) + 72):
        for j in range(11):
            a, b = base + j, base + j + 1
            h = t.query(P[a])[1]
            tri.append([a, b, h])
    return P, np.array(tri), E


class TestEarRefit(unittest.TestCase):
    def test_recovers_known_placement(self):
        P, T, E = head()
        truth = {'length': 1.12, 'width': .95, 'protrusion': .18, 'flare': 0., 'shift_a': 0., 'shift_u': 1.5,
                 'shift_n': 0.}
        ob0 = ES.EarObjective(P, T, E, 1, [], res=160)
        target_pts = ES.deform(P, ob0.setup, truth)
        tgt = ES.ear_silhouette(target_pts, T, ob0.ear_tri, ob0.frame, ob0.cams['right'], 160)
        tback = ES.ear_silhouette(target_pts, T, ob0.ear_tri, ob0.frame, ob0.cams['back'], 160)
        ob = ES.EarObjective(P, T, E, 1, [('right', tgt, False), ('back', tback, False)], res=160, w_front=0.)
        spec = StageSpec.from_json(ES.spec_json('right'))
        start = ob.render(spec.defaults())
        with tempfile.TemporaryDirectory() as d:
            res = run_stage(spec, d, ob.render, ob.metric, iters=8, popsize=8, seed=0)
        end = ob.render(res['values'])
        self.assertGreater(end['right'], max(start['right'], .85))
        self.assertGreater(end['back'], start['back'])

    def test_median_mask(self):
        a = np.zeros((4, 4), bool); a[:2] = True
        b = a.copy(); b[3, 3] = True
        c = a.copy(); c[0, 0] = False
        m = ES.median_mask([a, b, c])
        self.assertTrue(m[0, 0]); self.assertFalse(m[3, 3])


if __name__ == '__main__':
    unittest.main()
