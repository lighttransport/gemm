"""Stage 2 CLI: face texture in GNM UV (A = weighted fuse + feather paste, B = MRF + seam leveling + Poisson).

python -m server.vhuman.agentic.stages.run_face_texture --candidate C --views DIR [--raw] [--lighting L.json]
       --out OUT [--search] [--byte-exact]
Inputs: the candidate's photo texture (skin_basecolor.png, coverage = photo protection mask) and generated views.
With --lighting (Stage 1 lighting.json for the same views) each view's projected colours are delit by its SH.
Writes OUT/basecolor_{A,B}.png, debug maps (source view, protection mask, boundary band, confidence n.v^2,
correction magnitude), metrics.json, report.json. Never writes into the candidate.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ...reconstruction import generated_skin as skin
from ...reconstruction.mv_texture import fuse
from ...reconstruction.reference import linear_to_srgb, srgb_to_linear
from ...reconstruction.view_acceptance import srgb_to_lab
from ..vram import VramGuard
from . import face_texture as FT
from . import lighting as LT
from .run_lighting import load

SPEC = {'stage': 'face_texture', 'params': [
    {'name': 'mrf_smooth', 'lo': 0, 'hi': 3, 'default': .5, 'region': 'view_select'},
    {'name': 'level_log_smooth', 'lo': -2, 'hi': 2, 'default': 0, 'region': 'seam_level'},
    {'name': 'band_mm', 'lo': 4, 'hi': 32, 'default': 12, 'region': 'photo_boundary'},
    {'name': 'photo_band_mm', 'lo': 0, 'hi': 8, 'default': 3, 'region': 'photo_boundary'},
    {'name': 'log_photo_colour', 'lo': -3, 'hi': 0, 'default': -.5, 'region': 'photo'},
    {'name': 'max_correction', 'lo': .01, 'hi': .12, 'default': .06, 'region': 'photo'}]}


def to8(lin):
    return np.uint8(np.clip(linear_to_srgb(np.clip(lin, 0, 1)) * 255 + .5, 0, 255))


def method_A(colors, weights, photo, seen, points, feather_mm=10.):
    gen, support, _, _ = fuse(colors, weights)
    blend = skin.unseen_weight(points, seen, distance=feather_mm * .001) * np.clip(support / .05, 0, 1)
    out = photo * (1 - blend[:, None]) + gen * blend[:, None]
    out[seen] = photo[seen]
    return out, support


def method_B(colors, weights, photo, seen, points, edges, p, byte_exact=False):
    lab = FT.view_labels(colors, weights, edges, smooth=p['mrf_smooth'])
    lev, _ = FT.level_seams(colors, lab, edges, smooth=10 ** p['level_log_smooth'])
    support = np.clip(weights.max(0) / .05, 0, 1)
    # Unseen-by-any-view texels keep the nearest leveled colour (same policy as mv_texture.fill_unsupported).
    lev, support2 = fill(points, lev, lab >= 0)
    out, corr, band = FT.composite(photo, seen, lev, np.maximum(support, .2 * (lab < 0)), points, edges,
                                   band_mm=p['band_mm'], photo_band_mm=p.get('photo_band_mm', 3.), photo_colour=10 ** p['log_photo_colour'],
                                   byte_exact=byte_exact, max_correction=p.get('max_correction', .06))
    return out, dict(labels=lab, corr=corr, band=band, support=support)


def fill(points, col, ok):
    from scipy.spatial import cKDTree
    col = col.copy()
    if ok.any() and (~ok).any():
        _, j = cKDTree(points[ok]).query(points[~ok], k=8)
        col[~ok] = col[ok][j].mean(1)
    return col, ok


def boundaries(edges, labels, seen):
    l0, l1 = labels[edges[:, 0]], labels[edges[:, 1]]
    return ((l0 != l1) & (l0 >= 0) & (l1 >= 0) & ~seen[edges[:, 0]] & ~seen[edges[:, 1]]) | \
        (seen[edges[:, 0]] != seen[edges[:, 1]])


def heldout(colors, weights, photo, seen, points, edges, fn):
    """Leave one view out; dE of the composite vs that view on texels it sees that are not photo texels and that
    another view also sees (agreement with an unseen-by-the-fit observation)."""
    V = len(colors)
    errs = []
    for k in range(V):
        keep = [v for v in range(V) if v != k]
        out = fn(colors[keep], weights[keep])
        m = (weights[k] > .05) & ~seen & ((weights[keep] > .01).sum(0) >= 1)
        if m.sum() < 50:
            continue
        a = srgb_to_lab(to8(out[m]).astype(float))
        b = srgb_to_lab(to8(colors[k, m]).astype(float))
        errs.append(float(np.linalg.norm(a - b, axis=1).mean()))
    return float(np.mean(errs)) if errs else float('nan')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--views', required=True)
    ap.add_argument('--raw', action='store_true')
    ap.add_argument('--lighting')
    ap.add_argument('--out', required=True)
    ap.add_argument('--atlas', type=int, default=256)
    ap.add_argument('--search', action='store_true')
    ap.add_argument('--byte-exact', action='store_true')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with VramGuard('face_texture') as g:
        d = load(a.candidate, a.views, a.atlas, a.raw)
        from ...reconstruction import mv_texture
        _, base, observed = mv_texture.load(a.candidate)
        valid = d['valid']
        base_r = np.asarray(Image.fromarray(base).resize((a.atlas, a.atlas), Image.Resampling.LANCZOS))
        obs_r = np.asarray(Image.fromarray(np.uint8(observed * 255)).resize((a.atlas, a.atlas))) > 127
        photo = srgb_to_linear(base_r[valid] / 255.)
        seen = obs_r[valid]
        C, W, P, N = d['colors'], d['weights'], d['points'], d['normals']
        if a.lighting:
            rec = json.loads(Path(a.lighting).read_text())
            assert rec['views'] == [v['name'] for v in d['views']], 'lighting views differ'
            L = np.array(rec['sh'])
            C = np.stack([np.clip(C[v] / LT.view_shading(L[v], N, N[W[v] > .01], mask=W[v] > .01), 0, 1)
                          for v in range(len(C))])
        # Generators relight: match the generated level to the photo where both exist (as mv_texture.bake).
        gen0, sup0, _, _ = fuse(C, W)
        both = seen & (sup0 > .05)
        gain = np.median(photo[both], 0) / np.maximum(np.median(gen0[both], 0), 1e-6) if both.sum() > 500 else np.ones(3)
        C = np.clip(C * gain[None, None], 0, 1)
        E = FT.knn_graph(P, k=6)
        from ..spec import StageSpec
        spec = StageSpec.from_json(SPEC)
        p = spec.defaults()
        search = None
        if a.search:
            from ..loop import run_stage
            metric = lambda r: r['heldout'] + .5 * r['seam']

            def render(v):
                fnB = lambda c, w: method_B(c, w, photo, seen, P, E, v)[0]
                o, info = method_B(C, W, photo, seen, P, E, v)
                return {'heldout': heldout(C, W, photo, seen, P, E, fnB),
                        'seam': FT.seam_energy(o, E, boundaries(E, info['labels'], seen))['mean']}
            search = run_stage(spec, out / 'search', render, metric, iters=3, popsize=6)
            p = search['values']
        outA, supA = method_A(C, W, photo, seen, P)
        outB, info = method_B(C, W, photo, seen, P, E, p, a.byte_exact)
        bnd = boundaries(E, info['labels'], seen)
        fnA = lambda c, w: method_A(c, w, photo, seen, P)[0]
        fnB = lambda c, w: method_B(c, w, photo, seen, P, E, p, a.byte_exact)[0]
        pb = seen[E[:, 0]] != seen[E[:, 1]]
        vb = bnd & ~pb

        def ms(o, fn):
            return {'seam': FT.seam_energy(o, E, bnd), 'seam_photo_boundary': FT.seam_energy(o, E, pb),
                    'seam_view_boundary': FT.seam_energy(o, E, vb), 'heldout_dE': heldout(C, W, photo, seen, P, E, fn)}
        metrics = {
            'A': ms(outA, fnA),
            'B': ms(outB, fnB),
            'photo_correction': {
                'max_outside_band': float(info['corr'][seen & ~info['band']].max(initial=0)),
                'max_in_band': float(info['corr'][seen & info['band']].max(initial=0)),
                'p95': float(np.percentile(info['corr'][seen], 95)) if seen.any() else 0.0,
                'photo_texels_in_band': int((seen & info['band']).sum()), 'photo_texels': int(seen.sum())},
            'params': p, 'gain': gain.tolist(), 'byte_exact': a.byte_exact}

        def atlas(vals, fill_value=0):
            im = np.full(valid.shape + np.shape(vals)[1:], fill_value, dtype=np.asarray(vals).dtype)
            im[valid] = vals
            return im
        Image.fromarray(atlas(to8(outA))).save(out / 'basecolor_A.png')
        Image.fromarray(atlas(to8(outB))).save(out / 'basecolor_B.png')
        pal = np.array([[0, 0, 0], [230, 80, 60], [60, 160, 230], [240, 200, 40], [120, 200, 90], [180, 90, 220],
                        [250, 140, 30]], np.uint8)
        Image.fromarray(atlas(pal[info['labels'] + 1])).save(out / 'debug_source_view.png')
        Image.fromarray(atlas(np.uint8(seen * 255))).save(out / 'debug_protection.png')
        Image.fromarray(atlas(np.uint8(info['band'] * 255))).save(out / 'debug_band.png')
        Image.fromarray(atlas(np.uint8(np.clip(np.sqrt(W.max(0)), 0, 1) * 255))).save(out / 'debug_confidence.png')
        Image.fromarray(atlas(np.uint8(np.clip(info['corr'] * 4, 0, 1) * 255))).save(out / 'debug_correction.png')
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1, default=str))
    (out / 'report.json').write_text(json.dumps({'runtime_s': round(time.time() - t0, 1), **g.record(),
                                                 'inputs': vars(a), 'synthetic_texels': int((~seen).sum())}, indent=1))
    print(json.dumps({k: metrics[k] for k in ('A', 'B', 'photo_correction', 'params')}, default=str))


if __name__ == '__main__':
    main()
