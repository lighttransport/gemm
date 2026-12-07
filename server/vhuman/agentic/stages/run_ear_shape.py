"""Stage 3 CLI: refit both ears by CMA-ES against parsed side-view ear masks.

python -m server.vhuman.agentic.stages.run_ear_shape --candidate C --source DIR[:gen] [--source ...] --out OUT
Each source directory holds view_right.png / view_left.png (and optionally view_back.png). ':gen' marks a generated
source (soft target, lower weight); photo sources are full-weight. Ear masks come from BiSeNet (left_ear|right_ear,
since one ear is visible per side view) and are aggregated per view by a per-pixel median over sources.
Writes OUT/ear_shape.json (params per side, IoUs before/after, front lock), OUT/geometry_ears.npz (captured points
with refit ears; the candidate is not modified), OUT/sheet_<view>.png overlays, agent logs per side.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..loop import run_stage
from ..spec import StageSpec
from ..vram import VramGuard
from . import ear_shape as ES

SIDE_VIEWS = {1: ('right', 'back'), -1: ('left', 'back')}


def parse_masks(sources, views, res, parsing_model=None):
    from ...face_parsing import FaceParser, LABELS
    parser = FaceParser(model=parsing_model)
    ear_l = [LABELS.index('left_ear'), LABELS.index('right_ear')]
    out = {}
    for name in views:
        masks, gen_flags = [], []
        for src, gen in sources:
            f = Path(src) / f'view_{name}.png'
            if not f.exists():
                continue
            im = np.asarray(Image.open(f).convert('RGB').resize((768, 768)))
            lab, conf = parser.predict(im)
            m = np.isin(lab, ear_l) & (conf >= .5)
            masks.append(np.asarray(Image.fromarray(np.uint8(m * 255)).resize((res, res))) > 127)
            gen_flags.append(gen)
        if masks:
            out[name] = (ES.median_mask(masks), all(gen_flags), len(masks))
    return out


def overlay(render, target, path):
    im = np.zeros(render.shape + (3,), np.uint8)
    im[target] = [0, 160, 255]
    im[render] = [255, 80, 40]
    im[render & target] = [255, 255, 255]
    Image.fromarray(im).save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--source', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--res', type=int, default=384)
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--include-back', action='store_true', help='also fit the back view silhouette')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from ...rig.gnm_model import GNMModel
    with np.load(Path(a.candidate) / 'geometry.npz', allow_pickle=False) as z:
        P = z['captured'][0].astype(float)
        T = z['triangles']
    m = GNMModel()
    ear_mask = m.group('ears')[m.group('skin_exterior')]
    assert len(ear_mask) == len(P), 'candidate is not GNM skin_exterior topology'
    sources = [(s.split(':')[0], s.endswith(':gen')) for s in a.source]
    rec = {'candidate': a.candidate, 'sources': sources, 'sides': {}}
    newP = P.copy()
    with VramGuard('ear_shape') as g:
        masks = parse_masks(sources, ('right', 'left', 'back'), a.res)
        rec['targets'] = {k: {'generated': v[1], 'n_sources': v[2], 'pixels': int(v[0].sum())} for k, v in masks.items()}
        for side, sname in ((1, 'right'), (-1, 'left')):
            views = [v for v in SIDE_VIEWS[side] if v in masks and (v != 'back' or a.include_back)]
            if not views:
                rec['sides'][sname] = {'skipped': 'no target mask'}
                continue
            targets = [(v, masks[v][0], masks[v][1]) for v in views]
            ob = ES.EarObjective(P, T, ear_mask, side, targets, res=a.res)
            spec = StageSpec.from_json(ES.spec_json(sname))
            before = ob.render(spec.defaults())
            res = run_stage(spec, out / f'search_{sname}', ob.render, ob.metric, iters=a.iters, popsize=a.popsize)
            after = ob.render(res['values'])
            sub = ES.deform(P, ob.setup, res['values'])
            newP[ob.setup['idx']] = sub[ob.setup['idx']]
            for v in views:
                r = ES.ear_silhouette(sub, T, ob.ear_tri, ob.frame, ob.cams[v], a.res)
                overlay(r, masks[v][0], out / f'overlay_{sname}_{v}.png')
            rec['sides'][sname] = {'params': res['values'], 'before': before, 'after': after,
                                   'metric_before': ob.metric(before), 'metric_after': ob.metric(after)}
    np.savez_compressed(out / 'geometry_ears.npz', captured=newP[None].astype(np.float32))
    rec['report'] = {'runtime_s': round(time.time() - t0, 1), **g.record()}
    (out / 'ear_shape.json').write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('before', 'after', 'skipped')}
                      for k, v in rec['sides'].items()}, default=str))


if __name__ == '__main__':
    main()
