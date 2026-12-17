"""Stage 4a CLI: iris plate + gradient-free sclera fit + eye metrics.

python -m server.vhuman.agentic.stages.run_eyeball --front PORTRAIT [--view V ...] --out OUT [--iters 8]
Runs eye_personalize (iris plate, baseline sclera mapping A) into OUT/personalize, then CMA-ES over the procedural
sclera colour parameters (B) per photo statistics pooled over both eyes and all sources. Writes OUT/eyeball.json
(A vs B sclera error, iris strip correlations, overrides for offline_assets) and OUT/sclera_AB.png.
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
from . import eyeball as EB


def a_values(overrides):
    """Baseline A (eye_personalize.sclera_params) expressed in this stage's parameters."""
    s = overrides.get('sclera', {})
    v = {n: d for n, _, _, d in EB.PARAMS}
    if s.get('use_custom_tint'):
        from ...reconstruction.view_acceptance import srgb_to_lab
        from ...eye import optics
        lab = srgb_to_lab(optics.linear_to_srgb(np.clip(np.array(s['tint']), 0, 1)) * 255)
        v.update(tint_a=float(lab[1]), tint_b=float(lab[2]))
    for k in ('vascularity_intensity', 'vascularity_coverage'):
        if k in s:
            v[k] = float(s[k])
    return v


def swatch(lab, size=96):
    from ...reconstruction.vita_shades import lab_to_linear_rgb
    from ...eye import optics
    lab = np.asarray(lab)
    n = min(len(lab), size * size)
    idx = np.random.default_rng(0).choice(len(lab), n, replace=len(lab) < n)
    rgb = np.array([lab_to_linear_rgb(x) for x in lab[idx]])
    img = (optics.linear_to_srgb(np.clip(rgb, 0, 1)) * 255).astype(np.uint8)
    img = img[np.argsort(lab[idx][:, 1])]
    return np.resize(img, (size, size, 3))


def main(argv=None, *, extracted=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--front', required=True)
    ap.add_argument('--view', action='append', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--popsize', type=int, default=10)
    a = ap.parse_args(argv)
    from ...face_parsing import FaceParser
    from ...reconstruction import eye_personalize as EP
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with VramGuard('eyeball', strict=False) as g:  # CPU-only stage; the guard reads device-global VRAM
        report = EP.personalize(a.front, a.view, out / 'personalize')
        rows = EP.extract_plates([a.front] + a.view, parser=FaceParser())
        if extracted is not None:
            extracted.extend(rows)
        pix, radii, plates = [], [], []
        for r in rows:
            if r.get('plate') is None:
                continue
            if not EP.gate(r['plate'].quality):
                plates.append(r['plate'])
            lab, rad = EB.sclera_pixels(r['crop'], r['plate'], r.get('eye_mask'))
            if len(lab) >= 30:
                pix.append(lab)
                radii.append(rad)
        rec = dict(front=a.front, views=a.view, personalize_status=report['status'])
        n_pix = int(sum(len(x) for x in pix))
        if n_pix < EB.MIN_PIXELS:
            rec['sclera'] = f'{n_pix} sclera pixels < {EB.MIN_PIXELS}: too little evidence, procedural defaults kept'
        else:
            lab = np.concatenate(pix)
            target = EB.photo_stats(lab)
            ob = EB.ScleraObjective(target, float(np.median(radii)))
            spec = StageSpec.from_json(EB.spec_json())
            va = a_values(report.get('eye_param_overrides', {}))
            score_a = ob.metric(ob.render(va))
            score_def = ob.metric(ob.render(spec.defaults()))
            res = run_stage(spec, out / 'search_sclera', ob.render, ob.metric, iters=a.iters, popsize=a.popsize,
                            init=va)
            vb = res['values']
            score_b = ob.metric(ob.render(vb))
            keep_b = score_b < score_a
            p = EB.params_for(vb if keep_b else va)
            rec.update(target=dict(L=target[0], a=target[1], b=target[2], a_spread=target[3], pixels=int(len(lab))),
                       sclera_error=dict(defaults=score_def, A=score_a, B=score_b), A=va, B=vb, chosen='B' if keep_b else 'A',
                       overrides=dict(sclera={k: p['sclera'][k] for k in ('use_custom_tint', 'tint', 'vascularity_intensity',
                                                                          'vascularity_coverage')}),
                       limbus_px_median=float(np.median(radii)))
            Image.fromarray(np.concatenate([EB_sw for EB_sw in (swatch(lab), swatch(ob.render(va)), swatch(ob.render(vb)))], 1)).save(out / 'sclera_AB.png')
        rec['iris'] = dict(plates_accepted=len(plates), strip_correlation=EB.iris_correlations(plates) if len(plates) > 1 else [])
    rec.update(g.record(), seconds=round(time.time() - t0, 1))
    (out / 'eyeball.json').write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec.get(k) for k in ('personalize_status', 'sclera_error', 'chosen', 'iris', 'peak_vram_gb')}, default=float))


if __name__ == '__main__':
    main()
