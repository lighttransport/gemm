"""Stage 1 CLI: joint SH lighting + low-frequency UV albedo on a candidate's multiview images.

python -m server.vhuman.agentic.stages.run_lighting --candidate C --views DIR --out OUT [--search]
Writes OUT/lighting.json (per-view SH, chosen hyperparameters, spreads), OUT/albedo_low.png (atlas),
OUT/delit_<view>.png (texture-source images; geometry/landmarks keep using the originals) and report.json
(runtime, peak VRAM: CPU-only stage). Compares against the existing per-view delight (mv_delight).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ...reconstruction import generated_skin as skin
from ...reconstruction import mv_conditioning as cond
from ...reconstruction import mv_texture
from ...reconstruction.mv_delight import delight as per_view_delight
from ...reconstruction.reference import linear_to_srgb, srgb_to_linear
from ..vram import VramGuard
from . import lighting as LT

HORIZONTAL = ('front', 'right', 'back', 'left')


def view_path(views_dir, name, raw):
    # raw: each view's independent editor output; otherwise the sequential composite (overlaps are re-renders).
    return Path(views_dir) / (f'{name}/edited.png' if raw else f'view_{name}.png')


def load(candidate, views_dir, atlas_res=256, raw=False):
    frame, views = mv_texture.conditions(candidate)
    views = [v for v in views if v['name'] in HORIZONTAL and view_path(views_dir, v['name'], raw).exists()]
    res = views[0]['depth'].shape[0]
    images = [np.asarray(Image.open(view_path(views_dir, v['name'], raw)).convert('RGB').resize((res, res)))
              for v in views]
    geometry, _, _ = mv_texture.load(candidate)
    valid, points, normals = skin.atlas_surface(geometry, atlas_res)
    yy, xx = np.nonzero(valid)
    uv = np.stack([(xx + .5) / atlas_res, (yy + .5) / atlas_res], 1)
    colors, weights = cond.project_views(frame, views, images, points, normals)
    return dict(frame=frame, views=views, images=images, valid=valid, points=points, normals=normals, uv=uv,
                colors=colors, weights=weights)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--views', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--atlas', type=int, default=256)
    ap.add_argument('--raw', action='store_true', help='use <view>/edited.png (independent edits)')
    ap.add_argument('--hyper', help='JSON {grid, smooth, huber} (e.g. from a previous search)')
    ap.add_argument('--search', action='store_true', help='choose grid/smooth/huber by CMA-ES on held-out views')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with VramGuard('lighting') as g:
        d = load(a.candidate, a.views, a.atlas, a.raw)
        C, W, P, N, UV = d['colors'], d['weights'], d['points'], d['normals'], d['uv']
        hp = dict(grid=16, smooth=1.0, huber=1.5)
        search = None
        if a.hyper:
            hp = json.loads(a.hyper)
        elif a.search:
            hp, search = LT.choose(C, W, N, UV, out / 'search')
        fit = LT.joint_fit(C, W, N, UV, **hp)
        joint = LT.delight_colors(C, fit, N)
        # Baseline: existing per-view delight, re-projected.
        pv_imgs = [per_view_delight(im, v['normal'], v['valid'])[0] for v, im in zip(d['views'], d['images'])]
        pv, _ = cond.project_views(d['frame'], d['views'], pv_imgs, P, N)
        spreads = {'raw': LT.cross_view_spread(C, W), 'per_view_delight': LT.cross_view_spread(pv, W),
                   'joint': LT.cross_view_spread(joint, W)}
        held = LT.heldout_error(C, W, N, UV, **hp)
        # Delit view images (texture sources): divide each view's SH shading at its per-pixel normals.
        for i, v in enumerate(d['views']):
            n = np.asarray(v['normal'], float) * 2 - 1
            rgb = srgb_to_linear(d['images'][i] / 255.)
            s = LT.view_shading(fit['L'][i], n.reshape(-1, 3), N[W[i] > .01],
                                mask=v['valid'].reshape(-1)).reshape(rgb.shape)
            outimg = np.where(v['valid'][..., None], np.clip(rgb / s, 0, 1), rgb)
            Image.fromarray(np.uint8(np.clip(linear_to_srgb(outimg) * 255 + .5, 0, 255))).save(out / f"delit_{v['name']}.png")
        atlas = np.zeros((a.atlas, a.atlas, 3))
        atlas[d['valid']] = fit['albedo_low']
        Image.fromarray(np.uint8(np.clip(linear_to_srgb(np.clip(atlas, 0, 1)) * 255 + .5, 0, 255))).save(out / 'albedo_low.png')
    rec = {'schema': 'vhuman.agentic.lighting.v1', 'candidate': str(a.candidate), 'views_dir': str(a.views), 'raw': a.raw,
           'views': [v['name'] for v in d['views']], 'hyper': hp, 'sh': fit['L'].tolist(), 'log_rms': fit['log_rms'],
           'cross_view_spread': spreads, 'heldout_log_rms': held, 'search': search}
    (out / 'lighting.json').write_text(json.dumps(rec, indent=1, default=str))
    (out / 'report.json').write_text(json.dumps({'runtime_s': round(time.time() - t0, 1), **g.record()}, indent=1))
    print(json.dumps({'spread': spreads, 'heldout': held, 'hyper': hp, 'runtime_s': round(time.time() - t0, 1)}))


if __name__ == '__main__':
    main()
