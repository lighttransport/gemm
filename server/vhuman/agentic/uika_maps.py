"""Per-texel scores of baked skin maps against MetaHuman ground truth in GNM UV (plan-tex.md step 1).

usage: python -m server.vhuman.agentic.uika_appearance --maps --modes gmr2ear ... [--ids ...] [--out DIR]

For every ear_bench_<mode>/<id> run, the bake in recon/geometry/reconstruction/front (skin_basecolor, skin_normal,
skin_coverage) is compared with the subject's MetaHuman tex/{basecolor,cavity,normal}.png resampled into GNM UV through
binding_v1/texel_map_1024.npz, at the bake's resolution. Texels split into observed (skin_coverage) and filled.
  albedo: linear RMSE after the per-subject per-channel gain (median ratio on observed texels);
  normal: angular error (deg, mean / p90) against MH normal.png converted to GNM tangent space (normal_map.convert),
          with the flat map as the baseline;
  detail: correlation of the band-pass (DoG sigma 1..4 texels at 1024, scaled to the bake res) of the bake luminance and
          of the bake normal's slope against GT cavity and GT albedo band-pass.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

FRONT = Path('recon/geometry/reconstruction/front')


def _lin(x):
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)


@lru_cache(maxsize=8)
def ground_truth(sid):
    """MH maps resampled to GNM UV at 1024: linear albedo, cavity (scalar), tangent normal (unit, Blender), valid."""
    from ..metahuman.binding import evaluate, load_binding
    from ..metahuman.normal_map import convert
    from ..metahuman.register import OUT_DIR, resample
    from ..metahuman.samples import load_sample, texture, to_vhuman
    from .ear_bench import V1
    d = V1/'samples'/sid
    tmap = dict(np.load(OUT_DIR/'texel_map_1024.npz'))
    albedo, ok = resample(_lin(texture(d, 'basecolor')[..., :3]/255.), tmap)
    cavity, _ = resample(texture(d, 'cavity')[..., :1]/255., tmap)
    s = load_sample(d)
    mh_v = to_vhuman(s['face']['head'][0]).astype(np.float64)
    normal, nok = convert(np.asarray(Image.open(d/'tex'/'normal.png')), mh_v, evaluate(load_binding(), mh_v), tmap)
    return albedo, cavity[..., 0], normal.astype(np.float32), ok, ok & nok


def _down(x, res):
    """Area-average a 1024 map (H,W[,C]) to res (power-of-two divisor)."""
    f = x.shape[0]//res
    if f == 1:
        return x
    return x.reshape(res, f, res, f, *x.shape[2:]).mean((1, 3))


def _read(path, res):
    img = Image.open(path)
    if img.size != (res, res):
        img = img.resize((res, res), Image.BILINEAR)
    return np.asarray(img, np.float32)/255.


def _bandpass(x, mask, s1, s2):
    m = mask.astype(np.float32)

    def blur(s):
        return gaussian_filter(x*m, s)/np.maximum(gaussian_filter(m, s), 1e-6)
    return blur(s1)-blur(s2)


def _corr(a, b, m):
    if m.sum() < 100:
        return float('nan')
    a, b = a[m]-a[m].mean(), b[m]-b[m].mean()
    return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-12))


def _angles(n, gt, m):
    n = n/np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    g = gt/np.maximum(np.linalg.norm(gt, axis=-1, keepdims=True), 1e-6)
    return np.degrees(np.arccos(np.clip((n*g).sum(-1), -1, 1)))[m]


@lru_cache(maxsize=4)
def _cavity_mean(res):
    import os
    path = Path(os.environ.get('VHUMAN_MH_MODELS', '/mnt/nvme01/models/vhuman-mh'))/'skin_prior_v2.npz'
    if not path.is_file():
        return None
    with np.load(path) as z:
        if 'cavity_mean' not in z.files:
            return None
        c = z['cavity_mean'].astype(np.float32)
    c = c if c.ndim == 2 else c[..., 0]
    return _down(c, res)


def score_bake(sid, front, res=None):
    """Scores for one bake folder: dict region -> metrics, with baselines."""
    front = Path(front)
    if res is None:
        res = Image.open(front/'skin_basecolor.png').size[0]
    if 1024 % res:
        raise ValueError('bake res must divide 1024')
    gt_a, gt_c, gt_n, ok, nok = ground_truth(sid)
    gt_a, gt_c = _down(gt_a, res), _down(gt_c, res)
    gt_n = _down(gt_n, res)
    ok = _down(ok.astype(np.float32), res) > .99
    nok = _down(nok.astype(np.float32), res) > .99
    base = _lin(_read(front/'skin_basecolor.png', res)[..., :3])
    normal = _read(front/'skin_normal.png', res)[..., :3]*2-1
    observed = _read(front/'skin_coverage.png', res)
    observed = (observed if observed.ndim == 2 else observed[..., 0]) > .5
    covered = base.sum(-1) > 1e-4
    regions = dict(observed=ok & covered & observed, filled=ok & covered & ~observed)
    gain = np.median(gt_a[regions['observed']], 0)/np.maximum(np.median(base[regions['observed']], 0), 1e-4) \
        if regions['observed'].sum() > 100 else np.ones(3)
    a = base*gain
    s = res/1024.
    s1, s2 = max(1.*s, .5), max(4.*s, 1.)
    lum = np.log(np.maximum(a.mean(-1), 1e-4)); glum = np.log(np.maximum(gt_a.mean(-1), 1e-4))
    hp, ghp, chp = _bandpass(lum, ok & covered, s1, s2), _bandpass(glum, ok, s1, s2), _bandpass(gt_c, ok, s1, s2)
    slope = np.linalg.norm(normal[..., :2], axis=-1)
    nhp = _bandpass(slope, ok & covered, s1, s2)
    flat = np.zeros_like(gt_n); flat[..., 2] = 1
    cav = _read(front/'skin_cavity.png', res) if (front/'skin_cavity.png').is_file() else None
    cmean = _cavity_mean(res)
    out = dict(res=int(res), gain=[float(x) for x in gain])
    for name, m in regions.items():
        mn = m & nok
        ang, angf = _angles(normal, gt_n, mn), _angles(flat, gt_n, mn)
        out[name] = dict(
            texels=int(m.sum()),
            albedo_rmse=float(np.sqrt(((a-gt_a)[m]**2).mean())) if m.any() else float('nan'),
            normal_deg_mean=float(ang.mean()) if len(ang) else float('nan'),
            normal_deg_p90=float(np.percentile(ang, 90)) if len(ang) else float('nan'),
            flat_deg_mean=float(angf.mean()) if len(angf) else float('nan'),
            detail_albedo_corr=_corr(hp, ghp, m),
            detail_cavity_corr=_corr(-hp, chp, m),         # cavity bright = open skin; dark albedo HP = pore/crease
            normal_cavity_corr=_corr(-nhp, chp, m),
            cavity_corr=_corr(cav, gt_c, m) if cav is not None else float('nan'),
            cavity_rmse=float(np.sqrt(((cav-gt_c)[m]**2).mean())) if cav is not None and m.any() else float('nan'),
            cavity_mean_corr=_corr(cmean, gt_c, m) if cmean is not None else float('nan'))
    return out


def run(root, modes, ids, out):
    rows = []
    for mode in modes:
        for sid in ids:
            front = Path(root)/f'ear_bench_{mode}'/sid/FRONT
            if not (front/'skin_basecolor.png').is_file():
                print('missing', front, flush=True)
                continue
            r = score_bake(sid, front)
            rows.append(dict(mode=mode, subject=sid, **r))
            print(mode, sid, json.dumps({k: r[k] for k in ('observed', 'filled')}), flush=True)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out/'maps.json').write_text(json.dumps(rows, indent=1)+'\n')
    md = summarize(rows)
    (out/'maps.md').write_text(md)
    print(md)
    return rows


KEYS = ('albedo_rmse', 'normal_deg_mean', 'normal_deg_p90', 'flat_deg_mean', 'detail_albedo_corr', 'detail_cavity_corr',
        'normal_cavity_corr', 'cavity_corr', 'cavity_rmse', 'cavity_mean_corr')


def summarize(rows):
    lines = ['| Mode | Texels | N | albedo RMSE | normal deg | p90 | flat deg | HP-albedo r | HP-cavity r | N-cavity r '
             '| cavity r | cavity RMSE | prior-mean cavity r |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for mode in dict.fromkeys(r['mode'] for r in rows):
        for region in ('observed', 'filled'):
            sel = [r[region] for r in rows if r['mode'] == mode]
            v = [np.nanmean([s[k] for s in sel]) for k in KEYS]
            lines.append(f'| {mode} | {region} | {len(sel)} | {v[0]:.4f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} | '
                         f'{v[4]:.3f} | {v[5]:.3f} | {v[6]:.3f} | {v[7]:.3f} | {v[8]:.4f} | {v[9]:.3f} |')
    return '\n'.join(lines)+'\n'
