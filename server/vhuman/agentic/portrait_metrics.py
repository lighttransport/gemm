"""Texture metrics on real/synthetic portraits (no ground truth), read from a bake's VHUMAN_BAKE_DEBUG dump.

usage: python -m server.vhuman.agentic.portrait_metrics [--json OUT.json] NAME=DBG_DIR ...

All values x100 except lf_* and hf. Lower is better except hf (fill/observed detail ratio, 1 = matched).
  lf_med/lf_p90  observed->fill LF log-lum step at border texels (Gaussian 6 texels each side)
  hf             MAD std of high-pass log-lum, fill band / observed band
  mott           std of band-pass log-lum (G3 - G12 texels) inside the observed region
  dchrR          fill-vs-observed log-chroma difference not explained by the prior mean's regional colour
  dipL/dipC      photographed rim (0-4 mm from the fill) vs interior (12-24 mm), prior-relative lum / chroma
  warm/cool      p95 of 3-texel-smoothed prior-relative log R/G (log B/G) over its face median, measured texels
  asymL/asymC    median |left - right| of 6 mm-smoothed log-lum / log-chroma between mirrored observed texels
  lum            median linear luminance of the photographed face texels (plain value, neither x100 nor lower-is-better)
  tone           its percentile among 167 MetaHuman base colours: 100 = brighter than any real skin tone in that set
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

LUM = np.array([.2126, .7152, .0722])
_PRIOR = {}
MH_TONE = np.array([(0, .015), (1, .019), (5, .023), (50, .139), (95, .359), (99, .389), (100, .41)])      # (percentile, face luminance)


def _mb(x, m, s):
    m = m.astype(float)
    if x.ndim == 3:
        return np.stack([_mb(x[..., c], m, s) for c in range(x.shape[-1])], -1)
    return gaussian_filter(x*m, s)/np.maximum(gaussian_filter(m, s), 1e-6)


def _mad(x):
    return 1.4826*np.median(np.abs(x - np.median(x)))


def prior_log(res, path=None):
    """Log of the skin prior mean on a res x res atlas (NaN outside the prior's face region)."""
    if res not in _PRIOR:
        from PIL import Image
        from ..reconstruction.skin_prior import SkinPrior
        path = path or Path(os.environ.get('VHUMAN_MH_MODELS', '/mnt/nvme01/models/vhuman-mh'))/'skin_prior_v2.npz'
        p = SkinPrior(path)
        rec = p.reconstruct(dict(lf=np.zeros(p.lf_basis.shape[0], np.float32), hf=None, res=p.res))
        _PRIOR[res] = np.stack([np.asarray(Image.fromarray(rec[..., c], 'F').resize((res, res), Image.BILINEAR)) for c in range(3)], -1)
    return _PRIOR[res]


def seam(b, obs, cov):
    fill = cov & ~obs
    L = np.log(np.maximum(b @ LUM, 1e-4))
    do = distance_transform_edt(obs); df = distance_transform_edt(~obs)
    border = obs & (do <= 1.5) & (gaussian_filter(fill.astype(float), 2) > .05)
    step = (_mb(L, obs, 6) - _mb(L, fill, 6))[border]
    inner = binary_erosion(cov, iterations=2)
    so = _mad((L - _mb(L, obs, 1.5))[obs & (do >= 2) & (do <= 12) & inner])
    sf = _mad((L - _mb(L, fill, 1.5))[fill & (df >= 2) & (df <= 12) & inner])
    return dict(lf_med=float(np.median(np.abs(step))), lf_p90=float(np.percentile(np.abs(step), 90)), hf=float(sf/max(so, 1e-9)))


def measure(dump, key='completed', prior=None):
    """dump: directory holding complete.npz. prior: optional (res, res, 3) log prior mean (tests); default = skin prior."""
    z = np.load(Path(dump)/'complete.npz')
    r = int(z['res']); yy, xx, P, m = z['yy'], z['xx'], z['points'], z['measured']
    closed = z['closed'] if 'closed' in z.files else np.zeros_like(m)
    col = z[key]
    b = np.zeros((r, r, 3)); b[yy, xx] = col
    obs = np.zeros((r, r), bool); obs[yy[m], xx[m]] = True
    cov = np.zeros((r, r), bool); cov[yy, xx] = True
    out = seam(b, obs, cov)
    s = r/1024
    it = lambda n: max(1, int(round(n*s)))
    L = np.log(np.maximum(b @ LUM, 1e-4)); lg = np.log(np.maximum(b, 1e-4))
    pl = prior_log(r) if prior is None else prior
    # mottling inside the photographed region
    region = binary_erosion(binary_dilation(obs, iterations=it(6)), iterations=it(6)) & cov
    core = binary_erosion(region, iterations=it(8))
    out['mott'] = float(np.std((_mb(L, cov, 3*s) - _mb(L, cov, 12*s))[core]))*100
    # fill vs observed hue beyond the prior's own regional colour
    far = binary_dilation(obs, iterations=it(60)) & cov & ~obs
    ch = lambda a, k: np.array([np.median(a[k][:, 0] - a[k][:, 1]), np.median(a[k][:, 2] - a[k][:, 1])])
    out['dchrR'] = float(np.linalg.norm((ch(lg, far) - ch(lg, obs)) - (ch(pl, far) - ch(pl, obs))))*100 if far.any() else 0.
    # rim dip (surface distances)
    plt = pl[yy, xx]; face = np.isfinite(plt).all(1)
    rel = np.log(np.maximum(col, 1e-4)) - plt
    fill = ~m & ~closed & face
    out['dipL'] = out['dipC'] = float('nan')
    if fill.any() and m.any():
        near = cKDTree(P[m]).query(P[fill], distance_upper_bound=.03)[0]
        fid = np.flatnonzero(fill)[near < .03]
        if len(fid):
            dd = cKDTree(P[fid]).query(P, distance_upper_bound=.03)[0]*1e3
            rim = m & face & (dd < 4); inn = m & face & (dd >= 12) & (dd < 24)
            if rim.sum() > 50 and inn.sum() > 50:
                c2 = lambda k: np.median(rel[k][:, [0, 2]] - rel[k][:, [1]], 0)
                out['dipL'] = float(np.median(rel[rim].mean(1)) - np.median(rel[inn].mean(1)))*100
                out['dipC'] = float(np.linalg.norm(c2(rim) - c2(inn)))*100
    # warm / cool excess on photographed face texels
    fm = obs & np.isfinite(pl).all(-1)
    relmap = _mb(np.where(fm[..., None], lg - np.nan_to_num(pl), 0.), fm, 3*s)
    rg = (relmap[..., 0] - relmap[..., 1])[fm]; bg = (relmap[..., 2] - relmap[..., 1])[fm]
    out['warm'] = float(np.percentile(rg - np.median(rg), 95))*100
    out['cool'] = float(np.percentile(bg - np.median(bg), 95))*100
    # left/right asymmetry (the GNM atlas mirrors exactly: (r, c) <-> (r, W-1-c))
    sg = 11*s
    w = gaussian_filter(fm.astype(float), sg); both = fm & fm[:, ::-1] & (w > .6) & (w[:, ::-1] > .6)
    sm = _mb(np.where(fm[..., None], lg, 0.), fm, sg); d = (sm - sm[:, ::-1])[both]
    out['asym_n'] = int(both.sum())
    out['asymL'] = float(np.median(np.abs(d @ LUM)))*100 if both.sum() > 500 else float('nan')
    out['asymC'] = float(np.median(np.hypot(d[:, 0] - d[:, 1], d[:, 2] - d[:, 1])))*100 if both.sum() > 500 else float('nan')
    out['observed'] = float(m.mean())*100
    out['lum'] = float(np.median((b @ LUM)[fm])) if fm.any() else float('nan')
    out['tone'] = float(np.interp(np.log(max(out['lum'], 1e-4)), np.log(MH_TONE[:, 1]), MH_TONE[:, 0])) if fm.any() else float('nan')
    return out


COLS = ('lf_med', 'lf_p90', 'hf', 'mott', 'dchrR', 'dipL', 'dipC', 'warm', 'cool', 'asymL', 'asymC', 'observed', 'lum', 'tone')


def table(results):
    """Markdown table for {name: metrics}."""
    fmt = lambda k, v: f'{v:.3f}' if k.startswith('l') else f'{v:.2f}'
    lines = ['| portrait | ' + ' | '.join(COLS) + ' |', '|' + '---|'*(len(COLS) + 1)]
    for n, q in results.items():
        lines.append(f'| {n} | ' + ' | '.join(fmt(k, q[k]) for k in COLS) + ' |')
    if len(results) > 1:
        lines.append('| **mean** | ' + ' | '.join(fmt(k, float(np.nanmean([q[k] for q in results.values()]))) for k in COLS) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = None
    if argv and argv[0] == '--json':
        out = argv[1]; argv = argv[2:]
    res = {}
    for a in argv:
        n, d = a.split('=', 1)
        res[n] = measure(d)
        print(n, ' '.join(f'{k}={res[n][k]:.3f}' for k in COLS), file=sys.stderr, flush=True)
    print(table(res))
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
