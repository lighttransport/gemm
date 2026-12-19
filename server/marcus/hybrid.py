"""uika-flame texture with MARCUS filling the texels uika never observed (scalp, back, ears' backs, neck).

uika-flame's mesh and UV layout are kept. For every uika texel the 3D surface point (uika registration ->
MetaHuman ground-truth frame) is matched to the nearest point of the registered MARCUS head
(ear_bench_<marcus-mode>, also in the GT frame), whose texture is sampled at that point's UV. MARCUS colour is
matched to uika per channel (mean and spread over texels both observe), then blended in where uika's
skin_coverage is zero, with a feathered seam. Writes tmp/ear_bench_<out>/<sid> runs for uika_appearance.
Nothing in server/vhuman is modified (ear_eval.transform is imported read-only).

  python -m server.marcus.hybrid                       # uika-marcus + uika-marcus-raw for the 5 subjects
  python -m server.marcus.hybrid --score --device rocm
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from ..vhuman.agentic.ear_eval import transform
from .bench import FIT, IDS


def load_run(run):
    reg = json.loads((run/'registration.json').read_text())
    with np.load(run/FIT/'geometry.npz') as z:
        v, f, uv = z['captured'][0].astype(np.float64), z['triangles'], z['triangle_uvs'].astype(np.float64)
    tex = np.asarray(Image.open(run/FIT/'skin_basecolor.png').convert('RGB'), np.float32)/255
    return transform(v, reg), f, uv, tex


def texel_points(v, f, uv, size):
    """3D point per texel (NaN where no triangle covers it). uv: (F,3,2), image rows top-down (row = v*H)."""
    H, W = size
    pts = np.full((H, W, 3), np.nan)
    px = uv*np.array([W, H]) - .5
    for t in range(len(f)):
        a, b, c = px[t]
        x0, x1 = int(np.floor(min(a[0], b[0], c[0]))), int(np.ceil(max(a[0], b[0], c[0])))
        y0, y1 = int(np.floor(min(a[1], b[1], c[1]))), int(np.ceil(max(a[1], b[1], c[1])))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W-1), min(y1, H-1)
        if x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0:y1+1, x0:x1+1]
        d = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
        if abs(d) < 1e-12:
            continue
        l0 = ((b[1]-c[1])*(xs-c[0]) + (c[0]-b[0])*(ys-c[1]))/d
        l1 = ((c[1]-a[1])*(xs-c[0]) + (a[0]-c[0])*(ys-c[1]))/d
        l2 = 1-l0-l1
        m = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if m.any():
            tri = v[f[t]]
            pts[ys[m], xs[m]] = l0[m, None]*tri[0] + l1[m, None]*tri[1] + l2[m, None]*tri[2]
    return pts


def surface_samples(v, f, uv, n=4):
    """Points + UVs on every triangle (barycentric grid with n subdivisions)."""
    bary = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n+1-i)], float)/n
    P = np.einsum('kb,fbc->fkc', bary, v[f]).reshape(-1, 3)
    U = np.einsum('kb,fbc->fkc', bary, uv).reshape(-1, 2)
    return P, U


def bilinear(img, uv):
    H, W = img.shape[:2]
    x = np.clip(uv[:, 0]*W - .5, 0, W-1); y = np.clip(uv[:, 1]*H - .5, 0, H-1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, W-1), np.minimum(y0+1, H-1)
    fx, fy = (x-x0)[:, None], (y-y0)[:, None]
    return (img[y0, x0]*(1-fx)*(1-fy) + img[y0, x1]*fx*(1-fy) + img[y1, x0]*(1-fx)*fy + img[y1, x1]*fx*fy)


def hybrid(root, sid, marcus_mode, max_dist=.012, feather=2.0, smooth_sigma=3.0, conf_min=.3, sat_min=.12):
    urun, mrun = root/'ear_bench_uika-flame'/sid, root/f'ear_bench_{marcus_mode}'/sid
    uv_, uf, uuv, utex = load_run(urun)
    cov = np.asarray(Image.open(urun/FIT/'skin_coverage.png').convert('L'), np.float32)/255
    H, W = utex.shape[:2]
    pts = texel_points(uv_, uf, uuv, (H, W))
    mv, mf, muv, mtex = load_run(mrun)
    P, U = surface_samples(mv, mf, muv)
    valid = ~np.isnan(pts[..., 0])
    q = pts[valid]
    # nearest surface point where the heads agree; else the MARCUS point in the same direction from the head
    # centre (MARCUS's head is shallower and has no shoulders, so nearest-point maps the back of the head badly)
    d, idx = cKDTree(P).query(q)
    c = mv.mean(0)
    dirs = lambda x: (x - c)/np.linalg.norm(x - c, axis=1, keepdims=True)
    _, idx_dir = cKDTree(dirs(P)).query(dirs(q))
    far = d >= max_dist
    idx = np.where(far, idx_dir, idx)
    use = q[:, 1] > mv[:, 1].min() + .01  # below MARCUS's neck: keep uika's own fill
    mcol = np.zeros((H, W, 3), np.float32); have = np.zeros((H, W), bool)
    vi = np.flatnonzero(valid.ravel())[use]
    mcol.reshape(-1, 3)[vi] = bilinear(mtex, U[idx[use]])
    have.ravel()[vi] = True
    # colour: per-channel gain so MARCUS's mean matches uika's over texels both observe (near-point matches only)
    nearm = np.zeros((H, W), bool); nearm.ravel()[np.flatnonzero(valid.ravel())[~far & use]] = True
    both = nearm & (cov > .5)
    mu_u, sd_u = utex[both].mean(0), utex[both].std(0)
    mu_m, sd_m = mcol[both].mean(0), mcol[both].std(0)
    matched = np.clip(mcol*(mu_u/np.maximum(mu_m, 1e-3)), 0, 1)
    # uika where observed, MARCUS elsewhere; feathered weight, only where MARCUS has a sample
    obs = (cov > .5).astype(np.float32)
    w = np.clip(gaussian_filter(obs, feather), 0, 1)
    w = np.where(have, w, 1.0)[..., None]
    w_out = np.maximum(w, obs[..., None])  # feather outward only: observed texels stay uika's exactly
    smooth = np.stack([gaussian_filter(matched[..., k], smooth_sigma) for k in range(3)], -1)
    # 'conf': uika's observed texels that are low-confidence or grey (grazing views that picked up background /
    # clothing) are treated as unobserved too
    conf = np.asarray(Image.open(urun/FIT/'skin_confidence.png').convert('L'), np.float32)/255
    sat = (utex.max(-1) - utex.min(-1))/np.maximum(utex.max(-1), 1e-3)
    keep = ((cov > .5) & (conf > conf_min) & (sat > sat_min)).astype(np.float32)
    wc = np.where(have, np.clip(gaussian_filter(keep, feather), 0, 1), 1.0)[..., None]
    keep_g = ((cov > .5) & (sat > sat_min)).astype(np.float32)  # grey test only (front face texels stay uika's)
    wg = np.where(have, np.clip(gaussian_filter(keep_g, feather), 0, 1), 1.0)[..., None]
    out = {'uika-marcus-conf': wc*utex + (1-wc)*matched, 'uika-marcus-conf-smooth': wc*utex + (1-wc)*smooth,
           'uika-marcus-grey-smooth': wg*utex + (1-wg)*smooth,
           # control: same gate, but filled with uika's own mean skin colour instead of MARCUS
           'uika-greyfix': wg*utex + (1-wg)*mu_u[None, None, :],
           'uika-marcus': w*utex + (1-w)*matched, 'uika-marcus-raw': w*utex + (1-w)*mcol,
           'uika-marcus-out': w_out*utex + (1-w_out)*matched, 'uika-marcus-smooth': w_out*utex + (1-w_out)*smooth}
    stats = dict(fill_fraction=float(((1-w[..., 0]) > .5).mean()), matched_texels=int(both.sum()),
                 marcus_mean=mu_m.tolist(), uika_mean=mu_u.tolist(), marcus_std=sd_m.tolist(), uika_std=sd_u.tolist(),
                 marcus_covered=float(have[valid].mean()))
    for mode, tex in out.items():
        o = root/f'ear_bench_{mode}'/sid
        (o/FIT).mkdir(parents=True, exist_ok=True)
        shutil.copy(urun/'registration.json', o/'registration.json')
        shutil.copy(urun/FIT/'geometry.npz', o/FIT/'geometry.npz')
        Image.fromarray(np.round(tex*255).astype(np.uint8)).save(o/FIT/'skin_basecolor.png')
        (o/'hybrid.json').write_text(json.dumps(dict(base='uika-flame', fill=marcus_mode, **stats), indent=1))
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('tmp'))
    p.add_argument('--ids', nargs='+', default=IDS)
    p.add_argument('--marcus-mode', default='marcusn-delight', help='registered MARCUS run to fill from')
    p.add_argument('--score', action='store_true')
    p.add_argument('--device', choices=['cpu', 'rocm'], default='cpu')
    p.add_argument('--out', type=Path, default=Path('tmp/hybrid_appearance'))
    a = p.parse_args()
    for sid in a.ids:
        s = hybrid(a.root, sid, a.marcus_mode)
        print(f"{sid}: fill {s['fill_fraction']:.2f} of the atlas, MARCUS covers {s['marcus_covered']:.2f} of uika texels, "
              f"mean uika {np.round(s['uika_mean'], 2)} marcus {np.round(s['marcus_mean'], 2)}")
    if a.score:
        import subprocess, sys
        subprocess.run([sys.executable, '-m', 'server.vhuman.agentic.uika_appearance', '--root', str(a.root), '--out', str(a.out),
                        '--device', a.device, '--ids', *a.ids, '--modes', 'gmr2', 'uika-flame', a.marcus_mode,
                        'uika-marcus', 'uika-marcus-raw', 'uika-marcus-out', 'uika-marcus-smooth',
                        'uika-marcus-conf', 'uika-marcus-conf-smooth', 'uika-marcus-grey-smooth', 'uika-greyfix'], check=True)


if __name__ == '__main__':
    main()
