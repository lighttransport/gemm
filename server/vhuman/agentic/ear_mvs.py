"""Multi-view photo-consistency fold fit on a placed dense ear (ear_place output).

Each ear vertex gets a bounded displacement along its normal (band and root ring stay put). Under the fixed Multiface
lighting a skin point keeps its colour across views, so we minimise the robust spread of per-vertex log colour across
the calibrated training views that see it (per-camera log gains absorb exposure/white balance), coarse-to-fine over
blurred images, with a Laplacian smoothness prior. Held-out cameras score the result: their colour at each surface point
against the training consensus (lower = geometry closer to the truth). Real photos only; no generated views.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..reconstruction.reference import Camera
from . import ear_eval as E
from . import ear_place as EP


def _lin(rgb):
    c = rgb.astype(np.float32)/255
    return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4).astype(np.float32)


def side_data(h, pos, name):
    topo = h['topo']; nat = topo['native_count']
    k = np.sort(np.asarray(topo['sides'][name]['new']))
    loc = -np.ones(len(topo['base'])+nat, np.int64); loc[nat+k] = np.arange(len(k))
    tri = loc[topo['triangles']]; tri = tri[(tri >= 0).all(1)]
    free = ~topo['vertex_in_band'][k]
    # keep the ring of ear vertices touching the band fixed too
    touch = np.zeros(len(k), bool)
    for f in tri:
        if (~free[f]).any():
            touch[f] = True
    free &= ~touch
    return k, tri, free


def normals(p, tri):
    fn = np.cross(p[tri[:, 1]]-p[tri[:, 0]], p[tri[:, 2]]-p[tri[:, 0]])
    n = np.zeros_like(p)
    for i in range(3):
        np.add.at(n, tri[:, i], fn)
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def visible(h, full, cam, shape, verts):
    ids = E.raster(cam, full, h['triangles'], shape)
    seen = np.zeros(len(full), bool)
    seen[h['triangles'][ids[ids >= 0]].ravel()] = True
    return seen[verts]


def fit_side(h, pos_all, fixture, name, *, roles=('train',), min_yaw=28., steps=(120, 120, 120), sigmas=(6., 3., 1.5),
             max_mm=3., smooth=3., mode='normal', masks=None, sil_w=1., log=print):
    import torch
    import cv2
    nat = h['topo']['native_count']
    k, tri, free = side_data(h, pos_all, name)
    sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1
    views = [v for v in fixture['views'] if v['role'] in roles and min_yaw <= sign*v['yaw'] <= 130]
    if len(views) < 2:
        return pos_all, dict(fallback='fewer than two views')
    imgs = [_lin(np.asarray(Image.open(v['image']).convert('RGB'))) for v in views]
    cams = [Camera.from_dict(v['camera']) for v in views]
    Ps = torch.tensor(np.stack([E._P(c) for c in cams]))
    dt = torch.float64
    p0 = torch.tensor(pos_all[k], dtype=dt)
    n0 = torch.tensor(normals(pos_all[k], tri), dtype=dt)
    fr = torch.tensor(free, dtype=dt)
    # uniform Laplacian
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1), axis=0)
    ei = torch.tensor(e)
    raw = torch.zeros((len(k), 3) if mode == 'free' else len(k), dtype=dt, requires_grad=True)
    chw = torch.tensor([1., 1., .4], dtype=dt)
    # silhouette terms (same as ear_place) so the surface cannot drift into uniform regions
    import scipy.ndimage as nd
    sil = []
    if masks is not None:
        earv = torch.tensor(~h['topo']['vertex_in_band'][k])
        for vi, (v, c) in enumerate(zip(views, cams)):
            xy0, _ = c.project(pos_all[k])
            mask, _ = masks.pick(v, (imgs[vi]*255).astype(np.uint8), xy0.mean(0))
            if mask is None or mask.sum() < 400:
                continue
            m8 = mask.astype(np.uint8)
            edge = np.argwhere(m8-nd.binary_erosion(m8) > 0)[:, ::-1].astype(float)
            edge = edge[np.linspace(0, len(edge)-1, min(600, len(edge))).astype(int)]
            sil.append((vi, torch.tensor(nd.distance_transform_edt(~mask), dtype=dt), torch.tensor(edge, dtype=dt),
                        float(np.sqrt(mask.sum()))))
    gain = torch.zeros(len(views), 3, dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([{'params': [raw], 'lr': .05}, {'params': [gain], 'lr': .01}])

    def shape():
        if mode == 'free':
            d3 = max_mm*1e-3*torch.tanh(raw)*fr[:, None]
            return p0+d3, d3.norm(dim=1)
        d = max_mm*1e-3*torch.tanh(raw)*fr
        return p0+d[:, None]*n0, d

    full = np.r_[h['full'], h['topo']['base']].copy()
    full[nat:] = pos_all
    hist = []
    for stage, (n_it, sig) in enumerate(zip(steps, sigmas)):
        tex = [torch.tensor(cv2.GaussianBlur(im, (0, 0), sig), dtype=torch.float32).permute(2, 0, 1)[None] for im in imgs]
        with torch.no_grad():
            p, _ = shape()
        full[nat+k] = p.numpy()
        nn = torch.tensor(normals(full[nat+k], tri), dtype=dt)
        vis = []
        for c, im in zip(cams, imgs):
            seen = visible(h, full, c, im.shape[:2], nat+k)
            facing = ((torch.tensor(c.origin)-p)/torch.linalg.norm(torch.tensor(c.origin)-p, dim=1, keepdim=True)*nn).sum(1)
            vis.append(torch.tensor(seen) & (facing > .25))
        vis = torch.stack(vis).to(dt)                      # (V,n)
        wfac = vis
        multi = (vis.sum(0) >= 2) & (fr > 0)
        for it in range(n_it):
            opt.zero_grad()
            p, d = shape()
            hom = torch.cat([p, torch.ones(len(p), 1, dtype=dt)], 1)@Ps.transpose(1, 2)   # (V,n,3)
            xy = hom[..., :2]/hom[..., 2:3]
            cols = []
            for vi, t in enumerate(tex):
                H, W = t.shape[2:]
                g = torch.stack([xy[vi, :, 0]/(W-1)*2-1, xy[vi, :, 1]/(H-1)*2-1], -1).float()[None, None]
                cols.append(torch.nn.functional.grid_sample(t, g, align_corners=True)[0, :, 0].T)
            c = torch.log(torch.stack(cols).to(dt).clamp_min(1e-4))+(gain-gain.mean(0))[:, None, :]   # (V,n,3)
            w = wfac[..., None]
            mu = (c*w).sum(0)/w.sum(0).clamp_min(1e-6)
            r = ((c-mu)**2*w*chw).sum(0).sum(-1)/w[..., 0].sum(0).clamp_min(1)
            photo = torch.sqrt(r[multi]+1e-4).mean()
            disp = p-p0
            lap = (((disp[ei[:, 0]]-disp[ei[:, 1]])/1e-3)**2).sum(-1)
            loss = photo+smooth*1e-2*lap.mean()
            for vi, out_dt, edge, scale in sil:
                q = xy[vi][vis[vi].bool() & earv]
                if len(q) < 20:
                    continue
                H, W = out_dt.shape
                g = torch.stack([q[:, 0]/(W-1)*2-1, q[:, 1]/(H-1)*2-1], -1)[None, None]
                inside = torch.nn.functional.grid_sample(out_dt[None, None], g, align_corners=True)[0, 0, 0]
                dmin = torch.cdist(edge, q).min(1).values
                loss = loss+sil_w/len(sil)*(torch.nn.functional.smooth_l1_loss(inside/scale, torch.zeros_like(inside), beta=.02)
                                            + torch.nn.functional.smooth_l1_loss(dmin/scale, torch.zeros_like(dmin), beta=.02))
            loss.backward()
            opt.step()
            if it % 40 == 0 or it == n_it-1:
                log(f'  {name} s{stage} sigma {sig} it {it} photo {float(photo):.4f} loss {float(loss):.4f} |d| mm p95 '
                    f'{float(torch.quantile(d.abs()[fr > 0], .95))*1e3:.2f}')
            hist.append(float(photo.detach()))
    with torch.no_grad():
        p, d = shape()
    out = pos_all.copy(); out[k] = p.numpy()
    return out, dict(views=[v['camera_id'] for v in views], photo=[hist[0], hist[-1]],
                     disp_mm_p95=float(np.percentile(np.abs(d.numpy()[free]), 95)*1e3),
                     disp_mm_max=float(np.abs(d.numpy()).max()*1e3), free=int(free.sum()))


def heldout_consistency(h, pos_all, fixture, *, sigma=1.5, train_roles=('train',)):
    """Per side: median robust colour deviation of held-out cameras from the training consensus at visible ear vertices."""
    import cv2
    nat = h['topo']['native_count']
    full = np.r_[h['full'], h['topo']['base']].copy(); full[nat:] = pos_all
    res = {}
    for name in ('left', 'right'):
        k, tri, free = side_data(h, pos_all, name)
        sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1
        nn = normals(full[nat+k], tri)
        rows = []
        for v in fixture['views']:
            if not 28 <= sign*v['yaw'] <= 130:
                continue
            cam = Camera.from_dict(v['camera'])
            im = cv2.GaussianBlur(_lin(np.asarray(Image.open(v['image']).convert('RGB'))), (0, 0), sigma)
            seen = visible(h, full, cam, im.shape[:2], nat+k)
            vdir = cam.origin-full[nat+k]; vdir /= np.linalg.norm(vdir, axis=1, keepdims=True)
            ok = seen & ((vdir*nn).sum(1) > .25) & free
            xy, _ = cam.project(full[nat+k])
            col = np.stack([cv2.remap(im[..., c], xy[:, 0:1].astype(np.float32), xy[:, 1:2].astype(np.float32),
                                      cv2.INTER_LINEAR)[:, 0] for c in range(3)], 1)
            rows.append((v['role'], ok, np.log(np.maximum(col, 1e-4))))
        train = [(m, c) for r, m, c in rows if r in train_roles]
        if not train:
            continue
        W = np.stack([m for m, _ in train]).astype(float)[..., None]
        C = np.stack([c for _, c in train])
        cnt = W.sum(0)[:, 0]
        mu = (C*W).sum(0)/np.maximum(W.sum(0), 1e-6)
        for r, m, c in rows:
            if r != 'holdout':
                continue
            sel = m & (cnt >= 2)
            if sel.sum() < 50:
                continue
            dev = c[sel]-mu[sel]
            dev -= np.median(dev, 0)                     # per-camera gain
            res[f'{name}_{r}'] = dict(vertices=int(sel.sum()), median_dev=float(np.median(np.linalg.norm(dev, axis=1))),
                                      mean_dev=float(np.mean(np.linalg.norm(dev, axis=1))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixture', type=Path, required=True)
    ap.add_argument('--geometry', type=Path, required=True)
    ap.add_argument('--registration', type=Path, required=True)
    ap.add_argument('--placed', type=Path, required=True, help='ear_place.npz')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--max-mm', type=float, default=3.)
    ap.add_argument('--smooth', type=float, default=3.)
    ap.add_argument('--mode', choices=['normal', 'free'], default='normal')
    ap.add_argument('--masks', type=Path, default=None)
    ap.add_argument('--sil', type=float, default=1.)
    a = ap.parse_args()
    fx = json.loads(a.fixture.read_text()); reg = json.loads(a.registration.read_text())
    z = np.load(a.placed)
    h = EP.build_head(a.geometry, reg, float(z['band_m']))
    pos = z['positions'].copy()
    masks = None
    if a.masks:
        from ..face_parsing import FaceParser
        masks = E.EarMasks(FaceParser(), a.masks)
    rep = dict(before=heldout_consistency(h, pos, fx))
    print('before', rep['before'])
    for name in ('left', 'right'):
        pos, r = fit_side(h, pos, fx, name, max_mm=a.max_mm, smooth=a.smooth, mode=a.mode, masks=masks, sil_w=a.sil)
        rep[name] = r
    rep['after'] = heldout_consistency(h, pos, fx)
    print('after', rep['after'])
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out/'ear_place.npz', positions=pos, base=z['base'], band_m=z['band_m'])
    (a.out/'report.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__' and not __import__('os').environ.get('EAR_MVS_TWO_STAGE'):
    main()


# ---------------------------------------------------------------- two-stage: smooth alignment, then patch folds
def _quality(torch, p, p_init, tri_t, n0, e0):
    c = p[tri_t]; c0 = p_init[tri_t]
    n = torch.linalg.cross(c[:, 1]-c[:, 0], c[:, 2]-c[:, 0])
    flip = torch.relu(.2-(n*n0).sum(1)/(n0*n0).sum(1).clamp_min(1e-18))
    e = torch.stack([(c[:, i]-c[:, (i+1) % 3]).norm(dim=1) for i in range(3)], 1)
    return (flip**2).mean()+(torch.relu(e/e0.clamp_min(1e-9)-1.8)**2).mean()


def fit_two_stage(h, pos_all, fixture, name, masks, *, roles=('train',), min_yaw=28., modes=30, align_mm=8.,
                  fold_mm=1.5, align_steps=(150, 150), align_sigmas=(6., 3.), fold_steps=200, fold_sigma=1.,
                  q_w=10., sil_w=1., patch=5, spacing=.0004, log=print):
    import torch
    import cv2
    import scipy.ndimage as nd
    nat = h['topo']['native_count']
    k, tri, free = side_data(h, pos_all, name)
    sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1
    views = [v for v in fixture['views'] if v['role'] in roles and min_yaw <= sign*v['yaw'] <= 130]
    if len(views) < 2:
        return pos_all, dict(fallback='fewer than two views')
    imgs = [_lin(np.asarray(Image.open(v['image']).convert('RGB'))) for v in views]
    cams = [Camera.from_dict(v['camera']) for v in views]
    Ps = torch.tensor(np.stack([E._P(c) for c in cams]))
    dt = torch.float64
    p_init = torch.tensor(pos_all[k], dtype=dt)
    tri_t = torch.tensor(tri)
    c0 = p_init[tri_t]
    n0 = torch.linalg.cross(c0[:, 1]-c0[:, 0], c0[:, 2]-c0[:, 0])
    e0 = torch.stack([(c0[:, i]-c0[:, (i+1) % 3]).norm(dim=1) for i in range(3)], 1)
    fr = torch.tensor(free, dtype=dt)
    earv = torch.tensor(~h['topo']['vertex_in_band'][k])
    # Laplacian eigenbasis on free vertices (Dirichlet: fixed vertices clamped to 0)
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1), axis=0)
    n = len(k)
    A = np.zeros((n, n)); A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = 1
    L = np.diag(A.sum(1))-A
    fi = np.flatnonzero(free)
    w_, U = np.linalg.eigh(L[np.ix_(fi, fi)])
    B = np.zeros((n, modes)); B[fi] = U[:, :modes]
    B = torch.tensor(B, dtype=dt)
    sil = []
    for vi, (v, c) in enumerate(zip(views, cams)):
        xy0, _ = c.project(pos_all[k])
        mask, _ = masks.pick(v, (np.clip(imgs[vi], 0, 1)**(1/2.2)*255).astype(np.uint8), xy0.mean(0))
        if mask is None or mask.sum() < 400:
            continue
        m8 = mask.astype(np.uint8)
        edge = np.argwhere(m8-nd.binary_erosion(m8) > 0)[:, ::-1].astype(float)
        edge = edge[np.linspace(0, len(edge)-1, min(600, len(edge))).astype(int)]
        sil.append((vi, torch.tensor(nd.distance_transform_edt(~mask), dtype=dt), torch.tensor(edge, dtype=dt),
                    float(np.sqrt(mask.sum()))))
    full = np.r_[h['full'], h['topo']['base']].copy(); full[nat:] = pos_all

    def refresh(p):
        full[nat+k] = p.detach().numpy()
        nn = torch.tensor(normals(full[nat+k], tri), dtype=dt)
        vis = []
        for c, im in zip(cams, imgs):
            seen = visible(h, full, c, im.shape[:2], nat+k)
            d = torch.tensor(c.origin)-p.detach(); d = d/d.norm(dim=1, keepdim=True)
            vis.append(torch.tensor(seen) & ((d*nn).sum(1) > .3))
        return torch.stack(vis).to(dt), nn

    def project(p):
        hom = torch.cat([p, torch.ones(len(p), 1, dtype=dt)], -1)@Ps.transpose(1, 2) if p.dim() == 2 else None
        return hom[..., :2]/hom[..., 2:3]

    def sample(tex, xy):  # tex list of (1,C,H,W); xy (V,M,2) -> (V,M,C)
        out = []
        for vi, t in enumerate(tex):
            H, W = t.shape[2:]
            g = torch.stack([xy[vi, :, 0]/(W-1)*2-1, xy[vi, :, 1]/(H-1)*2-1], -1).float()[None, None]
            out.append(torch.nn.functional.grid_sample(t, g, align_corners=True)[0, :, 0].T)
        return torch.stack(out).to(dt)

    def silhouette(xy, vis):
        tot = 0
        for vi, out_dt, edge, scale in sil:
            q = xy[vi][vis[vi].bool() & earv]
            if len(q) < 20:
                continue
            H, W = out_dt.shape
            g = torch.stack([q[:, 0]/(W-1)*2-1, q[:, 1]/(H-1)*2-1], -1)[None, None]
            inside = torch.nn.functional.grid_sample(out_dt[None, None], g, align_corners=True)[0, 0, 0]
            dmin = torch.cdist(edge, q).min(1).values
            tot = tot+(torch.nn.functional.smooth_l1_loss(inside/scale, torch.zeros_like(inside), beta=.02)
                       + torch.nn.functional.smooth_l1_loss(dmin/scale, torch.zeros_like(dmin), beta=.02))/len(sil)
        return tot

    rep = dict(views=[v['camera_id'] for v in views], silhouettes=len(sil))
    # ---- stage A: low-frequency alignment warp
    coef = torch.zeros(modes, 3, dtype=dt, requires_grad=True)
    gain = torch.zeros(len(views), 3, dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([{'params': [coef], 'lr': 2e-4}, {'params': [gain], 'lr': .01}])
    chw = torch.tensor([1., 1., .4], dtype=dt)

    def warp():
        d = B@coef
        mag = d.norm(dim=1, keepdim=True)
        return p_init+d*torch.clamp(align_mm*1e-3/mag.clamp_min(1e-9), max=1.)

    for sig, n_it in zip(align_sigmas, align_steps):
        tex = [torch.tensor(cv2.GaussianBlur(im, (0, 0), sig)).permute(2, 0, 1)[None] for im in imgs]
        vis, _ = refresh(warp())
        multi = (vis.sum(0) >= 2) & (fr > 0)
        for it in range(n_it):
            opt.zero_grad()
            p = warp()
            xy = project(p)
            c = torch.log(sample(tex, xy).clamp_min(1e-3))+(gain-gain.mean(0))[:, None]
            w = vis[..., None]
            mu = (c*w).sum(0)/w.sum(0).clamp_min(1e-6)
            r = ((c-mu)**2*w*chw).sum(0).sum(-1)/vis.sum(0).clamp_min(1)
            photo = torch.sqrt(r[multi]+1e-4).mean()
            loss = photo+sil_w*silhouette(xy, vis)+q_w*_quality(torch, p, p_init, tri_t, n0, e0)
            loss.backward(); opt.step()
            if it % 50 == 0 or it == n_it-1:
                log(f'  {name} A sigma {sig} it {it} photo {float(photo):.4f} loss {float(loss):.4f}')
    with torch.no_grad():
        p_al = warp()
    rep['align_mm_p95'] = float(torch.quantile((p_al-p_init).norm(dim=1)[fr > 0], .95))*1e3
    # ---- stage B: normal-only folds from patch NCC
    vis, nn = refresh(p_al)
    multi = (vis.sum(0) >= 2) & (fr > 0)
    a = torch.linalg.cross(nn, torch.tensor([0., 1., 0.], dtype=dt).expand_as(nn))
    a = a/a.norm(dim=1, keepdim=True).clamp_min(1e-9); b2 = torch.linalg.cross(nn, a)
    g1 = torch.arange(patch, dtype=dt)-(patch-1)/2
    gu, gv = torch.meshgrid(g1, g1, indexing='ij')
    offs = (gu.reshape(-1, 1, 1)*a[None]+gv.reshape(-1, 1, 1)*b2[None])*spacing   # (P,n,3)
    grey = [torch.tensor(cv2.GaussianBlur(im @ np.array([.3, .6, .1], np.float32), (0, 0), fold_sigma))[None, None]
            for im in imgs]
    raw = torch.zeros(n, dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=.05)
    P = patch*patch

    def fold():
        d = fold_mm*1e-3*torch.tanh(raw)*fr
        return p_al+d[:, None]*nn, d

    hist = []
    for it in range(fold_steps):
        opt.zero_grad()
        p, d = fold()
        pts = (p[None]+offs).reshape(-1, 3)
        hom = torch.cat([pts, torch.ones(len(pts), 1, dtype=dt)], 1)@Ps.transpose(1, 2)
        xy = hom[..., :2]/hom[..., 2:3]
        s = sample(grey, xy)[..., 0].reshape(len(views), P, n)          # (V,P,n)
        s = s-s.mean(1, keepdim=True); s = s/s.norm(dim=1, keepdim=True).clamp_min(1e-6)
        w = vis[:, None, :]
        ref = (s*w).sum(0); ref = ref/ref.norm(dim=0, keepdim=True).clamp_min(1e-6)   # consensus patch
        ncc = (s*ref[None]).sum(1)                                        # (V,n)
        score = ((1-ncc)*vis).sum(0)/vis.sum(0).clamp_min(1)
        photo = score[multi].mean()
        lap = ((d[torch.tensor(e[:, 0])]-d[torch.tensor(e[:, 1])])/1e-3)**2
        loss = photo+.05*lap.mean()+q_w*_quality(torch, p, p_init, tri_t, n0, e0)
        loss.backward(); opt.step()
        hist.append(float(photo))
        if it % 50 == 0 or it == fold_steps-1:
            log(f'  {name} B it {it} 1-ncc {float(photo):.4f} |d| p95 mm {float(torch.quantile(d.abs()[fr > 0], .95))*1e3:.2f}')
    with torch.no_grad():
        p, d = fold()
    rep.update(fold_ncc=[hist[0], hist[-1]], fold_mm_p95=float(np.percentile(np.abs(d.numpy()[free]), 95)*1e3))
    out = pos_all.copy(); out[k] = p.numpy()
    out_al = pos_all.copy(); out_al[k] = p_al.numpy()
    return out, dict(rep, aligned=out_al)


def main2():
    from ..face_parsing import FaceParser
    from ..reconstruction import ear_mesh as em
    ap = argparse.ArgumentParser()
    for a_ in ('--fixture', '--geometry', '--registration', '--placed', '--out', '--masks'):
        ap.add_argument(a_, type=Path, required=True)
    ap.add_argument('--fold-mm', type=float, default=1.5)
    ap.add_argument('--quality', type=float, default=10.)
    a = ap.parse_args()
    fx = json.loads(a.fixture.read_text()); reg = json.loads(a.registration.read_text())
    z = np.load(a.placed)
    h = EP.build_head(a.geometry, reg, float(z['band_m']))
    pos = z['positions'].copy(); aligned = pos.copy()
    masks = E.EarMasks(FaceParser(), a.masks)
    rep = dict(before=heldout_consistency(h, pos, fx))
    for name in ('left', 'right'):
        pos, r = fit_two_stage(h, pos, fx, name, masks, fold_mm=a.fold_mm, q_w=a.quality)
        if 'aligned' in r:
            k = np.sort(np.asarray(h['topo']['sides'][name]['new'])); aligned[k] = r.pop('aligned')[k]
        rep[name] = r
    rep['aligned'] = heldout_consistency(h, aligned, fx)
    rep['after'] = heldout_consistency(h, pos, fx)
    nat = h['topo']['native_count']; tri = h['topo']['triangles']; allb = np.r_[h['full'], h['topo']['base']]
    for tag, P_ in (('aligned', aligned), ('after', pos)):
        allp = allb.copy(); allp[nat:] = P_
        rep[tag+'_mesh'] = dict(stretch_p99=float(np.percentile(em.edge_ratio(allb, allp, tri), 99)),
                                flipped=int((em.oriented_area_ratio(allb, allp, tri) < 0).sum()))
        rep[tag+'_silhouette'] = EP.score(fx, h, P_, masks)
    print(json.dumps({k: v for k, v in rep.items() if k not in ('left', 'right')}, indent=0)[:3000])
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out/'ear_place.npz', positions=pos, base=z['base'], band_m=z['band_m'])
    np.savez_compressed(a.out/'aligned.npz', positions=aligned, base=z['base'], band_m=z['band_m'])
    (a.out/'report.json').write_text(json.dumps(rep, indent=1))


if __name__ == '__main__' and __import__('os').environ.get('EAR_MVS_TWO_STAGE'):
    main2()
