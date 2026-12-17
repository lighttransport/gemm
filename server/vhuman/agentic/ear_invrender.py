"""Joint inverse rendering of a placed dense ear (plan Stage 3): geometry + albedo + light + per-camera exposure.

Model, per ear vertex i seen in calibrated view v (linear RGB):

    I_v(x_i) = exp(g_v) * a_i * max(SH(n_i) . L, eps)

* a_i: per-vertex albedo, shared by all views (smooth in log space, chroma tied to the ear median);
* L: one 2nd-order SH lighting in world space, shared by all views: the Multiface/MetaHuman rigs have fixed lights and
  moving cameras, so only exposure/white balance (g_v, 3 per camera) differs between views;
* n_i: normals of the ear surface after a bounded displacement d_i along the initial normals (Laplacian-smooth,
  band and root ring fixed, mesh-quality penalty).

Image colours are sampled at *detached* projected positions, so geometry can only change through shading, never by
sliding the surface to line up skin texture (the failure of the photo-consistency fits in ear_mvs.py). Robust loss on
log colour rejects highlights. Held-out cameras score the result after fitting only their 3 exposure gains.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..reconstruction.reference import Camera
from . import ear_eval as E
from . import ear_mvs as M
from . import ear_place as EP


def sh9(n, torch):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return torch.stack([torch.ones_like(x)*.282095, .488603*y, .488603*z, .488603*x, 1.092548*x*y, 1.092548*y*z,
                        .315392*(3*z*z-1), 1.092548*x*z, .546274*(x*x-y*y)], 1)


def vertex_normals(p, tri, torch):
    fn = torch.linalg.cross(p[tri[:, 1]]-p[tri[:, 0]], p[tri[:, 2]]-p[tri[:, 0]])
    n = torch.zeros_like(p)
    for i in range(3):
        n = n.index_add(0, tri[:, i], fn)
    return n/n.norm(dim=1, keepdim=True).clamp_min(1e-12)


def uniform_laplacian(n, tri, torch, dtype):
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1), axis=0)
    i = np.r_[e[:, 0], e[:, 1]]; j = np.r_[e[:, 1], e[:, 0]]
    deg = np.bincount(i, minlength=n).astype(float)
    rows = np.r_[i, np.arange(n)]; cols = np.r_[j, np.arange(n)]
    vals = np.r_[-1/deg[i], np.ones(n)]
    return torch.sparse_coo_tensor(np.stack([rows, cols]), vals, (n, n), dtype=dtype).coalesce()


def sphere_dirs(m, seed=0):
    """Fibonacci sphere, m unit directions (uniform)."""
    i = np.arange(m)+.5
    z = 1-2*i/m; r = np.sqrt(1-z*z); a = np.pi*(3-np.sqrt(5))*i
    return np.stack([r*np.cos(a), r*np.sin(a), z], 1)


def occlusion(points, normals, tris, dirs, *, eps=2e-4, chunk=4096):
    """V[i, d] = 1 if the ray from points[i] (offset along its normal) toward dirs[d] escapes the triangles
    (brute-force Moller-Trumbore in torch). Rays below the local horizon count as blocked."""
    import torch
    P = torch.tensor(points+normals*eps); D = torch.tensor(dirs)
    v0, v1, v2 = (torch.tensor(tris[:, i]) for i in range(3))
    e1, e2 = v1-v0, v2-v0
    V = torch.zeros(len(points), len(dirs), dtype=torch.bool)
    front = torch.tensor(normals)@D.T > 0
    oi, di = torch.nonzero(front, as_tuple=True)
    for s in range(0, len(oi), chunk):
        o = P[oi[s:s+chunk]]; d = D[di[s:s+chunk]]
        pv = torch.linalg.cross(d[:, None], e2[None].expand(len(d), -1, -1), dim=-1)
        det = (e1[None]*pv).sum(-1)
        inv = 1/torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        tv = o[:, None]-v0[None]
        u = (tv*pv).sum(-1)*inv
        qv = torch.linalg.cross(tv, e1[None].expand_as(tv), dim=-1)
        v = (d[:, None]*qv).sum(-1)*inv
        t = (e2[None]*qv).sum(-1)*inv
        hit = (det.abs() > 1e-12) & (u >= 0) & (v >= 0) & (u+v <= 1) & (t > 1e-6)
        V[oi[s:s+chunk], di[s:s+chunk]] = ~hit.any(1)
    return V.numpy()


def local_triangles(h, full, centre, radius=.06):
    T = h['triangles']
    keep = np.linalg.norm(full[T].mean(1)-centre, axis=1) < radius
    return full[T[keep]]


def shade(n, L, vis_dirs, torch):
    """Irradiance-like shading: plain SH (no occlusion) or visibility-weighted sum over sphere directions."""
    if vis_dirs is None:
        return sh9(n, torch)@L
    V, D, w = vis_dirs
    return ((V*torch.relu(n@D.T))@(sh9(D, torch)@L))*w


def gather(h, pos_all, fixture, name, roles, min_yaw, sigma):
    """Linear images (blurred), cameras and per-view visibility of this side's ear vertices."""
    import cv2
    from PIL import Image
    k, tri, free = M.side_data(h, pos_all, name)
    sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1
    views = [v for v in fixture['views'] if v['role'] in roles and min_yaw <= sign*v['yaw'] <= 130]
    imgs, cams = [], []
    for v in views:
        im = M._lin(np.asarray(Image.open(v['image']).convert('RGB')))
        imgs.append(cv2.GaussianBlur(im, (0, 0), sigma) if sigma > 0 else im)
        cams.append(Camera.from_dict(v['camera']))
    return k, tri, free, views, imgs, cams


class Observer:
    """Samples images at projected vertex positions (no gradient) with depth-tested, front-facing visibility."""

    def __init__(self, h, pos_all, k, tri, imgs, cams):
        self.h, self.k, self.tri, self.imgs, self.cams = h, k, tri, imgs, cams
        self.nat = h['topo']['native_count']
        self.full = np.r_[h['full'], h['topo']['base']].copy(); self.full[self.nat:] = pos_all

    def __call__(self, p):
        import cv2
        self.full[self.nat+self.k] = p
        n = M.normals(p, self.tri)
        cols, vis = [], []
        for c, im in zip(self.cams, self.imgs):
            seen = M.visible(self.h, self.full, c, im.shape[:2], self.nat+self.k)
            d = c.origin-p; d /= np.linalg.norm(d, axis=1, keepdims=True)
            xy, _ = c.project(p)
            H, W = im.shape[:2]
            inside = (xy[:, 0] > 2) & (xy[:, 0] < W-3) & (xy[:, 1] > 2) & (xy[:, 1] < H-3)
            m = xy.astype(np.float32).reshape(-1, 1, 2)
            col = cv2.remap(im, m[..., 0], m[..., 1], cv2.INTER_LINEAR).reshape(-1, 3)
            vis.append(seen & inside & ((d*n).sum(1) > .25) & (col.min(1) > 1e-3))
            cols.append(col)
        return np.stack(cols), np.stack(vis)


def fit_side(h, pos_all, fixture, name, *, roles=('train',), min_yaw=28., disp_mm=1.5, steps=400, refresh=100,
             sigma=1., smooth=20., albedo_smooth=2., chroma=1., q_w=10., geometry=True, lr=.02, shadows=0, log=print):
    import torch
    dt = torch.float64
    k, tri, free, views, imgs, cams = gather(h, pos_all, fixture, name, roles, min_yaw, sigma)
    if len(views) < 2:
        return pos_all, None, dict(fallback='fewer than two views')
    obs = Observer(h, pos_all, k, tri, imgs, cams)
    p0 = torch.tensor(pos_all[k], dtype=dt)
    tri_t = torch.tensor(tri)
    n0 = vertex_normals(p0, tri_t, torch).detach()
    c0 = p0[tri_t]
    fn0 = torch.linalg.cross(c0[:, 1]-c0[:, 0], c0[:, 2]-c0[:, 0])
    e0 = torch.stack([(c0[:, i]-c0[:, (i+1) % 3]).norm(dim=1) for i in range(3)], 1)
    fr = torch.tensor(free, dtype=dt)
    Lap = uniform_laplacian(len(k), tri, torch, dt)
    col, vis = obs(pos_all[k])
    col_t, vis_t = torch.tensor(col, dtype=dt), torch.tensor(vis, dtype=dt)
    # init: albedo = per-vertex median over views, gains from the median ratio, flat white light
    logc = torch.log(col_t.clamp_min(1e-4))
    med = torch.tensor(np.nanmedian(np.where(vis[..., None], np.log(np.maximum(col, 1e-4)), np.nan), 0), dtype=dt)
    seen_any = torch.tensor(vis.any(0))
    med = torch.where(seen_any[:, None], med, med[seen_any].median(0).values)
    raw = torch.zeros(len(k), dtype=dt, requires_grad=geometry)
    loga = med.clone().requires_grad_(True)
    g = torch.zeros(len(views), 3, dtype=dt, requires_grad=True)
    L = torch.zeros(9, dtype=dt); L[0] = 1/.282095
    vis_dirs = None
    if shadows:   # per-vertex visibility over sphere directions: ambient occlusion + cast shadows of the SH light
        dirs = sphere_dirs(shadows)
        Vd = occlusion(pos_all[k], M.normals(pos_all[k], tri), local_triangles(h, obs.full, pos_all[k].mean(0)), dirs)
        vis_dirs = (torch.tensor(Vd, dtype=dt), torch.tensor(dirs, dtype=dt), 4*np.pi/len(dirs))
        L[0] = 1/(.282095*np.pi)
    L = L.requires_grad_(True)
    chroma_ref = (med - med.mean(1, keepdim=True))[seen_any].median(0).values
    params = [loga, g, L] + ([raw] if geometry else [])
    opt = torch.optim.Adam(params, lr=lr)

    def shape():
        d = disp_mm*1e-3*torch.tanh(raw)*fr
        return p0+n0*d[:, None], d

    def predict(p):
        n = vertex_normals(p, tri_t, torch)
        s = shade(n, L, vis_dirs, torch).clamp_min(1e-3)
        return loga[None]+g[:, None]+torch.log(s)[None, :, None], s

    def losses(p, d):
        pred, s = predict(p)
        r = (pred-logc)*vis_t[..., None]
        photo = torch.nn.functional.smooth_l1_loss(r, torch.zeros_like(r), beta=.05, reduction='sum')/vis_t.sum().clamp_min(1)
        la = torch.sparse.mm(Lap, loga)
        reg_a = albedo_smooth*(la**2).sum(1).mean()
        reg_c = chroma*(((loga-loga.mean(1, keepdim=True))-chroma_ref)**2).sum(1).mean()
        reg_d = smooth*(torch.sparse.mm(Lap, (d*1e3)[:, None])**2).mean()
        c = p[tri_t]
        fn = torch.linalg.cross(c[:, 1]-c[:, 0], c[:, 2]-c[:, 0])
        flip = torch.relu(.2-(fn*fn0).sum(1)/(fn0*fn0).sum(1).clamp_min(1e-18))
        e = torch.stack([(c[:, i]-c[:, (i+1) % 3]).norm(dim=1) for i in range(3)], 1)
        reg_q = q_w*((flip**2).mean()+(torch.relu(e/e0.clamp_min(1e-9)-1.8)**2).mean())
        gauge = (g.mean(0)**2).sum() + 10*torch.relu(.05-s).mean()
        return photo, reg_a+reg_c+reg_d+reg_q+gauge

    hist = []
    for it in range(steps):
        if geometry and it and it % refresh == 0:
            col, vis = obs(shape()[0].detach().numpy())
            col_t, vis_t = torch.tensor(col, dtype=dt), torch.tensor(vis, dtype=dt)
            logc = torch.log(col_t.clamp_min(1e-4))
        opt.zero_grad()
        p, d = shape()
        photo, reg = losses(p, d)
        (photo+reg).backward()
        opt.step()
        if it % 50 == 0 or it == steps-1:
            hist.append((it, float(photo), float(reg)))
            log(f'{name} it {it} photo {float(photo):.5f} reg {float(reg):.5f} disp p95 {float(d.abs().quantile(.95))*1e3:.2f} mm')
    p, d = shape()
    out = pos_all.copy(); out[k] = p.detach().numpy()
    model = dict(k=k, albedo=np.exp(loga.detach().numpy()), light=L.detach().numpy(), gains=np.exp(g.detach().numpy()),
                 views=[v['camera_id'] for v in views], seen=vis.any(0))
    if vis_dirs is not None:
        model.update(visibility=vis_dirs[0].numpy(), dirs=vis_dirs[1].numpy())
    rep = dict(views=model['views'], history=hist, disp_mm_p95=float(d.abs().quantile(.95))*1e3,
               disp_mm_max=float(d.abs().max())*1e3, photo=float(photo), light=model['light'].tolist(),
               gains=model['gains'].tolist())
    return out, model, rep


def heldout_residual(h, pos_all, fixture, model, name, *, roles=('holdout',), sigma=1., min_yaw=28.):
    """Fit only the held-out camera's 3 log gains, then report the robust log-colour residual and a band-passed
    luminance correlation (shading structure) between the rendered and photographed ear."""
    import scipy.ndimage as nd
    k, tri, free, views, imgs, cams = gather(h, pos_all, fixture, name, roles, min_yaw, sigma)
    if not views or model is None:
        return []
    obs = Observer(h, pos_all, k, tri, imgs, cams)
    col, vis = obs(pos_all[k])
    import torch
    n = torch.tensor(M.normals(pos_all[k], tri))
    vd = None
    if 'visibility' in model:
        vd = (torch.tensor(model['visibility'], dtype=n.dtype), torch.tensor(model['dirs']), 4*np.pi/len(model['dirs']))
    s = np.maximum(shade(n, torch.tensor(model['light']), vd, torch).numpy(), 1e-3)
    pred = np.log(model['albedo'])+np.log(s)[:, None]
    out = []
    for v, c, m in zip(views, col, vis):
        m = m & model['seen']
        if m.sum() < 50:
            continue
        lo = np.log(np.maximum(c[m], 1e-4))
        r = lo-pred[m]; r -= np.median(r, 0)
        lum_o, lum_p = lo.mean(1), pred[m].mean(1)
        lum_o, lum_p = lum_o-lum_o.mean(), lum_p-lum_p.mean()
        corr = float((lum_o*lum_p).sum()/np.sqrt((lum_o**2).sum()*(lum_p**2).sum()+1e-12))
        out.append(dict(camera_id=v['camera_id'], vertices=int(m.sum()), mad=float(np.median(np.abs(r))),
                        rms=float(np.sqrt((r**2).mean())), lum_corr=corr))
    return out


def main():
    from ..face_parsing import FaceParser
    from ..reconstruction import ear_mesh as em
    ap = argparse.ArgumentParser()
    for a_ in ('--fixture', '--geometry', '--registration', '--placed', '--out'):
        ap.add_argument(a_, type=Path, required=True)
    ap.add_argument('--masks', type=Path)
    ap.add_argument('--disp-mm', type=float, default=1.5)
    ap.add_argument('--smooth', type=float, default=20.)
    ap.add_argument('--albedo-smooth', type=float, default=2.)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--no-geometry', action='store_true')
    ap.add_argument('--shadows', type=int, default=0, help='sphere directions for occlusion (0 = off)')
    a = ap.parse_args()
    fx = json.loads(a.fixture.read_text()); reg = json.loads(a.registration.read_text())
    z = np.load(a.placed)
    h = EP.build_head(a.geometry, reg, float(z['band_m']))
    pos = z['positions'].copy()
    rep, models = {}, {}
    for name in ('left', 'right'):
        base_pos = pos.copy()
        _, m0, _ = fit_side(h, base_pos, fx, name, geometry=False, steps=a.steps, albedo_smooth=a.albedo_smooth,
                            shadows=a.shadows)
        if a.no_geometry:
            m, r = m0, dict(views=m0['views'] if m0 else [], disp_mm_p95=0.)
        else:
            pos, m, r = fit_side(h, pos, fx, name, disp_mm=a.disp_mm, smooth=a.smooth, albedo_smooth=a.albedo_smooth,
                                 steps=a.steps, shadows=a.shadows)
        r['heldout_before'] = heldout_residual(h, base_pos, fx, m0, name)
        r['heldout_after'] = heldout_residual(h, pos, fx, m, name)
        rep[name] = r; models[name] = m
    nat = h['topo']['native_count']; tri = h['topo']['triangles']; allb = np.r_[h['full'], h['topo']['base']]
    allp = allb.copy(); allp[nat:] = pos
    rep['mesh'] = dict(stretch_p99=float(np.percentile(em.edge_ratio(allb, allp, tri), 99)),
                       flipped=int((em.oriented_area_ratio(allb, allp, tri) < 0).sum()))
    if a.masks:
        rep['silhouette'] = EP.score(fx, h, pos, E.EarMasks(FaceParser(), a.masks))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out/'ear_place.npz', positions=pos, base=z['base'], band_m=z['band_m'])
    np.savez_compressed(a.out/'albedo.npz', **{f'{s}_{key}': np.asarray(v) for s, m in models.items() if m
                                               for key, v in m.items() if key != 'views'})
    (a.out/'report.json').write_text(json.dumps(rep, indent=1, default=float))
    for s in ('left', 'right'):
        print(s, 'disp p95', round(rep[s].get('disp_mm_p95', 0), 2), 'held-out before',
              [(x['camera_id'], round(x['mad'], 4), round(x['lum_corr'], 3)) for x in rep[s].get('heldout_before', [])],
              'after', [(x['camera_id'], round(x['mad'], 4), round(x['lum_corr'], 3)) for x in rep[s].get('heldout_after', [])])
    print('mesh', rep['mesh'], 'silhouette', rep.get('silhouette'))


if __name__ == '__main__':
    main()
