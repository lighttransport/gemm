"""Fold fit from Sapiens surface normals on a placed dense ear (ear_place output).

Each free ear vertex gets a bounded offset along its initial normal. Loss: 1 - cos between the mesh vertex normal
(in each camera's OpenCV frame) and the Sapiens normal sampled at its projection, over calibrated training views where
the vertex is visible and facing; plus Laplacian smoothness and the mesh-quality barrier. The network's axis convention
is resolved once by signed-permutation search against the placed mesh, and each view's normals get one global rotation
(Kabsch, on the initial geometry) so only fold-scale structure drives the fit. Held-out views are scored, never fitted.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from ..reconstruction.reference import Camera
from . import ear_eval as E
from . import ear_place as EP
from .ear_mvs import side_data, normals, visible, _quality

FLIP = np.diag([1., -1., -1.])


def cam_frame(cam):
    """World -> OpenCV camera rotation (x right, y down, z forward)."""
    return FLIP@cam.rotation


def load_views(fixture, ndir, sign, roles):
    out = []
    for v in fixture['views']:
        f = Path(ndir)/f"{v['camera_id']}.npz"
        if v['role'] in roles and 28 <= sign*v['yaw'] <= 130 and f.exists():
            z = np.load(f)
            from PIL import Image
            W, H = Image.open(v['image']).size
            out.append(dict(view=v, cam=Camera.from_dict(v['camera']), n=z['normals'].astype(np.float32),
                            box=z['box'].astype(float), shape=(H, W)))
    return out


def sample_normals(rec, xy):
    import cv2
    x0, y0 = rec['box'][:2]
    u = (xy[:, 0]-x0).astype(np.float32)[:, None]; w = (xy[:, 1]-y0).astype(np.float32)[:, None]
    s = np.stack([cv2.remap(rec['n'][..., c], u, w, cv2.INTER_LINEAR, borderValue=0)[:, 0] for c in range(3)], 1)
    H, W = rec['n'].shape[:2]
    ok = (u[:, 0] >= 0) & (u[:, 0] < W-1) & (w[:, 0] >= 0) & (w[:, 0] < H-1)
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-6)
    return s, ok


def observe(h, full, k, tri, recs):
    """Per view: visible+facing mask, mesh normals in camera frame, sampled network normals."""
    nat = h['topo']['native_count']
    nw = normals(full[nat+k], tri)
    rows = []
    for r in recs:
        cam = r['cam']
        seen = visible(h, full, cam, r['shape'], nat+k)
        d = cam.origin-full[nat+k]; d /= np.linalg.norm(d, axis=1, keepdims=True)
        xy, _ = cam.project(full[nat+k])
        s, ok = sample_normals(r, xy)
        rows.append(dict(mask=seen & ok & ((d*nw).sum(1) > .3), mesh=nw@cam_frame(cam).T, net=s))
    return rows


def convention(rows):
    """Signed axis permutation M (net -> OpenCV camera) maximising agreement over all views."""
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            score = np.mean([np.mean((r['net'][r['mask']]@M.T*r['mesh'][r['mask']]).sum(1)) for r in rows if r['mask'].sum()])
            if best is None or score > best[0]:
                best = (score, M)
    return best


NET_TO_CV = np.diag([1., -1., -1.])   # Sapiens normals are OpenGL camera frame (x right, y up, z toward viewer)


def kabsch(a, b, max_deg=10.):
    """Rotation R minimising |R a - b| over unit vectors (rows), shrunk to at most max_deg."""
    from scipy.spatial.transform import Rotation
    u, _, vt = np.linalg.svd(b.T@a)
    d = np.sign(np.linalg.det(u@vt))
    rv = Rotation.from_matrix(u@np.diag([1, 1, d])@vt).as_rotvec()
    ang = np.linalg.norm(rv)
    if ang > np.radians(max_deg):
        rv *= np.radians(max_deg)/ang
    return Rotation.from_rotvec(rv).as_matrix()


def angle_stats(rows, M, rots):
    ang = []
    for r, R in zip(rows, rots):
        m = r['mask']
        if m.sum() < 30:
            continue
        net = r['net'][m]@M.T@R.T
        ang.append(np.degrees(np.arccos(np.clip((net*r['mesh'][m]).sum(1), -1, 1))))
    if not ang:
        return None
    a = np.concatenate(ang)
    return dict(vertices=int(len(a)), median_deg=float(np.median(a)), mean_deg=float(a.mean()))


def fit_side(h, pos_all, fixture, name, ndir, *, fold_mm=2., steps=250, smooth=.05, q_w=10., min_cos=.6, log=print):
    import torch
    nat = h['topo']['native_count']
    k, tri, free = side_data(h, pos_all, name)
    sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1
    train = load_views(fixture, ndir, sign, ('train',))
    hold = load_views(fixture, ndir, sign, ('holdout',))
    if len(train) < 1:
        return pos_all, dict(fallback='no normal views')
    full = np.r_[h['full'], h['topo']['base']].copy(); full[nat:] = pos_all
    rows = observe(h, full, k, tri, train)
    M = NET_TO_CV
    score = float(np.mean([np.mean((r['net'][r['mask']]@M.T*r['mesh'][r['mask']]).sum(1)) for r in rows if r['mask'].sum()]))
    agree = [float(np.mean((r['net'][r['mask']]@M.T*r['mesh'][r['mask']]).sum(1))) if r['mask'].sum() > 30 else -1 for r in rows]
    keep = [a_ >= min_cos for a_ in agree]
    rows = [r for r, k_ in zip(rows, keep) if k_]; train = [t for t, k_ in zip(train, keep) if k_]
    if not rows:
        return pos_all, dict(fallback='no view agrees with the placed ear', agree=agree)
    rots = [kabsch(r['net'][r['mask']]@M.T, r['mesh'][r['mask']]) if r['mask'].sum() > 30 else np.eye(3) for r in rows]
    hrows = observe(h, full, k, tri, hold)
    hrots = [kabsch(r['net'][r['mask']]@M.T, r['mesh'][r['mask']]) if r['mask'].sum() > 30 else np.eye(3) for r in hrows]
    rep = dict(views=[r['view']['camera_id'] for r in train], agree=agree, convention=M.tolist(), convention_cos=float(score),
               view_rot_deg=[float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1)))) for R in rots],
               train_before=angle_stats(rows, M, rots), heldout_before=angle_stats(hrows, M, hrots))
    log(name, 'agree', np.round(agree, 3).tolist(), 'view rot', np.round(rep['view_rot_deg'], 1).tolist())
    dt = torch.float64
    p0 = torch.tensor(pos_all[k], dtype=dt)
    n0v = torch.tensor(normals(pos_all[k], tri), dtype=dt)
    tri_t = torch.tensor(tri)
    c0 = p0[tri_t]
    n0 = torch.linalg.cross(c0[:, 1]-c0[:, 0], c0[:, 2]-c0[:, 0])
    e0 = torch.stack([(c0[:, i]-c0[:, (i+1) % 3]).norm(dim=1) for i in range(3)], 1)
    fr = torch.tensor(free, dtype=dt)
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1), axis=0)
    ea, eb = torch.tensor(e[:, 0]), torch.tensor(e[:, 1])
    targets = [(torch.tensor(r['mask']), torch.tensor(r['net']@M.T@R.T, dtype=dt), torch.tensor(cam_frame(t['cam']), dtype=dt))
               for r, R, t in zip(rows, rots, train)]
    raw = torch.zeros(len(k), dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=.05)

    def shape():
        d = fold_mm*1e-3*torch.tanh(raw)*fr
        return p0+d[:, None]*n0v, d

    def vnormals(p):
        c = p[tri_t]
        fn = torch.linalg.cross(c[:, 1]-c[:, 0], c[:, 2]-c[:, 0])
        n = torch.zeros_like(p)
        for i in range(3):
            n = n.index_add(0, tri_t[:, i], fn)
        return n/n.norm(dim=1, keepdim=True).clamp_min(1e-12)

    for it in range(steps):
        opt.zero_grad()
        p, d = shape()
        nv = vnormals(p)
        loss_n = 0; cnt = 0
        for m, tgt, Rc in targets:
            mm = m & (fr > 0)
            if mm.sum() < 30:
                continue
            nc = nv[mm]@Rc.T
            loss_n = loss_n+(1-(nc*tgt[mm]).sum(1)).mean(); cnt += 1
        loss_n = loss_n/max(cnt, 1)
        lap = ((d[ea]-d[eb])/1e-3)**2
        loss = loss_n+smooth*lap.mean()+q_w*_quality(torch, p, p0, tri_t, n0, e0)
        loss.backward(); opt.step()
        if it % 50 == 0 or it == steps-1:
            log(f'  {name} it {it} 1-cos {float(loss_n):.4f} |d| p95 mm {float(torch.quantile(d.abs()[fr > 0], .95))*1e3:.2f}')
    with torch.no_grad():
        p, d = shape()
    out = pos_all.copy(); out[k] = p.numpy()
    full[nat:] = out
    rows2 = observe(h, full, k, tri, train); hrows2 = observe(h, full, k, tri, hold)
    rep.update(train_after=angle_stats(rows2, M, rots), heldout_after=angle_stats(hrows2, M, hrots),
               fold_mm_p95=float(np.percentile(np.abs(d.numpy()[free]), 95)*1e3))
    return out, rep


def main():
    from ..reconstruction import ear_mesh as em
    from ..face_parsing import FaceParser
    ap = argparse.ArgumentParser()
    for a_ in ('--fixture', '--geometry', '--registration', '--placed', '--normals', '--out', '--masks'):
        ap.add_argument(a_, type=Path, required=True)
    ap.add_argument('--fold-mm', type=float, default=2.)
    ap.add_argument('--smooth', type=float, default=.05)
    ap.add_argument('--quality', type=float, default=10.)
    a = ap.parse_args()
    fx = json.loads(a.fixture.read_text()); reg = json.loads(a.registration.read_text())
    z = np.load(a.placed)
    h = EP.build_head(a.geometry, reg, float(z['band_m']))
    pos = z['positions'].copy(); rep = {}
    for name in ('left', 'right'):
        pos, rep[name] = fit_side(h, pos, fx, name, a.normals, fold_mm=a.fold_mm, smooth=a.smooth, q_w=a.quality)
    nat = h['topo']['native_count']; tri = h['topo']['triangles']; allb = np.r_[h['full'], h['topo']['base']]
    allp = allb.copy(); allp[nat:] = pos
    rep['mesh'] = dict(stretch_p99=float(np.percentile(em.edge_ratio(allb, allp, tri), 99)),
                       flipped=int((em.oriented_area_ratio(allb, allp, tri) < 0).sum()))
    with FaceParser() as fp:
        rep['silhouette'] = EP.score(fx, h, pos, E.EarMasks(fp, a.masks))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out/'ear_place.npz', positions=pos, base=z['base'], band_m=z['band_m'])
    (a.out/'report.json').write_text(json.dumps(rep, indent=1))
    for s in ('left', 'right'):
        print(s, {k: rep[s].get(k) for k in ('train_before', 'train_after', 'heldout_before', 'heldout_after', 'fold_mm_p95')})
    print(rep['mesh'], [(r['camera_id'], round(r.get('ear_iou', 0), 3)) for r in rep['silhouette']])


if __name__ == '__main__':
    main()
