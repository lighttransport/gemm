"""Calibrated ear placement + shape fit with the MetaHuman-derived dense-ear prior.

Per side the GNM ear disk is subdivided (ear_mesh.build_topology) on the reconstructed head, then replaced by the prior
shape (mean + modes, sigma units) under a similarity about the ear root, feathered to zero at the root loop so the ear
stays attached. Parameters (rotation, translation, log-scale, prior coefficients) are fitted to photo ear silhouettes in
calibrated training cameras with full perspective projection and depth-tested visibility. Held-out cameras are never
used here. All lengths in metres in the fixture (camera) frame.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from ..reconstruction import ear_mesh as em
from ..reconstruction.reference import Camera
from . import ear_eval as E

PRIOR = Path(os.environ.get('VHUMAN_EAR_PRIOR', Path(os.environ.get('VHUMAN_MH_MODELS', '/mnt/nvme01/models/vhuman-mh'))/'ear_prior_band12.npz'))


def load_prior(path=PRIOR):
    z = np.load(path)
    out = dict(template_points=z['template_points'], band=z['band'].astype(bool))
    for s in ('left', 'right'):
        out[s] = dict(index=z[s], mean=z[s+'_mean'], basis=z[s+'_basis'], sigma=z[s+'_sigma'],
                      hmean=z[s+'_hmean'] if s+'_hmean' in z.files else None)
    return out


BAND_M = .012


def topology(full, band_m=BAND_M):
    """Dense ear (+ moving skin band of width band_m) on a GNM-indexed surface; band limited to skin vertices."""
    from ..face_assets import asset_path
    z = np.load(asset_path('gnm'), allow_pickle=True)
    names = [str(n) for n in z['vertex_group_names']]
    group = lambda n: z['vertex_groups'][names.index(n)] > .5
    topo = em.build_topology(full, z['triangles'], z['triangle_uvs'], z['quads'], group('ears'), band_m=band_m,
                             allowed=group('skin'), region=group('skin'))
    band = np.zeros(len(topo['base']), bool); tband = []
    for name, _ in em.SIDES:
        sd = topo['sides'][name]
        band[sd['new']] = sd['new_in_band']; tband.append(sd['triangle_in_band'])
    topo['vertex_in_band'], topo['triangle_in_band'] = band, np.concatenate(tband)
    return topo, z


def head(geometry, reg, band_m=BAND_M):
    """Registered reconstructed skin (full GNM indexing) and dense-ear topology."""
    g = np.load(geometry)
    full = E.transform(g['full_captured'][0], reg)
    topo, z = topology(full, band_m)
    return dict(full=full, topo=topo, band_m=band_m, template=z['template_vertex_positions'].astype(float))


def side_setup(h, prior, name):
    topo = h['topo']
    k = np.sort(np.asarray(topo['sides'][name]['new']))
    key = topo['operator'][k] @ h['template']
    side = 'left' if key[:, 0].mean() > 0 else 'right'
    p = prior[side]
    from scipy.spatial import cKDTree
    ear_rows = ~prior['band'][p['index']]
    d, jj = cKDTree(prior['template_points'][p['index']][ear_rows]).query(key)
    j = np.flatnonzero(ear_rows)[jj]
    base = topo['base'][k]
    loop = topo['sides'][name]['boundary']
    # Root feather: geodesic distance on the dense ear from the native root loop.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    tri = topo['triangles']
    local = tri[np.isin(tri, np.r_[k+topo['native_count'], loop]).all(1)]
    e = np.r_[local[:, [0, 1]], local[:, [1, 2]], local[:, [2, 0]]]
    idx = {v: i for i, v in enumerate(np.unique(e))}
    allpos = np.r_[h['full'], topo['base']]
    a = np.array([idx[v] for v in e[:, 0]]); b = np.array([idx[v] for v in e[:, 1]])
    w = np.linalg.norm(allpos[e[:, 0]]-allpos[e[:, 1]], axis=1)
    g = csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(len(idx), len(idx)))
    src = [idx[v] for v in loop if v in idx]
    dist = dijkstra(g, indices=src, min_only=True)
    root = np.array([dist[idx[v+topo['native_count']]] for v in k])
    sd = topo['sides'][name]
    earsrc = [idx[v] for v in np.r_[sd['ear_loop_new']+topo['native_count'], sd['ear_loop_native']] if v in idx]
    de = dijkstra(g, indices=earsrc, min_only=True)
    in_band = topo['vertex_in_band'][k]
    ear_dist = np.where(in_band, 0., np.array([de[idx[v+topo['native_count']]] for v in k]))
    if not in_band.any():
        ear_dist = root
    mean = p['mean'][j]
    basis = p['basis'].reshape(len(p['sigma']), -1, 3)[:, j]*p['sigma'][:, None, None]
    # Initial similarity prior-mean -> subject GNM ear (Umeyama, interior weighted).
    from ..metahuman.register import umeyama
    wts = np.where(in_band, 0, em.smoothstep(ear_dist/.006)+.05)
    s, r, t = umeyama(mean, base, wts)
    # Low-pass operator on displacements: (I + alpha L^T L)^-1, uniform Laplacian, native ring held at zero.
    n = len(k); pos_of = {v+topo['native_count']: i for i, v in enumerate(k)}
    rows, cols = [], []
    for f in local:
        for x, y in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if x in pos_of:
                rows.append(pos_of[x]); cols.append(pos_of.get(y, -1))
            if y in pos_of:
                rows.append(pos_of[y]); cols.append(pos_of.get(x, -1))
    rows, cols = np.array(rows), np.array(cols)
    pairs = np.unique(np.c_[rows, cols], axis=0)
    deg = np.bincount(pairs[:, 0], minlength=n).astype(float)
    L = np.diag(deg)
    inner = pairs[pairs[:, 1] >= 0]
    L[inner[:, 0], inner[:, 1]] -= 1
    L /= deg[:, None]
    alpha = h.get('smooth_alpha', 0.)
    lowpass = np.linalg.inv(np.eye(n)+alpha*L.T@L) if alpha > 0 else None
    return dict(name=name, side=side, k=k, j=j, base=base, root=root, ear_dist=ear_dist, lowpass=lowpass, in_band=in_band,
                prior_w=np.where(in_band, 0., em.smoothstep(ear_dist/h.get('prior_feather_m', .004))),
                motion_w=em.smoothstep(root/(h['band_m']+h.get('feather_m', .004))), mean=mean, basis=basis, s0=s, r0=r, t0=t,
                match_mm=float(d[~topo['vertex_in_band'][k]].max()*1e3), pivot=allpos[loop].mean(0))


def add_relief(h, prior, st, pos, gain=1., iterations=60):
    """Replace the fitted ear's own relief by the prior mean relief (MetaHuman-derived), as in ear_prior_fit.relief_heights:
    heights along the normals of a 60-iteration Laplacian low-pass with band vertices fixed; faded by prior_w."""
    from scipy.sparse import csr_matrix
    from ..metahuman.ear_prior_fit import relief_heights
    p = prior[st['side']]
    if p['hmean'] is None or gain == 0:
        return pos
    topo = h['topo']; nat = topo['native_count']
    loc = -np.ones(len(topo['base'])+nat, np.int64); loc[nat+st['k']] = np.arange(len(st['k']))
    tri = loc[topo['triangles']]; tri = tri[(tri >= 0).all(1)]
    fixed = st['in_band']
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    n = len(pos)
    adj = csr_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1)[:, None]
    low = pos.copy()
    for _ in range(iterations):
        nxt = .5*low+.5*(adj@low)/deg
        nxt[fixed] = pos[fixed]
        low = nxt
    fn = np.cross(low[tri[:, 1]]-low[tri[:, 0]], low[tri[:, 2]]-low[tri[:, 0]])
    nl = np.zeros_like(low)
    for i in range(3):
        np.add.at(nl, tri[:, i], fn)
    nl /= np.maximum(np.linalg.norm(nl, axis=1, keepdims=True), 1e-12)
    own = ((pos-low)*nl).sum(1)
    target = p['hmean'][st['j']]
    w = st['prior_w']*gain
    return pos+(w*(target-own))[:, None]*nl


def rodrigues(v):
    import torch
    a = torch.linalg.norm(v)+1e-12
    kx = torch.zeros(3, 3, dtype=v.dtype)
    kx[0, 1], kx[0, 2], kx[1, 0], kx[1, 2], kx[2, 0], kx[2, 1] = -v[2], v[1], v[2], -v[0], -v[1], v[0]
    kx = kx/a
    return torch.eye(3, dtype=v.dtype)+torch.sin(a)*kx+(1-torch.cos(a))*kx@kx


def observations(fixture, sign, masks, roles=('train',), min_yaw=28.):
    """Photo ear masks in calibrated training views on one side (sign of yaw)."""
    import scipy.ndimage as nd
    out = []
    for v in fixture['views']:
        if v['role'] not in roles or not min_yaw <= sign*v['yaw'] <= 110:
            continue
        rgb = np.asarray(Image.open(v['image']).convert('RGB'))
        out.append(dict(view=v, cam=Camera.from_dict(v['camera']), rgb=rgb, shape=rgb.shape[:2]))
    return out


def _normal_map(path, cam, sigma):
    """Sapiens crop normals -> world frame, blurred; returns (3,H,W) float tensor and crop origin."""
    import cv2
    import torch
    z = np.load(path)
    n = z['normals'].astype(np.float32)@np.diag([1., -1., -1.]).astype(np.float32)   # OpenGL -> OpenCV camera
    n = n@(np.diag([1., -1., -1.])@cam.rotation).astype(np.float32)                   # camera -> world
    n = np.stack([cv2.GaussianBlur(n[..., c], (0, 0), sigma) for c in range(3)], 0)
    n /= np.maximum(np.linalg.norm(n, axis=0, keepdims=True), 1e-6)
    return torch.tensor(n), z['box'][:2].astype(float)


def fit_side(h, prior, name, obs, masks, *, modes=8, steps=150, lam=1., tr_w=.005, pen_w=.05, rot_w=1., q_w=0., relief=0.,
             normals=None, n_w=0., n_sigma=3., init=None, cov_trim=0., root_move=False, root_tr_mm=3., scale_w=1., aniso=False, protrude=False,
             protrude_max_deg=30., border_aware=False, log=print):
    import torch
    import scipy.ndimage as nd
    st = side_setup(h, prior, name)
    dt = torch.float64
    mean, basis = torch.tensor(st['mean'], dtype=dt), torch.tensor(st['basis'][:modes], dtype=dt)
    r0, t0 = torch.tensor(st['r0'], dtype=dt), torch.tensor(st['t0'], dtype=dt)
    base = torch.tensor(st['base'], dtype=dt)
    prior_w = torch.tensor(st['prior_w'], dtype=dt)[:, None]
    lowpass = None if st['lowpass'] is None else torch.tensor(st['lowpass'], dtype=dt)
    motion_w = torch.tensor(st['motion_w'], dtype=dt)[:, None]
    pivot = torch.tensor(st['pivot'], dtype=dt)
    rot = torch.zeros(3, dtype=dt, requires_grad=True)
    tr = torch.zeros(3, dtype=dt, requires_grad=True)
    ls = torch.zeros(1, dtype=dt, requires_grad=True)
    c = torch.zeros(modes, dtype=dt, requires_grad=True)
    lh = torch.zeros(1, dtype=dt, requires_grad=True)
    _b = st['base'][~st['in_band']]; _b = _b-_b.mean(0)
    up = torch.tensor(np.linalg.svd(_b, full_matrices=False)[2][0], dtype=dt)   # longest extent of the ear
    pa = torch.zeros(1, dtype=dt, requires_grad=True)
    loop = st['ear_dist'] < .0015
    # hinge on the anterior attachment line (+z is forward in the registered head frame)
    _lp = st['base'][loop] if loop.any() else st['base'][None, :].reshape(-1, 3)
    hinge = torch.tensor(_lp[_lp[:, 2] >= np.quantile(_lp[:, 2], .75)].mean(0), dtype=dt)
    hinge_w = torch.tensor(em.smoothstep(st['ear_dist']/.004), dtype=dt)[:, None]
    # sign so a positive angle moves the ear rim laterally (away from the head centre in x)
    with torch.no_grad():
        _Rp = rodrigues(up*.1)
        _rim = torch.tensor(st['base'][st['ear_dist'] > .01], dtype=dt)
        _side = 1. if _rim[:, 0].mean() > 0 else -1.
        psign = 1. if float((((_rim-hinge)@_Rp.T+hinge)[:, 0]-_rim[:, 0]).mean())*_side > 0 else -1.
    rrot = torch.zeros(3, dtype=dt, requires_grad=True)
    rtr = torch.zeros(3, dtype=dt, requires_grad=True)
    root_w = torch.tensor(em.smoothstep(st['root']/max(h['band_m'], 1e-6)), dtype=dt)[:, None]
    if init:
        with torch.no_grad():
            rot[:] = torch.tensor(init['rot']); tr[:] = torch.tensor(init['tr']); ls[:] = float(np.log(init['scale']))
            m0 = min(modes, len(init['coeffs'])); c[:m0] = torch.tensor(init['coeffs'][:m0])
    # local triangles of this side's dense ear for differentiable vertex normals (band excluded from the loss)
    ttri_all = h['topo']['triangles']; tnat_all = h['topo']['native_count']
    loc_all = -np.ones(len(h['topo']['base'])+tnat_all, np.int64); loc_all[tnat_all+st['k']] = np.arange(len(st['k']))
    ltri = loc_all[ttri_all]; ltri = torch.tensor(ltri[(ltri >= 0).all(1)])
    nloss_v = torch.tensor(~st['in_band'] & (st['ear_dist'] > .002))

    def vnormals(p):
        cc = p[ltri]
        fn = torch.linalg.cross(cc[:, 1]-cc[:, 0], cc[:, 2]-cc[:, 0])
        nv = torch.zeros_like(p)
        for i in range(3):
            nv = nv.index_add(0, ltri[:, i], fn)
        return nv/nv.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def shape():
        local = mean+(c[:, None, None]*basis).sum(0)
        prior_pos = st['s0']*local@r0.T+t0
        free = base+(lowpass@(prior_w*(prior_pos-base)) if lowpass is not None else prior_w*(prior_pos-base))
        R = rodrigues(rot+1e-9)
        if protrude:   # hinge the ear (not the band) away from the head about its long axis through the root
            Rp = rodrigues(up*(pa*psign)+1e-12)
            free = free+hinge_w*(((free-hinge)@Rp.T+hinge)-free)
        rel = free-pivot
        if aniso:   # extra stretch along the ear's long (vertical) axis
            rel = rel+(torch.exp(lh)-1)*(rel@up)[:, None]*up[None]
        moved = torch.exp(ls)*rel@R.T+pivot+tr
        out_ = base+motion_w*(moved-base)
        if root_move:   # second rigid motion of the whole ear + band, fading to zero at the band's outer edge
            Rr = rodrigues(rrot+1e-9)
            out_ = out_+root_w*(((out_-pivot)@Rr.T+pivot+rtr)-out_)
        return out_

    views = []
    for o in obs:
        cam = o['cam']
        P = torch.tensor(E._P(cam), dtype=dt)
        # predicted ear location from the initial shape picks the photo ear component
        xy0, _ = cam.project(st['base'])
        mask, src = masks.pick(o['view'], o['rgb'], xy0.mean(0))
        if mask is None:
            log(f"{name}: no {src} ear in {o['view']['camera_id']}")
            continue
        cen = [np.argwhere(mask).mean(0)[::-1]]; pick = 1
        span = np.ptp(xy0, axis=0).max()
        import cv2
        pred = np.zeros(o['shape'], np.uint8)
        cv2.fillPoly(pred, [cv2.convexHull(xy0.astype(np.int32))], 1)
        ratio = mask.sum()/max(pred.sum(), 1)
        if mask.sum() < 400 or np.linalg.norm(cen[pick-1]-xy0.mean(0)) > .75*span or not .2 <= ratio <= 5:
            log(f"{name}: reject {o['view']['camera_id']} (mask {int(mask.sum())} px, "
                f"offset {np.linalg.norm(cen[pick-1]-xy0.mean(0)):.0f} px vs ear span {span:.0f}, area ratio {ratio:.2f})")
            continue
        outside = torch.tensor(nd.distance_transform_edt(~mask), dtype=dt)
        m8 = mask.astype(np.uint8)
        edge = np.argwhere(m8-nd.binary_erosion(m8) > 0)[:, ::-1].astype(float)
        if border_aware:   # the frame edge of a cropped ear is not ear outline
            Hm, Wm = mask.shape
            edge = edge[(edge[:, 0] > 3) & (edge[:, 0] < Wm-4) & (edge[:, 1] > 3) & (edge[:, 1] < Hm-4)]
        edge = torch.tensor(edge[np.linspace(0, len(edge)-1, min(600, len(edge))).astype(int)], dtype=dt)
        scale = float(np.sqrt(mask.sum()))
        nmap = None
        if normals is not None and n_w > 0 and (Path(normals)/f"{o['view']['camera_id']}.npz").exists():
            nmap = _normal_map(Path(normals)/f"{o['view']['camera_id']}.npz", cam, n_sigma)
        views.append(dict(o=o, P=P, out=outside, edge=edge, scale=scale, vis=None, mask=mask, nmap=nmap))
    if not views:
        return None, dict(fallback='no usable views')
    log(f'{name}: {len(views)} views', [v['o']['view']['camera_id'] for v in views])

    # Head surface near this ear (native skin outside the ear patch) for the keep-out term.
    from scipy.spatial import cKDTree
    nat = h['triangles'][(h['triangles'] < h['topo']['native_count']).all(1)]
    vn = np.zeros_like(h['full'])
    fn = np.cross(h['full'][nat[:, 1]]-h['full'][nat[:, 0]], h['full'][nat[:, 2]]-h['full'][nat[:, 0]])
    for i in range(3):
        np.add.at(vn, nat[:, i], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    near = np.unique(nat)
    near = near[np.linalg.norm(h['full'][near]-st['pivot'], axis=1) < .05]
    tree = cKDTree(h['full'][near])
    active = torch.tensor((st['ear_dist'] > .002) | st['in_band'])
    band_t = torch.tensor(st['in_band'])
    keep = {}

    # Mesh-quality barrier on every triangle touching this side's dense ear (vs the unfitted ear).
    ttri = h['topo']['triangles']; tnat = h['topo']['native_count']
    qmask = np.isin(ttri, tnat+st['k']).any(1)
    qtri = ttri[qmask]
    loc = {v: i for i, v in enumerate(st['k'])}
    qidx = torch.tensor(np.vectorize(lambda v: loc.get(v-tnat, -1)-0 if v >= tnat else -1)(qtri))
    fixed = torch.tensor(np.r_[h['full'], h['topo']['base']][qtri], dtype=dt)
    def corners(pos):
        c = fixed.clone()
        sel = qidx >= 0
        c[sel] = pos[qidx[sel]]
        return c
    c0 = fixed.clone(); c0[qidx >= 0] = base[qidx[qidx >= 0]]
    n0 = torch.linalg.cross(c0[:, 1]-c0[:, 0], c0[:, 2]-c0[:, 0])
    e0 = torch.stack([(c0[:, i]-c0[:, (i+1) % 3]).norm(dim=1) for i in range(3)], 1)

    def quality(pos):
        c = corners(pos)
        n = torch.linalg.cross(c[:, 1]-c[:, 0], c[:, 2]-c[:, 0])
        flip = torch.relu(.2-(n*n0).sum(1)/(n0*n0).sum(1).clamp_min(1e-18))
        e = torch.stack([(c[:, i]-c[:, (i+1) % 3]).norm(dim=1) for i in range(3)], 1)
        stretch = torch.relu(e/e0.clamp_min(1e-9)-2.)
        return (flip**2).mean()+(stretch**2).mean()

    def keepout(pos_np):
        d, j = tree.query(pos_np)
        keep['q'] = torch.tensor(h['full'][near[j]]); keep['n'] = torch.tensor(vn[near[j]])
        keep['m'] = active & torch.tensor(d < .015)

    # Loss visibility: the ear may only be hidden by the fixed native head (not by the band or itself),
    # otherwise the optimiser can lower the silhouette loss by tucking the ear behind moving skin.
    vis_tri = h['triangles'][(h['triangles'] < h['topo']['native_count']).all(1) | h['ear_tri']]

    def visibility(pos):
        full = np.r_[h['full'], h['topo']['base']].copy()
        full[h['topo']['native_count']+st['k']] = pos
        for v in views:
            ids = E.raster(v['o']['cam'], full, vis_tri, v['o']['shape'])
            seen = np.zeros(len(full), bool)
            hit = vis_tri[ids[ids >= 0]].ravel()
            seen[hit] = True
            v['vis'] = torch.tensor(seen[h['topo']['native_count']+st['k']])

    opt = torch.optim.Adam([{'params': [rot], 'lr': .02}, {'params': [tr], 'lr': .0005},
                            {'params': [ls], 'lr': .005}, {'params': [c], 'lr': .05},
                            {'params': [lh], 'lr': .005}, {'params': [pa], 'lr': .01}, {'params': [rrot], 'lr': .01}, {'params': [rtr], 'lr': .0003}])
    hist = []
    for it in range(steps):
        if it % 50 == 0:
            with torch.no_grad():
                visibility(shape().numpy()); keepout(shape().numpy())
        opt.zero_grad()
        pos = shape()
        loss = 0
        for v in views:
            hom = torch.cat([pos, torch.ones(len(pos), 1, dtype=dt)], 1)@v['P'].T
            xy = hom[:, :2]/hom[:, 2:3]
            vis = v['vis']
            if vis.sum() < 20:
                continue
            q = xy[vis]
            H, W = v['out'].shape
            if border_aware:   # beyond the frame the ear is unobserved, not outside the mask
                q = q[(q[:, 0] > 2) & (q[:, 0] < W-3) & (q[:, 1] > 2) & (q[:, 1] < H-3)]
                if len(q) < 20:
                    continue
            g = torch.stack([q[:, 0]/(W-1)*2-1, q[:, 1]/(H-1)*2-1], -1)[None, None]
            inside = torch.nn.functional.grid_sample(v['out'][None, None], g, align_corners=True)[0, 0, 0]
            d_in = torch.nn.functional.smooth_l1_loss(inside/v['scale'], torch.zeros_like(inside), beta=.02)
            dmin = torch.cdist(v['edge'], q).min(1).values
            if cov_trim > 0:   # ignore the mask edge farthest from the ear (SAM bleeding into temple/sideburn skin)
                dmin = torch.sort(dmin).values[:max(1, int(len(dmin)*(1-cov_trim)))]
            d_cov = torch.nn.functional.smooth_l1_loss(dmin/v['scale'], torch.zeros_like(dmin), beta=.02)
            loss = loss+d_in+d_cov
            if v['nmap'] is not None:
                nm, (bx, by) = v['nmap']
                sel = vis & nloss_v
                nv = vnormals(pos)[sel]
                q2 = xy[sel]
                Hn, Wn = nm.shape[1:]
                g2 = torch.stack([(q2[:, 0]-bx)/(Wn-1)*2-1, (q2[:, 1]-by)/(Hn-1)*2-1], -1).float()[None, None]
                tgt = torch.nn.functional.grid_sample(nm[None], g2, align_corners=True)[0, :, 0].T.to(dt)
                to_cam = v['o']['cam'].origin
                facing = ((torch.tensor(to_cam)-pos[sel])*nv).sum(1) > 0
                if facing.sum() > 20:
                    cosv = (nv*tgt).sum(1)[facing]
                    loss = loss+n_w*(1-cosv).mean()
                    v['ncos'] = float(cosv.detach().mean())
        depth = ((pos-keep['q'])*keep['n']).sum(1)[keep['m']]
        pen = torch.relu(-depth/.001).pow(2).mean() if keep['m'].any() else 0
        bm = keep['m'] & band_t
        if bm.any():  # band skin slides on the head: no normal offset either way
            pen = pen+(((pos-keep['q'])*keep['n']).sum(1)[bm]/.001).pow(2).mean()
        loss = loss/len(views)+pen_w*pen+q_w*quality(pos)+lam*1e-3*(c**2).sum()+rot_w*(rot**2).sum()+scale_w*(ls**2).sum()+scale_w*(lh**2).sum()+tr_w*((tr/.005)**2).sum()
        if root_move:
            loss = loss+((rtr/(root_tr_mm*1e-3))**2).sum()*.01+((rrot/np.radians(10))**2).sum()*.01
        loss.backward()
        opt.step()
        with torch.no_grad():
            c.clamp_(-3, 3); ls.clamp_(-.25, .25); lh.clamp_(-.2, .2)
            pa.clamp_(np.radians(-5), np.radians(protrude_max_deg))
        hist.append(float(loss.detach()))
        if it % 50 == 0 or it == steps-1:
            log(f'  it {it} loss {float(loss):.4f} rot_deg {float(torch.linalg.norm(rot))*57.3:.2f} '
                f'tr_mm {(tr.detach().numpy()*1e3).round(2).tolist()} scale {float(torch.exp(ls)):.3f}')
    with torch.no_grad():
        pos = shape().numpy()
    pos = add_relief(h, prior, st, pos, relief)
    with torch.no_grad():
        keepout(pos)
        dep = ((torch.tensor(pos)-keep['q'])*keep['n']).sum(1)[keep['m']].numpy()
    rep_pen = dict(inside_fraction=float((dep < -.0005).mean()) if len(dep) else 0., inside_mm_p95=float(np.percentile(-dep, 95)*1e3) if len(dep) else 0.)
    tri = h['topo']['triangles']; nat = h['topo']['native_count']
    allb = np.r_[h['full'], h['topo']['base']]; allp = allb.copy(); allp[nat+st['k']] = pos
    mine = np.isin(tri, nat+st['k']).any(1)
    er = em.edge_ratio(allb, allp, tri[mine]); ar = em.oriented_area_ratio(allb, allp, tri[mine])
    rep_pen.update(edge_ratio_p99=float(np.percentile(er, 99)), edge_ratio_max=float(er.max()), flipped=int((ar < 0).sum()))
    rep = dict(**rep_pen, views=[v['o']['view']['camera_id'] for v in views], modes=modes, steps=steps,
               rotation_deg=float(np.linalg.norm(rot.detach().numpy()))*57.2958, translation_mm=(tr.detach().numpy()*1e3).tolist(),
               scale=float(torch.exp(ls)), coeffs=c.detach().numpy().tolist(), prior_side=st['side'],
               rot=rot.detach().numpy().tolist(), tr=tr.detach().numpy().tolist(),
               height_scale=float(torch.exp(lh)), protrusion_deg=float(np.degrees(float(pa.detach()))), root_rot_deg=float(np.degrees(np.linalg.norm(rrot.detach().numpy()))), root_tr_mm=(rtr.detach().numpy()*1e3).tolist(),
               normal_cos={v['o']['view']['camera_id']: v.get('ncos') for v in views},
               prior_key_match_mm=st['match_mm'], loss=[hist[0], hist[-1]],
               base_shift_mm=float(np.linalg.norm(pos-st['base'], axis=1).max()*1e3))
    return (st['k'], pos), rep


def build_head(geometry, reg, band_m=BAND_M):
    h = head(geometry, reg, band_m)
    g = np.load(geometry)
    t = h['topo']
    skin = g['full_component_ids'] == list(g['component_names']).index('skin')
    native = g['full_triangles'][skin & ~np.isin(np.arange(len(skin)), t['removed'])]
    h['triangles'] = np.r_[native, t['triangles']]
    h['ear_tri'] = np.r_[np.zeros(len(native), bool), ~t['triangle_in_band']]
    return h


def score(fixture, h, positions, masks, roles=('holdout',)):
    """Same metric as ear_eval.score_scene, on an arbitrary dense-ear mesh."""
    full = np.r_[h['full'], positions]
    rows = []
    for v in fixture['views']:
        if v['role'] not in roles or abs(v['yaw']) < 35:
            continue
        cam = Camera.from_dict(v['camera'])
        rgb = np.asarray(Image.open(v['image']).convert('RGB'))
        ids = E.raster(cam, full, h['triangles'], rgb.shape[:2])
        mine = (ids >= 0) & h['ear_tri'][np.maximum(ids, 0)]
        if mine.sum() < 50:
            rows.append(dict(camera_id=v['camera_id'], error='ear not visible')); continue
        ear, _ = masks.pick(v, rgb, np.argwhere(mine).mean(0)[::-1])
        if ear is None:
            rows.append(dict(camera_id=v['camera_id'], error='no photo ear')); continue
        ys, xs = np.nonzero(ear | mine)
        pad = int(.5*max(np.ptp(ys), np.ptp(xs)))
        roi = np.s_[max(ys.min()-pad, 0):ys.max()+pad, max(xs.min()-pad, 0):xs.max()+pad]
        a, b = mine[roi], ear[roi]
        rows.append(dict(camera_id=v['camera_id'], yaw=v['yaw'], ear_iou=float((a & b).sum()/max((a | b).sum(), 1)),
                         ear_contour_px=E.contour_px(a, b), ear_area_ratio=float(a.sum()/max(b.sum(), 1)),
                         centroid_px=float(np.linalg.norm(np.argwhere(a).mean(0)-np.argwhere(b).mean(0)))))
    return rows


def overlay(fixture, h, positions, out, roles=('holdout', 'train')):
    import cv2
    full = np.r_[h['full'], positions]
    tiles = []
    for v in fixture['views']:
        if v['role'] not in roles or not 35 <= abs(v['yaw']) <= 80:
            continue
        cam = Camera.from_dict(v['camera'])
        im = cv2.imread(v['image'])
        ids = E.raster(cam, full, h['triangles'], im.shape[:2])
        mine = (ids >= 0) & h['ear_tri'][np.maximum(ids, 0)]
        e = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
        ys, xs = np.nonzero(mine)
        im[e] = (255, 255, 0)
        cy, cx = int(ys.mean()), int(xs.mean())
        crop = im[max(cy-300, 0):cy+300, max(cx-300, 0):cx+300]
        cv2.putText(crop, f"{v['camera_id']} {v['role']}", (10, 30), 0, 1, (255, 255, 255), 2)
        tiles.append(cv2.resize(crop, (400, 400)))
    cv2.imwrite(str(out), np.hstack(tiles))


def main():
    from ..face_parsing import FaceParser
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixture', type=Path, required=True)
    ap.add_argument('--geometry', type=Path, required=True)
    ap.add_argument('--registration', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--modes', type=int, default=8)
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--band', type=float, default=BAND_M, help='moving skin band width (m)')
    ap.add_argument('--feather', type=float, default=.004, help='root motion feather (m)')
    ap.add_argument('--prior-feather', type=float, default=.004, help='root blend into prior shape (m)')
    ap.add_argument('--smooth', type=float, default=0., help='Laplacian low-pass strength on prior displacement')
    ap.add_argument('--quality', type=float, default=0., help='mesh-quality barrier weight')
    ap.add_argument('--relief', type=float, default=0., help='gain of prior mean relief applied after the fit')
    ap.add_argument('--masks', type=Path, default=None, help='sam3_ears.py output dir')
    ap.add_argument('--normals', type=Path, default=None, help='sapiens_normals.py output dir')
    ap.add_argument('--normal-weight', type=float, default=0.)
    ap.add_argument('--normal-sigma', type=float, default=3.)
    ap.add_argument('--rot-weight', type=float, default=1.)
    ap.add_argument('--lam', type=float, default=1.)
    ap.add_argument('--cov-trim', type=float, default=0.)
    ap.add_argument('--min-yaw', type=float, default=28.)
    ap.add_argument('--border-aware', action='store_true')
    ap.add_argument('--root-move', action='store_true')
    ap.add_argument('--scale-weight', type=float, default=1.)
    ap.add_argument('--aniso', action='store_true')
    ap.add_argument('--protrude', action='store_true')
    ap.add_argument('--protrude-max', type=float, default=30.)
    ap.add_argument('--root-tr-mm', type=float, default=3.)
    ap.add_argument('--init', type=Path, default=None, help='report.json of a previous fit to start from')
    a = ap.parse_args()
    fx = json.loads(a.fixture.read_text()); reg = json.loads(a.registration.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    h = build_head(a.geometry, reg, a.band)
    h['feather_m'] = a.feather
    h['prior_feather_m'] = a.prior_feather
    h['smooth_alpha'] = a.smooth
    prior = load_prior()
    pos0 = h['topo']['base'].copy()
    pos = pos0.copy()
    rep = dict(prior=str(PRIOR), modes=a.modes)
    with FaceParser() as fp:
        masks = E.EarMasks(fp, a.masks)
        rep['mask_source'] = str(a.masks) if a.masks else 'parser'
        for name, sign in (('left', 1), ('right', -1)):
            # +yaw cameras see the subject-left (+x) ear in this fixture; pick by ear position.
            k = h['topo']['sides'][name]['new']
            sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1
            obs = observations(fx, sign, masks, min_yaw=a.min_yaw)
            init = (lambda r: r.get('fits', r)[name])(json.loads(a.init.read_text())) if a.init else None
            res, r = fit_side(h, prior, name, obs, masks, modes=a.modes, steps=a.steps, q_w=a.quality, relief=a.relief,
                              normals=a.normals, n_w=a.normal_weight, n_sigma=a.normal_sigma, rot_w=a.rot_weight,
                              lam=a.lam, init=init, cov_trim=a.cov_trim,
                              root_move=a.root_move, root_tr_mm=a.root_tr_mm, scale_w=a.scale_weight, aniso=a.aniso,
                              protrude=a.protrude, protrude_max_deg=a.protrude_max, border_aware=a.border_aware)
            rep[name] = r
            if res is not None:
                pos[res[0]] = res[1]
        rep['baseline_dense'] = score(fx, h, pos0, masks)
        rep['fitted'] = score(fx, h, pos, masks)
        rep['fitted_train'] = score(fx, h, pos, masks, roles=('train',))
    np.savez_compressed(a.out/'ear_place.npz', positions=pos, base=pos0, band_m=h['band_m'])
    if any(v['role'] == 'holdout' for v in fx['views']):
        overlay(fx, h, pos0, a.out/'overlay_before.jpg'); overlay(fx, h, pos, a.out/'overlay_after.jpg')
    (a.out/'report.json').write_text(json.dumps(rep, indent=1))
    for k in ('baseline_dense', 'fitted', 'fitted_train'):
        for row in rep[k]:
            print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in row.items()})


if __name__ == '__main__':
    main()


def apply(source, fit_npz, reg, out, *, k=8):
    """Move a scene's auricle vertices with the fitted dense-ear displacement (recon frame), keeping its own detail.

    source: a stage dir with scene/ and ear_color.png (auricle or fusion). Writes out/scene + out/ear_color.png.
    The displacement is fitted in the fixture frame; it is mapped back through the inverse similarity."""
    import shutil
    from scipy.spatial import cKDTree
    source, out = Path(source), Path(out)
    shutil.copytree(source/'scene', out/'scene', dirs_exist_ok=True)
    shutil.copyfile(source/'ear_color.png', out/'ear_color.png')
    z = np.load(fit_npz)
    s, r, t = reg['scale'], np.asarray(reg['rotation']), np.asarray(reg['translation'])
    inv = lambda x: (np.asarray(x)-t)@r/s
    base, fitted = inv(z['base']), inv(z['positions'])
    delta = fitted-base
    moving = np.linalg.norm(delta, axis=1) > 1e-7
    path = out/'scene/scene_assets.npz'
    with np.load(path) as a:
        data = dict(a)
    p = data['skin_positions'].astype(float)
    ear = data['auricle_mask'].astype(bool)
    d, j = cKDTree(base).query(p[ear], k=k)
    w = 1/np.maximum(d, 1e-5)**2
    w /= w.sum(1, keepdims=True)
    disp = (delta[j]*w[..., None]).sum(1)
    # Vertices far from the dense ear (> 6 mm) get nothing; fade in between.
    disp *= em.smoothstep(1-(d[:, 0]-.003)/.003)[:, None]
    p[ear] += disp
    data['skin_positions'] = p.astype(np.float32)
    np.savez_compressed(path, **data)
    return dict(moved_vertices=int((np.linalg.norm(disp, axis=1) > 1e-5).sum()),
                max_mm=float(np.linalg.norm(disp, axis=1).max()*1e3),
                dense_moving=int(moving.sum()), source=str(source), fit=str(fit_npz))


def apply_dense(root, fit_npz, reg, out, *, colour_source=None):
    """Scene with the GNM ear patch replaced by the fitted dense ear (own subdivision UVs, no interpolation).

    root: reconstruction root (scene/, geometry/). colour_source: stage dir providing ear_color.png (default root/auricle).
    Static only (no native rig bindings), like the auricle stage."""
    import shutil
    from scipy.spatial import cKDTree
    from ..face_assets import asset_path
    root, out = Path(root), Path(out)
    colour_source = Path(colour_source or root/'auricle')
    shutil.copytree(root/'scene', out/'scene', dirs_exist_ok=True)
    shutil.copyfile(colour_source/'ear_color.png', out/'ear_color.png')
    g = np.load(root/'geometry/reconstruction/front/geometry.npz')
    full = g['full_captured'][0].astype(float)
    f = np.load(fit_npz)
    # Same connectivity as the fit: build on the registered head, then evaluate on the raw head.
    topo, z = topology(E.transform(full, reg), float(f['band_m']) if 'band_m' in f.files else 0.)
    topo['base'] = topo['operator']@full
    names = [str(n) for n in z['vertex_group_names']]
    ears = z['vertex_groups'][names.index('ears')] > .5
    s, r, t = reg['scale'], np.asarray(reg['rotation']), np.asarray(reg['translation'])
    dense = (f['positions']-t)@r/s
    if not np.allclose((f['base']-t)@r/s, topo['base'], atol=1e-6):
        raise ValueError('fit was made on a different head or registration')
    path = out/'scene/scene_assets.npz'
    with np.load(path) as a:
        data = dict(a)
    ids = data.pop('skin_native_ids')
    native = len(full)
    inv = -np.ones(native, np.int64); inv[ids] = np.arange(len(ids))
    skin = np.flatnonzero(g['full_component_ids'] == 0)
    ft = inv[g['full_triangles'][skin]]
    ok = (ft >= 0).all(1)
    if not np.array_equal(ft[ok], data['skin_triangles']):
        raise ValueError('scene skin triangles do not follow geometry order')
    keep = ~np.isin(skin[ok], topo['removed'])
    dt = topo['triangles'].copy()
    old = dt < native
    if (inv[dt[old]] < 0).any():
        raise ValueError('dense ear attaches to non-scene vertices')
    dt[old] = inv[dt[old]]
    dt[~old] = len(ids)+dt[~old]-native
    p = np.r_[data['skin_positions'], dense].astype(np.float32)
    tri = np.r_[data['skin_triangles'][keep], dt].astype(np.int32)
    uv = np.r_[data['skin_uvs'][keep], topo['triangle_uvs']].astype(np.float32)
    prof = np.zeros(native); prof[ids] = data['skin_profile_weight']
    profile = np.r_[data['skin_profile_weight'], topo['operator']@prof].astype(np.float32)
    used = np.zeros(len(p), bool); used[tri] = True
    ear = np.r_[ears[ids], ~topo['vertex_in_band']]
    border = tri[~ear[tri].all(1)]
    distance = cKDTree(p[np.unique(border)]).query(p)[0]
    data.update(scene_native_count=np.int64(len(ids)), skin_positions=p, skin_triangles=tri, skin_uvs=uv, skin_profile_weight=profile,
                auricle_mask=ear, auricle_weight=em.smoothstep(distance/.005).astype(np.float32))
    np.savez_compressed(path, **data)
    import json as _json
    scene = _json.loads((out/'scene/scene.json').read_text()); scene['static_ear_detail'] = True
    (out/'scene/scene.json').write_text(_json.dumps(scene, indent=2))
    return dict(vertices=len(p), triangles=len(tri), dense=len(dense), unused_vertices=int((~used).sum()))


def _depth_buffer(cam, points, triangles, shape):
    """Per-pixel nearest depth (CPU painter's algorithm over triangle ids)."""
    ids = E.raster(cam, points, triangles, shape)
    _, z = cam.project(points)
    tz = z[triangles].min(1)
    depth = np.where(ids >= 0, tz[np.maximum(ids, 0)], np.inf)
    return depth


def _delight(colour, valid, conf, is_ear, res, fine_px=4., coarse_px=150., strength=1.):
    """Remove fold-scale shading from baked linear colour in atlas space: keep chroma, keep luminance detail finer
    than fine_px (pores) and coarser than coarse_px (overall tone); flatten the band between (folds, crevice shadow)."""
    import cv2
    w = np.zeros((res, res), np.float32); w[valid] = np.clip(conf, 0, 1)*is_ear
    lum = np.zeros((res, res), np.float32)
    L = np.maximum(colour@np.array([.2126, .7152, .0722]), 1e-4)
    lum[valid] = np.log(L)

    def nblur(x, s):
        return cv2.GaussianBlur(x*w, (0, 0), s)/np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-6)

    mid = nblur(lum, fine_px); coarse = nblur(lum, coarse_px)
    new = lum-strength*(mid-coarse)            # replace the mid band by the coarse level
    k = is_ear*np.clip(conf, 0, 1)
    dl = (new[valid]-lum[valid])*k
    return colour*np.exp(dl)[:, None], float(np.std((mid-coarse)[valid][k > .5])) if (k > .5).any() else 0.


def bake_calibrated(out, fixture, reg, *, res=1024, roles=('train',), min_yaw=28., delight=0., feather_px=0., border_px=0., log=print):
    """Bake ear_<side>.png atlases (+ ear_uv_<side> channels) for a scene written by apply_dense.

    Colour comes only from calibrated real photos: texel -> 3D (inverse registration) -> camera -> depth test.
    Per camera, colour is matched in log space to the scene's base map on the band/root ring so it blends into the
    temple; weights favour views facing the surface. Alpha fades to zero at the band's outer edge."""
    import scipy.ndimage as nd
    from ..rig.bake import rasterize_uv
    from ..rig.common import vertex_normals
    out = Path(out)
    path = out/'scene/scene_assets.npz'
    with np.load(path) as a:
        data = dict(a)
    p_raw = data['skin_positions'].astype(float); tri = data['skin_triangles']; uvs = data['skin_uvs']
    p = E.transform(p_raw, reg)
    normals = vertex_normals(p, tri)
    base = np.asarray(Image.open(out/'ear_color.png').convert('RGB')).astype(np.float32)/255
    lin = lambda c: np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
    srgb = lambda c: np.where(c <= .0031308, c*12.92, 1.055*np.power(np.maximum(c, 0), 1/2.4)-.055)
    weight_v = data['auricle_weight']
    report = {}
    views = [v for v in fixture['views'] if v['role'] in roles and abs(v['yaw']) >= min_yaw]
    depth = {}
    # Dense ear/band vertices are those appended by apply_dense (beyond the scene's native count).
    native = int(data.get('scene_native_count', -1))
    if native < 0:
        raise ValueError('scene lacks scene_native_count; rebuild with apply_dense')
    newv = np.zeros(len(p), bool); newv[native:] = True
    centre_x = np.median(p[:, 0])
    for side in ('left', 'right'):
        # subject-left = +x in the fixture frame, seen by +yaw cameras (same rule as main()).
        sel_v = newv & ((p[:, 0]-centre_x) > 0 if side == 'left' else (p[:, 0]-centre_x) < 0)
        selected = np.flatnonzero(sel_v[tri].any(1))
        ear_v = data['auricle_mask'].astype(bool)
        original = uvs[selected]
        lo = original.min((0, 1)); span = np.maximum(np.ptp(original, axis=(0, 1)), 1e-6)
        luv = (original-lo)/span*.96+.02
        tid, bary = rasterize_uv(luv.reshape(-1, 2), np.arange(luv.size//2).reshape(-1, 3), res)
        valid = tid >= 0
        faces = tri[selected][tid[valid]]
        b = bary[valid][:, :, None]
        X = (p[faces]*b).sum(1); N = (normals[faces]*b).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True)
        texuv = (original[tid[valid]]*b).sum(1)
        anchor = np.stack([nd.map_coordinates(lin(base[..., c]), (texuv[:, ::-1]*len(base)-.5).T, order=1, mode='nearest')
                           for c in range(3)], 1)
        ear_s = (ear_v[faces]*b[:, :, 0]).sum(1)          # barycentric ear membership (continuous across triangles)
        is_ear = ear_s > .5
        ring = ear_s < .05  # band / root skin: colour reference
        acc = np.zeros((valid.sum(), 3)); wsum = np.zeros(valid.sum()); used = []
        for v in views:
            if (v['yaw'] > 0) != (side == 'left'):  # +yaw cameras see subject-left
                continue
            cam = Camera.from_dict(v['camera'])
            if v['camera_id'] not in depth:
                rgb = np.asarray(Image.open(v['image']).convert('RGB'))
                depth[v['camera_id']] = (_depth_buffer(cam, p, tri, rgb.shape[:2]), lin(rgb.astype(np.float32)/255))
            zbuf, img = depth[v['camera_id']]
            xy, z = cam.project(X)
            H, W = zbuf.shape
            xi, yi = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
            inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            vis = np.zeros(len(X), bool)
            vis[inside] = z[inside] <= zbuf[yi[inside], xi[inside]]+.0015
            facing = np.clip(((cam.origin-X)/np.linalg.norm(cam.origin-X, axis=1, keepdims=True)*N).sum(1), 0, 1)
            if feather_px > 0:   # ramp each view's weight down toward its own occlusion boundaries (no hard seams)
                import cv2
                va = np.zeros((res, res), np.float32); va[valid] = vis
                ins = np.zeros((res, res), np.float32); ins[valid] = 1
                soft = cv2.GaussianBlur(va, (0, 0), feather_px)/np.maximum(cv2.GaussianBlur(ins, (0, 0), feather_px), 1e-6)
                vis = vis*np.clip((soft[valid]-.5)*2, 0, 1)
            if border_px > 0:   # cameras that crop the ear: fade toward the frame edge instead of a straight colour cut
                edge = np.minimum.reduce([xy[:, 0], W-1-xy[:, 0], xy[:, 1], H-1-xy[:, 1]])
                vis = vis*np.clip(edge/border_px, 0, 1)
            w = vis*facing**4
            if (w > .05).sum() < 200:
                continue
            col = np.stack([nd.map_coordinates(img[..., c], (xy[:, ::-1]).T, order=1, mode='nearest') for c in range(3)], 1)
            ok = (col.max(1) < .9) & (col.mean(1) > .003)  # no clipped highlights / black
            w = w*ok
            ref = ring & (w > .1)
            if ref.sum() < 100:
                ref = w > .1
            gain = np.exp(np.median(np.log(np.maximum(anchor[ref], 1e-4)), 0)-np.median(np.log(np.maximum(col[ref], 1e-4)), 0))
            acc += np.log(np.maximum(col*gain, 1e-4))*w[:, None]; wsum += w
            used.append(dict(camera_id=v['camera_id'], yaw=v['yaw'], gain=gain.round(3).tolist(), texels=int((w > .05).sum())))
        colour = np.exp(acc/np.maximum(wsum, 1e-6)[:, None])
        conf = np.clip(wsum/.5, 0, 1)
        shading_std = None
        if delight > 0:
            colour, shading_std = _delight(colour, valid, conf, ear_s.astype(np.float32), res, strength=delight)
        fade = (weight_v[faces]*b[:, :, 0]).sum(1)  # 0 at band outer edge region
        alpha = conf*np.maximum(ear_s, np.clip(fade, 0, 1))
        img = np.zeros((res, res, 4), np.float32)
        img[valid, :3] = srgb(np.clip(colour, 0, 1)); img[valid, 3] = alpha
        near = nd.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        img[~valid, :3] = img[tuple(near[:, ~valid])][:, :3]
        Image.fromarray(np.rint(np.clip(img, 0, 1)*255).astype(np.uint8)).save(out/f'ear_{side}.png')
        channel = np.zeros_like(uvs); channel[selected] = luv
        data[f'ear_uv_{side}'] = channel.astype(np.float32)
        report[side] = dict(views=used, texels=int(valid.sum()), covered=float((conf > .5).mean()),
                            delight=delight, removed_shading_log_std=shading_std)
        log(side, report[side]['covered'], [u['camera_id'] for u in used])
    np.savez_compressed(path, **data)
    return report


BV2 = dict(band=.012, smooth=30., quality=10., modes=8, steps=150, feather=.004, prior_feather=.004, delight=1.,
           border_aware=True)
P1A = dict(BV2, normal_weight=.5, normal_sigma=3.)   # bv2 + Sapiens normal-map term (used when a normals cache exists)


def fit_both(h, prior, fixture, masks, *, modes=8, steps=150, quality=10., normals=None, normal_weight=0.,
             normal_sigma=3., border_aware=False, log=print):
    """Fit both ears; returns (positions over all dense vertices, unfitted base, per-side reports)."""
    pos0 = h['topo']['base'].copy(); pos = pos0.copy(); rep = {}
    for name in ('left', 'right'):
        k = h['topo']['sides'][name]['new']
        sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1   # +yaw cameras see subject-left (+x)
        res, r = fit_side(h, prior, name, observations(fixture, sign, masks), masks, modes=modes, steps=steps,
                          q_w=quality, normals=normals, n_w=normal_weight, n_sigma=normal_sigma,
                          border_aware=border_aware, log=log)
        rep[name] = r
        if res is not None:
            pos[res[0]] = res[1]
    return pos, pos0, rep


def calibrated(root, fixture_path, out, *, masks_dir=None, normals_dir=None, bake=True, settings=None, prior_path=None,
               log=print):
    """Stage entry for reconstruct.py: calibrated ear placement with the MetaHuman-derived prior (bv2 recipe).

    fixture_path: JSON with calibrated views (ear_fixture.build format: image, camera, yaw, pitch, role).
    Views with role 'holdout' are only scored. Output dir mimics a fusion stage (scene/, ear_color.png, atlases)."""
    from ..face_parsing import FaceParser
    root, out = Path(root), Path(out)
    fixture = json.loads(Path(fixture_path).read_text())
    geometry = root/'geometry/reconstruction/front/geometry.npz'
    if settings is None:
        settings = P1A if normals_dir else BV2
    reg = E.register(fixture, geometry)
    (out/'registration.json').write_text(json.dumps(reg, indent=1))
    log('registration', reg['inliers'], reg['residual_mm'])
    h = build_head(geometry, reg, settings['band'])
    h.update(feather_m=settings['feather'], prior_feather_m=settings['prior_feather'], smooth_alpha=settings['smooth'])
    prior = load_prior(prior_path or PRIOR)
    with FaceParser() as fp:
        masks = E.EarMasks(fp, masks_dir)
        pos, pos0, fits = fit_both(h, prior, fixture, masks, modes=settings['modes'], steps=settings['steps'],
                                   quality=settings['quality'], normals=normals_dir,
                                   normal_weight=settings.get('normal_weight', 0.) if normals_dir else 0.,
                                   normal_sigma=settings.get('normal_sigma', 3.),
                                   border_aware=settings.get('border_aware', False), log=log)
        holdout = [v for v in fixture['views'] if v.get('role') == 'holdout']
        scores = dict(before=score(fixture, h, pos0, masks), after=score(fixture, h, pos, masks)) if holdout else {}
    np.savez_compressed(out/'ear_place.npz', positions=pos, base=pos0, band_m=h['band_m'])
    scene = apply_dense(root, out/'ear_place.npz', reg, out)
    baked = bake_calibrated(out, fixture, reg, delight=settings.get('delight', 1.), log=log) if bake else None
    return dict(method='calibrated_prior_v1', settings=settings, prior=str(prior_path or PRIOR),
                mask_source=str(masks_dir) if masks_dir else 'parser',
                normal_source=str(normals_dir) if normals_dir else None, registration=reg, fits=fits,
                heldout=scores, scene=scene, bake=baked, static_only=True)


IDENTITY = dict(scale=1., rotation=np.eye(3).tolist(), translation=[0., 0., 0.])


def prior_positions(h, prior, name, modes=0):
    """Dense ear for one side with the prior mean shape and no fitted motion (the bv2 recipe at zero parameters)."""
    st = side_setup(h, prior, name)
    local = st['mean'] if modes == 0 else st['mean']
    prior_pos = st['s0']*local@st['r0'].T+st['t0']
    d = st['prior_w'][:, None]*(prior_pos-st['base'])
    free = st['base']+(st['lowpass']@d if st['lowpass'] is not None else d)
    return st['k'], st['base']+st['motion_w'][:, None]*(free-st['base'])


def _apply_motion(h, prior, name, motion):
    """Prior-mean ear for one side moved by a fitted (rot, tr, scale) in fit_side's parameterisation (no shape modes)."""
    st = side_setup(h, prior, name)
    k, free = prior_positions(h, prior, name)
    # prior_positions already includes the motion feather; recompute the unfeathered prior shape for the similarity
    prior_pos = st['s0']*st['mean']@st['r0'].T+st['t0']
    d = st['prior_w'][:, None]*(prior_pos-st['base'])
    free = st['base']+(st['lowpass']@d if st['lowpass'] is not None else d)
    import torch
    R = rodrigues(torch.tensor(motion['rot'], dtype=torch.float64)+1e-9).numpy()
    moved = motion['scale']*(free-st['pivot'])@R.T+st['pivot']+np.asarray(motion['tr'])
    return k, st['base']+st['motion_w'][:, None]*(moved-st['base'])


PRIOR_SINGLE = dict(BV2, tr_w=.5)   # front-view fit: stiff translation (band shear -> comb shading), see README


def prior_only(root, out, *, settings=PRIOR_SINGLE, prior_path=None, masks_dir=None, log=print, export_scene=True):
    """Stage entry for single-portrait runs: replace the GNM ear by the MetaHuman-prior dense ear in the reconstruction
    frame. With masks_dir (SAM 3 cache for camera_id 'front'), each ear visible in the front photo is fitted through the
    reconstruction's own front camera (similarity + 8 prior modes, silhouettes only); an ear that cannot be fitted gets
    the other side's fitted motion mirrored across the x=0 midplane. Geometry only; the ear keeps the auricle colours."""
    from ..face_parsing import FaceParser
    root, out = Path(root), Path(out)
    geometry = root/'geometry/reconstruction/front/geometry.npz'
    h = build_head(geometry, IDENTITY, settings['band'])
    h.update(feather_m=settings['feather'], prior_feather_m=settings['prior_feather'], smooth_alpha=settings['smooth'])
    prior = load_prior(prior_path or PRIOR)
    pos0 = h['topo']['base'].copy(); pos = pos0.copy()
    fits = {}
    if masks_dir is not None:
        folder = root/'geometry/reconstruction/front'
        manifest = json.loads((folder/'manifest.json').read_text())
        obs_doc = json.loads((folder/'observations.json').read_text())
        fixture = dict(views=[dict(camera_id='front', image=str(folder/obs_doc['views'][0]['image']), yaw=0., pitch=0.,
                                   role='train', camera=manifest['geometry']['fitted_cameras'][0])])
        with FaceParser() as fp:
            masks = E.EarMasks(fp, masks_dir)
            for name in ('left', 'right'):
                k = h['topo']['sides'][name]['new']
                sign = 1 if h['topo']['base'][k][:, 0].mean() > 0 else -1
                res, r = fit_side(h, prior, name, observations(fixture, sign, masks, min_yaw=0.), masks,
                                  modes=settings['modes'], steps=settings['steps'], q_w=settings['quality'],
                                  tr_w=settings.get('tr_w', .005), border_aware=settings.get('border_aware', False),
                                  log=log)
                if res is not None:
                    pos[res[0]] = res[1]; fits[name] = r
    for name in ('left', 'right'):
        if name in fits:
            continue
        other = fits.get('right' if name == 'left' else 'left')
        if other is not None and 'rot' in other:   # mirror only a real fit, never a prior-mean fallback
            rx, ry, rz = other['rot']; tx, ty, tz = other['tr']
            motion = dict(rot=[rx, -ry, -rz], tr=[-tx, ty, tz], scale=other['scale'])
            k, p = _apply_motion(h, prior, name, motion)
            fits[name] = dict(mirrored_from='right' if name == 'left' else 'left', motion=motion)
        else:
            k, p = prior_positions(h, prior, name)
            fits[name] = dict(prior_mean=True)
        pos[k] = p
    tri = h['topo']['triangles']
    allb = np.r_[h['full'], pos0]; allp = np.r_[h['full'], pos]
    mesh = dict(stretch_p99=float(np.percentile(em.edge_ratio(allb, allp, tri), 99)),
                flipped=int((em.oriented_area_ratio(allb, allp, tri) < 0).sum()),
                max_shift_mm=float(np.linalg.norm(pos-pos0, axis=1).max()*1e3))
    np.savez_compressed(out/'ear_place.npz', positions=pos, base=pos0, band_m=h['band_m'])
    scene = apply_dense(root, out/'ear_place.npz', IDENTITY, out) if export_scene else None
    log('prior ear', mesh)
    return dict(method='prior_only_v3' if masks_dir else 'prior_only_v1', settings=settings,
                prior=str(prior_path or PRIOR), mask_source=str(masks_dir) if masks_dir else None, fits=fits, mesh=mesh,
                scene=scene, static_only=True)
