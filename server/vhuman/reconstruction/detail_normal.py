"""Photographed normal detail for the skin bake (plan-tex.md step 2): Sapiens portrait normals -> GNM tangent space.

Sapiens normals (OpenGL camera frame, agentic/sapiens_normals.py --portrait) are sampled at each texel's projection in
the front view, taken to world, then expressed in the texel's tangent frame on the same (captured) surface
(metahuman.normal_map.corner_frames / texel_frames; Blender convention, green = +V up). The mesh normal is (0,0,1) in
that frame, so the tangent xy is the network's deviation from the mesh. Its low frequencies (network bias, mesh misfit,
expression) are removed with a masked Gaussian in UV, leaving pores, wrinkles and creases only.

Two ways in. detail/combine: the network relief is added to the average MetaHuman map (Sapiens: weak and noisy).
relief/swap: relief finer than a few mm is taken from the photo instead of the average map (the skin estimator, whose normals
belong to this person). With perfect normals on five test heads, seen from the front: relief correlates .82 with the truth at
.87 of its strength, against .64 and .78 when added, and .23 and .44 with the average map alone (2026-12-23).
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter

NET_TO_CV = np.diag([1., -1., -1.])                 # Sapiens: x right, y up, z toward the viewer
FLIP = np.diag([1., -1., -1.])                       # world camera (OpenGL) -> OpenCV, as ear_normals.cam_frame


def sample(normals, pixels):
    """Bilinear sample (H,W,3) camera normals at pixel coords -> unit vectors, in-bounds mask."""
    from scipy.ndimage import map_coordinates
    h, w = normals.shape[:2]
    u = pixels[:, 0]-.5; v = pixels[:, 1]-.5
    n = np.stack([map_coordinates(normals[..., c].astype(np.float32), [v, u], order=1, mode='constant') for c in range(3)], 1)
    ok = (u >= 0) & (u < w-1) & (v >= 0) & (v < h-1)
    size = np.linalg.norm(n, axis=1, keepdims=True)
    return n/np.maximum(size, 1e-6), ok & (size[:, 0] > .5)                # zero: nothing known (learned_colour)


def world_normals(net, cam):
    """Network camera-frame normals (N,3) -> world: OpenCV camera = FLIP @ R @ world."""
    cv = net@NET_TO_CV.T
    return cv@(FLIP@cam.rotation)


def tangent_xy(world, frames):
    """World normals (N,3) in texel frames (N,3,3 rows T, B_row, N) -> Blender tangent (N,3), green = +V up."""
    local = np.einsum('nkj,nj->nk', frames, world)
    local[:, 1] *= -1
    return local/np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-6)


def masked_blur(img, mask, sigma):
    m = mask.astype(np.float32)
    num = np.stack([gaussian_filter(img[..., c]*m, sigma) for c in range(img.shape[-1])], -1)
    return num/np.maximum(gaussian_filter(m, sigma), 1e-6)[..., None]


def texel_size_mm(p, yy, xx, res):
    """Median distance on the head between horizontal neighbours in the atlas."""
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = p
    return float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))*1e3


def detail(surface, triangles, triangle_uvs, t, b, yy, xx, res, cam, normals, conf, *, sigma_mm=4., texel_mm=None,
           min_conf=.3):
    """Tangent-space detail xy (res,res,2) and weight (res,res) from one view's network normals.

    t, b, yy, xx: bake texel triangles (triangle_uvs order), barycentrics and raster coords; conf: the view's texel
    confidence (visibility, facing, masks). sigma_mm: high-pass scale; texel_mm: metres per texel (estimated if None)."""
    from ..metahuman.normal_map import corner_frames, texel_frames
    p = (surface[triangles[t]]*b[..., None]).sum(1)
    frames = texel_frames(corner_frames(surface, triangles, triangle_uvs), t, b.astype(np.float64))
    pixels, z = cam.project(p)
    net, ok = sample(normals, pixels)
    w = np.where(ok & (z > 0), np.clip((conf-min_conf)/(1-min_conf), 0, 1), 0.)
    loc = tangent_xy(world_normals(net, cam), frames)
    xy = np.zeros((res, res, 2), np.float32); wt = np.zeros((res, res), np.float32)
    xy[yy, xx] = loc[:, :2]; wt[yy, xx] = w
    if texel_mm is None:
        texel_mm = texel_size_mm(p, yy, xx, res)
    sigma = max(sigma_mm/max(texel_mm, 1e-6), 1.)
    hp = (xy-masked_blur(xy, wt > 0, sigma))*(wt > 0)[..., None]
    return hp, wt, dict(texel_mm=texel_mm, sigma_texels=sigma, texels=int((wt > 0).sum()))


def combine(prior_xy, detail_xy, weight, *, gain=1., feather=2., mode='replace'):
    """mode replace: prior detail where unphotographed, network detail (times gain) where photographed;
    mode add: prior everywhere plus gain x network detail where photographed. Weight feathered in UV."""
    w = np.minimum(gaussian_filter(weight, feather), weight) if feather else weight      # fade in; never leak past measured
    w = np.clip(w, 0, 1)
    if mode == 'add':
        xy = prior_xy+detail_xy*gain*w[..., None]
    elif mode == 'replace':
        xy = prior_xy*(1-w[..., None])+detail_xy*gain*w[..., None]
    else:
        raise ValueError(mode)
    return unit(xy)


def unit(xy):
    """Tangent xy -> unit normals (H,W,3), at most 72 degrees off the surface."""
    r = np.linalg.norm(xy, axis=-1, keepdims=True)
    xy = xy*np.minimum(1, .95/np.maximum(r, 1e-9))
    return np.concatenate([xy, np.sqrt(np.clip(1-(xy**2).sum(-1, keepdims=True), 0, 1))], -1)


def _ramp(x, lo, hi):
    x = np.clip((x-lo)/(hi-lo), 0, 1)
    return x*x*(3-2*x)


def relief(surface, triangles, triangle_uvs, t, b, yy, xx, res, cam, normals, conf, *, keep=None, texel_mm=None, trust=(.05, .3),
           agree_deg=(20., 35.), step=.35, step_reach_mm=2., step_grow_mm=2., folds=None, hidden=None, hidden_reach_mm=12.):
    """Tangent-space normal xy (res,res,2) of one view, how far to trust it (res,res) and a report.

    conf: the view's texel confidence, trusted between the two `trust` values. Two checks, because the fitted head is a few mm off:
    texels whose normal, averaged over 1.5 mm, turns away from the mesh by more than agree_deg show another part of the head; and
    where the normal changes by more than `step` across 2 x step_reach_mm, one part ends in front of another (jaw over neck). Left
    in, that edge became a second jaw line below the first. keep: texels exempt from the second check (lips, which meet there).
    folds, hidden: texels where a sharp change may be a fold (fold_vertices), and texels that this view cannot show, behind another part
    of the head or turned away. The second check passes the former unless they are within hidden_reach_mm of a patch of the latter: there nothing can end in front of something else, and a sharp change is a deep fold (lao's cheeks)."""
    from ..metahuman.normal_map import corner_frames, texel_frames
    p = (surface[triangles[t]]*b[..., None]).sum(1)
    frames = texel_frames(corner_frames(surface, triangles, triangle_uvs), t, b.astype(np.float64))
    pixels, z = cam.project(p)
    net, ok = sample(normals, pixels)
    loc = tangent_xy(world_normals(net, cam), frames)
    grid = lambda v: _on_grid(v, yy, xx, res)
    xy = grid(loc[:, :2].astype(np.float32)); conf = grid(np.where(ok & (z > 0), conf, 0).astype(np.float32)); seen = conf > .02
    if texel_mm is None:
        texel_mm = texel_size_mm(p, yy, xx, res)
    texels = lambda mm: max(mm/max(texel_mm, 1e-6), 1.)
    weight = _ramp(conf, *trust)
    turn = np.degrees(np.arcsin(np.clip(np.linalg.norm(masked_blur(xy, seen, texels(1.5)), axis=-1), 0, 1)))
    weight = weight*(1-_ramp(turn, *agree_deg))
    from scipy.ndimage import distance_transform_edt
    low = masked_blur(xy, seen, max(1./max(texel_mm, 1e-6), .5)); k = int(round(texels(step_reach_mm))); edge = np.zeros(seen.shape, bool)
    for axis in (0, 1):
        both = np.roll(seen, k, axis) & np.roll(seen, -k, axis)
        edge |= both & (np.linalg.norm(np.roll(low, k, axis)-np.roll(low, -k, axis), axis=-1) > step)
    if edge.any():
        near = distance_transform_edt(~edge) <= texels(step_grow_mm)
        if keep is not None:
            near &= ~grid(np.asarray(keep, bool))
        if folds is not None and hidden is not None and os.environ.get('VHUMAN_RELIEF_FOLDS', '1') != '0':
            away = grid(np.asarray(hidden, bool)); r = int(round(texels(2.)))
            away = distance_transform_edt(away) > r                         # not the thin strips at the lids
            beside = distance_transform_edt(~away) <= texels(hidden_reach_mm) if away.any() else np.zeros(seen.shape, bool)
            near &= beside | ~grid(np.asarray(folds, bool))
        weight = np.where(near, 0., weight)
    return xy, weight.astype(np.float32), dict(texel_mm=texel_mm, texels=int((weight > .5).sum()), edge_texels=int(edge.sum()))


def fold_vertices(under=-.25, edge=.010):
    """Per GNM skin_exterior vertex: True where a sharp change of the photographed normal is a fold of the skin. False on the nose, on the
    neck and within `edge` metres of the jaw's underside, where one part of the head ends in front of another."""
    from scipy.spatial import cKDTree
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); ext = model.group('skin_exterior'); points = model.data['template_vertex_positions']; tri = model.data['triangles']
    normal = np.zeros(points.shape); face = np.cross(points[tri[:, 1]]-points[tri[:, 0]], points[tri[:, 2]]-points[tri[:, 0]])
    for c in range(3):
        np.add.at(normal, tri[:, c], face)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    lips = points[model.group('upper_lip') | model.group('lower_lip')]; low = points[:, 1] < lips[:, 1].min()
    down = ext & low & ((normal[:, 1] < under) | (normal[:, 2] < 0) | (points[:, 1] < points[model.group('chin_region')][:, 1].min()))
    return (~model.group('nose_region') & (cKDTree(points[down]).query(points)[0] > edge))[ext]


def swap(prior_xy, xy, weight, texel_mm, *, band_mm=8., feather_mm=1.1, gain=1.):
    """Unit normals (res,res,3): the average map, with its relief finer than band_mm replaced by the photographed one where that is
    trusted. The broad shape of either map stays out of it: the mesh has that, and the average map brings what the mesh lacks."""
    s = max(band_mm/max(texel_mm, 1e-6), 1.); f = feather_mm/max(texel_mm, 1e-6)
    seen = weight > .02
    w = np.clip(np.minimum(gaussian_filter(weight.astype(np.float32), f), weight), 0, 1)[..., None]    # fades in, never beyond the trusted texels
    fine = (xy-masked_blur(xy, seen, s))*seen[..., None]
    average = prior_xy-masked_blur(prior_xy, np.ones(seen.shape, bool), s)
    return unit(prior_xy+w*(gain*fine-average))


def fold_height(xy, weight, pixels, p, yy, xx, res, texel_mm, *, anchors, chin_y, protect=None,
                sigma_fine_mm=4., sigma_broad_mm=20., corner_mm=28., neck_mm=5., peak_mm=1.2, grid=256):
    """Metric height (res,res) in metres of broad mouth-corner and neck folds from photographed tangent slopes.

    `xy`, `weight` are the raw (unswapped) tangent slopes and trust of one view's `relief`, `pixels` and `p` the photo
    pixel and 3D position of each bake texel, `anchors` the photo's mouth-left/mouth-right xy, `chin_y` the lowest chin
    vertex in metres, and `protect` an optional atlas mask (lips, nose, eye contacts) kept free of grooves. Only the
    band between sigma_fine_mm and sigma_broad_mm is integrated: the mesh owns broader shape and `swap` owns finer
    relief. The amplitude never amplifies a smooth head (gain <= 1) and is capped at `peak_mm` (99.5th percentile).
    """
    from scipy.ndimage import binary_dilation, gaussian_filter
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    from PIL import Image

    grid_fn = lambda v: _on_grid(v, yy, xx, res)
    seen = weight > .02
    if not seen.any() or texel_mm <= 0:
        return np.zeros((res, res), np.float32), dict(status='empty', peak_mm=0., roi_texels=0)
    texels = lambda mm: max(mm/texel_mm, 1.)
    s = masked_blur(xy, seen, texels(sigma_fine_mm)) - masked_blur(xy, seen, texels(sigma_broad_mm))
    s = np.where(seen[..., None], s, 0.).astype(np.float32)

    # Mouth corners around the photo's anchors, plus the neck below the chin; lips, nose and eye contacts stay untouched.
    centres = []
    for key in ('mouth_left', 'mouth_right'):
        point = anchors.get(key)
        if point is None or point.get('xy') is None:
            continue
        target = np.asarray(point['xy'], float)
        d = np.where(seen[yy, xx], np.linalg.norm(pixels-target, axis=1), 1e9)
        centres.append(p[np.argmin(d)])
    mouth = grid_fn((np.linalg.norm(p[:, None, :]-np.asarray(centres)[None, :, :], axis=-1) < corner_mm*.001).any(1)) if centres else np.zeros((res, res), bool)
    neck = grid_fn(p[:, 1] < chin_y-neck_mm*.001)
    guard = binary_dilation(protect, iterations=int(round(texels(2.)))) if protect is not None else False
    roi = (mouth | neck) & ~guard
    if not roi.any():
        return np.zeros((res, res), np.float32), dict(status='empty', peak_mm=0., roi_texels=0)
    roi = gaussian_filter(roi.astype(np.float32), texels(3.))
    roi = np.clip(roi/max(roi.max(), 1e-6), 0, 1)
    s *= roi[..., None]

    # Dirichlet Poisson solve on the fold band, restricted to the ROI (no global DC leakage).
    n = min(grid, res); k = res//n
    sb = s.reshape(n, k, n, k, 2).mean((1, 3))
    div = np.zeros((n, n), np.float32)
    div[:, 1:-1] -= (sb[:, 2:, 0]-sb[:, :-2, 0])/2
    div[1:-1, :] -= (sb[2:, :, 1]-sb[:-2, :, 1])/2
    roi_b = roi.reshape(n, k, n, k).mean((1, 3)) > .05
    div = (gaussian_filter(div, 1.)-gaussian_filter(div, 6.))*roi_b
    r_idx, c_idx = np.nonzero(roi_b)
    index = -np.ones((n, n), np.int32); index[r_idx, c_idx] = np.arange(len(r_idx))
    rows, cols, vals = [], [], []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r2, c2 = r_idx+dr, c_idx+dc
        ok = (r2 >= 0) & (r2 < n) & (c2 >= 0) & (c2 < n)
        ok[ok] &= index[r2[ok], c2[ok]] >= 0
        rows.append(np.arange(len(r_idx))[ok]); cols.append(index[r2[ok], c2[ok]]); vals.append(-np.ones(ok.sum()))
    rows.append(np.arange(len(r_idx))); cols.append(np.arange(len(r_idx))); vals.append(np.full(len(r_idx), 4.))
    matrix = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(len(r_idx), len(r_idx))).tocsr()
    h = np.zeros((n, n), np.float32)
    h[r_idx, c_idx] = spsolve(matrix, div[r_idx, c_idx].astype(np.float64))
    H = np.asarray(Image.fromarray(h.astype(np.float32)).resize((res, res), Image.BILINEAR))
    H = gaussian_filter(H, 1.)*roi
    H_m = H*(texel_mm*k*1e-3)
    raw = float(np.percentile(np.abs(H_m[seen]), 99.5))
    gain = min(1., peak_mm*1e-3/max(raw, 1e-9))
    H_m = np.clip(H_m*gain, -.002, .002).astype(np.float32)
    return H_m, dict(status='applied', raw_peak_mm=round(raw*1e3, 3), peak_mm=round(float(np.percentile(np.abs(H_m[seen]), 99.5))*1e3, 3),
                     gain=round(gain, 3), roi_texels=int((roi > .5).sum()), band_mm=[sigma_fine_mm*2, sigma_broad_mm*2])


def _on_grid(v, yy, xx, res):
    out = np.zeros((res, res)+v.shape[1:], v.dtype); out[yy, xx] = v
    return out
