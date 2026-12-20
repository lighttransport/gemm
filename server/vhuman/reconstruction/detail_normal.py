"""Photographed normal detail for the skin bake (plan-tex.md step 2): Sapiens portrait normals -> GNM tangent space.

Sapiens normals (OpenGL camera frame, agentic/sapiens_normals.py --portrait) are sampled at each texel's projection in
the front view, taken to world, then expressed in the texel's tangent frame on the same (captured) surface
(metahuman.normal_map.corner_frames / texel_frames; Blender convention, green = +V up). The mesh normal is (0,0,1) in
that frame, so the tangent xy is the network's deviation from the mesh. Its low frequencies (network bias, mesh misfit,
expression) are removed with a masked Gaussian in UV, leaving pores, wrinkles and creases only.
"""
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
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6), ok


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
        # metres per texel: mean 3D distance between horizontally adjacent covered texels
        grid = np.full((res, res, 3), np.nan); grid[yy, xx] = p
        d = np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)
        texel_mm = float(np.nanmedian(d))*1e3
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
    r = np.linalg.norm(xy, axis=-1, keepdims=True)
    xy = xy*np.minimum(1, .95/np.maximum(r, 1e-9))
    return np.concatenate([xy, np.sqrt(np.clip(1-(xy**2).sum(-1, keepdims=True), 0, 1))], -1)
