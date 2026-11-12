"""Macro patch cameras for SSS-radius fitting.

The SSS radius barely changes a head-sized image (about 0.5 % rms between 1.8 and 5.6 mm), but a close-up of a sharp
shadow edge makes it observable (see README, "SSS radius observability"). `shadow_edge_views` renders the face under
one small key light, finds the strongest shadow-edge gradient and returns cameras aimed at it at a given zoom.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import rt, integrator, interp
from .camera import Camera, View, look_at
from .edges import camera_dirs
from .shading import openpbr, sss


def step_ratio(img) -> float:
    """|net gradient along the dominant edge direction| / total gradient: ~1 for a broad step (shadow edge), ~0 for a thin
    line (gradients of opposite sign cancel)."""
    L = img.mean(-1)
    gy, gx = torch.gradient(L, dim=(0, 1))
    g = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    w, v = torch.linalg.eigh(g.T @ g)
    n = v[:, -1]
    proj = g @ n
    return float(proj.sum().abs() / (g.norm(dim=-1).sum() + 1e-12))


def zoom_view(origin, target, hw, zoom, fov=18.0) -> View:
    focal = 0.5 * hw[0] / math.tan(math.radians(fov) / 2) * zoom
    return View(Camera(focal, hw[1] / 2, hw[0] / 2, np.asarray(origin, float), look_at(np.asarray(origin, float), target)), hw)


def shadow_edge_views(sc, env, head_view: View, head_centre, hw, zoom, yaws=(0.0, 20.0), probe_zoom=4.0, border=8,
                      device='cuda', n_candidates=10, radii=(1.0e-3, 3.5e-3), spp=48, n_patches=1, min_separation=0.02, min_step=0.0):
    """Cameras (one per yaw) aimed at the strongest shadow edge of the current lighting. The scene `sc` must already
    be in the lighting condition to probe (materials' emission set). Returns (views, aim point)."""
    from scipy import ndimage as nd
    engine = rt.Engine()
    mats = openpbr.MaterialSet(sc.materials, sc.textures, device=device)
    R = integrator.Renderer(sc, engine, mats, env)
    origin = np.asarray(head_view.camera.origin, float)
    centre = np.asarray(head_centre, float)
    probe = zoom_view(origin, centre, head_view.hw, probe_zoom)
    img, a = R.render(probe, integrator.RenderOptions(spp=64, max_depth=2, batch_spp=32, sss=sss.BurleySSS(), seed=3))
    lum = img.mean(-1).cpu().numpy()
    # only front-facing skin well away from holes: through a nostril or an open neck the camera sees the inside of the
    # mesh, where shading differs from Cycles' two-sided surfaces and the patch would sit on a cavity edge
    H, W = probe.hw
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    xyall = torch.stack([xx.reshape(-1), yy.reshape(-1)], -1).float() + 0.5
    dall = camera_dirs(probe.camera, xyall)
    oall = torch.as_tensor(origin, dtype=torch.float32, device=device).expand(H * W, 3)
    spa = interp.surface_points(R.rt_scene.trace(rt.make_rays(oall, dall, 0.0, 1e3)), dall, sc.verts, sc.faces, sc.normals,
                                sc.uvs, sc.mat_id)
    front = (spa.valid & ((spa.Nraw * spa.Ns).sum(-1) >= 0)).view(H, W).cpu().numpy()
    m = nd.binary_erosion(front & (a.cpu().numpy() > .99), iterations=border)
    g = np.hypot(nd.sobel(nd.gaussian_filter(lum, 1.0), 0), nd.sobel(nd.gaussian_filter(lum, 1.0), 1)) * m
    # candidate locations: the strongest shadow-edge gradients, at least 8 px apart
    gg, cand = g.copy(), []
    for _ in range(n_candidates):
        if gg.max() <= 0:
            break
        py, px = np.unravel_index(np.argmax(gg), gg.shape)
        cand.append((px, py))
        gg[max(0, py - 8):py + 9, max(0, px - 8):px + 9] = 0
    xy = torch.tensor([[px + .5, py + .5] for px, py in cand], device=device)
    o = torch.as_tensor(origin, dtype=torch.float32, device=device).expand(len(cand), 3)
    d = camera_dirs(probe.camera, xy)
    hit = R.rt_scene.trace(rt.make_rays(o, d, 0.0, 1e3))
    sp = interp.surface_points(hit, d, sc.verts, sc.faces, sc.normals, sc.uvs, sc.mat_id)
    aims = sp.P.detach().cpu().numpy()
    dist0 = float(np.linalg.norm(origin - centre))
    mk = lambda aim, yaw: zoom_view(aim + dist0 * np.array([math.sin(math.radians(yaw)), 0.0, math.cos(math.radians(yaw))]),
                                    aim, hw, zoom)
    # choose the candidate whose patch reacts most to the SSS radius: a crisp shadow edge on skin, not a soft crease
    r0 = mats.params['subsurface_radius'].data[0].clone()
    score, steps, sens_l = [], [], []
    for aim in aims:
        v = mk(aim, yaws[0])
        ims = []
        for r in radii:
            mats.params['subsurface_radius'].data[0] = r
            im, al = R.render(v, integrator.RenderOptions(spp=spp, max_depth=2, batch_spp=spp, sss=sss.BurleySSS(), seed=4))
            ims.append((im, al))
        full = float((ims[0][1] > .99).float().mean())
        sens = 0.0 if full < 0.95 else float(((ims[0][0] - ims[1][0]) ** 2).mean().sqrt() / ims[0][0].mean().clamp_min(1e-6))
        steps.append(step_ratio(ims[0][0]))
        sens_l.append(sens)
        score.append(sens)
    mats.params['subsurface_radius'].data[0] = r0
    if min_step > 0:
        # a thin dark line (a lip seam, an eyelid crease) has gradients of both signs a pixel apart and its rendering differs
        # between renderers at sub-pixel width; only broad steps (shadow edges on smooth skin) tell the SSS radius
        score = [sc_ if st_ >= min_step else 0.0 for sc_, st_ in zip(score, steps)]
    chosen = []                                    # best candidates, at least min_separation apart (metres)
    for idx in np.argsort(score)[::-1]:
        if score[idx] <= 0:
            break
        if all(np.linalg.norm(aims[idx] - aims[c]) >= min_separation for c in chosen):
            chosen.append(int(idx))
        if len(chosen) == n_patches:
            break
    if not chosen:                                  # nothing passes: take the broadest step available
        chosen = [int(np.argmax(steps))]
    print('macro candidates (aim, radius sensitivity, step ratio):',
          [(np.round(a_, 3).tolist(), round(sl_, 4), round(st_, 2)) for a_, sl_, st_ in zip(aims, sens_l, steps)],
          '-> chose', chosen, flush=True)
    R.rt_scene.close()
    engine.close()
    views = [mk(aims[c], yaw) for c in chosen for yaw in yaws]
    return views, aims[chosen[0]]
