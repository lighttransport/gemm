"""Mitsuba 3 cross-check of the area-light shadow path: a sphere over a plane lit by a finite quad emitter.

Stage diffrt: plane_quad_light (plane albedo 0.6) + a diffuse sphere (albedo 0.7) above it, quad light 1.5 m at
(1,4,1) radiance 20; write the exact plane/sphere meshes to OBJ; render.
Stage mitsuba: load the OBJs (identical geometry + smooth sphere normals), diffuse 0.6/0.7, the same rectangle
light (facing down) and camera; render.
Stage compare: per-pixel ratio over the visible surfaces, and the mean over the soft-shadow (penumbra) region.

Run:
  python diffrt/reference/mitsuba_shadow_check.py diffrt      # ROCm env (GPU)
  <mitsuba-venv>/bin/python diffrt/reference/mitsuba_shadow_check.py mitsuba
  python diffrt/reference/mitsuba_shadow_check.py compare
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'tmp' / 'mitsuba_shadow_check'
HW = (64, 64)
FOV = 45.0
ORIGIN = (0.0, 2.5, 6.0)
TARGET = (0.0, 0.3, 0.0)
PLANE_SIZE = 10.0
PLANE_ALB = 0.6
SPHERE_C = np.array([0.0, 1.6, 0.0])
SPHERE_R = 1.0
SPHERE_ALB = 0.7
LIGHT_POS = (1.0, 4.0, 1.0)
LIGHT_SIZE = 1.5
RAD = 20.0


def _write_obj(path, verts, normals, faces):
    with open(path, 'w') as fh:
        for p in verts:
            fh.write(f'v {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n')
        for n in normals:
            fh.write(f'vn {n[0]:.8f} {n[1]:.8f} {n[2]:.8f}\n')
        for t in faces:
            fh.write(f'f {t[0] + 1}//{t[0] + 1} {t[1] + 1}//{t[1] + 1} {t[2] + 1}//{t[2] + 1}\n')


def stage_diffrt():
    import torch
    from diffrt import rt, camera, integrator, scenes
    from diffrt.scenes import append_mesh, default_material, quad
    from diffrt.shading import openpbr

    OUT.mkdir(parents=True, exist_ok=True)
    # plane + area light (plane albedo 0.6, light faces down)
    sc = scenes.plane_quad_light('cuda', size=PLANE_SIZE, light_pos=LIGHT_POS, light_size=LIGHT_SIZE,
                                 light_radiance=RAD,
                                 material=dict(base_color=(PLANE_ALB,) * 3, base_weight=1.0, specular_weight=0.0,
                                               subsurface_weight=0.0))
    PV, PF = quad((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), PLANE_SIZE)
    PN_v = np.tile(np.array([0.0, 1.0, 0.0]), (len(PV), 1))                     # OBJ: one vn per vertex
    PN_f = np.tile(np.array([0.0, 1.0, 0.0]), (len(PF), 3, 1))                  # append_mesh: per face corner
    # sphere from the OpenPBR sphere scene, translated above the plane
    sph = scenes.load_scene(scenes.SPHERE_SCENE, 'cpu')
    SV0 = sph.verts.numpy()
    SV = SV0 + SPHERE_C
    SF = sph.faces.numpy()
    SN_v = SV0 / np.maximum(np.linalg.norm(SV0, axis=1, keepdims=True), 1e-12)  # OBJ: smooth per-vertex normals
    SN_f = sph.normals.numpy()                                                  # append_mesh: per face corner (5120,3,3)
    _write_obj(OUT / 'plane.obj', PV, PN_v, PF)
    _write_obj(OUT / 'sphere.obj', SV, SN_v, SF)
    sc = append_mesh(sc, SV, SF, default_material('sphere', base_color=(SPHERE_ALB,) * 3, specular_weight=0.0,
                                                  subsurface_weight=0.0), 'sphere', normals=SN_f)
    view = camera.View(camera.make_camera(ORIGIN, TARGET, FOV, HW), HW)
    eng = rt.Engine()
    R = integrator.Renderer(sc, eng, openpbr.MaterialSet(sc.materials, sc.textures), None)
    img, alpha = R.render(view, integrator.RenderOptions(spp=1024, max_depth=2, batch_spp=64, seed=7))
    R.rt_scene.close()
    eng.close()
    np.savez(OUT / 'diffrt.npz', img=img.detach().cpu().numpy(), alpha=alpha.detach().cpu().numpy(), hw=np.array(HW),
             fov=FOV, origin=np.array(ORIGIN), target=np.array(TARGET), light_pos=np.array(LIGHT_POS),
             light_size=LIGHT_SIZE, rad=RAD, plane_alb=PLANE_ALB, sphere_alb=SPHERE_ALB)
    print('diffrt shadow: mean', float(img[alpha > 0.99].mean()), 'pixels', int((alpha > 0.99).sum()))


def stage_mitsuba():
    import mitsuba as mi

    mi.set_variant('llvm_ad_rgb')
    d = np.load(OUT / 'diffrt.npz')
    hw = tuple(int(x) for x in d['hw'])
    Tp = mi.ScalarTransform4f.translate([float(x) for x in d['light_pos']]).rotate(axis=[1, 0, 0], angle=90).scale(
        float(d['light_size']) / 2.0)
    scene = mi.load_dict({
        'type': 'scene', 'integrator': {'type': 'path', 'max_depth': 4},
        'plane': {'type': 'obj', 'filename': str(OUT / 'plane.obj'),
                  'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [float(d['plane_alb'])] * 3}}},
        'sphere': {'type': 'obj', 'filename': str(OUT / 'sphere.obj'),
                   'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [float(d['sphere_alb'])] * 3}}},
        'light': {'type': 'rectangle', 'to_world': Tp,
                  'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': [float(d['rad'])] * 3}}},
        'sensor': {'type': 'perspective', 'fov': FOV, 'fov_axis': 'y',
                   'to_world': mi.ScalarTransform4f.look_at(origin=[float(x) for x in d['origin']],
                                                            target=[float(x) for x in d['target']], up=[0, 1, 0]),
                   'film': {'type': 'hdrfilm', 'width': hw[1], 'height': hw[0], 'rfilter': {'type': 'box'}},
                   'sampler': {'type': 'independent', 'sample_count': 1024}},
    })
    img = np.array(mi.render(scene, spp=1024))
    np.savez(OUT / 'mitsuba.npz', img=img)
    print('mitsuba shadow: mean', float(img.reshape(-1, 3).mean()))


def stage_compare():
    a = np.load(OUT / 'diffrt.npz')
    b = np.load(OUT / 'mitsuba.npz')
    al = a['alpha'].astype(np.float64)
    ia = a['img'].astype(np.float64)
    ib = b['img'].astype(np.float64)
    m = al > 0.99
    ra, rb = ia[m].mean(-1), ib[m].mean(-1)
    print(f'surfaces: {int(m.sum())} px  diffrt {ra.mean():.5f}  mitsuba {rb.mean():.5f}  '
          f'ratio {ra.sum() / max(rb.sum(), 1e-12):.4f}  mean|rel| {np.mean(np.abs(ra - rb) / (rb + 1e-6)):.4f}')
    # penumbra: the top-decile of |dI/dx|+|dI/dy| in the diffrt image (soft shadow edge)
    g = np.abs(np.diff(ia, axis=1)).sum(-1)
    g = np.pad(g, ((0, 0), (0, 1)))
    thr = np.quantile(g[m], 0.90)
    pm = m & (g >= thr)
    pa, pb = ia[pm].mean(-1), ib[pm].mean(-1)
    print(f'penumbra: {int(pm.sum())} px  ratio {pa.sum() / max(pb.sum(), 1e-12):.4f}  '
          f'mean|rel| {np.mean(np.abs(pa - pb) / (pb + 1e-6)):.4f}')


if __name__ == '__main__':
    {'diffrt': stage_diffrt, 'mitsuba': stage_mitsuba, 'compare': stage_compare}[sys.argv[1]]()
