"""Mitsuba 3 cross-check on the no-SSS OpenPBR sphere scene (curved geometry, smooth normals, diffuse BSDF).

Stage diffrt: load SPHERE_SCENE, force a uniform Lambertian (albedo 0.7, no SSS, no specular), render (a) a furnace
(constant env radiance 1 -> expected radiance 0.7 everywhere on a convex object) and (b) an area light, and write the
exact mesh to OBJ.
Stage mitsuba: load the OBJ (identical geometry + vertex normals), diffuse 0.7, same camera/env/light, render.
Stage compare: mean/ratio over the sphere.

Run:
  python diffrt/reference/mitsuba_sphere_check.py diffrt        # ROCm env (GPU)
  <mitsuba-venv>/bin/python diffrt/reference/mitsuba_sphere_check.py mitsuba
  python diffrt/reference/mitsuba_sphere_check.py compare       # any numpy env
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'tmp' / 'mitsuba_sphere_check'
HW = (64, 64)
FOV = 40.0
ORIGIN = (0.0, 0.0, 3.0)
TARGET = (0.0, 0.0, 0.0)
ALBEDO = 0.7
LIGHT_POS = (1.5, 2.0, 2.0)
LIGHT_SIZE = 1.0
RAD = 8.0


def stage_diffrt():
    import torch
    from diffrt import rt, camera, integrator, scenes
    from diffrt.lights import Environment
    from diffrt.scenes import quad, append_mesh, emitter_material
    from diffrt.shading import openpbr

    OUT.mkdir(parents=True, exist_ok=True)
    sc = scenes.load_scene(scenes.SPHERE_SCENE, device='cuda')
    sc.materials[0].textures.clear()
    sc.materials[0].params.update(base_color=(ALBEDO,) * 3, base_weight=1.0, subsurface_weight=0.0, specular_weight=0.0)
    V = sc.verts.detach().cpu().numpy()
    F = sc.faces.detach().cpu().numpy()
    nrm = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    obj = OUT / 'sphere.obj'
    with obj.open('w') as fh:
        for p in V:
            fh.write(f'v {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n')
        for n in nrm:
            fh.write(f'vn {n[0]:.8f} {n[1]:.8f} {n[2]:.8f}\n')
        for t in F:
            fh.write(f'f {t[0] + 1}//{t[0] + 1} {t[1] + 1}//{t[1] + 1} {t[2] + 1}//{t[2] + 1}\n')
    view = camera.View(camera.make_camera(ORIGIN, TARGET, FOV, HW), HW)
    eng = rt.Engine()
    opt = integrator.RenderOptions(spp=1024, max_depth=2, batch_spp=64, seed=7)
    # (a) furnace: constant env radiance 1, no explicit lights
    R = integrator.Renderer(sc, eng, openpbr.MaterialSet(sc.materials, sc.textures), Environment(strength=1.0))
    R.lights = None
    img_f, alpha = R.render(view, opt)
    R.rt_scene.close()
    # (b) area light
    LV, LF = quad(LIGHT_POS, (-np.array(LIGHT_POS)), LIGHT_SIZE)
    sc = append_mesh(sc, LV, LF, emitter_material('key', (1., 1., 1.), RAD), 'key')
    R2 = integrator.Renderer(sc, eng, openpbr.MaterialSet(sc.materials, sc.textures), None)
    img_l, _ = R2.render(view, opt)
    R2.rt_scene.close()
    eng.close()
    np.savez(OUT / 'diffrt.npz', furnace=img_f.detach().cpu().numpy(), light=img_l.detach().cpu().numpy(),
             alpha=alpha.detach().cpu().numpy(), albedo=ALBEDO, hw=np.array(HW), fov=FOV,
             origin=np.array(ORIGIN), target=np.array(TARGET), light_pos=np.array(LIGHT_POS),
             light_size=LIGHT_SIZE, rad=RAD)
    print('diffrt sphere: furnace mean', float(img_f[alpha > 0.99].mean()), ' light mean', float(img_l[alpha > 0.99].mean()))


def stage_mitsuba():
    import mitsuba as mi

    mi.set_variant('llvm_ad_rgb')
    d = np.load(OUT / 'diffrt.npz')
    hw = tuple(int(x) for x in d['hw'])
    albedo = float(d['albedo'])
    obj = str(OUT / 'sphere.obj')
    ll = [float(x) for x in d['light_pos']]
    # diffrt's quad(light_pos, normal=-light_pos, side) faces the origin; a Mitsuba rectangle's +z must point at the
    # origin too (a straight-down orientation gave 1.39x too little light)
    Tl = mi.ScalarTransform4f.look_at(origin=ll, target=[0.0, 0.0, 0.0], up=[0, 1, 0]).scale(float(d['light_size']) / 2.0)

    def make(env=None, light=False):
        dd = {'type': 'scene', 'integrator': {'type': 'path', 'max_depth': 4},
              'sphere': {'type': 'obj', 'filename': obj,
                         'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [albedo] * 3}}},
              'sensor': {'type': 'perspective', 'fov': FOV, 'fov_axis': 'y',
                         'to_world': mi.ScalarTransform4f.look_at(origin=[float(x) for x in d['origin']],
                                                                  target=[float(x) for x in d['target']], up=[0, 1, 0]),
                         'film': {'type': 'hdrfilm', 'width': hw[1], 'height': hw[0], 'rfilter': {'type': 'box'}},
                         'sampler': {'type': 'independent', 'sample_count': 1024}}}
        if env is not None:
            dd['env'] = {'type': 'constant', 'radiance': {'type': 'rgb', 'value': [env] * 3}}
        if light:
            dd['light'] = {'type': 'rectangle', 'to_world': Tl,
                           'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': [float(d['rad'])] * 3}}}
        return mi.load_dict(dd)

    img_f = np.array(mi.render(make(env=1.0), spp=1024))
    img_l = np.array(mi.render(make(light=True), spp=1024))
    np.savez(OUT / 'mitsuba.npz', furnace=img_f, light=img_l)
    print('mitsuba sphere: furnace mean', float(img_f.reshape(-1, 3).mean()), ' light mean', float(img_l.reshape(-1, 3).mean()))


def stage_compare():
    a = np.load(OUT / 'diffrt.npz')
    b = np.load(OUT / 'mitsuba.npz')
    al = a['alpha'].astype(np.float64)
    m = al > 0.99
    for key in ('furnace', 'light'):
        ra = a[key].astype(np.float64)[m].mean(-1)
        rb = b[key].astype(np.float64)[m].mean(-1)
        print(f'{key:8s}: diffrt {ra.mean():.5f}  mitsuba {rb.mean():.5f}  ratio {ra.sum() / max(rb.sum(), 1e-12):.4f}  '
              f'mean|rel| {np.mean(np.abs(ra - rb) / (rb + 1e-6)):.4f}')


if __name__ == '__main__':
    {'diffrt': stage_diffrt, 'mitsuba': stage_mitsuba, 'compare': stage_compare}[sys.argv[1]]()
