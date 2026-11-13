"""Mitsuba 3 cross-check of indirect (multi-bounce) light transport: a two-plane corner lit by an area light.

Floor (y=0, albedo 0.6) + wall (z=-2 facing +z, albedo 0.5) + a quad light above the floor (radiance 20). The wall
receives direct light at grazing incidence *and* light bounced off the floor, so the image tests the path integrator's
bounces (the plane/sphere/shadow checks are all direct-only). Identical OBJ meshes in both renderers; high max_depth
(8) in both so the depth-convention difference is negligible.

Run:
  python diffrt/reference/mitsuba_corner_check.py diffrt      # ROCm env (GPU)
  <mitsuba-venv>/bin/python diffrt/reference/mitsuba_corner_check.py mitsuba
  python diffrt/reference/mitsuba_corner_check.py compare
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'tmp' / 'mitsuba_corner_check'
HW = (64, 64)
FOV = 45.0
ORIGIN = (0.0, 1.5, 5.0)
TARGET = (0.0, 1.0, -2.0)
FLOOR_ALB = 0.6
WALL_ALB = 0.5
WALL_C, WALL_N, WALL_SZ = np.array([0.0, 2.0, -2.0]), np.array([0.0, 0.0, 1.0]), 6.0
LIGHT_POS = (0.0, 3.0, 0.5)
LIGHT_SIZE = 1.0
RAD = 20.0
DEPTH = 8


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
    from diffrt.shading import openpbr
    from diffrt.scenes import quad, append_mesh, default_material

    OUT.mkdir(parents=True, exist_ok=True)
    sc = scenes.plane_quad_light('cuda', size=6.0, light_pos=LIGHT_POS, light_size=LIGHT_SIZE, light_radiance=RAD,
                                 material=dict(base_color=(FLOOR_ALB,) * 3, base_weight=1.0, specular_weight=0.0,
                                               subsurface_weight=0.0))
    Vw, Fw = quad(tuple(WALL_C), tuple(WALL_N), WALL_SZ)
    Nw = np.tile(WALL_N, (len(Vw), 1))
    _write_obj(OUT / 'floor.obj', sc.verts[:4].detach().cpu().numpy(), np.tile([0., 1., 0.], (4, 1)), sc.faces[:2].detach().cpu().numpy())
    _write_obj(OUT / 'wall.obj', Vw, Nw, Fw)
    sc = append_mesh(sc, Vw, Fw, default_material('wall', base_color=(WALL_ALB,) * 3, base_weight=1.0,
                                                  specular_weight=0.0, subsurface_weight=0.0), 'wall',
                     normals=np.tile(WALL_N, (len(Fw), 3, 1)))
    view = camera.View(camera.make_camera(ORIGIN, TARGET, FOV, HW), HW)
    eng = rt.Engine()
    R = integrator.Renderer(sc, eng, openpbr.MaterialSet(sc.materials, sc.textures), None)
    img8, alpha = R.render(view, integrator.RenderOptions(spp=1024, max_depth=DEPTH, batch_spp=64, seed=7))
    img1, _ = R.render(view, integrator.RenderOptions(spp=1024, max_depth=1, batch_spp=64, seed=7))
    R.rt_scene.close()
    eng.close()
    np.savez(OUT / 'diffrt.npz', img=img8.detach().cpu().numpy(), direct=img1.detach().cpu().numpy(),
             alpha=alpha.detach().cpu().numpy(), hw=np.array(HW), fov=FOV, origin=np.array(ORIGIN),
             target=np.array(TARGET), light_pos=np.array(LIGHT_POS), light_size=LIGHT_SIZE, rad=RAD,
             floor_alb=FLOOR_ALB, wall_alb=WALL_ALB, depth=DEPTH)
    m = alpha > 0.99
    print('diffrt corner: mean', float(img8[m].mean()), ' direct-only mean', float(img1[m].mean()),
          ' indirect fraction', float((img8[m].mean() - img1[m].mean()) / img8[m].mean()))


def stage_mitsuba():
    import mitsuba as mi

    mi.set_variant('llvm_ad_rgb')
    d = np.load(OUT / 'diffrt.npz')
    hw = tuple(int(x) for x in d['hw'])
    Tl = mi.ScalarTransform4f.translate([float(x) for x in d['light_pos']]).rotate(axis=[1, 0, 0], angle=90).scale(
        float(d['light_size']) / 2.0)
    scene = mi.load_dict({
        'type': 'scene', 'integrator': {'type': 'path', 'max_depth': int(d['depth'])},
        'floor': {'type': 'obj', 'filename': str(OUT / 'floor.obj'),
                  'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [float(d['floor_alb'])] * 3}}},
        'wall': {'type': 'obj', 'filename': str(OUT / 'wall.obj'),
                 'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [float(d['wall_alb'])] * 3}}},
        'light': {'type': 'rectangle', 'to_world': Tl,
                  'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': [float(d['rad'])] * 3}}},
        'sensor': {'type': 'perspective', 'fov': FOV, 'fov_axis': 'y',
                   'to_world': mi.ScalarTransform4f.look_at(origin=[float(x) for x in d['origin']],
                                                            target=[float(x) for x in d['target']], up=[0, 1, 0]),
                   'film': {'type': 'hdrfilm', 'width': hw[1], 'height': hw[0], 'rfilter': {'type': 'box'}},
                   'sampler': {'type': 'independent', 'sample_count': 1024}},
    })
    img = np.array(mi.render(scene, spp=1024))
    np.savez(OUT / 'mitsuba.npz', img=img)
    print('mitsuba corner: mean', float(img.reshape(-1, 3).mean()))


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
    br = rb > 0.05
    print(f'  bright (mitsuba>0.05): {int(br.sum())} px  ratio {ra[br].sum() / max(rb[br].sum(), 1e-12):.4f}  '
          f'mean|rel| {np.mean(np.abs(ra[br] - rb[br]) / rb[br]):.4f}')


if __name__ == '__main__':
    {'diffrt': stage_diffrt, 'mitsuba': stage_mitsuba, 'compare': stage_compare}[sys.argv[1]]()
