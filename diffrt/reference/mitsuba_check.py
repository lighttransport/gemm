"""Independent Mitsuba 3 cross-check of diffrt's forward renderer (direct area lighting, no SSS).

Scene: diffuse plane (side 20, at y=0, normal +y) + a 0.5 x 0.5 quad area light at (0,1,0), radiance 20,
emitting down. A box-filtered 64 x 64 camera at (0,2,3) looks at the origin (vertical fov 50 deg); black world,
so the plane is lit only by the light.

Two conventions must match or the comparison is off by a constant factor:
  * diffrt's OpenPBR diffuse albedo is base_color * base_weight (0.7 * 0.8 = 0.56 here), not base_color -- so
    Mitsuba's `diffuse` reflectance is set to the effective albedo read back from the renderer.
  * Mitsuba's `rectangle` spans [-1,1]^2 (side 2, area 4), so shapes are scaled by size/2.

Stages (run each with the interpreter that provides the module; the Mitsuba stage needs no diffrt import):
    python -m diffrt.reference.mitsuba_check --stage diffrt                 # diffrt venv (GPU)
    <mitsuba-venv>/bin/python -m diffrt.reference.mitsuba_check --stage mitsuba
    python -m diffrt.reference.mitsuba_check --stage compare                # any venv with numpy

Outputs go to <repo>/tmp/mitsuba_check. Expected (measured 2026-11-13, Mitsuba 3.9.1): diffrt/Mitsuba total
ratio 1.0003, median per-pixel ratio 1.0001, mean |relative error| 0.48 %.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'tmp' / 'mitsuba_check'
HW = (64, 64)
FOV = 50.0
ORIGIN = (0.0, 2.0, 3.0)
TARGET = (0.0, 0.0, 0.0)
PLANE_SIZE = 20.0
LIGHT_POS = (0.0, 1.0, 0.0)
LIGHT_SIZE = 0.5
RAD = 20.0
BASE_COLOR = 0.7


def stage_diffrt():
    import torch
    from diffrt import rt, camera, integrator, scenes
    from diffrt.shading import openpbr

    OUT.mkdir(parents=True, exist_ok=True)
    e = rt.Engine()
    sc = scenes.plane_quad_light('cuda', size=PLANE_SIZE, light_pos=LIGHT_POS, light_size=LIGHT_SIZE,
                                 light_radiance=RAD,
                                 material=dict(base_color=(BASE_COLOR,) * 3, specular_weight=0.0, subsurface_weight=0.0))
    view = camera.View(camera.make_camera(ORIGIN, TARGET, FOV, HW), HW)
    R = integrator.Renderer(sc, e, openpbr.MaterialSet(sc.materials, sc.textures), None)
    im, _ = R.render(view, integrator.RenderOptions(spp=4096, max_depth=2, batch_spp=256, seed=7))
    img = im.detach().cpu().numpy()
    # effective diffuse albedo = base_color * base_weight (read back from what the renderer uses)
    p0 = R.mats.gather(torch.tensor([0], device='cuda'), torch.tensor([[0.5, 0.5]], device='cuda'))
    albedo_eff = float(p0['base_color'][0, 0]) * float(p0['base_weight'][0, 0])
    np.savez(OUT / 'diffrt.npz', img=img, hw=np.array(HW), fov=FOV, origin=np.array(ORIGIN), target=np.array(TARGET),
             plane_size=PLANE_SIZE, light_pos=np.array(LIGHT_POS), light_size=LIGHT_SIZE, rad=RAD,
             albedo_eff=albedo_eff)
    print(f'diffrt rendered {img.shape}, effective albedo {albedo_eff:.4f}, mean {img.reshape(-1, 3).mean(0)}')
    R.rt_scene.close()
    e.close()


def stage_mitsuba():
    import mitsuba as mi

    mi.set_variant('llvm_ad_rgb')
    d = np.load(OUT / 'diffrt.npz')
    hw = tuple(int(x) for x in d['hw'])
    fov = float(d['fov'])
    origin = [float(x) for x in d['origin']]
    target = [float(x) for x in d['target']]
    plane_size = float(d['plane_size'])
    light_pos = [float(x) for x in d['light_pos']]
    light_size = float(d['light_size'])
    rad = float(d['rad'])
    albedo = float(d['albedo_eff'])
    Tp = mi.ScalarTransform4f.translate([0, 0, 0]).rotate(axis=[1, 0, 0], angle=-90).scale(plane_size / 2.0)
    Tl = mi.ScalarTransform4f.translate(light_pos).rotate(axis=[1, 0, 0], angle=90).scale(light_size / 2.0)
    scene = mi.load_dict({
        'type': 'scene',
        'integrator': {'type': 'path', 'max_depth': 4},
        'plane': {'type': 'rectangle', 'to_world': Tp,
                  'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [albedo] * 3}}},
        'light': {'type': 'rectangle', 'to_world': Tl,
                  'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': [rad] * 3}}},
        'sensor': {'type': 'perspective', 'fov': fov, 'fov_axis': 'y',
                   'to_world': mi.ScalarTransform4f.look_at(origin=origin, target=target, up=[0, 1, 0]),
                   'film': {'type': 'hdrfilm', 'width': hw[1], 'height': hw[0], 'rfilter': {'type': 'box'}},
                   'sampler': {'type': 'independent', 'sample_count': 4096}},
    })
    img = np.array(mi.render(scene, spp=4096))
    np.savez(OUT / 'mitsuba.npz', img=img)
    print(f'mitsuba rendered {img.shape}, mean {img.reshape(-1, 3).mean(0)}')


def stage_compare():
    a = np.load(OUT / 'diffrt.npz')['img'].astype(np.float64)
    b = np.load(OUT / 'mitsuba.npz')['img'].astype(np.float64)
    ok = (a.max(-1) < 2.0) & (b.max(-1) < 2.0)     # exclude the (very bright) directly seen emitter
    ra, rb = a[ok], b[ok]
    print(f'compared {ok.sum()} / {a.shape[0] * a.shape[1]} pixels')
    print(f'sum ratio diffrt/Mitsuba : {ra.sum() / max(rb.sum(), 1e-12):.4f}')
    print(f'median per-pixel ratio    : {np.median((ra + 1e-6) / (rb + 1e-6)):.4f}')
    print(f'mean |relative error|     : {np.mean(np.abs(ra - rb) / (rb + 1e-6)):.4f}')
    print(f'mean signed rel. error    : {np.mean((ra - rb) / (rb + 1e-6)):+.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('diffrt', 'mitsuba', 'compare'), required=True)
    args = ap.parse_args()
    {'diffrt': stage_diffrt, 'mitsuba': stage_mitsuba, 'compare': stage_compare}[args.stage]()


if __name__ == '__main__':
    main()
