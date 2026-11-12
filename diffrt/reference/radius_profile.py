"""Radius-only loss profile per head: render diffrt at a grid of SSS radii (all other materials at the
truth) against the Cycles targets saved by head_fit, and locate the argmin.

This tests whether the radius is identifiable at the truth: if the rel_l2 loss minimum sits near the
authored radius, an unbiased fit should land there; if it sits far, the model/target mismatch biases it.

Usage:
  python diffrt/reference/radius_profile.py <fit_dir> [<fit_dir> ...]
where <fit_dir> is e.g. tmp/diffrt/head_r2_mh_000010 (needs report.json + view*/beauty.exr).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from diffrt import rt, integrator, imgio, metrics
from diffrt.head import load_head, head_views
from diffrt.lights import EnvSH9
from diffrt.scenes import quad, append_mesh, emitter_material
from diffrt.shading import openpbr, sss
from diffrt.head_fit import SH_TRUTH

MULTS = (0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8)


def profile(fitdir, spp=32, max_depth=3, texture=64):
    d = json.load(open(f'{fitdir}/report.json'))
    cand, hw = d['candidate'], int(d['hw'][0])
    kl, kl2 = float(d.get('key_light', 0.0)), float(d.get('key_light2', 0.0))
    vp = [tuple(float(x) for x in v.split(':')) for v in d['views'].split(',')]
    yaws = [v[0] for v in vp]
    pitches = [v[1] for v in vp]
    zooms = [v[2] if len(v) > 2 else 1.0 for v in vp]
    dev = 'cuda'
    eng = rt.Engine()
    sc = load_head(cand, dev, texture_size=texture)
    V0 = sc.verts.detach().cpu().numpy()
    centre = (V0.min(0) + V0.max(0)) / 2
    size = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    if kl > 0:
        for pos, name, rad in ((centre + size * np.array([0.9, 1.3, 1.4]), 'key_light', kl),
                               (centre + size * np.array([-1.0, -1.3, 1.2]), 'key_light2', kl2 or kl)):
            LV, LF = quad(pos, centre - pos, 0.6 * size)
            sc = append_mesh(sc, LV, LF, emitter_material(name, (1., 1., 1.), rad), name)
    views = head_views(sc, (hw, hw), yaws=yaws, pitches=pitches, zooms=zooms)
    env = EnvSH9(torch.tensor(SH_TRUTH), device=dev)
    mats = openpbr.MaterialSet(sc.materials, sc.textures, device=dev)
    R = integrator.Renderer(sc, eng, mats, env)

    def set_cond(c):
        for k, val in enumerate(c, start=1):
            sc.materials[k].params['emission_luminance'] = float(val)
            mats.params['emission_luminance'].data[k] = float(val)
        R.refresh_lights()

    conds = [(kl, 0.)] if kl2 <= 0 else [(kl, 0.), (0., kl2)]
    tgts = {}
    for ci in range(len(conds)):
        for vi in range(len(views)):
            p = Path(f'{fitdir}/view{vi}_c{ci}/beauty.exr')
            if p.exists():
                tgts[(vi, ci)] = imgio.read_exr(p)
    opt = integrator.RenderOptions(spp=spp, max_depth=max_depth, batch_spp=8, sss=sss.BurleySSS())
    truth = float(mats.params['subsurface_radius'][0].detach())
    out = []
    for m in MULTS:
        mats.params['subsurface_radius'].data[0] = truth * m
        losses = []
        for (vi, ci), ref in tgts.items():
            set_cond(conds[ci])
            im, al = R.render(views[vi], opt)
            img, alp = im.cpu().numpy(), al.cpu().numpy()
            msk = metrics.common_mask(alp, ref[..., 3]) & (ref[..., :3].max(-1) < 1.0) & (img.max(-1) < 2.0)
            if not msk.any():
                continue
            tgt = ref[..., :3]
            w = 1.0 / (tgt + 0.05) ** 2
            losses.append(float((((img - tgt) ** 2) * w * msk[..., None]).sum() / msk.sum() / 3))
        out.append((m, truth * m, float(np.mean(losses)) if losses else float('nan')))

    def mean_loss(mult, seed):
        mats.params['subsurface_radius'].data[0] = truth * mult
        o = integrator.RenderOptions(**{**opt.__dict__, 'seed': seed})
        losses = []
        for (vi, ci), ref in tgts.items():
            set_cond(conds[ci])
            im, al = R.render(views[vi], o)
            img, alp = im.cpu().numpy(), al.cpu().numpy()
            msk = metrics.common_mask(alp, ref[..., 3]) & (ref[..., :3].max(-1) < 1.0) & (img.max(-1) < 2.0)
            if not msk.any():
                continue
            tgt = ref[..., :3]
            w = 1.0 / (tgt + 0.05) ** 2
            losses.append(float((((img - tgt) ** 2) * w * msk[..., None]).sum() / msk.sum() / 3))
        return float(np.mean(losses)) if losses else float('nan')

    # seed-to-seed noise floor of the loss at the truth and at 1.5x, to judge whether the profile is informative
    noise = {}
    for mult in (1.0, 1.5):
        a, b = mean_loss(mult, 11), mean_loss(mult, 22)
        noise[mult] = abs(a - b)
    R.rt_scene.close()
    eng.close()
    return dict(fitdir=fitdir, truth=truth, got=d.get('sss_radius', {}).get('got'), prof=out,
                targets=len(tgts), noise=noise)


def main():
    for fd in sys.argv[1:]:
        r = profile(fd)
        prof = r['prof']
        best = min(prof, key=lambda t: t[2])
        vals = [l for _, _, l in prof]
        spread = max(vals) / max(min(vals), 1e-12)
        print(f'== {r["fitdir"]}  truth={r["truth"]:.6f}  got={r["got"]}  targets={r["targets"]}')
        print('   mult  radius     loss')
        for m, rad, l in prof:
            print(f'   {m:4.2f}  {rad:.6f}  {l:.6e}' + ('   <- argmin' if (m, rad, l) == best else ''))
        print(f'   argmin r = {best[1]:.6f} ({best[0]:.2f}x truth)  loss spread max/min = {spread:.2f}')
        n = r['noise']
        print(f'   seed-to-seed |dloss| at 1.0x = {n[1.0]:.3e}, at 1.5x = {n[1.5]:.3e}')


if __name__ == '__main__':
    main()
