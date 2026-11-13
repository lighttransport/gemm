"""P4 driver: skin head vs Cycles, then fit albedo / roughness / SSS / lighting from the Cycles renders.

    LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib tmp/vhuman-rocm-venv/bin/python -m diffrt.head_fit \
        --candidate /mnt/nvme01/data/vhuman-mh/compare_v1/mh_000100/head/reconstruction/mh --hw 192 --iters 60

Stage 1 renders the Cycles references (BURLEY SSS, CPU by default) for the fit views plus one
hold-out view and reports the diffrt forward match. Stage 2 perturbs the material (flat grey
albedo, roughness .7, SSS radius x2), fits the free parameters and reports hold-out metrics
against the inverse_texture-style baseline (the unfitted perturbed scene).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import rt, integrator, imgio, metrics, fit, SCRATCH
from .camera import crop_view
from .head import load_head, head_views
from .lights import EnvSH9, sh9_to_latlong
from .reference import cycles
from .shading import openpbr, sss

DEFAULT_CANDIDATE = '/mnt/nvme01/data/vhuman-mh/compare_v1/mh_000100/head/reconstruction/mh'
SH_TRUTH = [[0.55, 0.52, 0.5], [0.15, 0.1, 0.05], [0.2, 0.2, 0.22], [0.25, 0.22, 0.2], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0.03, 0.02, 0.0], [0.02, 0.02, 0.02]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', default=DEFAULT_CANDIDATE)
    ap.add_argument('--hw', type=int, default=192)
    ap.add_argument('--iters', type=int, default=60)
    ap.add_argument('--spp', type=int, default=8)
    ap.add_argument('--cycles-samples', type=int, default=128)
    ap.add_argument('--cycles-device', default='cpu')
    ap.add_argument('--out', default=str(SCRATCH / 'head_fit'))
    ap.add_argument('--texture', type=int, default=512)
    ap.add_argument('--skip-fit', action='store_true')
    ap.add_argument('--free', default='tex:0:base_color,specular_roughness@0,subsurface_radius@0')
    ap.add_argument('--radius-bounds', default='1e-3,3e-3', help='box constraint for subsurface_radius (m); default is the SSS prior (1-3 mm, population value): the macro-patch fitted radius is not a validated measurement (see the README, "Why three heads were low")')
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--lr-tex', type=float, default=0.01)
    ap.add_argument('--tex-smooth', type=float, default=0.01)
    ap.add_argument('--views', default='0:0,35:0,-35:0,70:0',
                    help='yaw:pitch[:zoom] list (degrees; zoom narrows the field of view for close-ups); the last view is the hold-out')
    ap.add_argument('--targets', choices=('cycles', 'diffrt'), default='cycles',
                    help='fit against Cycles renders, or against diffrt renders of the true scene (no model gap)')
    ap.add_argument('--loss', choices=('huber_tone', 'rel_l2', 'rel_l2_smooth'), default='rel_l2')
    ap.add_argument('--lr-final', type=float, default=0.1, help='cosine learning-rate decay target (fraction of the start rate)')
    ap.add_argument('--perturb', default='albedo,roughness,radius', help='which truth values to perturb before fitting')
    ap.add_argument('--perturb-radius', type=float, default=2.0,
                    help='radius multiplier for the perturbation (default 2; use <1 to start below the truth so the '
                         'fit has room to recover it rather than being clipped to the prior upper bound)')
    ap.add_argument('--key-light2', type=float, default=0.0,
                    help='second key light (left-low); each fit view is rendered once per key light (light-stage style)')
    ap.add_argument('--stage1', type=int, default=0,
                    help='iterations fitting everything except specular_roughness first (roughness compensates for a wrong albedo otherwise)')
    ap.add_argument('--extra-keys', type=int, default=0, choices=(0, 1, 2),
                    help='with --key-light2: up to two more key lights (mirrored diagonals), one condition each')
    ap.add_argument('--crop-portraits', action='store_true',
                    help='fit the portraits on the bounding box of the head only (same pixels, ~8 percent of the rays): '
                         'about 2x faster per iteration; the hold-out is still evaluated on the full frame')
    ap.add_argument('--targets-per-iter', type=int, default=0,
                    help='K > 0: render only K of the fit targets per iteration (shuffled rotation); use more iterations')
    ap.add_argument('--albedo-first', type=int, default=0,
                    help='N > 0: before stage 1, fit the albedo from the portraits only for N iterations, then freeze it for the '
                         'radius stage (stage 1 then fits the radius alone)')
    ap.add_argument('--rough-grid', action='store_true',
                    help='after stage 1: grid over roughness x global albedo scale, start stage 2 from the best cell')
    ap.add_argument('--radius-grid', action='store_true',
                    help='after stage 1: grid over SSS radius x global albedo scale against the targets and restart '
                         'stage 2 from the best cell; decouples the radius from the albedo-roughness valley')
    ap.add_argument('--freeze-radius-stage2', action='store_true',
                    help='keep the SSS radius found in stage 1 (with --stage1 > 0): once roughness joins, the portraits pull '
                         'the radius to ~5 mm while the macro patch alone holds it near the truth')
    ap.add_argument('--macro-zoom', type=float, default=0.0,
                    help='>0: add two macro-patch cameras (zoom factor) aimed at the strongest shadow edge under two small key '
                         'lights (needs --key-light and --key-light2): identifies the SSS radius jointly with the portraits')
    ap.add_argument('--macro-patches', type=int, default=1, help='number of macro patches (each: two views x the two small lights)')
    ap.add_argument('--macro-min-step', type=float, default=0.0,
                    help='minimum step ratio of a macro patch (> 0 rejects thin dark lines such as the mouth slit; 0 = off, the '
                         'documented behaviour: but broad-step patches carry no radius information, see the README)')
    ap.add_argument('--macro-hw', type=int, default=96, help='macro patch resolution (zoom ~ 0.6 x this gives ~0.3 mm/px)')
    ap.add_argument('--macro-cycles-samples', type=int, default=1024)
    ap.add_argument('--macro-light-size', type=float, default=0.1, help='small key light size relative to the key lights')
    ap.add_argument('--key-light', type=float, default=0.0,
                    help='radiance of a square key light above-front-left of the head (0 = SH environment only)')
    ap.add_argument('--sss', choices=('burley', 'rw'), default='burley',
                    help='diffrt subsurface model; Cycles references use BURLEY or RANDOM_WALK_SKIN to match')
    ap.add_argument('--no-fused', action='store_true',
                    help='force the torch per-step random-walk SSS (A/B benchmarking of the fused on-device walk)')
    ap.add_argument('--compile-shader', action='store_true',
                    help='fuse the per-direction BSDF shader with torch.compile (-11%% render_grad, -12%% forward at '
                         'hw=192; ~12 s first-call compile), worth it for many-iteration fits')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    engine = rt.Engine()
    sc = load_head(args.candidate, dev, texture_size=args.texture)
    hw = (args.hw, args.hw)
    vp = [tuple(float(x) for x in v.split(':')) for v in args.views.split(',')]
    views = head_views(sc, hw, yaws=[v[0] for v in vp], pitches=[v[1] for v in vp],   # last one = hold-out
                       zooms=[v[2] if len(v) > 2 else 1.0 for v in vp])
    if args.key_light > 0:
        from .scenes import quad, append_mesh, emitter_material
        V0 = sc.verts.detach().cpu().numpy()
        centre = (V0.min(0) + V0.max(0)) / 2
        size = float(np.linalg.norm(V0.max(0) - V0.min(0)))
        pos = centre + size * np.array([0.9, 1.3, 1.4])             # above the frames of all views
        LV, LF = quad(pos, centre - pos, 0.6 * size)
        sc = append_mesh(sc, LV, LF, emitter_material('key_light', (1., 1., 1.), args.key_light), 'key_light')
        if args.key_light2 > 0:
            pos2 = centre + size * np.array([-1.0, -1.3, 1.2])          # below the frames of all views
            LV2, LF2 = quad(pos2, centre - pos2, 0.6 * size)
            sc = append_mesh(sc, LV2, LF2, emitter_material('key_light2', (1., 1., 1.), args.key_light2), 'key_light2')
            # extra light-stage keys at the mirrored diagonals (also outside every view frame)
            for k, p_ in enumerate([(-0.9, 1.3, 1.4), (1.0, -1.3, 1.2)][:args.extra_keys]):
                posk = centre + size * np.array(p_)
                LVk, LFk = quad(posk, centre - posk, 0.6 * size)
                sc = append_mesh(sc, LVk, LFk, emitter_material(f'key_light{k + 3}', (1., 1., 1.), args.key_light),
                                 f'key_light{k + 3}')
            if args.macro_zoom > 0:
                for k, p_ in enumerate([(0.9, 1.3, 1.4), (-1.0, -1.3, 1.2)]):       # same directions as the two main keys
                    # 3 % closer to the head than the main key in the same direction: coplanar with the (switched-off)
                    # big quad, the shadow ray to the small light grazes it and Cycles / diffrt resolve the tie differently
                    posm = centre + 0.97 * size * np.array(p_)
                    LVm, LFm = quad(posm, centre - posm, 0.6 * size * args.macro_light_size)
                    sc = append_mesh(sc, LVm, LFm, emitter_material(f'macro_light{k + 1}', (1., 1., 1.),
                                                                    args.key_light / args.macro_light_size ** 2), f'macro_light{k + 1}')
            head_centre = centre
    if args.compile_shader:
        openpbr.set_compiled(True)
    sss_model = ((lambda: sss.BurleySSS(fused=not args.no_fused)) if args.sss == 'burley' else
                 (lambda: sss.RandomWalkSSS(fused=not args.no_fused)))
    sss_method = 'BURLEY' if args.sss == 'burley' else 'RANDOM_WALK_SKIN'
    coeffs = torch.tensor(SH_TRUTH)
    env_img = sh9_to_latlong(coeffs, 64, 128)
    imgio.write_exr(out / 'env.exr', env_img.numpy())

    # ---- lighting conditions: one per key light when there are two (light-stage style), else the full rig
    nkeys = 0 if args.key_light2 <= 0 else 2 + args.extra_keys
    nmac = 2 if args.macro_zoom > 0 else 0
    assert not nmac or nkeys, '--macro-zoom needs --key-light and --key-light2'
    rad = [args.key_light, args.key_light2] + [args.key_light] * args.extra_keys + [args.key_light / args.macro_light_size ** 2] * nmac
    conds = [None] if not nkeys else [tuple(rad[k] if k == j else 0.0 for k in range(nkeys + nmac)) for j in range(nkeys + nmac)]
    holder = {}

    def set_cond(c):
        if c is None:
            return
        for k, val in enumerate(c, start=1):        # emitter materials follow the head's (index 0)
            sc.materials[k].params['emission_luminance'] = float(val)
            if 'mats' in holder:
                holder['mats'].params['emission_luminance'].data[k] = float(val)
        if 'R' in holder:
            holder['R'].refresh_lights()

    # ---- stage 1: references + forward match
    entries = []            # (view index, condition index, view, reference rgba)
    t0 = time.time()
    macro_views = []
    if nmac:
        from .macro import shadow_edge_views
        set_cond(conds[nkeys])
        macro_views, aim = shadow_edge_views(sc, EnvSH9(coeffs, device=dev), views[0], head_centre, (args.macro_hw,) * 2,
                                             args.macro_zoom, n_patches=args.macro_patches, min_step=args.macro_min_step)
        print('macro aim', np.round(aim, 4), f'{len(macro_views)} views at zoom {args.macro_zoom:g}', flush=True)
    allviews = views + macro_views
    for j, c in enumerate(conds):
        set_cond(c)
        for i, v in enumerate(allviews):
            if (i >= len(views)) != (j >= nkeys and nmac > 0):       # portraits under the main keys, patches under the small ones
                continue
            tag = f'view{i}' if c is None else f'view{i}_c{j}'
            exr = cycles.render(sc, v, out / tag, env_strength=1.0, env_image=out / 'env.exr',
                                samples=args.macro_cycles_samples if i >= len(views) else args.cycles_samples,
                                device=args.cycles_device, max_bounces=3, sss_method=sss_method)
            entries.append([i, j, v, imgio.read_exr(exr)])
            imgio.write_png(out / tag / 'cycles.png', entries[-1][3][..., :3])
    print(f'cycles references {time.time() - t0:.0f}s')
    env = EnvSH9(coeffs, device=dev)
    mats = openpbr.MaterialSet(sc.materials, sc.textures, device=dev)
    R = integrator.Renderer(sc, engine, mats, env)
    holder.update(mats=mats, R=R)
    opt = integrator.RenderOptions(spp=64, max_depth=3, batch_spp=8, sss=sss_model())
    report = dict(forward=[], hw=hw, candidate=str(args.candidate), key_light=args.key_light, key_light2=args.key_light2,
                  sss=args.sss, views=args.views, loss=args.loss)
    t0 = time.time()
    for i, j, v, ref in entries:
        set_cond(conds[j])
        img, alpha = R.render(v, opt)
        img, alpha = img.cpu().numpy(), alpha.cpu().numpy()
        tag = f'view{i}' if conds[j] is None else f'view{i}_c{j}'
        imgio.write_png(out / tag / 'diffrt.png', img)
        imgio.write_exr(out / tag / 'diffrt.exr', img)
        m = metrics.compare(img, ref, metrics.common_mask(alpha, ref[..., 3]))
        m.update(view=i, cond=j)
        report['forward'].append(m)
        print('forward view', i, 'cond', j, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k in ('rmse', 'de_mean', 'de_p95')})
    print(f'diffrt forward {time.time() - t0:.0f}s')
    if args.targets == 'diffrt':
        for e_ in entries:
            set_cond(conds[e_[1]])
            img, alpha = R.render(e_[2], integrator.RenderOptions(spp=256, max_depth=3, batch_spp=16, sss=sss_model(), seed=12345))
            e_[3] = torch.cat([img, alpha[..., None]], -1).cpu().numpy()
        report['targets'] = 'diffrt'
    if args.skip_fit:
        (out / 'report.json').write_text(json.dumps(report, indent=1))
        return

    # ---- stage 2: perturb and fit
    truth_tex = mats.texture('0:base_color').detach().clone()
    radius_truth = float(mats.params['subsurface_radius'][0].detach())   # authored value, before the radius perturbation
    with torch.no_grad():
        pert = [p_ for p_ in args.perturb.split(',') if p_]
        if 'albedo' in pert:
            mats.texture('0:base_color').fill_(0.4)
        if 'roughness' in pert:
            mats.params['specular_roughness'][0] = 0.7
        if 'radius' in pert:
            mats.params['subsurface_radius'][0] *= args.perturb_radius
        if 'env.coeffs' in args.free:
            env.coeffs.zero_()
            env.coeffs[0] = 0.4
    last = len(views) - 1
    def crop(i, v, r):
        if not args.crop_portraits or i >= len(views):         # macro patches are already tight
            return v, r
        ys, xs = np.nonzero(r[..., 3] > 0.5)
        if not len(ys):
            return v, r
        y0, y1 = max(0, ys.min() - 4), min(r.shape[0], ys.max() + 5)
        x0, x1 = max(0, xs.min() - 4), min(r.shape[1], xs.max() + 5)
        return crop_view(v, x0, y0, x1, y1), r[y0:y1, x0:x1]

    fit_targets, portrait_targets = [], []
    for i, j, v, r in entries:
        if i != last:
            v_, r_ = crop(i, v, r)
            fit_targets.append((v_, r_[..., :3], r_[..., 3], (lambda c=conds[j]: set_cond(c))))
            if i < len(views):
                portrait_targets.append(fit_targets[-1])
    hold = next((v, r, j) for i, j, v, r in entries if i == last)
    fopt = integrator.RenderOptions(spp=args.spp, max_depth=2, batch_spp=args.spp, sss=sss_model())

    def holdout(tag):
        set_cond(conds[hold[2]])
        img, alpha = R.render(hold[0], integrator.RenderOptions(spp=32, max_depth=3, batch_spp=8, sss=sss_model()))
        img, alpha = img.cpu().numpy(), alpha.cpu().numpy()
        imgio.write_png(out / f'holdout_{tag}.png', img)
        return metrics.compare(img, hold[1], metrics.common_mask(alpha, hold[1][..., 3]))

    def eval_loss(fitter):
        """Deterministic loss over ALL fit targets (spp 16, fixed seed): comparable across restarts, unlike the training loss
        logged over 4-target subsets. Truth-free: lower is better (it agreed with the true roughness on every head tried)."""
        gopt = integrator.RenderOptions(spp=16, max_depth=2, batch_spp=16, sss=sss_model(), seed=77)
        tot = 0.0
        with torch.no_grad():
            for (view_, tgt_, msk_), setup_ in zip(fitter.targets, fitter.setups):
                if setup_ is not None:
                    setup_()
                img_, _ = R.render(view_, gopt)
                w_ = 1.0 / (tgt_ + 0.05) ** 2
                tot += float((((img_ - tgt_) ** 2) * w_ * msk_[..., None]).sum() / msk_.sum().clamp_min(1) / 3)
        return tot / len(fitter.targets)

    report['holdout_before'] = holdout('before')
    print('hold-out before fit', report['holdout_before'])
    lo, hi = (float(x) for x in args.radius_bounds.split(','))
    f = fit.Fitter(R, fit_targets, free=args.free.split(','), reg=dict(tex_smooth=args.tex_smooth),
                   bounds={'subsurface_radius@0': (lo, hi)}, loss=args.loss)
    if args.stage1 > 0:
        free1 = [n for n in args.free.split(',') if not n.startswith('specular_roughness')]
        if args.albedo_first > 0:
            # Stage A: albedo from the portraits only (radius and roughness at their start values); then the albedo is frozen
            # and stage 1 fits the radius alone on every target, so the albedo texels under the macro patch cannot absorb
            # part of the radius effect (hypothesis for the heads whose radius came out 12-26 % low).
            fA = fit.Fitter(R, portrait_targets, free=['tex:0:base_color'], reg=dict(tex_smooth=args.tex_smooth),
                            bounds={'subsurface_radius@0': (lo, hi)}, loss=args.loss)
            rA = fA.run(iters=args.albedo_first, lr=args.lr, spp=args.spp, max_depth=2, sss=sss_model(), log_every=10,
                        lr_direct=args.lr_tex, lr_final=args.lr_final, targets_per_iter=args.targets_per_iter or None)
            report['stage_albedo'] = dict(loss_last=rA.history[-1]['loss'])
            free1 = [n for n in free1 if not n.startswith('tex:')]
        f1 = fit.Fitter(R, fit_targets, free=free1, reg=dict(tex_smooth=args.tex_smooth),
                        bounds={'subsurface_radius@0': (lo, hi)}, loss=args.loss)
        r1 = f1.run(iters=args.stage1, lr=args.lr, spp=args.spp, max_depth=2, sss=sss_model(), log_every=10, lr_direct=args.lr_tex, lr_final=args.lr_final, targets_per_iter=args.targets_per_iter or None)
        report['stage1'] = dict(loss_last=r1.history[-1]['loss'], params={k: v for k, v in r1.params.items() if not k.startswith('tex:')})
        if args.rough_grid:
            # Stage 1 fitted the albedo with roughness held at the (wrong) start value, so the joint fit can slide along the
            # roughness-albedo valley the wrong way (two of four heads ended at roughness .8 although the loss against
            # the references is minimal at the truth): scan roughness x a global albedo scale, restart from the best cell.
            alb1 = mats.texture('0:base_color').detach().clone()
            grid_r, grid_s = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), (0.85, 0.92, 1.0, 1.08, 1.18)
            best = (1e30, None, None)
            for rr in grid_r:
                mats.params['specular_roughness'].data[0] = rr
                for ss in grid_s:
                    mats.texture('0:base_color').data.copy_((alb1 * ss).clamp_(0, 1))
                    tot = eval_loss(f1) * len(f1.targets)
                    if tot < best[0]:
                        best = (tot, rr, ss)
            mats.params['specular_roughness'].data[0] = best[1]
            mats.texture('0:base_color').data.copy_((alb1 * best[2]).clamp_(0, 1))
            report['rough_grid'] = dict(loss=best[0] / len(f1.targets), roughness=best[1], albedo_scale=best[2])
            print(f'rough grid: roughness {best[1]} albedo x{best[2]} loss {best[0] / len(f1.targets):.5f}', flush=True)
        if args.radius_grid:
            # Decouple the radius from the albedo/roughness valley: hold roughness at its stage-1 value and scan the
            # SSS radius x a global albedo scale against the same targets, restarting stage 2 from the best cell.
            alb1 = mats.texture('0:base_color').detach().clone()
            grid_r = tuple(radius_truth * x for x in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4))
            grid_s = (0.85, 0.95, 1.0, 1.05, 1.15)
            best = (1e30, None, None)
            for rr in grid_r:
                mats.params['subsurface_radius'].data[0] = rr
                for ss in grid_s:
                    mats.texture('0:base_color').data.copy_((alb1 * ss).clamp_(0, 1))
                    tot = eval_loss(f1) * len(f1.targets)
                    if tot < best[0]:
                        best = (tot, rr, ss)
            mats.params['subsurface_radius'].data[0] = best[1]
            mats.texture('0:base_color').data.copy_((alb1 * best[2]).clamp_(0, 1))
            report['radius_grid'] = dict(loss=best[0] / len(f1.targets), radius=best[1], albedo_scale=best[2])
            print(f'radius grid: radius {best[1] * 1e3:.3f} mm (truth {radius_truth * 1e3:.3f}) albedo x{best[2]} '
                  f'loss {best[0] / len(f1.targets):.5f}', flush=True)
        free2 = [n for n in args.free.split(',') if not (args.freeze_radius_stage2 and n.startswith('subsurface_radius'))]
        f = fit.Fitter(R, fit_targets, free=free2,
                       reg=dict(tex_smooth=args.tex_smooth), bounds={'subsurface_radius@0': (lo, hi)}, loss=args.loss)
    res = f.run(iters=args.iters, lr=args.lr, spp=args.spp, max_depth=2, sss=sss_model(), log_every=10, out_dir=out, lr_direct=args.lr_tex, lr_final=args.lr_final, targets_per_iter=args.targets_per_iter or None)
    report['fit'] = dict(nonfinite_grad_iters=sum(1 for h in res.history if h.get('nonfinite_grads')), seconds=res.seconds, loss_first=res.history[0]['loss'], loss_last=res.history[-1]['loss'],
                         params={k: v for k, v in res.params.items() if not k.startswith('tex:')})
    report['final_loss'] = eval_loss(f)
    print(f'final loss over all targets (truth-free, lower is better): {report["final_loss"]:.5f}', flush=True)
    report['holdout_after'] = holdout('after')
    print('hold-out after fit', report['holdout_after'])
    got = mats.texture('0:base_color').detach()
    seen = (got - 0.4).abs().sum(-1) > 1e-3
    report['texture'] = dict(seen_fraction=seen.float().mean().item(), mae_seen=(got[seen] - truth_tex[seen]).abs().mean().item())
    report['sss_radius'] = dict(truth=0.001835, got=res.params.get('subsurface_radius@0')
                                or mats.params['subsurface_radius'][0].detach().flatten()[:1].cpu().tolist())   # frozen: stage 1
    report['env_coeffs'] = env.coeffs.detach().cpu().tolist()
    np.save(out / 'albedo_fit.npy', got.cpu().numpy())                 # float, for re-evaluating the fitted solution
    imgio.write_png(out / 'albedo_fit.png', got.cpu().numpy())
    imgio.write_png(out / 'albedo_truth.png', truth_tex.cpu().numpy())
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ('holdout_before', 'holdout_after', 'texture', 'sss_radius')}, indent=1))


if __name__ == '__main__':
    main()
