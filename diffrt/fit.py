"""Inverse rendering: fit material / texture / light parameters to reference images.

    fitter = Fitter(renderer, [(view, target_rgb, target_alpha), ...], free=['base_color', 'specular_roughness'])
    result = fitter.run(iters=200, lr=0.05, spp=16)

Free parameters are addressed by name: material parameters of the renderer's MaterialSet
(`params[name]`, all materials or `name@k` for material k), texture slots (`tex:<key>`), and
light parameters (`env.coeffs`, `env.strength`, `env.color`). Each is optimised through a
range-respecting reparameterisation (sigmoid for [0,1] quantities and colours, log for positive
ones). The loss is a Huber distance on tone-mapped radiance (as inverse_texture.py) averaged
over the target mask; gradients reach the scene through Renderer.backward (path replay in
sample chunks) so memory stays bounded at any spp.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import integrator
from .camera import View

UNIT = {'base_weight', 'specular_weight', 'specular_roughness', 'coat_weight', 'coat_roughness', 'subsurface_weight',
        'base_color', 'subsurface_color', 'coat_color', 'emission_color', 'specular_color'}
POSITIVE = {'subsurface_radius', 'subsurface_radius_scale', 'subsurface_scale', 'emission_luminance', 'specular_ior',
            'coat_ior', 'env.strength'}


def sanitize_grads(params) -> int:
    """Zero non-finite gradient entries (rare Monte Carlo outliers would otherwise poison Adam's state).
    Returns the number of parameters that had any non-finite entry."""
    bad = 0
    for p in params:
        if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
            p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            bad += 1
    return bad


def to_tone(x):
    return x.clamp_min(1e-4) ** (1 / 2.2)


class Reparam:
    """Maps an unconstrained latent to the parameter range and writes it into the target tensor rows."""

    def __init__(self, target: torch.Tensor, rows, kind: str, bounds=None):
        self.target, self.rows, self.kind = target, rows, kind
        self.bounds = bounds
        with torch.no_grad():
            v = target[rows].detach().clone()
            if bounds is not None:
                lo, hi = bounds
                self.kind = kind = 'bounded'
                t = ((v - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
                self.latent = torch.nn.Parameter(torch.log(t / (1 - t)))
            elif kind == 'sigmoid':
                v = v.clamp(1e-4, 1 - 1e-4)
                self.latent = torch.nn.Parameter(torch.log(v / (1 - v)))
            elif kind == 'log':
                self.latent = torch.nn.Parameter(torch.log(v.clamp_min(1e-6)))
            else:
                self.latent = torch.nn.Parameter(v)

    def value(self):
        if self.kind == 'bounded':
            lo, hi = self.bounds
            return lo + (hi - lo) * torch.sigmoid(self.latent)
        if self.kind == 'sigmoid':
            return torch.sigmoid(self.latent)
        if self.kind == 'log':
            return torch.exp(self.latent)
        return self.latent

    def apply(self):
        """Write the current value into the live parameter tensor (differentiably)."""
        self.target.data[self.rows] = self.value().detach()
        # route gradients: register a hook that forwards grad of the target rows to the latent
        return self


@dataclass
class FitResult:
    history: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    seconds: float = 0.0


class Fitter:
    def __init__(self, renderer: integrator.Renderer, targets, free, *, mask_from_alpha=True, huber_delta=0.05,
                 reg: dict | None = None, bounds: dict | None = None, loss='huber_tone'):
        """targets: list of (View, rgb (H,W,3) tensor/ndarray linear, alpha (H,W) or None).
        bounds: {free name: (lo, hi)} optional box constraints (scaled sigmoid), e.g. {'subsurface_radius@0': (5e-4, 1e-2)}."""
        self.bounds = bounds or {}
        # 'huber_tone': Huber on tone-mapped radiance (robust, but biased with noisy renders: the tone curve is
        #   concave, so E[tone(I)] < tone(E[I]) and less noisy parameter settings are preferred).
        # 'rel_l2': squared linear error weighted by 1/(target+.05)^2 — the weight depends only on the target, so
        #   with independent primal/adjoint samples the gradient is unbiased w.r.t. the render noise; but the weight
        #   is correlated with the TARGET's noise: the minimiser is ~mu - 2 sigma^2/(mu+.05), which pulls noisy
        #   highlights down (biases roughness up against 256-spp Cycles targets).
        # 'rel_l2_smooth': same, with the weight taken from a 5x5 masked box blur of the target (computed once), so
        #   it no longer depends on the target's per-pixel noise.
        self.loss_kind = loss
        self.R = renderer
        self.targets = []
        dev = renderer.device
        self.setups = []
        self.weights = []
        for tgt in targets:
            view, rgb, alpha = tgt[:3]
            rgb = torch.as_tensor(rgb, dtype=torch.float32, device=dev)[..., :3]
            m = torch.ones(rgb.shape[:2], dtype=torch.bool, device=dev) if (alpha is None or not mask_from_alpha) \
                else torch.as_tensor(alpha, device=dev) > 0.5
            self.targets.append((view, rgb, m))
            self.weights.append(self._smooth_weight(rgb, m) if loss == 'rel_l2_smooth' else None)
            self.setups.append(tgt[3] if len(tgt) > 3 else None)   # optional callable: lighting condition of this target
        self.delta = huber_delta
        self.reg = reg or {}
        self.reparams = {}
        self.direct = []      # parameters optimised directly (textures, SH coefficients)
        for name in free:
            self._register(name)

    # ---------------------------------------------------------------- parameter plumbing
    def _resolve(self, name):
        mats, env = self.R.mats, self.R.env
        if name.startswith('tex:'):
            return mats.texture(name[4:]), None, 'direct'
        if name.startswith('env.'):
            attr = name[4:]
            t = getattr(env, attr)
            return t, None, ('log' if name in POSITIVE else 'direct')
        base, _, k = name.partition('@')
        t = mats.params[base]
        rows = slice(None) if not k else [int(i) for i in k.split(',')]
        kind = 'sigmoid' if base in UNIT else 'log' if base in POSITIVE else 'direct'
        return t, rows, kind

    def _register(self, name):
        t, rows, kind = self._resolve(name)
        if kind == 'direct' and rows is None:
            t.requires_grad_(True)
            self.direct.append((name, t))
        else:
            rows = slice(None) if rows is None else rows
            self.reparams[name] = Reparam(t, rows, kind, self.bounds.get(name))
            t.requires_grad_(True)

    def _push(self):
        """Latents -> live tensors (values only; gradients are pulled back in _pull)."""
        with torch.no_grad():
            for rp in self.reparams.values():
                rp.target.data[rp.rows] = rp.value()

    def _pull(self):
        """Chain the gradients accumulated on live tensors back to the latents."""
        for rp in self.reparams.values():
            g = rp.target.grad
            if g is None:
                continue
            v = rp.value()
            (v * g[rp.rows].detach()).sum().backward()
            rp.target.grad = None

    def parameters(self):
        return [rp.latent for rp in self.reparams.values()] + [t for _, t in self.direct]

    def values(self):
        out = {}
        for name, rp in self.reparams.items():
            out[name] = rp.value().detach().cpu().tolist()
        for name, t in self.direct:
            out[name] = t.detach().cpu().tolist() if t.numel() <= 64 else f'tensor{tuple(t.shape)}'
        return out

    # ---------------------------------------------------------------- loss
    @staticmethod
    def _smooth_weight(rgb, mask, k=5):
        m = mask.float()[None, None]
        x = (rgb.permute(2, 0, 1)[None] * m)
        box = torch.nn.functional.avg_pool2d
        num = box(x, k, 1, k // 2, count_include_pad=False)
        den = box(m, k, 1, k // 2, count_include_pad=False).clamp_min(1e-6)
        return (1.0 / (num / den + 0.05) ** 2)[0].permute(1, 2, 0).contiguous()

    def loss_and_grad(self, img, target, mask, weight=None):
        img = torch.nan_to_num(img.detach(), nan=0.0, posinf=0.0, neginf=0.0).requires_grad_(True)
        if self.loss_kind in ('rel_l2', 'rel_l2_smooth'):
            w = weight if weight is not None else 1.0 / (target.detach() + 0.05) ** 2
            loss = (((img - target) ** 2) * w * mask[..., None]).sum() / mask.sum().clamp_min(1) / 3
            loss.backward()
            return loss.detach(), img.grad
        d = to_tone(img) - to_tone(target)
        a = d.abs()
        huber = torch.where(a < self.delta, 0.5 * a * a / self.delta, a - 0.5 * self.delta)
        loss = (huber * mask[..., None]).sum() / mask.sum().clamp_min(1) / 3
        loss.backward()
        return loss.detach(), img.grad

    def regularisers(self):
        total = torch.zeros((), device=self.R.device)
        for name, t in self.direct:
            if name.startswith('tex:') and self.reg.get('tex_smooth', 0) > 0:
                total = total + self.reg['tex_smooth'] * ((t[1:] - t[:-1]).abs().mean() + (t[:, 1:] - t[:, :-1]).abs().mean())
        return total

    # ---------------------------------------------------------------- loop
    def run(self, iters=100, lr=0.05, spp=16, max_depth=3, sss=None, log_every=10, out_dir: Path | None = None,
            callback=None, seed_per_iter=True, lr_direct=None, lr_final=1.0, targets_per_iter=None) -> FitResult:
        """lr_final < 1: cosine decay of every learning rate to lr_final x its start value. Use it for texture fits:
        Monte Carlo gradients are noisy and with a constant rate Adam leaves each texel jittering by about one step
        (texture MAE ~ lr). Default 1.0 = constant rate (fast for a handful of scalar parameters).
        targets_per_iter = K < number of targets: each iteration renders only K targets, taken in turn from a shuffled
        order so every target is used equally often (same expected gradient, noisier; a fit target costs ~1-3 s
        regardless of its sample count at low spp, so this cuts the iteration time almost in proportion)."""
        groups = [dict(params=[rp.latent for rp in self.reparams.values()], lr=lr)]
        if self.direct:
            groups.append(dict(params=[t for _, t in self.direct], lr=lr_direct or lr))
        opt_adam = torch.optim.Adam([g for g in groups if g['params']])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt_adam, lambda i: lr_final + (1 - lr_final) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / max(iters, 1))))
        res = FitResult()
        t0 = time.time()
        import random
        rng, queue = random.Random(1234), []
        n_t = len(self.targets)
        for it in range(iters):
            opt_adam.zero_grad(set_to_none=True)
            self._push()
            ropt = integrator.RenderOptions(spp=spp, max_depth=max_depth, batch_spp=min(spp, 16), chunk_spp=min(spp, 8),
                                            sss=sss, seed=it if seed_per_iter else 0)
            total = 0.0
            if targets_per_iter and targets_per_iter < n_t:
                while len(queue) < targets_per_iter:
                    perm = list(range(n_t))
                    rng.shuffle(perm)
                    queue += perm
                chosen, queue = queue[:targets_per_iter], queue[targets_per_iter:]
            else:
                chosen = range(n_t)
            for k in chosen:
                (view, target, mask), setup, wgt = self.targets[k], self.setups[k], self.weights[k]
                if setup is not None:
                    setup()
                img, _ = self.R.render(view, ropt)
                loss, gimg = self.loss_and_grad(img, target, mask, wgt)
                self.R.backward(view, ropt, gimg)
                total += float(loss)
            reg = self.regularisers()
            if reg.requires_grad:
                reg.backward()
            self._pull()
            bad = sanitize_grads(self.parameters())
            opt_adam.step()
            sched.step()
            with torch.no_grad():
                for name, t in self.direct:
                    if name.startswith('tex:'):
                        t.clamp_(0, 1)
            res.history.append(dict(iter=it, loss=total / len(chosen), nonfinite_grads=bad))
            if callback:
                callback(it, res)
            if log_every and (it % log_every == 0 or it == iters - 1):
                print(f'iter {it:4d} loss {total / len(chosen):.5f} {self._short()}', flush=True)
        self._push()
        res.params = self.values()
        res.seconds = time.time() - t0
        if out_dir:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / 'fit.json').write_text(json.dumps(dict(history=res.history, params=res.params, seconds=res.seconds), indent=1))
        return res

    def _short(self):
        parts = []
        for name, rp in self.reparams.items():
            v = rp.value().detach().flatten()
            parts.append(f'{name}=' + ','.join(f'{x:.3f}' for x in v[:6].tolist()))
        return ' '.join(parts)
