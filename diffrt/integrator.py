"""Wavefront path tracer: LightRT (HIP) visibility, torch autograd shading.

`Renderer.render` produces a linear RGB image (and alpha) for a `camera.View`. Every bounce
is one batched trace over all paths (dead paths are masked, never compacted, so there are no
host synchronisations in the loop); emitters are sampled by next-event estimation (environment
and emissive triangles, both MIS-weighted against BSDF sampling). Random numbers come from a
torch.Generator seeded per (seed, sample) so a second pass with the same arguments replays
identical paths; `Renderer.backward` uses that to back-propagate an adjoint image through the
throughput in sample chunks (path-replay style, bounded memory). Visibility (hit positions as
barycentrics, shadow rays, sampling pdfs) is detached; BSDF values, emission, environment
radiance, textures and the barycentric position interpolation are differentiable.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import rt, interp
from .camera import View, pixel_rays
from .lights import Environment, EmissiveTriangles
from .shading import openpbr

LUM = (0.2126, 0.7152, 0.0722)


def _mis(pdf_a, pdf_b):
    a2, b2 = pdf_a * pdf_a, pdf_b * pdf_b
    return a2 / (a2 + b2).clamp_min(1e-20)


def _m(mask):
    """bool (n,) -> float (n,1) multiplier."""
    return mask.to(torch.float32)[:, None]


@dataclass
class RenderOptions:
    spp: int = 16
    max_depth: int = 4
    seed: int = 0
    rr_depth: int = 100           # Russian roulette disabled by default (keeps replay simple)
    chunk_spp: int = 8            # samples per autograd chunk in backward()
    batch_spp: int = 16           # samples traced per wavefront (memory ~ pixels × batch_spp)
    tmax: float = 1e30
    sss: object = None            # optional subsurface model (shading/sss.py), None = diffuse mix
    sss_exits: int = 1            # exit samples per subsurface event (NEE at each; variance reduction)
    film_transparent: bool = True  # camera rays that miss see black (premultiplied alpha), as Cycles' transparent film
    sss_two_sided: bool = True    # back-face SSS entries scatter to exits on their own side (open meshes, as Cycles)
    adjoint_seed_offset: int = 7_777_777   # backward() replays with decorrelated samples (unbiased ∂E[loss])


class Renderer:
    def __init__(self, scene, engine: rt.Engine, materials: openpbr.MaterialSet, env: Environment | None,
                 device='cuda', use_torch_stream=True):
        self.vertex_hook = None       # optional callable(depth, surface points, hit, throughput, rays) in trace_paths
        self.scene = scene            # scene_usd.SceneTensors (on device)
        self.engine = engine
        self.mats = materials
        self.env = env
        self.device = device
        self.rt_scene = rt.Scene.from_mesh(engine, scene.verts, scene.faces)
        if use_torch_stream:
            engine.use_torch_stream()
        self.lum = torch.tensor(LUM, device=device)
        self.refresh_lights()

    def refresh_lights(self):
        """Rebuild the emissive-triangle sampler from the current material emission values."""
        em_ids = self.mats.emissive_material_ids()
        self.light_of_prim = torch.full((self.scene.ntris,), -1, dtype=torch.long, device=self.device)
        self.lights = None
        if len(em_ids):
            sel = torch.isin(self.scene.mat_id, em_ids)
            idx = torch.nonzero(sel).squeeze(-1)
            if len(idx):
                em = (self.mats.params['emission_color'] * self.mats.params['emission_luminance'])[self.scene.mat_id[idx]]
                self.lights = EmissiveTriangles(self.scene.tri_verts()[idx], em)
                self.light_of_prim[idx] = torch.arange(len(idx), device=self.device)

    def refit(self):
        """After vertex changes: refit the device BVH (topology fixed) and the light sampler."""
        self.rt_scene.refit(self.scene.tri_verts().detach().reshape(-1, 9).contiguous())
        self.refresh_lights()

    # ------------------------------------------------------------------ random numbers
    def _gen(self, seed, sample):
        g = torch.Generator(device=self.device)
        g.manual_seed((seed * 1_000_003 + sample * 7919) & 0x7FFFFFFF)
        return g

    def _rand(self, g, n, k):
        return torch.rand((n, k), generator=g, device=self.device)

    def _strat_rand(self, g, n, dims):
        """Latin-hypercube uniforms across the k samples of each pixel in the current wavefront (rows s*npix+i):
        r = (perm_{i,d}(s) + u) / k with an independent random permutation of the k strata per pixel and dimension.
        Rows stay marginally uniform (unbiased); each dimension is evenly covered, and pairings across dimensions are
        random. (A shared shift per sample, (s + shift_{i,d}) % k, put a pixel's samples on one diagonal line in 2-D:
        area-light / pixel-jitter estimates then had ~10x the iid variance.)"""
        npix, k = getattr(self, '_wave', (n, 1))
        u = self._rand(g, n, dims)
        if k <= 1 or n != npix * k:
            return u
        perm = torch.argsort(torch.rand((k, npix, dims), generator=g, device=self.device), dim=0)
        return (perm.reshape(n, dims).to(u.dtype) + u) / k

    # ------------------------------------------------------------------ one wavefront
    def sample_paths(self, view: View, opt: RenderOptions, sample: int, k: int = 1):
        """Radiance (k·n,3) and alpha (k·n,) for samples [sample, sample+k) of every pixel (one wavefront)."""
        g = self._gen(opt.seed, sample)
        npix = view.hw[0] * view.hw[1]
        n = npix * k
        self._wave = (npix, k)
        jitter = self._strat_rand(g, n, 2)
        o, d = self._rays_k(view, jitter, k)
        rays = rt.make_rays(o, d, 0.0, opt.tmax)
        return self.trace_paths(rays, g, opt)

    def trace_paths(self, rays: torch.Tensor, g: torch.Generator, opt: RenderOptions):
        """Radiance (n,3) and primary-hit mask (n,) for paths starting with the given (n,8) rays."""
        n = rays.shape[0]
        L = torch.zeros((n, 3), device=self.device)
        beta = torch.ones((n, 3), device=self.device)
        alive = torch.ones(n, dtype=torch.bool, device=self.device)
        pdf_prev = torch.zeros(n, device=self.device)   # BSDF pdf of the ray that produced this hit
        alpha = None
        sc = self.scene
        for depth in range(opt.max_depth + 1):
            hits = self.rt_scene.trace(rays)
            sp = interp.surface_points(hits, rays[:, 4:7], sc.verts, sc.faces, sc.normals, sc.uvs, sc.mat_id, rays[:, 0:3])
            hit = sp.valid & alive
            if depth == 0:
                alpha = hit.float()
            # --- escaped rays see the environment (MIS against environment NEE for bounce rays)
            if self.env is not None:
                miss = alive & ~sp.valid
                if depth == 0 and opt.film_transparent:
                    miss = miss & False
                dm = rays[:, 4:7]
                Le = self.env.radiance(dm)
                w = torch.ones(n, device=self.device) if depth == 0 else _mis(pdf_prev, self.env.pdf(dm))
                L = L + _m(miss) * beta * Le * w[:, None]
            if depth == opt.max_depth and not (self.lights is not None or self.mats.has_emission):
                break
            P, Ng, Ns, uv, wo, mid = sp.P, sp.Ng, sp.Ns, sp.uv, sp.wo, sp.mat_id
            params = self.mats.gather(mid, uv)
            nv = (Ns * wo).sum(-1).clamp_min(1e-4)
            lb = openpbr.lobes(params, nv, sss_separate=opt.sss is not None)
            # --- emission at the hit
            if self.mats.has_emission:
                if depth == 0 or self.lights is None:
                    w = torch.ones(n, device=self.device)
                else:
                    li = self.light_of_prim[sp.prim.clamp_min(0)]
                    pl = self.lights.pdf_for_hit(li.clamp_min(0), rays[:, 0:3], P.detach(), rays[:, 4:7])
                    w = torch.where(li >= 0, _mis(pdf_prev, pl), torch.ones(n, device=self.device))
                L = L + _m(hit) * beta * lb.emission * w[:, None]
            if depth == opt.max_depth:
                break
            if self.vertex_hook is not None and depth >= 1:
                self.vertex_hook(depth, sp, hit, beta, rays)       # edges.SecondaryEdgeSampler collects bounce vertices
            # --- next-event estimation at the surface point
            L = self._nee(L, hit, beta, P, Ng, Ns, wo, lb, g, opt)
            # --- subsurface lobe: teleport a subset of the paths to a diffusion exit point
            if opt.sss is not None:
                sw = lb.sss_weight.detach()
                lumA = (params['subsurface_color'].detach() * params['base_weight'].detach() * self.lum).sum(-1).clamp(0, 1)
                lum_surf = (lb.diff_albedo.detach() * self.lum).sum(-1) + lb.spec_w.detach() * 0.1 + lb.coat_w.detach() * 0.1
                p_sss = (sw * lumA / (sw * lumA + lum_surf + 1e-6)).clamp(0, 0.95)
                r = self._strat_rand(g, n, 5)
                act = hit & (sw > 0)                      # subsurface NEE on every SSS hit (deterministic split)
                go = act & (r[:, 0] < p_sss)              # path continues from the exit with probability p_sss
                entry = 1 - (lb.spec_w > 0) * openpbr.spec_albedo(lb.f0, torch.sqrt(lb.alpha), nv)
                base_scale = lb.sss_weight[:, None] * entry[:, None]
                lb_exit = openpbr.lambert_where(lb, act)
                nx = max(1, int(opt.sss_exits))
                if hasattr(opt.sss, 'entry_backfacing'):
                    opt.sss.entry_backfacing = (sp.Nraw * sp.Ns).sum(-1) < 0 if opt.sss_two_sided else None
                for j in range(nx):
                    rj = r[:, 1:5] if j == 0 else self._rand(g, n, 4)
                    X, Nx, wgt, okx = opt.sss.teleport(self, P, Ng, Ns, mid, params, rj, g, act, wo=wo)
                    Gx = getattr(opt.sss, 'last_geometric_normal', None)
                    Gx = Nx if Gx is None else Gx
                    tele = act & okx
                    bj = beta * torch.where(tele[:, None], base_scale * wgt, torch.zeros_like(wgt))
                    L = self._nee(L, tele, bj / nx, X, Gx, Nx, Nx, lb_exit, g, opt)
                p_go = p_sss.clamp(1e-3, 1 - 1e-3)[:, None]
                beta = torch.where(go[:, None], bj / p_go, torch.where(act[:, None], beta / (1 - p_go), beta))
                P = torch.where(go[:, None], X, P)
                Ng = torch.where(go[:, None], Gx, Ng)
                Ns = torch.where(go[:, None], Nx, Ns)
                lb = openpbr.lambert_where(lb, go)
            # --- continue the path with a BSDF sample
            r = self._rand(g, n, 3)
            wi, f, pdf_b, okb = openpbr.sample_bsdf(lb, Ns, wo, r)
            cos = (Ns * wi).sum(-1).clamp_min(0)
            okb = okb & ((Ng * wi).sum(-1) > 0) & hit
            new_beta = beta * f * (cos / pdf_b.clamp_min(1e-12))[:, None]
            if depth >= opt.rr_depth:
                q = new_beta.detach().max(-1).values.clamp(0.05, 1.0)
                keep = self._rand(g, n, 1)[:, 0] < q
                new_beta = new_beta / q[:, None]
                okb = okb & keep
            alive = okb
            beta = torch.where(okb[:, None], new_beta, torch.zeros_like(new_beta))
            pdf_prev = pdf_b
            rays = rt.make_rays(interp.offset_ray_origin(P, Ng, wi), wi, 0.0, opt.tmax)
            rays[:, 7] = torch.where(okb, rays[:, 7], torch.zeros_like(rays[:, 7]))   # dead paths trace nothing
        return L, alpha

    def _nee(self, L, active, beta, P, Ng, Ns, wo, lb, g, opt):
        """Next-event estimation (environment + emissive triangles) for shading points P with lobes lb."""
        n = P.shape[0]
        if self.env is not None:
            r = self._strat_rand(g, n, 2)
            wi, pdf_l = self.env.sample(r)
            cos = (Ns * wi).sum(-1)
            ok = active & (cos > 0) & (pdf_l > 0) & ((Ng * wi).sum(-1) > 0)
            sh = rt.make_rays(interp.offset_ray_origin(P, Ng, wi), wi, 0.0, opt.tmax)
            sh[:, 7] = torch.where(ok, sh[:, 7], torch.zeros_like(sh[:, 7]))
            vis = ok & ~self.rt_scene.occluded(sh)
            f, pdf_b = openpbr.eval_bsdf(lb, Ns, wo, wi)
            Le = self.env.radiance(wi)
            w = _mis(pdf_l, pdf_b)
            L = L + _m(vis) * beta * f * Le * (cos.clamp_min(0) * w / pdf_l.clamp_min(1e-12))[:, None]
        if self.lights is not None:
            r = self._strat_rand(g, n, 3)
            # directions are held fixed (solid-angle measure, like every other sample): a moving shading point changes
            # what it sees only at boundaries (light / occluder edges), handled by edges.SecondaryEdgeSampler
            wi, dist, Le, pdf_l, okl = self.lights.sample(P.detach(), r)
            cos = (Ns * wi).sum(-1)
            ok = active & okl & (cos > 0) & (pdf_l > 0) & ((Ng * wi).sum(-1) > 0)
            o_sh = interp.offset_ray_origin(P, Ng, wi.detach())
            sh = rt.make_rays(o_sh, wi.detach(), 0.0, 1.0)
            # length to the emitter plane from the OFFSET origin (the origin shift s along Ng shortens the ray by
            # ~s/cos_light): measuring from P let grazing shadow rays reach the emitter itself and count as blocked,
            # which blacked out close area lights at grazing incidence
            Xl, nl = self.lights.last_point.detach(), self.lights.last_normal
            den = (wi.detach() * nl).sum(-1)
            den = torch.where(den.abs() > 1e-8, den, torch.full_like(den, 1e-8))
            d_sh = ((Xl - o_sh) * nl).sum(-1) / den
            sh[:, 7] = torch.where(ok, (d_sh * (1 - 1e-4)).clamp_min(1e-6), torch.zeros_like(d_sh))
            vis = ok & ~self.rt_scene.occluded(sh)
            f, pdf_b = openpbr.eval_bsdf(lb, Ns, wo, wi)
            w = _mis(pdf_l.detach(), pdf_b)
            L = L + _m(vis) * beta * f * Le * (cos.clamp_min(0) * w / pdf_l.clamp_min(1e-12))[:, None]
        return L

    def _rays_k(self, view, jitter, k):
        """Camera rays for k samples per pixel (pixel-major repeat: sample s of pixel i at s*npix+i)."""
        npix = view.hw[0] * view.hw[1]
        o, d = [], []
        for s in range(k):
            oi, di = pixel_rays(view.camera, view.hw, jitter[s * npix:(s + 1) * npix], self.device)
            o.append(oi)
            d.append(di)
        return torch.cat(o), torch.cat(d)

    def _reduce(self, L, k, npix):
        return L.view(k, npix, -1).sum(0) if L.dim() == 2 else L.view(k, npix).sum(0)

    # ------------------------------------------------------------------ images
    @torch.no_grad()
    def render(self, view: View, opt: RenderOptions):
        """Linear RGB (H,W,3) and alpha (H,W) averaged over opt.spp samples (no autograd)."""
        npix = view.hw[0] * view.hw[1]
        acc = torch.zeros((npix, 3), device=self.device)
        a = torch.zeros(npix, device=self.device)
        for s in range(0, opt.spp, opt.batch_spp):
            k = min(opt.batch_spp, opt.spp - s)
            L, alpha = self.sample_paths(view, opt, s, k)
            acc += self._reduce(L, k, npix)
            a += self._reduce(alpha, k, npix)
        return (acc / opt.spp).view(*view.hw, 3), (a / opt.spp).view(*view.hw)

    def render_grad(self, view: View, opt: RenderOptions, samples=None):
        """Differentiable render over the given sample indices (default all). Memory grows with spp."""
        samples = list(range(opt.spp) if samples is None else samples)
        npix = view.hw[0] * view.hw[1]
        acc = torch.zeros((npix, 3), device=self.device)
        for i in range(0, len(samples), opt.batch_spp):
            k = min(opt.batch_spp, len(samples) - i)
            L, _ = self.sample_paths(view, opt, samples[i], k)
            acc = acc + self._reduce(L, k, npix)
        return (acc / opt.spp).view(*view.hw, 3)

    def backward(self, view: View, opt: RenderOptions, grad_image: torch.Tensor, retain_graph=False):
        """Accumulate d(loss)/d(params) given d(loss)/d(image) (H,W,3), replaying paths in chunks.
        retain_graph=True when scene tensors (verts/normals) are themselves autograd results shared across calls."""
        # The primal image used for d(loss)/d(image) and the differentiated replay must use independent
        # samples: with the same seeds the noise of the two factors correlates and biases the gradient.
        aopt = RenderOptions(**{**opt.__dict__, 'seed': opt.seed + opt.adjoint_seed_offset})
        for start in range(0, opt.spp, opt.chunk_spp):
            img = self.render_grad(view, aopt, range(start, min(opt.spp, start + opt.chunk_spp)))
            (img * grad_image.detach()).sum().backward(retain_graph=retain_graph)
