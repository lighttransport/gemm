"""Subsurface scattering lobes for diffrt (differentiable in the OpenPBR subsurface parameters).

Both models expose `teleport(renderer, P, Ng, Ns, mat_id, params, r4, g, active)` returning exit points X,
outward shading normals Nx, a per-channel weight (n,3) and a validity mask; the integrator then shades the
exit with a white Lambert lobe (NEE + continuation). `last_geometric_normal` holds the exit's geometric normal.

BurleySSS — Christensen & Burley 2015 normalized diffusion, probe-ray exit sampling.
    l_c = subsurface_radius * subsurface_radius_scale_c * subsurface_scale; default (Cycles) d_c = l_c / (4 pi),
    measured to match Cycles BURLEY and RANDOM_WALK_SKIN shadow-edge bleed; convention='cb' uses d_c = l_c / s(A_c),
    s(A) = 1.9 - A + 3.5 (A - 0.8)^2 (12x wider).  R_c(r) = A_c (e^{-r/d} + e^{-r/3d}) / (8 pi d r).
    Probe axis = N (p .85) or a tangent (.075 each; CB15 uses .5/.25/.25, which has 4x the weight variance on
    convex skin because half the tangent probes miss), channel uniform, radius by Newton inversion of the CDF.
    All hits on the same material along the probe are candidates; each has the CB15 combined pdf over axes and
    channels. Variance reduction: the candidate is chosen with probability proportional to the luminance of its
    estimator weight R/pdf (not uniformly), and the weight is divided by that probability (unbiased).
    Sampling is detached; R(r) and A are differentiable.

RandomWalkSSS — volumetric random walk as Cycles' RANDOM_WALK_SKIN: cosine-weighted diffuse entry, isotropic
    (or Henyey-Greenstein) scattering, single-scattering albedo alpha(A) and sigma_t = 1 / (l s(A)) from the
    same Christensen-Burley inversion Cycles and lightrt use, spectral (hero-channel) MIS free-flight
    sampling with channel probabilities proportional to the current walk throughput, exit through the mesh
    boundary. Positions/directions are sampled with detached coefficients; the walk weight is the ratio of the
    differentiable path density to the detached sampling density (path replay), so gradients reach
    radius, radius scale, scale and colour without score-function terms.

Exit normals are the authored (smooth) vertex normals: meshes must carry outward-facing normals (USD convention).
"""
from __future__ import annotations

import math

import torch

from .. import rt, interp
from . import openpbr

LUM = (0.2126, 0.7152, 0.0722)


def burley_s(A):
    return 1.9 - A + 3.5 * (A - 0.8) ** 2


def burley_profile(r, d):
    """R(r)/A for shape parameter d (broadcast); integrates to 1 over the plane."""
    r = r.clamp_min(1e-6)
    return (torch.exp(-r / d) + torch.exp(-r / (3 * d))) / (8 * math.pi * d * r)


def burley_cdf(r, d):
    return 1 - 0.25 * torch.exp(-r / d) - 0.75 * torch.exp(-r / (3 * d))


def burley_pdf_r(r, d):
    """pdf of the radius r (2 pi r R(r)/A)."""
    return (torch.exp(-r / d) + torch.exp(-r / (3 * d))) / (4 * d)


def sample_burley_radius(u, d, iters=10):
    """Invert the Burley CDF by Newton iteration (detached). u in [0,1), d > 0."""
    u = u.clamp(1e-6, 1 - 1e-6)
    r = -3 * d * torch.log(1 - u)      # start from the wide lobe
    for _ in range(iters):
        f = burley_cdf(r, d) - u
        r = (r - f / burley_pdf_r(r, d).clamp_min(1e-12)).clamp_min(1e-7 * d)
    return r


def mean_free_path(params):
    """Per-hit (n,3) multiple-scattering albedo A and diffuse mean free path l (OpenPBR inputs)."""
    A = (params['subsurface_color'] * params['base_weight']).clamp(0, 1)   # base_weight scales the whole base layer
    radius = params['subsurface_radius'] * params['subsurface_scale']
    l = (radius * params['subsurface_radius_scale']).clamp_min(1e-6)
    return A, l


def _fused_available(renderer, symbol):
    """A fused native entry point is available and the scene has a device copy."""
    rs = getattr(renderer, 'rt_scene', None)
    if rs is None or getattr(rs, 'gpu', None) is None:
        return False
    return getattr(rt.lib(), symbol, None) is not None


def _outward(sp):
    """Authored (unflipped) exit normal and the geometric normal oriented like it."""
    N = sp.Nraw.detach()
    G = sp.Ng.detach() * torch.where((sp.Ng * sp.Nraw).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    return N, G


class BurleySSS:
    """Probe-ray Burley BSSRDF. max_hits probe intersections per probe (sequential re-tracing)."""

    def __init__(self, max_hits=4, rmax_scale=16.0, weight_clamp=1e3, debug=False, weighted_pick=True,
                 p_axis=(0.85, 0.075, 0.075), convention='cycles', grad_floor=0.1, fused=True):
        """convention 'cycles': d = radius * 0.25/pi (Cycles bssrdf_setup_radius for BURLEY; matches Cycles BURLEY
        and RANDOM_WALK_SKIN bleed profiles); 'cb': d = l / s(A) (Christensen-Burley diffuse mean free path)."""
        self.convention = convention
        self.p_axis = tuple(float(x) for x in p_axis)
        self.max_hits = max_hits
        self.rmax_scale = rmax_scale
        self.weight_clamp = weight_clamp
        self.debug = debug
        self.weighted_pick = weighted_pick
        self.stats = []
        self.fused = fused
        self.last_geometric_normal = None
        self.grad_floor = grad_floor     # >0: no gradient through the entry-exit distance below grad_floor x d (value unchanged)
        self.entry_backfacing = None     # (n,) bool, set by the integrator: entry seen from behind its authored normal

    def shape(self, params):
        """Per-hit (n,3) albedo A and Burley shape d."""
        A, l = mean_free_path(params)
        if self.convention == 'cycles':
            return A, l * (0.25 / math.pi)
        return A, l / burley_s(A).clamp_min(1e-3)

    def teleport(self, renderer, P, Ng, Ns, mat_id, params, r4, g, active=None, wo=None):
        dev = P.device
        n = P.shape[0]
        A, d = self.shape(params)
        dd = d.detach()
        ar = torch.arange(n, device=dev)
        # the sampling frame is a sampling device: the pdf is a function of the sampled variates, so letting it depend on
        # the normal made the pdf (~1/r^2 in the projected radius) a heavy-tailed function of the vertices
        Ngf = Ng.detach()
        t, b = openpbr.build_frame(Ngf)
        frame = torch.stack([Ngf, t, b], 1)                 # (n, 3 axes, 3)
        pa = self.p_axis
        axis = torch.where(r4[:, 0] < pa[0], 0, torch.where(r4[:, 0] < pa[0] + pa[1], 1, 2))
        ch = (r4[:, 1] * 3).long().clamp(0, 2)
        dch = dd.gather(1, ch[:, None]).squeeze(1)
        rmax = self.rmax_scale * dd.max(1).values
        rad = sample_burley_radius(r4[:, 2], dch).clamp_max(rmax * 0.999)
        phi = 2 * math.pi * r4[:, 3]
        ax, u, v = frame[ar, axis], frame[ar, (axis + 1) % 3], frame[ar, (axis + 2) % 3]
        h = torch.sqrt((rmax * rmax - rad * rad).clamp_min(0))
        start = P + rad[:, None] * (torch.cos(phi)[:, None] * u + torch.sin(phi)[:, None] * v) + h[:, None] * ax
        dirn = -ax
        cand_X, cand_N, cand_G, cand_ok = [], [], [], []
        remaining = 2 * h if active is None else torch.where(active, 2 * h, torch.zeros_like(h))
        can_fuse = (not torch.is_grad_enabled()) or not (renderer.scene.verts.requires_grad or P.requires_grad)
        fused = self.fused and can_fuse and _fused_available(renderer, 'diffrt_burley_probe_device')
        if fused:
            # forward path: run the max_hits sequential probe traces in one kernel; the candidate pdf/weight/pick stays
            # in torch (detached here, so no autograd is needed)
            oh, ook = renderer.rt_scene.burley_probe(
                start.detach().contiguous(), dirn.detach().contiguous(), remaining.detach().contiguous(),
                mat_id.to(torch.int32).contiguous(), renderer.scene.mat_id.to(torch.int32).contiguous(),
                None if active is None else active.to(torch.uint8).contiguous(), self.max_hits)
            for j in range(self.max_hits):
                sp = interp.surface_points(oh[:, j], dirn, renderer.scene.verts.detach(), renderer.scene.faces,
                                           renderer.scene.normals, renderer.scene.uvs, renderer.scene.mat_id)
                N_out, G_out = _outward(sp)
                cand_X.append(sp.P)
                cand_N.append(N_out)
                cand_G.append(G_out)
                cand_ok.append(ook[:, j].bool())
        else:
            org = start
            for _ in range(self.max_hits):
                rays = rt.make_rays(org.detach(), dirn, 0.0, 1.0)
                rays[:, 7] = remaining.clamp_min(0)
                hits = renderer.rt_scene.trace(rays)
                sp = interp.surface_points(hits, dirn, renderer.scene.verts, renderer.scene.faces,
                                           renderer.scene.normals, renderer.scene.uvs, renderer.scene.mat_id)
                ok = sp.valid & (sp.mat_id == mat_id) & (remaining > 0)
                N_out, G_out = _outward(sp)
                Xc = sp.P
                if sp.P.requires_grad or org.requires_grad:
                    # the exit point is the re-intersection of the probe ray with the moving triangle, and the probe starts
                    # at the (differentiable) entry point: |X - P| then changes only through the local shape between them
                    # (strain x r), not through the displacement of the entry point itself
                    tri = renderer.scene.verts[renderer.scene.faces[sp.prim.clamp_min(0)]]
                    _, um, vm, okm = interp.moller_trumbore(org, dirn, tri)
                    bw = interp.bary(torch.where(okm, um, um.detach()), torch.where(okm, vm, vm.detach()))
                    Xc = (bw[..., None] * tri).sum(1)
                    # the exit normals at that (moving) point: interpolated authored normal and the moving triangle's normal,
                    # oriented like it (they were detached: the cosine at the exit never saw the surface move)
                    N_out = (bw[..., None] * renderer.scene.normals[sp.prim.clamp_min(0)]).sum(1)
                    N_out = N_out / N_out.norm(dim=-1, keepdim=True).clamp_min(1e-20)
                    G_out = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
                    G_out = G_out / G_out.norm(dim=-1, keepdim=True).clamp_min(1e-20)
                    G_out = G_out * torch.where((G_out * N_out).sum(-1, keepdim=True) < 0, -1.0, 1.0)
                cand_X.append(Xc)
                cand_N.append(N_out)
                cand_G.append(G_out)
                cand_ok.append(ok)
                step = sp.t + 1e-4 * (1 + sp.P.detach().abs().max(-1).values)
                org = org + step[:, None] * dirn
                remaining = remaining - step
        X = torch.stack(cand_X, 1)                            # (n,k,3)
        Nx = torch.stack(cand_N, 1)
        Gx = torch.stack(cand_G, 1)
        if self.entry_backfacing is not None and self.entry_backfacing.shape[0] == n:
            # entered from behind (open meshes: e.g. the inside of a neck cut): exits face the same side as the entry,
            # as Cycles shades them (two-sided), instead of the authored outside
            s_ = torch.where(self.entry_backfacing, -1.0, 1.0)[:, None, None]
            Nx, Gx = Nx * s_, Gx * s_
        okk = torch.stack(cand_ok, 1)                         # (n,k)
        k = okk.shape[1]
        valid = okk.any(1)
        # per-candidate CB15 combined pdf (axes x channels) and estimator weight R/pdf (n,k,3)
        dvec = X.detach() - P.detach()[:, None]
        pdf = torch.zeros(okk.shape, device=dev)
        p_axis = self.p_axis
        for a in range(3):
            axv = frame[:, a][:, None]
            proj = dvec - (dvec * axv).sum(-1, keepdim=True) * axv
            rp = proj.norm(dim=-1).clamp_min(1e-6)
            cosx = (Gx * axv).sum(-1).abs()      # disk -> area density uses the hit's GEOMETRIC normal (Cycles hit_Ng);
            #   the smooth shading normal adds spurious tangent-axis pdf on smooth-shaded meshes (head: -3 % red)
            pdf_r = (burley_pdf_r(rp[..., None], dd[:, None]) / (2 * math.pi * rp[..., None])).mean(-1)
            pdf = pdf + p_axis[a] * cosx * pdf_r
        pdf = pdf.clamp_min(1e-12)
        # differentiable in P AND X: both move with the surface, so a rigid motion leaves |X - P| (and the weight)
        # unchanged and a deformation changes it by strain x r. With X detached the derivative of the profile
        # (~1/r^2 near the entry point) multiplied the full displacement of P: heavy-tailed, 100x the true gradient.
        rdist = (X - P[:, None]).norm(dim=-1).clamp_min(1e-6)
        rr = rdist[..., None]
        if self.grad_floor > 0:
            # d R / d r ~ R (1/d + 1/r): the nearest exit points carry a heavy-tailed geometry gradient. Their distance keeps
            # its value but no gradient (the clamp passes none below the floor): a bias of at most their share of the samples
            rflo = rr.detach().clamp_min(self.grad_floor * d.detach()[:, None])
            rr = rr.detach() + (torch.maximum(rr, rflo) - torch.maximum(rr, rflo).detach())
        Rk = A[:, None] * burley_profile(rr, d[:, None])                      # (n,k,3) differentiable in A, d
        wk = Rk / pdf[..., None]
        lum = torch.tensor(LUM, device=dev)
        if self.weighted_pick:
            score = (wk.detach() * lum).sum(-1).clamp_min(0) * okk
        else:
            score = okk.float()
        tot = score.sum(1)
        cdf = torch.stack([score[:, :i + 1].sum(1) for i in range(k)], 1)
        u_pick = torch.rand(n, generator=g, device=dev) * tot
        pick = ((cdf <= u_pick[:, None]) & True).sum(1).clamp_max(k - 1)
        p_pick = (score[ar, pick] / tot.clamp_min(1e-20)).clamp_min(1e-12)
        weight = wk[ar, pick] / p_pick[:, None]
        valid = valid & okk[ar, pick] & (tot > 0)
        weight = torch.where(valid[:, None], weight, torch.zeros_like(weight))
        self.last_geometric_normal = Gx[ar, pick]
        if self.debug:
            w = weight.detach().max(-1).values
            self.stats.append(dict(n=n, valid=valid.float().mean().item(),
                                   clipped=(w > self.weight_clamp).float().mean().item(),
                                   mean_w=w.clamp_max(self.weight_clamp).mean().item(),
                                   count_hist=torch.bincount(okk.sum(1), minlength=self.max_hits + 1).tolist()))
        return X[ar, pick].detach(), Nx[ar, pick], weight.clamp_max(self.weight_clamp), valid


def random_walk_coefficients(A, l, g=0.0):
    """Christensen-Burley mapping (lightrt common/sss.hh): A, mean free path l -> sigma_t, single-scattering alpha.
    Reproduces A exactly for a half-space with diffuse entry (checked against an independent simulation)."""
    A = A.clamp(0, 0.999)
    alpha = 1 - torch.exp(A * (-5.09406 + A * (2.61188 - A * 4.31805)))
    s = burley_s(A)
    if g != 0.0:
        s = s * (1 - g)
    sigma_t = 1.0 / (l * s).clamp_min(1e-12)
    return sigma_t, alpha


def van_de_hulst_alpha(A, g=0.0):
    """Cycles (d'Eon, Hitchhiker's Guide eq. 53.7): multiple-scattering albedo -> single-scattering albedo."""
    s = 4.09712 + 4.20863 * A - torch.sqrt((9.59217 + 41.6808 * A + 17.7126 * A * A).clamp_min(0))
    s2 = s * s
    return ((1 - s2) / (1 - g * s2)).clamp(0, 0.999999)


def dipole_rd(alpha_p, fourthird_a):
    s = torch.sqrt((3 * (1 - alpha_p)).clamp_min(0))
    return 0.5 * alpha_p * (1 + torch.exp(-fourthird_a * s)) * torch.exp(-s)


def dipole_alpha_prime(A, ior=1.4):
    """Cycles bssrdf_dipole_compute_alpha_prime (12-step bisection) plus one differentiable Newton step,
    so d(alpha')/dA = 1 / Rd'(alpha') flows by implicit differentiation."""
    inv_eta = 1.0 / ior
    f_dr = inv_eta * (-1.440 * inv_eta + 0.710) + 0.668 + 0.0636 * ior
    fa = (4.0 / 3.0) * (1 + f_dr) / (1 - f_dr)
    Ad = A.detach()
    x0, x1 = torch.zeros_like(Ad), torch.ones_like(Ad)
    for _ in range(12):
        xm = 0.5 * (x0 + x1)
        lo = dipole_rd(xm, fa) < Ad
        x0, x1 = torch.where(lo, xm, x0), torch.where(lo, x1, xm)
    xm = 0.5 * (x0 + x1)
    with torch.enable_grad():
        xr = xm.clone().requires_grad_(True)
        d = torch.autograd.grad(dipole_rd(xr, fa).sum(), xr)[0]
    a_p = xm - (dipole_rd(xm, fa) - A) / d.clamp_min(1e-6)
    a_p = torch.where(Ad < 1e-4, torch.zeros_like(a_p), torch.where(Ad >= 0.995, torch.full_like(a_p, 0.999999), a_p))
    return a_p


def cycles_walk_coefficients(A, l, skin=True, ior=1.4, g=0.0):
    """Cycles RANDOM_WALK / RANDOM_WALK_SKIN: sigma_t = 1/radius (skin: radius *= sqrt(3(1-alpha'))), van de Hulst alpha."""
    A = A.clamp(0, 0.999)
    if skin:
        l = l * torch.sqrt((3 * (1 - dipole_alpha_prime(A, ior))).clamp_min(1e-8))
    sigma_t = 1.0 / l.clamp_min(1e-16) / (1 - g)
    return sigma_t, van_de_hulst_alpha(A, g)


def sample_hg(wi, g, r):
    """Henyey-Greenstein direction around wi (g=0 -> uniform sphere)."""
    if g == 0.0:
        z = 1 - 2 * r[:, 0]
        cos_t = z
    else:
        sq = (1 - g * g) / (1 - g + 2 * g * r[:, 0])
        cos_t = (1 + g * g - sq * sq) / (2 * g)
    sin_t = torch.sqrt((1 - cos_t * cos_t).clamp_min(0))
    phi = 2 * math.pi * r[:, 1]
    t, b = openpbr.build_frame(wi)
    return sin_t[:, None] * (torch.cos(phi)[:, None] * t + torch.sin(phi)[:, None] * b) + cos_t[:, None] * wi


class RandomWalkSSS:
    """Differentiable volumetric random walk (path replay with detached sampling).

    mode 'cycles_skin' (default) follows Cycles RANDOM_WALK_SKIN: dipole-adjusted radius, van de Hulst albedo,
    entry 50 % cosine-diffuse / 50 % GGX refraction with roughness 1 and the subsurface IOR.
    mode 'cycles' follows RANDOM_WALK: unadjusted radius, refractive entry with the material roughness.
    mode 'cb' is the Christensen-Burley mapping with diffuse entry (exact for a half-space).
    """

    def __init__(self, max_steps=256, anisotropy=0.0, check_every=16, weight_clamp=1e3, mode='cycles_skin', ior=1.4,
                 fused=True):
        self.max_steps = max_steps
        self.g = anisotropy
        self.check_every = check_every
        self.weight_clamp = weight_clamp
        self.mode = mode
        self.ior = ior
        self.fused = fused
        self.last_geometric_normal = None
        self.last_steps = 0

    def coefficients(self, params):
        A, l = mean_free_path(params)
        if self.mode == 'cb':
            return random_walk_coefficients(A, l, self.g)
        return cycles_walk_coefficients(A, l, skin=self.mode == 'cycles_skin', ior=self.ior, g=self.g)

    def entry_direction(self, Ng, wo, params, r):
        tt, bb = openpbr.build_frame(Ng)
        diffuse = -to_world(openpbr.sample_cosine(r[:, 1:3]), Ng, tt, bb)
        if self.mode == 'cb' or wo is None:
            return diffuse
        if self.mode == 'cycles_skin':
            alpha = torch.ones_like(r[:, 0])
            use_diffuse = r[:, 0] < 0.5
        else:
            alpha = (params['specular_roughness'].detach().squeeze(-1) ** 2).clamp_min(1e-4)
            use_diffuse = torch.zeros_like(r[:, 0], dtype=torch.bool)
        wo_l = openpbr.to_local(wo, Ng, tt, bb)
        wo_l = torch.stack([wo_l[:, 0], wo_l[:, 1], wo_l[:, 2].clamp_min(1e-4)], -1)
        H = openpbr.to_world(openpbr.sample_ggx_vndf(wo_l, alpha, r[:, 1:3]), Ng, tt, bb)
        eta = 1.0 / self.ior
        c = (wo * H).sum(-1, keepdim=True)
        k = 1 - eta * eta * (1 - c * c)
        refr = -eta * wo + (eta * c - torch.sqrt(k.clamp_min(0))) * H
        refr = refr / refr.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        bad = (k.squeeze(-1) <= 0) | ((refr * Ng).sum(-1) >= 0)
        return torch.where((use_diffuse | bad)[:, None], diffuse, refr)

    def _fuse_ok(self, renderer):
        """Fused walk is available and enabled (native symbol + device scene)."""
        if not self.fused:
            return False
        rs = getattr(renderer, 'rt_scene', None)
        if rs is None or getattr(rs, 'gpu', None) is None:
            return False
        return getattr(rt.lib(), 'diffrt_sss_walk_device', None) is not None

    def _teleport_fused(self, renderer, P, Ng, mat_id, params, r4, g, active, wo):
        """Fused forward random walk (no autograd): the whole per-walk loop runs on-device, so there is one host
        sync per batch instead of one per step. Positions/dirs are detached; the exit point/normals come from the
        kernel's last-step hit via interp.surface_points."""
        sc = renderer.scene
        dev = P.device
        sigma_t, alpha = self.coefficients(params)
        wdir = self.entry_direction(Ng.detach(), None if wo is None else wo.detach(), params, r4)
        pos = (P.detach() - 1e-5 * (1 + P.detach().abs().max(-1, keepdim=True).values) * Ng.detach()).contiguous()
        wm = mat_id.to(torch.int32).contiguous()
        tm = sc.mat_id.to(torch.int32).contiguous()
        act = None if active is None else active.to(torch.uint8).contiguous()
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g, device=dev, dtype=torch.int64).item())
        logw, exited, hits, rays, _, _ = renderer.rt_scene.sss_walk_forward(
            pos, wdir, sigma_t.detach().contiguous(), alpha.detach().contiguous(), wm, tm, act,
            self.max_steps, float(self.g), seed)
        valid = exited.bool()
        # inactive/short walks leave the scratch uninitialised: zero those hits so surface_points' gather of
        # faces[prim]/normals[prim] stays in bounds (their P/Nx are ignored, weight 0)
        hits = torch.where(valid[:, None], hits, torch.zeros_like(hits))
        sp = interp.surface_points(hits, rays[:, 4:7], sc.verts.detach(), sc.faces, sc.normals, sc.uvs, sc.mat_id)
        Nx, Gx = _outward(sp)
        weight = torch.exp(logw).clamp_max(self.weight_clamp)
        weight = torch.where(valid[:, None], weight, torch.zeros_like(weight))
        self.last_geometric_normal = Gx
        self.last_steps = self.max_steps
        return sp.P.detach(), Nx, weight, valid

    def _replay_weight(self, tts, state, sigma_t, alpha):
        """Differentiable weight replay from the fused walk's per-step (tts, state): the ray tracing stays on-device,
        this reproduces the torch loop's log-weight accumulation with sigma_t/alpha live for autograd. state: 0
        inactive, 1 scatter, 2 leave. Two passes: a detached sequential pdf pass (the hero-channel beta recurrence is
        not vectorisable), then a chunked vectorised differentiable log-weight (few graph nodes, not one per step)."""
        st_d = sigma_t.detach()
        n = sigma_t.shape[0]
        nzr = torch.nonzero((state != 0).any(dim=1), as_tuple=False)
        last = int(nzr[-1, 0]) if nzr.numel() else -1
        if last < 0:
            return torch.ones_like(sigma_t)
        S = last + 1
        # detached pass: sequential channel pdfs (beta depends only on detached sigma_t/alpha)
        beta = torch.ones_like(sigma_t)
        lps = torch.empty((S, n), dtype=sigma_t.dtype, device=sigma_t.device)
        lpe = torch.empty((S, n), dtype=sigma_t.dtype, device=sigma_t.device)
        with torch.no_grad():
            for k in range(S):
                st = state[k]
                sc = st == 1
                lv = st == 2
                tt = tts[k]
                pc = beta / beta.sum(-1, keepdim=True).clamp_min(1e-20)
                e = torch.exp(-st_d * tt[:, None])
                psc = (pc * st_d * e).sum(-1).clamp_min(1e-30)
                pex = (pc * e).sum(-1).clamp_min(1e-30)
                lps[k] = torch.log(psc)
                lpe[k] = torch.log(pex)
                beta = beta * torch.where(sc[:, None], (alpha.detach() * st_d * e) / psc[:, None],
                                          torch.where(lv[:, None], e / pex[:, None], torch.ones_like(e)))
        # chunked vectorised differentiable log-weight
        tt = tts[:S]
        logas = torch.log((alpha * sigma_t).clamp_min(1e-30))          # (n,3)
        logw = torch.zeros_like(sigma_t)
        cz = 32
        for c0 in range(0, S, cz):
            c1 = min(S, c0 + cz)
            t = tt[c0:c1]                                             # (c,n)
            base = -sigma_t[None] * t[..., None]                      # (c,n,3)
            log_sc = logas[None] + base - lps[c0:c1][..., None]
            log_ex = base - lpe[c0:c1][..., None]
            sc = (state[c0:c1] == 1)[..., None]
            lv = (state[c0:c1] == 2)[..., None]
            logw = logw + torch.where(sc, log_sc, torch.where(lv, log_ex, torch.zeros_like(log_sc))).sum(0)
        return torch.exp(logw).clamp_max(self.weight_clamp)

    def _teleport_fused_grad(self, renderer, P, Ng, mat_id, params, r4, g, active, wo):
        """Fused trace + differentiable replay: the walk runs on-device, the per-step (tts, state) drive a torch
        log-weight replay so gradients reach sigma_t/alpha (and radius/albedo) exactly as the torch loop."""
        sc = renderer.scene
        dev = P.device
        sigma_t, alpha = self.coefficients(params)
        wdir = self.entry_direction(Ng.detach(), None if wo is None else wo.detach(), params, r4)
        pos = (P.detach() - 1e-5 * (1 + P.detach().abs().max(-1, keepdim=True).values) * Ng.detach()).contiguous()
        wm = mat_id.to(torch.int32).contiguous()
        tm = sc.mat_id.to(torch.int32).contiguous()
        act = None if active is None else active.to(torch.uint8).contiguous()
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g, device=dev, dtype=torch.int64).item())
        logw_det, exited, hits, rays, tts, state = renderer.rt_scene.sss_walk_forward(
            pos, wdir, sigma_t.detach().contiguous(), alpha.detach().contiguous(), wm, tm, act,
            self.max_steps, float(self.g), seed, store_steps=True)
        weight = self._replay_weight(tts, state, sigma_t, alpha)
        valid = exited.bool()
        hits = torch.where(valid[:, None], hits, torch.zeros_like(hits))
        sp = interp.surface_points(hits, rays[:, 4:7], sc.verts.detach(), sc.faces, sc.normals, sc.uvs, sc.mat_id)
        Nx, Gx = _outward(sp)
        weight = torch.where(valid[:, None], weight, torch.zeros_like(weight))
        self.last_geometric_normal = Gx
        self.last_steps = self.max_steps
        return sp.P.detach(), Nx, weight, valid

    def teleport(self, renderer, P, Ng, Ns, mat_id, params, r4, g, active=None, wo=None):
        if self._fuse_ok(renderer):
            if torch.is_grad_enabled():
                return self._teleport_fused_grad(renderer, P, Ng, mat_id, params, r4, g, active, wo)
            return self._teleport_fused(renderer, P, Ng, mat_id, params, r4, g, active, wo)
        dev = P.device
        n = P.shape[0]
        sigma_t, alpha = self.coefficients(params)
        st_d = sigma_t.detach()
        wdir = self.entry_direction(Ng.detach(), None if wo is None else wo.detach(), params, r4)
        pos = P.detach() - 1e-5 * (1 + P.detach().abs().max(-1, keepdim=True).values) * Ng.detach()
        walking = torch.ones(n, dtype=torch.bool, device=dev) if active is None else active.clone()
        exited = torch.zeros(n, dtype=torch.bool, device=dev)
        logw = torch.zeros((n, 3), device=dev)            # differentiable log path weight (per channel)
        beta_d = torch.ones((n, 3), device=dev)          # detached throughput for hero-channel probabilities
        X = torch.zeros((n, 3), device=dev)
        Nx = torch.zeros((n, 3), device=dev)
        Gx = torch.zeros((n, 3), device=dev)
        sc = renderer.scene
        steps = 0
        for step in range(self.max_steps):
            steps = step + 1
            # Sample the hero-channel free-flight distance first, then trace only that far. A hit within `tfree`
            # means the boundary is nearer than the next scatter (exit); no hit means scatter at tfree. This is the
            # same estimator as tracing an infinite ray and comparing `tfree` to the nearest hit, but the ray is
            # short: for a dense medium (skin mfp ~2 mm in a ~0.1 m head) the BVH never visits the nodes beyond it.
            pc = beta_d / beta_d.sum(-1, keepdim=True).clamp_min(1e-20)
            r = torch.rand((n, 4), generator=g, device=dev)
            ch = (r[:, 0:1] > pc[:, 0:1]).long() + (r[:, 0:1] > (pc[:, 0:1] + pc[:, 1:2])).long()
            stc = st_d.gather(1, ch).squeeze(1)
            tfree = -torch.log(1 - r[:, 1].clamp_max(1 - 1e-7)) / stc
            rays = rt.make_rays(pos, wdir, 0.0, 1.0)
            rays[:, 7] = torch.where(walking, tfree, torch.zeros_like(tfree))
            hits = renderer.rt_scene.trace(rays)
            sp = interp.surface_points(hits, wdir, sc.verts, sc.faces, sc.normals, sc.uvs, sc.mat_id)
            hit = sp.valid & walking
            scatter = walking & ~hit
            leave = hit
            # sampling densities (detached) and differentiable path densities
            tt_s = torch.where(scatter, tfree, sp.t)
            e_det = torch.exp(-st_d * tt_s[:, None])                       # (n,3)
            pdf_sc = (pc * st_d * e_det).sum(-1)
            pdf_ex = (pc * e_det).sum(-1)
            log_sc = torch.log((alpha * sigma_t).clamp_min(1e-30)) - sigma_t * tt_s[:, None] - torch.log(pdf_sc.clamp_min(1e-30))[:, None]
            log_ex = -sigma_t * tt_s[:, None] - torch.log(pdf_ex.clamp_min(1e-30))[:, None]
            logw = logw + torch.where(scatter[:, None], log_sc, torch.where(leave[:, None], log_ex, torch.zeros_like(log_sc)))
            with torch.no_grad():
                beta_d = beta_d * torch.where(scatter[:, None], (alpha.detach() * st_d * e_det) / pdf_sc.clamp_min(1e-30)[:, None],
                                              torch.where(leave[:, None], e_det / pdf_ex.clamp_min(1e-30)[:, None], torch.ones_like(e_det)))
            # exits: record the boundary point (must be the same material, otherwise the walk ends)
            same = sp.mat_id == mat_id
            ex_ok = leave & same
            N_out, G_out = _outward(sp)
            X = torch.where(ex_ok[:, None], sp.P.detach(), X)
            Nx = torch.where(ex_ok[:, None], N_out, Nx)
            Gx = torch.where(ex_ok[:, None], G_out, Gx)
            exited = exited | ex_ok
            # scatter: move and pick a new direction
            pos = torch.where(scatter[:, None], pos + tfree[:, None] * wdir, pos)
            wdir = torch.where(scatter[:, None], sample_hg(wdir, self.g, r[:, 2:4]), wdir)
            walking = scatter
            if (step + 1) % self.check_every == 0 and not bool(walking.any()):
                break
        self.last_steps = steps
        valid = exited
        weight = torch.exp(logw).clamp_max(self.weight_clamp)
        weight = torch.where(valid[:, None], weight, torch.zeros_like(weight))
        self.last_geometric_normal = Gx
        return X, Nx, weight, valid


def to_world(v, n, t, b):
    return v[:, :1] * t + v[:, 1:2] * b + v[:, 2:3] * n
