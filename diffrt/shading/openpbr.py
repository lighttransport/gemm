"""Differentiable OpenPBR surface subset (reflection lobes) in torch.

Lobes: Lambert base (albedo scaled by the dielectric specular directional albedo), GGX
specular with exact dielectric Fresnel (specular_ior, specular_weight), GGX coat with
Schlick Fresnel (coat_ior, coat_weight) attenuating the layers below, emission. Metalness,
transmission, sheen, fuzz are not implemented (kept at their scene value but ignored).
Subsurface is handled in shading/sss.py; here it only changes the diffuse albedo mix.

Conventions: all directions unit length, `n` faces the viewer side, `wo` towards the eye,
`wi` towards the light. eval() returns the BSDF value f (without cosine) and the sampling
pdf of the lobe mixture for `wi`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as Fn

PARAM_NAMES = ['base_weight', 'base_color', 'specular_weight', 'specular_roughness', 'specular_ior',
               'coat_weight', 'coat_roughness', 'coat_ior', 'coat_color',
               'subsurface_weight', 'subsurface_color', 'subsurface_radius', 'subsurface_radius_scale', 'subsurface_scale',
               'emission_luminance', 'emission_color']
CHANNELS = {'base_color': 3, 'coat_color': 3, 'subsurface_color': 3, 'subsurface_radius_scale': 3, 'emission_color': 3}
INV_PI = 1.0 / math.pi
MULTISCATTER = True     # GGX multiple-scattering energy compensation (Cycles Principled v2 has it)


class MaterialSet(torch.nn.Module):
    """Stacked per-material OpenPBR parameters (K materials) with optional textures.

    Every scalar/colour parameter is a (K,c) tensor; textured inputs are (H,W,3) tensors looked
    up by UV with bilinear filtering. Both are nn.Parameters so a fit can free any subset.
    """

    def __init__(self, materials, textures: dict, device='cuda'):
        super().__init__()
        K = len(materials)
        self.names = [m.name for m in materials]
        self.params = torch.nn.ParameterDict()
        for name in PARAM_NAMES:
            c = CHANNELS.get(name, 1)
            rows = []
            for m in materials:
                v = m.params.get(name, 0.0)
                v = tuple(v) if hasattr(v, '__len__') else (float(v),) * c
                rows.append(v[:c])
            self.params[name] = torch.nn.Parameter(torch.tensor(rows, dtype=torch.float32, device=device))
        # textured inputs: material index -> (param name -> texture key)
        self.textures = torch.nn.ParameterDict()
        self.tex_binding = {}  # name -> (K,) long tensor of texture slot or -1
        slots = []
        for name in PARAM_NAMES:
            binding = torch.full((K,), -1, dtype=torch.long)
            for i, m in enumerate(materials):
                key = m.textures.get(name)
                if key is not None and key in textures:
                    if key not in slots:
                        slots.append(key)
                        self.textures[self._slot_name(key)] = torch.nn.Parameter(textures[key].to(device).float().clone())
                    binding[i] = slots.index(key)
            self.tex_binding[name] = binding.to(device)
        self.slots = slots
        self._onehot_cache = (None, None)
        self.slots_for = {name: sorted(set(b[b >= 0].tolist())) for name, b in self.tex_binding.items() if (b >= 0).any()}
        self.device = device

    @staticmethod
    def _slot_name(key):
        return 'tex_' + key.replace(':', '_')

    def texture(self, key):
        return self.textures[self._slot_name(key)]

    def lookup(self, name: str, mat_id: torch.Tensor, uv: torch.Tensor,
               emb: torch.Tensor | None = None) -> torch.Tensor:
        """Per-hit parameter (n,c): texture sample where bound, otherwise the material constant (no host syncs)."""
        out = emb if emb is not None else Fn.embedding(mat_id, self.params[name])
        for slot in self.slots_for.get(name, ()):
            key = self._slot_name(self.slots[slot])
            cache = getattr(self, '_tex_cache', None)
            # several params (e.g. base_color and subsurface_color) share one texture: sample it once per gather and
            # reuse the same graph node, so the gradient from both uses is summed into it exactly as before
            full = cache.get(key) if cache is not None else None
            if full is None:
                full = sample_texture(self.textures[key], uv)
                if cache is not None:
                    cache[key] = full
            vals = full[:, :out.shape[1]]
            sel = (self.tex_binding[name][mat_id] == slot)[:, None]
            out = torch.where(sel, vals, out)
        return out

    def _onehot(self, mat_id):
        key = (mat_id.data_ptr(), mat_id.shape[0])
        if self._onehot_cache[0] != key:
            oh = torch.zeros((mat_id.shape[0], len(self.names)), device=mat_id.device)
            oh.scatter_(1, mat_id[:, None], 1.0)
            self._onehot_cache = (key, oh)
        return self._onehot_cache[1]

    def gather(self, mat_id, uv) -> dict:
        self._onehot_cache = (None, None)
        self._tex_cache = {}                                     # dedupe texture gathers shared by several params
        cols, off, pos = [], {}, 0
        for name in PARAM_NAMES:
            p = self.params[name]
            c = p.shape[1]
            cols.append(p if c == 3 else p.expand(-1, 3))        # pad scalars to 3 channels, sliced back below
            off[name] = (pos, c)
            pos += 3
        # ONE embedding lookup (one sort-based backward) for all params instead of one per param
        stacked = torch.cat(cols, dim=1)
        if bool((mat_id == mat_id[:1]).all()):
            # uniform material (the common head-fit case): broadcast one row -> a sum in the backward, not a sort
            emb = stacked[int(mat_id[0])].expand(mat_id.shape[0], -1)
        else:
            emb = Fn.embedding(mat_id, stacked)
        try:
            return {name: self.lookup(name, mat_id, uv, emb[:, off[name][0]:off[name][0] + off[name][1]])
                    for name in PARAM_NAMES}
        finally:
            self._tex_cache = None

    @property
    def has_emission(self):
        return bool((self.params['emission_luminance'].detach() > 0).any())

    def emissive_material_ids(self):
        lum = self.params['emission_luminance'].detach().squeeze(-1)
        return torch.nonzero(lum > 0).squeeze(-1)


def sample_texture(tex: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of (H,W,C) with USD/GL UV convention (v=0 at the bottom row), repeat wrap."""
    H, W, C = tex.shape
    uvw = uv.detach() % 1.0
    grid = torch.stack([uvw[:, 0] * 2 - 1, (1 - uvw[:, 1]) * 2 - 1], -1).view(1, 1, -1, 2)
    img = tex.permute(2, 0, 1)[None]
    out = Fn.grid_sample(img, grid, mode='bilinear', padding_mode='border', align_corners=False)
    return out[0, :, 0, :].transpose(0, 1)


# ----------------------------------------------------------------------------- microfacet helpers
def _dot(a, b):
    return (a * b).sum(-1)


def ggx_D(nh, alpha):
    a2 = alpha * alpha
    d = nh * nh * (a2 - 1) + 1
    return a2 / (math.pi * d * d).clamp_min(1e-12)


def smith_G1(nx, alpha):
    a2 = alpha * alpha
    return 2 * nx / (nx + torch.sqrt(a2 + (1 - a2) * nx * nx)).clamp_min(1e-12)


def fresnel_dielectric(cos_i, eta):
    """Unpolarized Fresnel reflectance for light arriving from air (n=1) at cos_i to a medium of index eta."""
    cos_i = cos_i.clamp(0, 1)
    sin2_t = (1 - cos_i * cos_i) / (eta * eta)
    tir = sin2_t >= 1
    cos_t = torch.sqrt((1 - sin2_t).clamp_min(0))
    rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t).clamp_min(1e-12)
    rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t).clamp_min(1e-12)
    F = 0.5 * (rs * rs + rp * rp)
    return torch.where(tir, torch.ones_like(F), F)


def schlick(cos, f0):
    return f0 + (1 - f0) * (1 - cos).clamp(0, 1) ** 5


def spec_albedo_approx(f0, roughness, nv):
    """Directional albedo of a GGX+Fresnel lobe (Karis' analytic env-BRDF fit). f0 (n,) or (n,c)."""
    c0 = torch.tensor([-1.0, -0.0275, -0.572, 0.022], device=nv.device)
    c1 = torch.tensor([1.0, 0.0425, 1.04, -0.04], device=nv.device)
    r = roughness[..., None] * c0 + c1
    a004 = torch.minimum(r[..., 0] * r[..., 0], torch.exp2(-9.28 * nv)) * r[..., 0] + r[..., 1]
    scale = a004 * -1.04 + r[..., 2]
    bias = a004 * 1.04 + r[..., 3]
    if f0.dim() > nv.dim():
        return (f0 * scale[..., None] + bias[..., None]).clamp(0, 1)
    return (f0 * scale + bias).clamp(0, 1)


_SPEC_E = {}


def _spec_albedo_table(device, n_mu=32, n_rough=32, n_f0=24, n_samples=16384):
    """E[mu, rough, sqrt(f0)]: directional albedo of THIS module's specular lobe (exact dielectric Fresnel at the
    effective IOR of f0, GGX, Turquin compensation as in eval_bsdf), integrated with VNDF samples. Used for the
    albedo-scaling layering of the base under the specular layer so that the two exchange energy exactly (Cycles
    derives its layering weight from tables of its own lobe; Karis' Schlick fit was ~0.7 % absolute low at mu~.5)."""
    key = str(device)
    if key in _SPEC_E:
        return _SPEC_E[key]
    g = torch.Generator(device=device).manual_seed(1234)
    mu = torch.linspace(0, 1, n_mu, device=device).clamp_min(1e-3)
    rough = torch.linspace(0, 1, n_rough, device=device).clamp_min(0.02)
    sf = torch.linspace(0, 1, n_f0, device=device).clamp_max(0.999)
    f0 = sf * sf
    eta = ((1 + sf) / (1 - sf)).clamp_min(1.0001)
    table = torch.zeros(n_f0, n_rough, n_mu, device=device)
    # stratified 2D samples shared by every cell
    m = int(math.isqrt(n_samples))
    jj, ii = torch.meshgrid(torch.arange(m, device=device), torch.arange(m, device=device), indexing='ij')
    r = torch.stack([(ii.flatten() + torch.rand(m * m, generator=g, device=device)) / m,
                     (jj.flatten() + torch.rand(m * m, generator=g, device=device)) / m], -1)
    ns = r.shape[0]
    E1 = spec_albedo_approx(torch.ones(n_mu, device=device), torch.zeros(n_mu, device=device), mu)  # replaced per row
    for ir in range(n_rough):
        a = rough[ir] * rough[ir]
        c = mu.repeat_interleave(ns)                                       # (n_mu*ns,) all mu at once
        wo = torch.stack([torch.sqrt(1 - c * c), torch.zeros_like(c), c], -1)
        h = sample_ggx_vndf(wo, a.expand(c.shape[0]), r.repeat(n_mu, 1))
        vh = (wo * h).sum(-1).clamp_min(0)
        nl = (2 * vh[:, None] * h - wo)[:, 2]
        w = (smith_G1(nl.clamp_min(1e-6), a) * (nl > 0)).view(n_mu, ns)  # f cos / pdf_vndf without F
        vh = vh.view(n_mu, ns)
        E1 = spec_albedo_approx(torch.ones(n_mu, device=device), rough[ir].expand(n_mu), mu).clamp(0.05, 1)
        for k in range(n_f0):
            F = fresnel_dielectric(vh, eta[k].expand_as(vh))
            comp = (1 + f0[k] * (1 - E1) / E1) if MULTISCATTER else 1.0
            table[k, ir] = (F * w).mean(1) * comp
    table[0] = 0.0
    _SPEC_E[key] = table.clamp(0, 1)
    return _SPEC_E[key]


def spec_albedo(f0, roughness, nv):
    """Differentiable (trilinear) lookup of the specular-lobe directional albedo; f0, roughness, nv (n,)."""
    T = _spec_albedo_table(nv.device)
    x = nv.clamp(0, 1) * 2 - 1
    y = roughness.clamp(0, 1) * 2 - 1
    z = torch.sqrt(f0.clamp(0, 0.998) + 1e-12) * 2 - 1
    grid = torch.stack([x, y, z], -1).view(1, -1, 1, 1, 3)
    out = Fn.grid_sample(T[None, None], grid, mode='bilinear', padding_mode='border', align_corners=True)
    return out.view(-1).view(nv.shape)


def build_frame(n):
    """Orthonormal tangent frame (t, b) for normals n (n,3)."""
    sign = torch.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1.0 / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = torch.stack([1 + sign * n[:, 0] * n[:, 0] * a, sign * b, -sign * n[:, 0]], -1)
    bt = torch.stack([b, sign + n[:, 1] * n[:, 1] * a, -n[:, 1]], -1)
    return t, bt


def to_local(v, n, t, b):
    return torch.stack([_dot(v, t), _dot(v, b), _dot(v, n)], -1)


def to_world(v, n, t, b):
    return v[:, :1] * t + v[:, 1:2] * b + v[:, 2:3] * n


def sample_cosine(r):
    phi = 2 * math.pi * r[:, 0]
    r2 = r[:, 1]
    rad = torch.sqrt(r2)
    return torch.stack([rad * torch.cos(phi), rad * torch.sin(phi), torch.sqrt((1 - r2).clamp_min(0))], -1)


def sample_ggx_vndf(wo_l, alpha, r):
    """Heitz 2018 visible-normal sampling in local frame; returns the microfacet normal."""
    vh = torch.stack([alpha * wo_l[:, 0], alpha * wo_l[:, 1], wo_l[:, 2]], -1)
    vh = vh / vh.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    lensq = vh[:, 0] ** 2 + vh[:, 1] ** 2
    T1 = torch.where((lensq > 1e-12)[:, None], torch.stack([-vh[:, 1], vh[:, 0], torch.zeros_like(lensq)], -1)
                     / torch.sqrt(lensq).clamp_min(1e-12)[:, None], torch.tensor([1.0, 0.0, 0.0], device=vh.device).expand_as(vh))
    T2 = torch.cross(vh, T1, dim=-1)
    rad = torch.sqrt(r[:, 0])
    phi = 2 * math.pi * r[:, 1]
    t1 = rad * torch.cos(phi)
    t2 = rad * torch.sin(phi)
    s = 0.5 * (1 + vh[:, 2])
    t2 = (1 - s) * torch.sqrt((1 - t1 * t1).clamp_min(0)) + s * t2
    nh = t1[:, None] * T1 + t2[:, None] * T2 + torch.sqrt((1 - t1 * t1 - t2 * t2).clamp_min(0))[:, None] * vh
    ne = torch.stack([alpha * nh[:, 0], alpha * nh[:, 1], nh[:, 2].clamp_min(0)], -1)
    return ne / ne.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def pdf_ggx_vndf(wo_l, h_l, alpha):
    nv = wo_l[:, 2].clamp_min(1e-6)
    D = ggx_D(h_l[:, 2].clamp_min(0), alpha)
    G1 = smith_G1(nv, alpha)
    vh = _dot(wo_l, h_l).clamp_min(0)
    return G1 * vh * D / (4 * nv * vh).clamp_min(1e-12) if False else G1 * D * vh / nv / (4 * vh).clamp_min(1e-12)


@dataclass
class Lobes:
    """Per-hit derived quantities shared by eval and sample."""
    diff_albedo: torch.Tensor   # (n,3) Lambert albedo (base, subsurface-mixed, coat-darkened)
    f0: torch.Tensor            # (n,) specular normal-incidence reflectance (weighted)
    eta: torch.Tensor           # (n,) specular IOR
    spec_w: torch.Tensor        # (n,) specular_weight
    alpha: torch.Tensor         # (n,) GGX alpha
    coat_w: torch.Tensor        # (n,)
    coat_f0: torch.Tensor       # (n,)
    coat_alpha: torch.Tensor    # (n,)
    coat_color: torch.Tensor    # (n,3)
    emission: torch.Tensor      # (n,3)
    probs: torch.Tensor         # (n,3) lobe selection probabilities (diffuse, specular, coat)
    sss_weight: torch.Tensor = None   # (n,)
    # per-hit constants (functions of the parameters and nv only): cached here because eval_bsdf runs once per NEE
    # direction and again per BSDF sample, and recomputing them dominated the backward's elementwise op count
    e_spec: torch.Tensor = None       # (n,) specular directional albedo * (spec_w > 0)
    atten: torch.Tensor = None        # (n,3) coat attenuation applied to all lobes
    E_ms: torch.Tensor = None         # (n,) single-scatter directional albedo for the multiscatter compensation
    has_coat: bool = True             # False: coat_weight is exactly zero and not fitted, so the coat lobe is skipped
    has_spec: bool = True             # False: specular_weight is exactly zero and not fitted, so the spec lobe is skipped


def lobes(p: dict, nv: torch.Tensor, sss_separate=False) -> Lobes:
    base = p['base_color'] * p['base_weight']
    sw = p['subsurface_weight'].squeeze(-1)
    if sss_separate:
        diff = base * (1 - sw)[:, None]          # the SSS lobe carries the rest
    else:
        diff = torch.lerp(base, p['subsurface_color'] * p['base_weight'], sw[:, None])
    eta0 = p['specular_ior'].squeeze(-1).clamp_min(1.0001)
    spec_w = p['specular_weight'].squeeze(-1).clamp_min(0)
    # OpenPBR / Cycles: specular_weight scales F0, which is converted back to an effective IOR (Fresnel -> 1 at grazing)
    f0 = (((eta0 - 1) / (eta0 + 1)) ** 2 * spec_w).clamp(0, 0.999)
    sf = torch.sqrt(f0.clamp_min(1e-12))
    eta = ((1 + sf) / (1 - sf)).clamp_min(1.0001)
    rough = p['specular_roughness'].squeeze(-1).clamp(0.02, 1.0)
    alpha = rough * rough
    coat_w = p['coat_weight'].squeeze(-1).clamp(0, 1)
    ceta = p['coat_ior'].squeeze(-1).clamp_min(1.0001)
    coat_f0 = ((ceta - 1) / (ceta + 1)) ** 2
    crough = p['coat_roughness'].squeeze(-1).clamp(0.02, 1.0)
    # coat darkening of the base (internal reflection series), as in OpenPBR / mtlxrender
    Ri = -1.440 / (ceta * ceta) + 0.710 / ceta + 0.668 + 0.0636 * ceta
    k = (Ri * coat_w)[:, None]
    diff = diff / (1 - diff * k).clamp_min(1e-3)
    emission = p['emission_color'] * p['emission_luminance']
    lum_d = (diff * torch.tensor([0.2126, 0.7152, 0.0722], device=diff.device)).sum(-1)
    e_spec = (spec_w > 0) * spec_albedo(f0, rough, nv)
    pd = lum_d * (1 - e_spec) + 1e-3
    ps = e_spec + 1e-3
    # a coat that is exactly zero and not fitted contributes nothing (and no gradient): skip its lobe entirely,
    # which removes ~20 elementwise ops from every eval_bsdf call (the head/plane scenes all have coat 0)
    has_coat = True
    if not coat_w.requires_grad and not bool((coat_w != 0).any()):
        has_coat = False
    # likewise a specular lobe with weight exactly 0 (and no gradient needed) contributes nothing to f or to the pdf
    has_spec = True
    if not spec_w.requires_grad and not bool((spec_w != 0).any()):
        has_spec = False
    pc = coat_w * spec_albedo_approx(coat_f0, crough, nv) + 1e-4 if has_coat else None
    probs = torch.stack([pd, ps, pc], -1) if has_coat else torch.stack([pd, ps], -1)
    probs = probs / probs.sum(-1, keepdim=True)
    if not has_coat:
        probs = torch.cat([probs, torch.zeros_like(probs[:, :1])], -1)   # coat is never sampled
    if not has_spec:
        probs = torch.cat([probs[:, :1], torch.zeros_like(probs[:, :1]), probs[:, 2:]], -1)  # nor is specular
        probs = probs / probs.sum(-1, keepdim=True)
    atten = (torch.lerp(torch.ones_like(p['coat_color']), p['coat_color'], coat_w[:, None])
             * (1 - coat_w * schlick(nv, coat_f0))[:, None]) if has_coat else None
    E_ms = spec_albedo_approx(torch.ones_like(f0), torch.sqrt(alpha), nv).clamp(0.05, 1) if MULTISCATTER else None
    return Lobes(diff, f0, eta, spec_w, alpha, coat_w, coat_f0, crough * crough,
                 p['coat_color'], emission, probs.detach(), sw,
                 e_spec, atten, E_ms, has_coat, has_spec)


def _eval_bsdf_eager(L: Lobes, n, wo, wi, return_pdf=True):
    """f(wo,wi) (n,3) and mixture pdf (n,) for reflection directions; zero below the horizon."""
    nl = _dot(n, wi)
    nv = _dot(n, wo).clamp_min(1e-4)
    up = nl > 0
    nl = nl.clamp_min(1e-6)
    h = wo + wi
    h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    nh = _dot(n, h).clamp_min(0)
    vh = _dot(wo, h).clamp_min(0)
    # coat on top
    if L.has_coat:
        Fc = L.coat_w * schlick(vh, L.coat_f0)
        coat = Fc * ggx_D(nh, L.coat_alpha) * smith_G1(nv, L.coat_alpha) * smith_G1(nl, L.coat_alpha) / (4 * nv * nl)
        atten = L.atten if L.atten is not None else (
            torch.lerp(torch.ones_like(L.coat_color), L.coat_color, L.coat_w[:, None])
            * (1 - L.coat_w * schlick(nv, L.coat_f0))[:, None])
    else:
        coat = atten = None
    # dielectric specular (skipped when specular_weight is exactly 0 and no gradient is needed)
    if L.has_spec:
        F = fresnel_dielectric(vh, L.eta) * (L.spec_w > 0)
        spec = F * ggx_D(nh, L.alpha) * smith_G1(nv, L.alpha) * smith_G1(nl, L.alpha) / (4 * nv * nl)
        if MULTISCATTER:
            # Turquin 2019 energy compensation (Cycles' microfacet_ggx_preserve_energy): f *= 1 + F0 (1 - E) / E,
            # E = single-scatter directional albedo of the lobe with F = 1 (cached in lobes: depends only on alpha, nv)
            E = L.E_ms if L.E_ms is not None else spec_albedo_approx(
                torch.ones_like(L.f0), torch.sqrt(L.alpha), nv).clamp(0.05, 1)
            spec = spec * (1 + L.f0 * (1 - E) / E)
    else:
        spec = None
    # base diffuse under the specular layer (albedo scaling by the specular directional albedo)
    e_spec = L.e_spec if L.e_spec is not None else (L.spec_w > 0) * spec_albedo(L.f0, torch.sqrt(L.alpha), nv)
    f = L.diff_albedo * (1 - e_spec)[:, None] * INV_PI
    if L.has_spec:
        f = f + spec[:, None]
    if L.has_coat:
        f = (f + coat[:, None]) * atten
    f = torch.where(up[:, None], f, torch.zeros_like(f))
    if not return_pdf:
        return f, None
    pdf = L.probs[:, 0] * (nl * INV_PI)
    if L.has_spec:
        # GGX VNDF pdf = D(h) G1(wo) / (4 nv): inserting the sampling pdf's 1/(4 |wo.h|) makes the |wo.h| factors
        # cancel exactly, so the (previously computed) vh/vh.clamp ratio is dropped instead of evaluated
        pdf = pdf + L.probs[:, 1] * (ggx_D(nh, L.alpha) * smith_G1(nv, L.alpha) / (4 * nv))
    if L.has_coat:
        pdf = pdf + L.probs[:, 2] * (ggx_D(nh, L.coat_alpha) * smith_G1(nv, L.coat_alpha) / (4 * nv))
    pdf = torch.where(up, pdf, torch.zeros_like(pdf)).detach()
    return f, pdf


_COMPILED_EVAL = None


def set_compiled(on: bool = True):
    """Fuse the per-direction shader with torch.compile: `eval_bsdf` is ~30 small elementwise ops, each a separate
    kernel, and it runs once per NEE direction plus once per BSDF sample. Measured on the head (hw=192, spp 8,
    depth 2): render_grad 324 -> 289 ms (-11 %), forward 66 -> 58 ms (-12 %). Costs ~12 s compile on the first call
    (and again if the shader's lobe set changes), so it is opt-in and intended for fits with many iterations."""
    global eval_bsdf, _COMPILED_EVAL
    if not on:
        eval_bsdf = _eval_bsdf_eager
        return False
    if _COMPILED_EVAL is None:
        _COMPILED_EVAL = torch.compile(_eval_bsdf_eager, dynamic=True)
    eval_bsdf = _COMPILED_EVAL
    return True


eval_bsdf = _eval_bsdf_eager      # set_compiled() swaps this for the fused version


def sample_bsdf(L: Lobes, n, wo, r: torch.Tensor):
    """r (n,3) uniforms -> wi (n,3), f (n,3), pdf (n,) (detached), valid mask."""
    t, b = build_frame(n)
    wo_l = to_local(wo, n, t, b)
    wo_l = torch.stack([wo_l[:, 0], wo_l[:, 1], wo_l[:, 2].clamp_min(1e-4)], -1)
    sel = r[:, 0:1]
    c0 = L.probs[:, 0:1]
    c1 = c0 + L.probs[:, 1:2]
    lobe = ((sel >= c0).long() + (sel >= c1).long()).squeeze(1)  # 0 diffuse, 1 spec, 2 coat
    r2 = r[:, 1:3]
    # The sampled direction is held FIXED for differentiation (detached parameters and frame): the replay then
    # differentiates f(wi; theta) / pdf with pdf detached, the consistent "fixed-sample" estimator. Sampling with a
    # differentiable alpha moved wi with roughness and added a spurious df/dwi * dwi/dalpha term (head: dI/drough
    # 5.7x too large), which pushed Cycles-target fits to roughness ~.8.
    wo_d = wo_l.detach()
    wi_d = sample_cosine(r2)
    if L.has_spec:
        h_s = sample_ggx_vndf(wo_d, L.alpha.detach(), r2)
        wi_s = 2 * _dot(wo_d, h_s)[:, None] * h_s - wo_d
    else:
        wi_s = wi_d                                   # specular probability is exactly 0: never selected
    if L.has_coat:
        h_c = sample_ggx_vndf(wo_d, L.coat_alpha.detach(), r2)
        wi_c = 2 * _dot(wo_d, h_c)[:, None] * h_c - wo_d
    else:
        wi_c = wi_s                                    # coat probability is exactly 0: never selected
    wi_l = torch.where((lobe == 0)[:, None], wi_d, torch.where((lobe == 1)[:, None], wi_s, wi_c))
    wi = to_world(wi_l, n.detach(), t.detach(), b.detach())
    wi = (wi / wi.norm(dim=-1, keepdim=True).clamp_min(1e-12)).detach()
    f, pdf = eval_bsdf(L, n, wo, wi)
    valid = (pdf > 1e-9) & (wi_l[:, 2] > 1e-5)
    return wi, f, pdf, valid


def lambert_where(lb: Lobes, mask: torch.Tensor) -> Lobes:
    """Lobes where rows with mask become a white Lambert lobe (after a subsurface teleport)."""
    m1 = mask[:, None]
    z = torch.zeros_like(lb.spec_w)
    return Lobes(diff_albedo=torch.where(m1, torch.ones_like(lb.diff_albedo), lb.diff_albedo),
                 f0=torch.where(mask, z, lb.f0), eta=lb.eta, spec_w=torch.where(mask, z, lb.spec_w), alpha=lb.alpha,
                 coat_w=torch.where(mask, z, lb.coat_w), coat_f0=lb.coat_f0, coat_alpha=lb.coat_alpha, coat_color=lb.coat_color,
                 emission=torch.where(m1, torch.zeros_like(lb.emission), lb.emission),
                 probs=torch.where(m1, torch.tensor([1.0, 0.0, 0.0], device=lb.probs.device).expand_as(lb.probs), lb.probs),
                 sss_weight=torch.where(mask, z, lb.sss_weight) if lb.sss_weight is not None else None,
                 e_spec=torch.where(mask, z, lb.e_spec) if lb.e_spec is not None else None,
                 atten=None, E_ms=lb.E_ms, has_coat=lb.has_coat, has_spec=lb.has_spec)
