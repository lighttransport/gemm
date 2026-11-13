"""Lights for diffrt: environment (constant or lat-long, Blender equirectangular convention)
and emissive triangles (sampled by area·luminance). All sampling pdfs are per solid angle.

Direction convention: scene (USD) coordinates. The environment texture is addressed
exactly like Blender's Environment Texture node after the Y-up→Z-up conversion used by
reference/cycles_openpbr.py, so the same EXR lights both renderers identically (verified against
Cycles background renders in six axis directions):
    d_blender = (x, -z, y);  u = 0.5 - atan2(d.y, d.x)/(2π);  v = 0.5 + asin(d.z)/π
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn


def usd_to_blender_dir(d):
    return torch.stack([d[:, 0], -d[:, 2], d[:, 1]], -1)


def blender_to_usd_dir(d):
    return torch.stack([d[:, 0], d[:, 2], -d[:, 1]], -1)


def dir_to_equirect(d_usd):
    d = usd_to_blender_dir(d_usd)
    u = 0.5 - torch.atan2(d[:, 1], d[:, 0]) / (2 * math.pi)
    v = 0.5 + torch.asin(d[:, 2].clamp(-1, 1)) / math.pi
    return torch.stack([u, v], -1)


def equirect_to_dir(uv):
    phi = (0.5 - uv[:, 0]) * 2 * math.pi
    theta = (uv[:, 1] - 0.5) * math.pi
    d = torch.stack([torch.cos(phi) * torch.cos(theta), torch.sin(phi) * torch.cos(theta), torch.sin(theta)], -1)
    return blender_to_usd_dir(d)


class Environment(torch.nn.Module):
    """Constant colour × strength, optionally multiplied by a lat-long image (H,W,3) linear."""

    def __init__(self, color=(1., 1., 1.), strength=1.0, image: torch.Tensor | None = None, device='cuda'):
        super().__init__()
        self.color = torch.nn.Parameter(torch.tensor(color, dtype=torch.float32, device=device))
        self.strength = torch.nn.Parameter(torch.tensor(float(strength), device=device))
        self.image = torch.nn.Parameter(image.to(device).float()) if image is not None else None
        if image is not None:
            self._build_cdf()

    def _build_cdf(self):
        img = self.image.detach()
        H, W, _ = img.shape
        lum = (img * torch.tensor([0.2126, 0.7152, 0.0722], device=img.device)).sum(-1)
        theta = (torch.arange(H, device=img.device) + 0.5) / H * math.pi - math.pi / 2
        w = (lum + 1e-4) * torch.cos(theta)[:, None]  # pixel solid angle weight
        self.pdf_img = w / w.sum()
        flat = self.pdf_img.flatten()
        self.cdf = flat.cumsum(0)
        self.H, self.W = H, W

    def radiance(self, d: torch.Tensor) -> torch.Tensor:
        L = (self.color * self.strength).expand(d.shape[0], 3)
        if self.image is None:
            return L
        uv = dir_to_equirect(d).detach()
        grid = torch.stack([uv[:, 0] * 2 - 1, (1 - uv[:, 1]) * 2 - 1], -1).view(1, 1, -1, 2)
        img = self.image.permute(2, 0, 1)[None]
        s = Fn.grid_sample(img, grid, mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0, :].T
        return L * s

    def pdf(self, d: torch.Tensor) -> torch.Tensor:
        if self.image is None:
            return torch.full((d.shape[0],), 1 / (4 * math.pi), device=d.device)
        uv = dir_to_equirect(d)
        x = (uv[:, 0] * self.W).long().clamp(0, self.W - 1)
        y = ((1 - uv[:, 1]) * self.H).long().clamp(0, self.H - 1)
        p = self.pdf_img[y, x]
        theta = (uv[:, 1] - 0.5) * math.pi
        sa = (2 * math.pi / self.W) * (math.pi / self.H) * torch.cos(theta).clamp_min(1e-4)
        return p / sa

    def sample(self, r: torch.Tensor):
        """r (n,2) -> directions (n,3), pdf (n,)."""
        n = r.shape[0]
        if self.image is None:
            z = 1 - 2 * r[:, 0]
            phi = 2 * math.pi * r[:, 1]
            s = torch.sqrt((1 - z * z).clamp_min(0))
            d = torch.stack([s * torch.cos(phi), z, s * torch.sin(phi)], -1)
            return d, torch.full((n,), 1 / (4 * math.pi), device=r.device)
        idx = torch.searchsorted(self.cdf, r[:, 0].contiguous()).clamp(0, self.H * self.W - 1)
        y, x = idx // self.W, idx % self.W
        u = (x.float() + r[:, 1]) / self.W
        v = 1 - (y.float() + torch.rand_like(r[:, 1])) / self.H
        d = equirect_to_dir(torch.stack([u, v], -1))
        return d, self.pdf(d)


class EmissiveTriangles:
    """Area-light sampling of emissive scene triangles. Emission is evaluated by the material."""

    def __init__(self, tri_verts: torch.Tensor, emission: torch.Tensor):
        """tri_verts (m,3,3) world; emission (m,3) radiance per triangle (constant per material)."""
        self.tri = tri_verts.detach()
        self.emission = emission.detach()
        e1, e2 = self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0]
        cr = torch.cross(e1, e2, dim=-1)
        self.area = 0.5 * cr.norm(dim=-1)
        self.normal = cr / cr.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        lum = (self.emission * torch.tensor([0.2126, 0.7152, 0.0722], device=self.tri.device)).sum(-1)
        w = self.area * lum
        self.weights = w / w.sum()
        self.cdf = self.weights.cumsum(0)
        self.count = self.tri.shape[0]

    def sample(self, P: torch.Tensor, r: torch.Tensor):
        """Sample a point per shading point. Returns wi (n,3), distance (n,), Le (n,3), pdf_sa (n,), valid."""
        idx = torch.searchsorted(self.cdf, r[:, 0].contiguous()).clamp(0, self.count - 1)
        su = torch.sqrt(r[:, 1])
        b0, b1 = 1 - su, su * r[:, 2]
        b2 = 1 - b0 - b1
        tri = self.tri[idx]
        X = b0[:, None] * tri[:, 0] + b1[:, None] * tri[:, 1] + b2[:, None] * tri[:, 2]
        dvec = X - P
        dist = dvec.norm(dim=-1)
        wi = dvec / dist.clamp_min(1e-12)[:, None]
        nl = self.normal[idx]
        cos_l = (-wi * nl).sum(-1).abs()  # two-sided emitters
        pdf_area = self.weights[idx] / self.area[idx].clamp_min(1e-20)
        pdf_sa = pdf_area * dist * dist / cos_l.clamp_min(1e-6)
        valid = cos_l > 1e-6
        self.last_point, self.last_normal = X, nl          # for exact shadow-ray lengths from offset origins
        return wi, dist, self.emission[idx], pdf_sa, valid

    def pdf_for_hit(self, light_tri_index: torch.Tensor, P: torch.Tensor, X: torch.Tensor, wi: torch.Tensor):
        """Solid-angle pdf of having sampled emissive triangle `light_tri_index` at X from P (for MIS)."""
        nl = self.normal[light_tri_index]
        cos_l = (-wi * nl).sum(-1).abs().clamp_min(1e-6)
        dist2 = ((X - P) ** 2).sum(-1)
        return self.weights[light_tri_index] / self.area[light_tri_index].clamp_min(1e-20) * dist2 / cos_l


def sh9_basis(d: torch.Tensor) -> torch.Tensor:
    """Real SH basis up to l=2 (same ordering as server/vhuman/reconstruction/inverse_texture.sh9)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return torch.stack((torch.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1), -1)


class EnvSH9(torch.nn.Module):
    """Environment radiance L(d) = relu(sum_k c_k Y_k(d)) with 9x3 coefficients; uniform-sphere sampling."""

    def __init__(self, coeffs=None, device='cuda', bands=2):
        """bands=1 restricts the fit/eval to l<=1 (4 coefficients): a Lambertian object barely constrains l=2."""
        super().__init__()
        c = torch.zeros(9, 3) if coeffs is None else torch.as_tensor(coeffs, dtype=torch.float32)
        self.coeffs = torch.nn.Parameter(c.to(device))
        self.image = None
        self.mask = torch.ones(9, 1, device=device)
        if bands < 2:
            self.mask[4:] = 0

    def radiance(self, d):
        b = sh9_basis(d)                                   # (n,9)
        c = self.coeffs * self.mask                        # (9,3)
        # explicit 9-term sum: a tall-skinny (n,9)@(9,3) rocBLAS GEMM is overhead-bound (~15 ms at n=3e5)
        L = b[:, 0:1] * c[0]
        for k in range(1, 9):
            L = L + b[:, k:k + 1] * c[k]
        return L.clamp_min(0)

    def pdf(self, d):
        return torch.full((d.shape[0],), 1 / (4 * math.pi), device=d.device)

    def sample(self, r):
        z = 1 - 2 * r[:, 0]
        phi = 2 * math.pi * r[:, 1]
        s = torch.sqrt((1 - z * z).clamp_min(0))
        d = torch.stack([s * torch.cos(phi), z, s * torch.sin(phi)], -1)
        return d, self.pdf(d)


def sh9_to_latlong(coeffs, H=64, W=128, device='cpu') -> torch.Tensor:
    """Bake SH9 radiance into a lat-long image in the Blender/diffrt equirectangular convention (for Cycles)."""
    v = 1 - (torch.arange(H, device=device) + 0.5) / H
    u = (torch.arange(W, device=device) + 0.5) / W
    vv, uu = torch.meshgrid(v, u, indexing='ij')
    d = equirect_to_dir(torch.stack([uu.reshape(-1), vv.reshape(-1)], -1))
    c = torch.as_tensor(coeffs, dtype=torch.float32, device=device)
    return (sh9_basis(d) @ c).clamp_min(0).view(H, W, 3)
