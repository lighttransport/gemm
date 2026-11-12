"""Hit-point attribute interpolation (autograd) from LightRT hits.

LightRT reports Möller–Trumbore barycentrics: P = (1-u-v)·v0 + u·v1 + v·v2 with v0,v1,v2 the
triangle corners in index order. u, v and prim_id are detached visibility outputs; the
interpolated position/normal/UV carry gradients to the vertex / corner attribute tensors.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as Fn

from . import rt


def gather_rows(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """table[index] for a (R, ...) table and (n,) index with a sort-based backward (no atomic scatter)."""
    flat = table.reshape(table.shape[0], -1)
    out = Fn.embedding(index, flat)
    return out.reshape(index.shape[0], *table.shape[1:])


@dataclass
class SurfacePoint:
    valid: torch.Tensor      # (n,) bool  hit mask
    prim: torch.Tensor       # (n,) int64 (-1 miss)
    t: torch.Tensor          # (n,) ray distance (detached)
    P: torch.Tensor          # (n,3) position (grad -> vertices)
    Ng: torch.Tensor         # (n,3) geometric normal, facing the incoming ray
    Ns: torch.Tensor         # (n,3) shading normal (per-corner interpolation, flipped with Ng)
    uv: torch.Tensor         # (n,2)
    mat_id: torch.Tensor     # (n,) int64
    wo: torch.Tensor         # (n,3) unit direction towards the ray origin
    Nraw: torch.Tensor = None  # (n,3) interpolated shading normal as authored (not flipped)


def bary(u, v):
    return torch.stack([1 - u - v, u, v], -1)  # (n,3)


def moller_trumbore(org, d, tri):
    """Differentiable ray/triangle parameters (t, u, v) for rays fixed in space; tri (n,3,3)."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    pv = torch.cross(d, e2, dim=-1)
    det = (e1 * pv).sum(-1)
    ok = det.detach().abs() > 1e-12
    inv = 1.0 / torch.where(ok, det, torch.ones_like(det))
    tv = org - tri[:, 0]
    u = (tv * pv).sum(-1) * inv
    qv = torch.cross(tv, e1, dim=-1)
    v = (d * qv).sum(-1) * inv
    t = (e2 * qv).sum(-1) * inv
    return t, u, v, ok


def surface_points(hits: torch.Tensor, ray_dirs: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor,
                   normals: torch.Tensor, uvs: torch.Tensor, mat_id: torch.Tensor, ray_orgs: torch.Tensor | None = None) -> SurfacePoint:
    """With `ray_orgs`, barycentrics are recomputed differentiably on the hit triangle (ray held fixed: the
    correct interior derivative); without, LightRT's barycentrics are used as constants (point moves with
    the surface)."""
    t, u, v, prim, valid = rt.unpack_hits(hits)
    pid = prim.clamp_min(0)
    tri = gather_rows(verts, faces[pid].reshape(-1)).reshape(-1, 3, 3)   # (n,3,3)
    if ray_orgs is not None and tri.requires_grad:
        tm, um, vm, ok = moller_trumbore(ray_orgs.detach(), ray_dirs.detach(), tri)
        ok = ok & valid
        u = torch.where(ok, um, u)
        v = torch.where(ok, vm, v)
        w = bary(u, v)
    else:
        w = bary(u, v).detach()                                   # (n,3)
    P = (w[..., None] * tri).sum(1)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    Ng = torch.cross(e1, e2, dim=-1)
    Ng = Ng / Ng.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    Ns = (w[..., None] * gather_rows(normals, pid)).sum(1)
    Ns = Ns / Ns.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    Nraw = Ns
    wo = -ray_dirs
    flip = (Ng * wo).sum(-1, keepdim=True) < 0
    Ng = torch.where(flip, -Ng, Ng)
    Ns = torch.where((Ns * Ng).sum(-1, keepdim=True) < 0, -Ns, Ns)
    uv = (w[..., None] * gather_rows(uvs, pid)).sum(1)
    return SurfacePoint(valid, prim, t.detach(), P, Ng, Ns, uv, mat_id[pid], wo, Nraw)


def offset_ray_origin(P: torch.Tensor, Ng: torch.Tensor, wi: torch.Tensor, eps=1e-4) -> torch.Tensor:
    """Push the origin off the surface on the side of `wi` (scaled by |P| for large scenes)."""
    scale = eps * (1 + P.detach().abs().max(-1, keepdim=True).values)
    side = torch.where((Ng * wi).sum(-1, keepdim=True) >= 0, 1.0, -1.0)
    return P.detach() + side * scale * Ng.detach()
