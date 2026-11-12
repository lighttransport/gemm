"""Edge sampling (Li, Aittala, Durand, Lehtinen 2018) for primary-visibility boundary gradients.

The image integral I_p = ∫_pixel f(x) dx (pixel units) is discontinuous where a triangle edge is a
silhouette as seen from the camera, including interior silhouettes in front of other geometry. Moving such
an edge by δ along its screen normal n swaps the radiance on a strip of width δ, so

    ∂L/∂θ (boundary) = ∫_edges  a(x) · (f₋(x) − f₊(x)) · (n · ∂x/∂θ) dl,

with a(x) = ∂L/∂I at the pixel containing x and f± the radiance just on either side. We sample edges in
proportion to their projected length, a point uniformly along it, test that the point is visible, trace one
full path on each side (x ± ε n), and back-propagate the surrogate Σ w · (n · x(θ)) whose θ-gradient is the
Monte Carlo estimate (x(θ) = projected edge point, differentiable in the vertex positions).

Silhouette edges: mesh boundary edges and edges whose two faces face opposite ways w.r.t. the camera.

Secondary visibility (SecondaryEdgeSampler, Li et al. 2018 §5 in direction space): at a primary shading point x
the reflected radiance ∫_Ω g(ω) dω, g = f·cos·L_in, jumps where an edge that is a silhouette *as seen from x*
crosses the incoming radiance (shadow boundaries of area lights, occlusion of the environment or of other
surfaces). With ω(t) the unit direction to the edge point p(t) = v0 + t(v1 - v0) and m̂ the unit normal of the
plane (x, v0, v1) (tangent to the direction sphere, normal to the projected arc),

    ∂/∂θ ∫ g dω (boundary) = ∫_arc (g₋ − g₊) · (m̂ · ∂ω/∂θ) dl_ω,     dl_ω = |(I − ωωᵀ)(v1 − v0)| / |p − x| dt.

Shading points come from uniformly placed camera rays, edges are sampled per point in proportion to their arc
angle (boosted 0 / 1/2 / 1 where the arc is outside / crosses / lies fully inside an emitter's cone, so shadow
edges get most samples), and g± are evaluated
with one path traced on each side of the edge (depth max_depth - 1). Only primary shading points are handled
(shadow edges seen in mirror/indirect paths are not); the shading point follows its surface (camera ray re-intersected,
as in the interior term) so self-shadowing gets the relative motion; emitters are treated as fixed, and SSS materials
use their diffuse-mix BSDF.
"""
from __future__ import annotations

import torch

import math

from . import rt, interp
from .camera import View
from .shading import openpbr


def camera_dirs(cam, xy: torch.Tensor) -> torch.Tensor:
    """Unit world directions of camera rays through pixel positions xy (n,2) (pixel units, y down)."""
    fyc = cam.focal if cam.focal_y is None else cam.focal_y
    Rm = torch.as_tensor(cam.rotation, dtype=xy.dtype, device=xy.device)
    yy = (xy[:, 1] - cam.cy) / fyc
    xx = (xy[:, 0] - cam.cx - cam.skew * yy) / cam.focal
    d = torch.stack([xx, -yy, -torch.ones_like(xx)], -1) @ Rm
    return d / d.norm(dim=-1, keepdim=True)


def mesh_edges(faces: torch.Tensor):
    """Unique edges (E,2) and their adjacent faces (E,2) (-1 when there is only one)."""
    F = faces.long()
    m = F.shape[0]
    e = torch.cat([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = torch.arange(m, device=F.device).repeat(3)
    key = torch.sort(e, dim=1).values
    uniq, inv = torch.unique(key, dim=0, return_inverse=True)
    E = uniq.shape[0]
    order = torch.argsort(inv, stable=True)
    inv_s, fid_s = inv[order], fid[order]
    first = torch.ones_like(inv_s, dtype=torch.bool)
    first[1:] = inv_s[1:] != inv_s[:-1]
    adj = torch.full((E, 2), -1, dtype=torch.long, device=F.device)
    adj[inv_s[first], 0] = fid_s[first]
    second = ~first
    adj[inv_s[second], 1] = fid_s[second]      # non-manifold edges keep their last extra face
    return uniq, adj


def project(cam, P: torch.Tensor):
    """World points -> pixel coordinates (n,2) and depth (n,) in the reference.Camera convention."""
    R = torch.as_tensor(cam.rotation, dtype=P.dtype, device=P.device)
    o = torch.as_tensor(cam.origin, dtype=P.dtype, device=P.device)
    pc = (P - o) @ R.T
    z = -pc[:, 2]
    fy = cam.focal if cam.focal_y is None else cam.focal_y
    x = (cam.focal * pc[:, 0] - cam.skew * pc[:, 1]) / z + cam.cx
    y = -fy * pc[:, 1] / z + cam.cy
    return torch.stack([x, y], -1), z


class EdgeSampler:
    def __init__(self, faces: torch.Tensor):
        self.edges, self.adj = mesh_edges(faces)

    def sample(self, renderer, view: View, grad_image: torch.Tensor, n_samples: int, opt, seed=0, eps=1e-3):
        """Return the surrogate scalar (differentiable in renderer.scene.verts) and diagnostics."""
        sc = renderer.scene
        V = sc.verts
        cam = view.camera
        H, W = view.hw
        dev = V.device
        g = torch.Generator(device=dev)
        g.manual_seed((int(seed) * 2654435761 + 12345) & 0x7FFFFFFF)
        with torch.no_grad():
            Vd = V.detach()
            tri = Vd[sc.faces]
            fn = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
            o = torch.as_tensor(cam.origin, dtype=Vd.dtype, device=dev)
            front = (fn * (tri.mean(1) - o)).sum(-1) < 0
            a0, a1 = self.adj[:, 0], self.adj[:, 1]
            boundary = a1 < 0
            sil = boundary | (front[a0] != front[a1.clamp_min(0)])
            e = self.edges[sil]
            if e.shape[0] == 0:
                return None, dict(edges=0)
            p0, z0 = project(cam, Vd[e[:, 0]])
            p1, z1 = project(cam, Vd[e[:, 1]])
            ok = (z0 > 1e-6) & (z1 > 1e-6)
            seg = p1 - p0
            length = seg.norm(dim=-1) * ok
            # crude cull of segments entirely outside the image
            lo = torch.minimum(p0, p1)
            hi = torch.maximum(p0, p1)
            inside = (hi[:, 0] >= 0) & (lo[:, 0] <= W) & (hi[:, 1] >= 0) & (lo[:, 1] <= H)
            length = length * inside
            total = length.sum()
            if total <= 0:
                return None, dict(edges=int(sil.sum()))
            cdf = torch.cumsum(length / total, 0)
            ue = torch.rand(n_samples, generator=g, device=dev)
            pick = torch.searchsorted(cdf, ue.contiguous()).clamp_max(len(cdf) - 1)
            s = torch.rand(n_samples, generator=g, device=dev)
            ep = e[pick]
            x = p0[pick] + s[:, None] * seg[pick]
            nrm = torch.stack([-seg[pick][:, 1], seg[pick][:, 0]], -1)
            nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            in_img = (x[:, 0] >= 0) & (x[:, 0] < W) & (x[:, 1] >= 0) & (x[:, 1] < H)
            # 3-D point on the edge (perspective-correct) and visibility from the camera
            iz0, iz1 = 1.0 / z0[pick], 1.0 / z1[pick]
            t3 = s * iz1 / ((1 - s) * iz0 + s * iz1)
            X3 = Vd[ep[:, 0]] + t3[:, None] * (Vd[ep[:, 1]] - Vd[ep[:, 0]])
            dvec = X3 - o
            dist = dvec.norm(dim=-1)
            dirs = dvec / dist[:, None]
            rays = rt.make_rays(o.expand(n_samples, 3), dirs, 0.0, 1.0)
            rays[:, 7] = dist * (1 - 1e-4)
            occluded = renderer.rt_scene.occluded(rays)
            valid = in_img & ~occluded
            # radiance on both sides: camera rays through x ± eps·n (pixel units)
            cam_dirs = lambda xy: camera_dirs(cam, xy)

            both = torch.cat([x + eps * nrm, x - eps * nrm])
            prays = rt.make_rays(o.expand(2 * n_samples, 3), cam_dirs(both), 0.0, opt.tmax)
            renderer._wave = (2 * n_samples, 1)
            gpath = torch.Generator(device=dev)
            gpath.manual_seed((int(seed) * 97 + 1) & 0x7FFFFFFF)
            Lr, _ = renderer.trace_paths(prays, gpath, opt)
            f_plus, f_minus = Lr[:n_samples], Lr[n_samples:]
            px = x[:, 0].long().clamp(0, W - 1)
            py = x[:, 1].long().clamp(0, H - 1)
            adj = grad_image.detach()[py, px]                        # (n,3)
            w = (adj * (f_minus - f_plus)).sum(-1) * total / n_samples
            w = torch.where(valid, w, torch.zeros_like(w))
        # differentiable edge point in screen space
        q0, _ = project(cam, V[ep[:, 0]])
        q1, _ = project(cam, V[ep[:, 1]])
        xq = q0 + s[:, None] * (q1 - q0)
        surrogate = (w * (nrm * xq).sum(-1)).sum()
        return surrogate, dict(edges=int(sil.sum()), valid=float(valid.float().mean()), total_length=float(total))


def boundary_backward(renderer, view, grad_image, n_samples=20000, opt=None, seed=0, sampler: EdgeSampler | None = None,
                      retain_graph=False):
    """Accumulate the primary-visibility boundary term of d(loss)/d(verts) into the autograd graph."""
    from .integrator import RenderOptions
    sampler = sampler or EdgeSampler(renderer.scene.faces)
    opt = opt or RenderOptions(max_depth=2)
    sur, info = sampler.sample(renderer, view, grad_image, n_samples, opt, seed)
    if sur is not None and sur.requires_grad:
        sur.backward(retain_graph=retain_graph)
    return info


def _morton3(P: torch.Tensor, bits=10) -> torch.Tensor:
    """Morton (Z-order) keys of 3-D points (n,3) quantised to `bits` per axis: sorting by them makes consecutive
    chunks compact patches, so the per-chunk silhouette prefilter keeps few edges."""
    lo, hi = P.min(0).values, P.max(0).values
    q = ((P - lo) / (hi - lo).clamp_min(1e-12) * ((1 << bits) - 1)).long().clamp(0, (1 << bits) - 1)
    key = torch.zeros(P.shape[0], dtype=torch.long, device=P.device)
    for b in range(bits):
        for a in range(3):
            key |= ((q[:, a] >> b) & 1) << (3 * b + a)
    return key


def _cone_tier(cos0: torch.Tensor, cos1: torch.Tensor, sin2_cone: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
    """Three-tier emitter-cone weight for a candidate arc (see SecondaryEdgeSampler._pick_edges).

    cos0 / cos1 are the cosines of the angles between the emitter centre and the two arc endpoints (both in
    [-1, 1]); sin2_cone = (light radius / distance)^2 = sin^2(cone half-angle); near marks arcs that reach the
    cone at all. Returns 1.0 when both endpoints lie inside the cone (sin^2(theta) = 1 - cos^2(theta) <= sin^2
    of the half-angle), 0.5 when the arc crosses the boundary (near but not fully inside), 0.0 outside."""
    full = ((1.0 - cos0 * cos0) <= sin2_cone) & ((1.0 - cos1 * cos1) <= sin2_cone)
    one = torch.ones_like(cos0)
    return torch.where(full, one, torch.where(near, 0.5 * one, torch.zeros_like(one)))


class SecondaryEdgeSampler:
    """Shadow / occlusion-edge gradients at primary shading points (see the module docstring)."""

    def __init__(self, faces: torch.Tensor, base_weight=0.05, max_cells=2.5e7, chunk=128, mode='all'):
        """mode 'all': every edge that is a silhouette from x (unbiased for any incoming radiance: area lights,
        environment occlusion, indirect). mode 'lights': only edges that can bound an emitter's visible part, i.e.
        silhouettes as seen from some point ON an emitter (the ray from x through such an edge point reaches the
        emitter, and every point of that line beyond the edge sees the edge as a silhouette too) plus the emitters'
        own edges -- unbiased for direct area-light shadows only, environment / indirect occlusion edges are skipped;
        a few percent of a head's edges, so far cheaper."""
        assert mode in ('all', 'lights')
        self.mode = mode
        self.edges, self.adj = mesh_edges(faces)
        self.chunk = chunk                    # shading points per chunk (Morton-sorted, so chunks are compact)
        self.prefilter = True
        self.eps = 1e-4                       # side-ray rotation (rad)
        self.faces = faces.long()
        self.chain_follow = True              # bounce vertices also follow the displacement of their predecessors
        self.pilot = 0.25                     # >0: two-pass pixel allocation with ~pilot x n_points pilot points
        self.alpha = 0.8                      # share of main points allocated by the pilot score (rest uniform)
        self.dynamic = None                   # optional bool (V,) mask of vertices that move (None: all)
        self.base_weight = base_weight        # importance of edges not crossing an emitter cone (environment occlusion)
        self.max_cells = max_cells            # points x edges x lights per chunk
        self.in_cone_frac = 0.5               # share of edge-parameter samples drawn uniformly inside an emitter cone
        self.in_cone_grid = 16                # grid resolution used to locate the in-cone sub-arc along an edge

    @torch.no_grad()
    def _pick_edges(self, renderer, x, prim, Ng, g, moving=None):
        """One silhouette edge per shading point: edge index (n,), probability (n,), valid (n,).

        x must be ordered so consecutive chunks are compact (Morton order). Per chunk, a conservative prefilter keeps
        boundary edges and edges with a face plane through the chunk's bounding box (otherwise the silhouette status
        is the same for the whole box: the corner test); points are then scored against their chunk's candidates in a
        few padded groups. One host sync for the candidate counts (per-chunk syncs dominated on a shared GPU)."""
        dev = x.device
        V = renderer.scene.verts.detach()
        E = self.edges
        v0, v1 = V[E[:, 0]], V[E[:, 1]]
        tri = V[self.faces]
        fn = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        a0, a1 = self.adj[:, 0], self.adj[:, 1]
        boundary = a1 < 0
        n0, n1 = fn[a0], fn[a1.clamp_min(0)]
        own = self.faces[prim.clamp_min(0)]                                    # (n,3) vertices of x's triangle
        lights = renderer.lights
        K = 0 if lights is None else lights.tri.shape[0]
        n = x.shape[0]
        none = (torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, device=dev),
                torch.zeros(n, dtype=torch.bool, device=dev))
        light_only = self.mode == 'lights'
        self.last_boost = None
        allowed = torch.ones(E.shape[0], dtype=torch.bool, device=dev)
        if K:
            lc = lights.tri.mean(1)                                            # (K,3) emitter triangle centres
            lr = (lights.tri - lc[:, None]).norm(dim=-1).max(1).values         # (K,) radii
        if light_only:
            if not K:
                return none
            # silhouettes as seen from some point of an emitter triangle: a face plane separates the triangle's
            # corners, or the two faces' signs differ at a corner
            Lp = lights.tri.reshape(-1, 3)
            sd0 = ((Lp[None] - v0[:, None]) * n0[:, None]).sum(-1).view(-1, K, 3)
            sd1 = ((Lp[None] - v0[:, None]) * n1[:, None]).sum(-1).view(-1, K, 3)
            cut0 = (sd0.max(-1).values >= 0) & (sd0.min(-1).values <= 0)
            cut1 = (sd1.max(-1).values >= 0) & (sd1.min(-1).values <= 0)
            allowed = boundary | ((sd0[..., 0] > 0) != (sd1[..., 0] > 0)).any(1) | cut0.any(1) | cut1.any(1)
        # ---- chunks and their candidate edges: face-plane offsets of the 8 box corners as one matrix product
        C = self.chunk
        nc = (n + C - 1) // C
        pad = nc * C - n
        xp = torch.cat([x, x[-1:].expand(pad, 3)]) if pad else x
        xc = xp.view(nc, C, 3)
        lo, hi = xc.min(1).values, xc.max(1).values                            # (nc,3)
        bits = torch.tensor([[(i >> k) & 1 for k in range(3)] for i in range(8)], device=dev, dtype=torch.bool)
        corners = torch.where(bits[None], hi[:, None], lo[:, None]).reshape(-1, 3)   # (nc*8,3)
        cen0 = corners.mean(0)
        cr_rel = corners - cen0
        v0r = v0 - cen0
        c0n, c1n = (v0r * n0).sum(-1), (v0r * n1).sum(-1)                      # plane offsets
        # tolerance keeps the prefilter conservative under float rounding (|n| scaled)
        tol0 = 1e-6 * n0.norm(dim=-1) * (1 + v0r.norm(dim=-1))
        tol1 = 1e-6 * n1.norm(dim=-1) * (1 + v0r.norm(dim=-1))
        cand = torch.zeros((nc, E.shape[0]), dtype=torch.bool, device=dev)
        step = max(1, int(4e7 // (E.shape[0] * 8)))
        for q0 in range(0, nc, step):
            q1 = min(nc, q0 + step)
            cr_ = cr_rel[q0 * 8:q1 * 8]
            sd0 = (cr_ @ n0.T - c0n).view(q1 - q0, 8, -1)                       # (s,8,E)
            sd1 = (cr_ @ n1.T - c1n).view(q1 - q0, 8, -1)
            st0 = (sd0.max(1).values >= -tol0) & (sd0.min(1).values <= tol0)
            st1 = (sd1.max(1).values >= -tol1) & (sd1.min(1).values <= tol1)
            cand[q0:q1] = (boundary[None] | ((sd0[:, 0] > 0) != (sd1[:, 0] > 0)) | st0 | st1) & allowed[None]
            del sd0, sd1
        pairs = torch.nonzero(cand)                                            # (M,2) sorted by chunk
        counts = torch.bincount(pairs[:, 0], minlength=nc)
        counts_h = counts.cpu().tolist()                                       # the one host sync
        starts = [0]
        for cnt in counts_h:
            starts.append(starts[-1] + cnt)
        # ---- score points against their chunk's candidates. Everything is a dot product between the point and
        # per-edge vectors (batched matmuls) in coordinates relative to the chunk centre:
        #   s_f = n_f.(v0 - x), |d0 x d1|^2 = |d0|^2 |d1|^2 - (d0.d1)^2, (d0 x d1).cp = det(v0,v1,c) - x.N  with
        #   N = v0 x v1 + v1 x c + c x v0, and Binet-Cauchy for the light-cone "between" tests.
        pick = torch.zeros(nc * C, dtype=torch.long, device=dev)
        prob = torch.zeros(nc * C, device=dev)
        ok = torch.zeros(nc * C, dtype=torch.bool, device=dev)
        boost = torch.zeros(nc * C, device=dev)      # per point: arc weight on edges inside an emitter cone
        self.last_boost = boost
        ownp = torch.cat([own, own[-1:].expand(pad, 3)]) if pad else own
        Ngp = torch.cat([Ng, Ng[-1:].expand(pad, 3)]) if pad else Ng
        movp = None if moving is None else (torch.cat([moving, moving[-1:].expand(pad)]) if pad else moving)
        budget = self.max_cells / max(K + 1, 1) * 3
        bmm = torch.bmm
        q0 = 0
        while q0 < nc:
            lmax, q1 = 0, q0
            while q1 < nc and ((q1 - q0 + 1) * C * max(lmax, counts_h[q1], 1) <= budget or q1 == q0):
                lmax = max(lmax, counts_h[q1])
                q1 += 1
            if lmax == 0:
                q0 = q1
                continue
            gsz = q1 - q0
            idx = torch.full((gsz, lmax), -1, dtype=torch.long, device=dev)
            for j in range(gsz):
                cnt = counts_h[q0 + j]
                if cnt:
                    idx[j, :cnt] = pairs[starts[q0 + j]:starts[q0 + j] + cnt, 1]
            valid_e = idx >= 0
            ei = idx.clamp_min(0)                                              # (g,L)
            cen = xc[q0:q1].mean(1, keepdim=True)                              # (g,1,3)
            X = xc[q0:q1] - cen                                                # (g,C,3) points, chunk-relative
            A, B = v0[ei] - cen, v1[ei] - cen                                  # (g,L,3) edge endpoints
            N0, N1 = n0[ei], n1[ei]
            XX = (X * X).sum(-1, keepdim=True)                                 # (g,C,1)
            XA, XB = bmm(X, A.transpose(1, 2)), bmm(X, B.transpose(1, 2))      # (g,C,L)
            AA, BB, AB = [(u * v).sum(-1)[:, None] for u, v in ((A, A), (B, B), (A, B))]   # (g,1,L)
            s0 = (N0 * A).sum(-1)[:, None] - bmm(X, N0.transpose(1, 2))
            s1 = (N1 * A).sum(-1)[:, None] - bmm(X, N1.transpose(1, 2))
            sil = boundary[ei][:, None] | ((s0 > 0) != (s1 > 0))
            dd0 = (AA - 2 * XA + XX).clamp_min(0)                              # |d0|^2
            dd1 = (BB - 2 * XB + XX).clamp_min(0)
            d01 = AB - XA - XB + XX                                            # d0.d1
            crn = (dd0 * dd1 - d01 * d01).clamp_min(0).sqrt()                  # |d0 x d1|
            ang = torch.atan2(crn, d01)
            ng = Ngp[q0 * C:q1 * C].view(gsz, C, 3)
            xng = (X * ng).sum(-1, keepdim=True)
            above = (bmm(ng, A.transpose(1, 2)) - xng > 0) | (bmm(ng, B.transpose(1, 2)) - xng > 0)
            ow = ownp[q0 * C:q1 * C].view(gsz, C, 1, 3)
            Eg = E[ei][:, None]                                                # (g,1,L,2)
            mine = ((Eg[..., 0:1] == ow) | (Eg[..., 1:2] == ow)).any(-1)
            use = sil & above & ~mine & (crn > 1e-12) & valid_e[:, None]
            if self.dynamic is not None:
                # only edges that move, or any edge seen from a point whose own triangle moves, have a nonzero
                # derivative; static edges seen from static points (e.g. light outlines over a fixed floor) are
                # skipped instead of taking most of the samples
                e_dyn = self.dynamic[E[ei]].any(-1)[:, None]                  # (g,1,L)
                p_dyn = self.dynamic[ow[:, :, 0]].any(-1)[..., None]           # (g,C,1)
                if movp is not None:                                           # a predecessor on the path moves
                    p_dyn = p_dyn | movp[q0 * C:q1 * C].view(gsz, C)[..., None]
                use = use & (e_dyn | p_dyn)
            w = ang * use
            imp = torch.full_like(w, 0.0 if light_only else self.base_weight)
            if K:
                dn0, dn1 = dd0.sqrt(), dd1.sqrt()
                AxB = torch.cross(A, B, dim=-1)                                # (g,L,3)
                for k in range(K):
                    Lc = lc[k] - cen                                           # (g,1,3)
                    Nk = AxB + torch.cross(B, Lc.expand_as(B), dim=-1) + torch.cross(Lc.expand_as(A), A, dim=-1)
                    Tk = (AxB * Lc).sum(-1)[:, None]                           # det(A,B,Lc)  (g,1,L)
                    hcr = Tk - bmm(X, Nk.transpose(1, 2))                      # (d0 x d1).cp
                    h = hcr / crn.clamp_min(1e-20)                             # signed plane distance of the centre
                    XL = (X * Lc).sum(-1, keepdim=True)                        # (g,C,1)
                    LL = (Lc * Lc).sum(-1, keepdim=True)
                    cpcp = LL - 2 * XL + XX                                    # |cp|^2
                    dist = cpcp.clamp_min(0).sqrt()
                    LA, LB = bmm(Lc, A.transpose(1, 2)), bmm(Lc, B.transpose(1, 2))   # (g,1,L)
                    cpd0 = LA - XL - XA + XX                                   # cp.d0
                    cpd1 = LB - XL - XB + XX
                    qn = (cpcp - h * h).clamp_min(1e-24).sqrt()
                    tolk = lr[k] / dist.clamp_min(1e-9)
                    b0 = (dd0 * cpd1 - d01 * cpd0) / (crn * dn0 * qn).clamp_min(1e-30) >= -tolk
                    b1 = (cpd0 * dd1 - cpd1 * d01) / (crn * dn1 * qn).clamp_min(1e-30) >= -tolk
                    near = (h.abs() <= lr[k]) & b0 & b1 & (dn0.minimum(dn1) < dist + lr[k])
                    # three-tier boost instead of the binary near: 0 outside the emitter cone, 1/2 where the
                    # arc crosses the cone boundary, 1 when both endpoints lie inside it.
                    cos0 = (cpd0 / (dist * dn0).clamp_min(1e-30)).clamp(-1.0, 1.0)
                    cos1 = (cpd1 / (dist * dn1).clamp_min(1e-30)).clamp(-1.0, 1.0)
                    imp = imp + _cone_tier(cos0, cos1, tolk * tolk, near)
            if getattr(self, 'debug', False):
                self._imp_dbg = getattr(self, '_imp_dbg', {})
                self._imp_dbg[q0] = imp.expand_as(w).reshape(gsz * C, lmax)
            boost[q0 * C:q1 * C] = (w * (imp - (0.0 if light_only else self.base_weight))).reshape(gsz * C, lmax).sum(1) if K else 0.0
            w = (w * imp).reshape(gsz * C, lmax)
            tot = w.sum(1)
            cdf = torch.cumsum(w, 1) / tot.clamp_min(1e-30)[:, None]
            u = torch.rand(gsz * C, 1, generator=g, device=dev)
            pk = torch.searchsorted(cdf.contiguous(), u).squeeze(1).clamp_max(lmax - 1)
            sl = slice(q0 * C, q1 * C)
            pick[sl] = ei.repeat_interleave(C, 0)[torch.arange(gsz * C, device=dev), pk]
            prob[sl] = w.gather(1, pk[:, None]).squeeze(1) / tot.clamp_min(1e-30)
            if getattr(self, 'debug', False):
                self.boosted = getattr(self, 'boosted', torch.zeros(nc * C, dtype=torch.bool, device=dev))
                if self.boosted.shape[0] != nc * C:
                    self.boosted = torch.zeros(nc * C, dtype=torch.bool, device=dev)
                self.boosted[sl] = self._imp_dbg[q0].gather(1, pk[:, None]).squeeze(1) > self.base_weight * 1.5
            ok[sl] = tot > 0
            q0 = q1
        return pick[:n], prob[:n], ok[:n] & (prob[:n] > 0)

    @torch.no_grad()
    def _primary(self, renderer, cam, xy, opt):
        """Camera rays through pixel positions xy (n,2): rays origin/direction, surface points, lobes, hit mask."""
        sc, dev = renderer.scene, xy.device
        o = torch.as_tensor(cam.origin, dtype=torch.float32, device=dev).expand(xy.shape[0], 3)
        d = camera_dirs(cam, xy)
        hits = renderer.rt_scene.trace(rt.make_rays(o, d, 0.0, opt.tmax))
        sp = interp.surface_points(hits, d, sc.verts.detach(), sc.faces, sc.normals, sc.uvs, sc.mat_id)
        lb, hit = self._lobes(renderer, sp, sp.valid)
        return o, d, sp, lb, hit

    @staticmethod
    def _lobes(renderer, sp, valid):
        params = renderer.mats.gather(sp.mat_id, sp.uv)
        nv = (sp.Ns * sp.wo).sum(-1).clamp_min(1e-4)
        lb = openpbr.lobes({k: v.detach() for k, v in params.items()}, nv, sss_separate=False)
        return lb, valid & (lb.emission.abs().sum(-1) == 0)

    @torch.no_grad()
    def _pick(self, renderer, sp, hit, g, moving=None):
        """One silhouette edge per surface point (see _pick_edges): offset points x, edge index, probability, valid.
        Only points that hit a surface take part: the work of _pick_edges is (chunk size x area covered x candidate
        edges), independent of the number of points, and misses (92 % of a portrait's pixels) used to fill whole
        chunks around a stand-in point."""
        n = sp.P.shape[0]
        dev = sp.P.device
        # all edge geometry is taken from the offset point that the renderer's shadow / bounce rays start from:
        # silhouettes seen from the bare surface point differ for nearly edge-on faces, and grazing rays from the
        # offset origin then hit those faces just before the edge (fine meshes lost ~15 % of the boundary)
        x = interp.offset_ray_origin(sp.P.detach(), sp.Ng, sp.Ng)
        ei = torch.zeros(n, dtype=sp.prim.dtype, device=dev)
        pe = torch.zeros(n, device=dev)
        okp = torch.zeros(n, dtype=torch.bool, device=dev)
        self.point_boost = torch.zeros(n, device=dev)
        hidx = torch.nonzero(hit).squeeze(1)
        if hidx.numel() == 0:
            return x, ei, pe, okp
        xh = x[hidx]
        order = torch.argsort(_morton3(xh))
        sel = hidx[order]
        ei_s, pe_s, ok_s = self._pick_edges(renderer, x[sel], sp.prim[sel], sp.Ng[sel], g,
                                            None if moving is None else moving[sel])
        ei[sel], pe[sel], okp[sel] = ei_s, pe_s, ok_s
        lbst = getattr(self, 'last_boost', None)
        if lbst is not None and lbst.shape[0] >= sel.numel():
            self.point_boost[sel] = lbst[:sel.numel()]
        self.point_boost = torch.where(hit & okp, self.point_boost, torch.zeros_like(pe))
        if getattr(self, 'debug', False):
            bst = torch.zeros(n, dtype=torch.bool, device=dev)
            bst[sel] = self.boosted[:sel.numel()]
            self.boosted_pts = bst
        return x, ei, pe, okp

    @torch.no_grad()
    def _points(self, renderer, cam, xy, opt, g):
        """Primary hits for pixel positions xy (n,2) and one picked edge per point."""
        o, d, sp, lb, hit = self._primary(renderer, cam, xy, opt)
        x, ei, pe, okp = self._pick(renderer, sp, hit, g)
        return o, d, sp, lb, hit, x, ei, pe, okp

    @torch.no_grad()
    def _allocate(self, renderer, cam, view, grad_image, n_points, opt, g):
        """Two-pass pixel allocation. Pilot: one point per b x b pixel block (about pilot x n_points points) scores
        the block by |adjoint| x the arc weight of its point's movable edges inside an emitter cone; scores are
        spread to the 3x3 neighbourhood (a one-point pilot misses parts of thin penumbrae). Main points are drawn
        from q = (1 - alpha) uniform + alpha score by systematic sampling, uniform inside the block, and weighted by
        block area / (n q) -- unbiased because q > 0 everywhere. Returns xy (n,2) and per-point weights (n,)."""
        H, W = view.hw
        dev = grad_image.device
        b = max(1, math.ceil(math.sqrt(H * W / max(1.0, self.pilot * n_points))))
        bh, bw = math.ceil(H / b), math.ceil(W / b)
        by, bx = torch.meshgrid(torch.arange(bh, device=dev), torch.arange(bw, device=dev), indexing='ij')
        lo = torch.stack([bx.reshape(-1) * b, by.reshape(-1) * b], -1).float()           # block corners (x, y)
        size = torch.stack([(W - lo[:, 0]).clamp(max=b), (H - lo[:, 1]).clamp(max=b)], -1)
        xy0 = lo + torch.rand(lo.shape[0], 2, generator=g, device=dev) * size
        self._points(renderer, cam, xy0, opt, g)
        a = grad_image.detach().abs().sum(-1)
        ap = torch.nn.functional.pad(a, (0, bw * b - W, 0, bh * b - H))
        ablk = ap.view(bh, b, bw, b).sum((1, 3))                                          # |adjoint| per block
        sc_ = (self.point_boost.view(bh, bw) * ablk)[None, None]
        sc_ = torch.nn.functional.max_pool2d(sc_, 3, 1, 1)[0, 0].reshape(-1)
        area = size.prod(-1)
        quni = area / area.sum()
        tot = float(sc_.sum())
        q = quni if tot <= 0 else (1 - self.alpha) * quni + self.alpha * sc_ / tot
        cdf = torch.cumsum(q, 0)
        cdf = cdf / cdf[-1]
        u = (torch.arange(n_points, device=dev) + torch.rand(1, generator=g, device=dev)) / n_points
        blk = torch.searchsorted(cdf, u).clamp_max(q.numel() - 1)
        xy = lo[blk] + torch.rand(n_points, 2, generator=g, device=dev) * size[blk]
        self.alloc = dict(block=b, pilot_points=lo.shape[0], active=float((sc_ > 0).float().mean()))
        return xy, area[blk] / (n_points * q[blk])

    def sample(self, renderer, view: View, grad_image: torch.Tensor, n_points: int, opt, seed=0, eps=None, bounces=0):
        """Surrogate scalar (differentiable in renderer.scene.verts) and diagnostics. eps: side-ray rotation (rad);
        it must stay below the angular size of the thinnest lit sliver (umbra onsets) and above float noise.
        bounces > 0: also the shadow-edge terms at the path vertices of depth 1..bounces (indirect shadows: a moving
        occluder changes the light reaching the vertex, weighted by the throughput of the path so far)."""
        from dataclasses import replace
        eps = self.eps if eps is None else eps
        sc = renderer.scene
        V = sc.verts
        cam = view.camera
        H, W = view.hw
        dev = V.device
        g = torch.Generator(device=dev)
        g.manual_seed((int(seed) * 2654435761 + 54321) & 0x7FFFFFFF)
        with torch.no_grad():
            pix_w = None
            if self.pilot > 0:
                xy, pix_w = self._allocate(renderer, cam, view, grad_image, n_points, opt, g)
            else:
                # pixel-stratified positions (equal count per pixel, random pixel order for the remainder): the weights
                # have both signs (a shadow brightens on one side, darkens on the other) and the net sum cancels, so
                # uneven pixel coverage was most of the seed-to-seed noise
                pix = torch.arange(n_points, device=dev) % (H * W)
                pix = torch.randperm(H * W, generator=g, device=dev)[pix] if n_points % (H * W) else pix
                xy = torch.stack([pix % W, pix // W], -1).float() + torch.rand(n_points, 2, generator=g, device=dev)
            o, d, sp, lb, hit = self._primary(renderer, cam, xy, opt)
            px = xy[:, 0].long().clamp(0, W - 1)
            py = xy[:, 1].long().clamp(0, H - 1)
            dens = (H * W / n_points) if pix_w is None else pix_w[:, None]
            w3 = grad_image.detach()[py, px] * dens                                  # (n,3) adjoint x pixel density
            verts = []
            chain = [(sp.prim, o, d)]                    # (triangle, ray origin, ray direction) of the path's vertices by depth
            if bounces > 0 and opt.max_depth >= 2:
                # follow the camera paths and keep their vertices of depth 1..min(bounces, max_depth - 1)
                def hook(depth, sp_, hit_, beta_, rays_):
                    if depth <= bounces:
                        chain.append((sp_.prim, rays_[:, 0:3].clone(), rays_[:, 4:7].clone()))
                        if depth <= opt.max_depth - 1:
                            verts.append((depth, sp_, hit_, beta_.clone(), rays_[:, 0:3].clone(), rays_[:, 4:7].clone()))
                renderer._wave = (n_points, 1)
                gv = torch.Generator(device=dev)
                gv.manual_seed((int(seed) * 197 + 3) & 0x7FFFFFFF)
                renderer.vertex_hook = hook
                try:
                    renderer.trace_paths(rt.make_rays(o, d, 0.0, opt.tmax), gv, opt)
                finally:
                    renderer.vertex_hook = None
        sur, info = self._vertex_term(renderer, sp, lb, hit, o, d, w3, opt, 0, g, eps, seed)
        valid_all = [info['valid']]
        for depth, sp_, hit_, beta_, ro, rd in verts:
            with torch.no_grad():
                lb_, hit_ = self._lobes(renderer, sp_, sp_.valid & hit_)
            follow = V.requires_grad and self.chain_follow
            delta = self._chain_delta(V, sc.faces, chain, depth) if follow else None
            moving = None
            if follow and self.dynamic is not None:        # moves if any triangle on the path up to here moves
                moving = torch.zeros(n_points, dtype=torch.bool, device=dev)
                for prim_k, _, _ in chain[:depth + 1]:
                    moving |= self.dynamic[sc.faces[prim_k.clamp_min(0)]].any(-1)
            s_, i_ = self._vertex_term(renderer, sp_, lb_, hit_, ro, rd, w3 * beta_, opt, depth, g, eps, seed,
                                       ray_delta=delta, moving=moving)
            sur = sur + s_
            valid_all.append(i_['valid'])
        return sur, dict(valid=valid_all[0], points=n_points, bounce_valid=valid_all[1:])

    @staticmethod
    def _chain_delta(V, faces, chain, upto):
        """Zero-valued, differentiable displacement of the path vertex of depth upto - 1 (the origin of the ray that
        produced vertex `upto`): every vertex is the re-intersection of its fixed ray, whose origin is the previous
        vertex, with its own moving triangle. Without it a vertex only follows its triangle, not its predecessor."""
        delta = None
        for prim, o_, d_ in chain[:upto]:
            tri = V[faces[prim.clamp_min(0)]]
            _, um, vm, okm = interp.moller_trumbore(o_ if delta is None else o_ + delta, d_, tri)
            bw = interp.bary(torch.where(okm, um, um.detach()), torch.where(okm, vm, vm.detach()))
            P = (bw[..., None] * tri).sum(1)
            delta = torch.where(okm[:, None], P - P.detach(), torch.zeros_like(P))
        return delta

    @torch.no_grad()
    def _edge_t(self, renderer, x, v0, v1, g):
        """Edge parameter t with density q: draw `in_cone_frac` of the samples uniformly over the sub-arc whose
        direction from x lies inside an emitter's cone (union over emitters), the rest uniformly over the complement.
        Returns (t, q); divide the estimator weight by q to stay unbiased. Any sub-interval gives an unbiased
        mixture -- the cone interval only concentrates samples where the shadow boundary (the signal) is."""
        n, dev = x.shape[0], x.device
        t = torch.rand(n, generator=g, device=dev)
        q = torch.ones(n, device=dev)
        lights = renderer.lights
        if self.in_cone_frac <= 0.0 or lights is None or lights.tri.shape[0] == 0:
            return t, q
        a, b = v0 - x, v1 - v0
        C, D, E = (a * a).sum(-1), (a * b).sum(-1), (b * b).sum(-1)
        m = self.in_cone_grid
        tg = torch.linspace(0.0, 1.0, m, device=dev)
        inside = torch.zeros(n, m, dtype=torch.bool, device=dev)
        lc = lights.tri.mean(1)                                            # (K,3) emitter centres
        lr = (lights.tri - lc[:, None]).norm(dim=-1).max(1).values         # (K,) radii
        for k in range(lights.tri.shape[0]):
            dL = lc[k] - x                                                 # (n,3) emitter centre - x
            L = (dL * dL).sum(-1).clamp_min(1e-20)
            f = (1.0 - lr[k] * lr[k] / L).clamp(0.0, 1.0)                  # cos^2(cone half-angle) = 1 - (lr/dist)^2
            A, B = (b * dL).sum(-1), (a * dL).sum(-1)                      # d(t).dL = B + tA, |d(t)|^2 = C + 2tD + t^2E
            dp = B[:, None] + tg[None] * A[:, None]
            dp2 = C[:, None] + 2 * tg[None] * D[:, None] + (tg * tg)[None] * E[:, None]
            inside |= (dp >= 0) & (dp * dp >= f[:, None] * L[:, None] * dp2)
        has = inside.any(1)
        if not bool(has.any()):
            return t, q
        first = inside.float().argmax(1)                                   # first grid index inside the union
        last = (m - 1) - inside.flip(1).float().argmax(1)                  # last grid index inside the union
        t_lo, t_hi = tg[first], tg[last]
        width = (t_hi - t_lo) * has.float()
        ok = has & (width > 1.0 / m) & (width < 1.0 - 1.0 / m)             # skip degenerate / near-full intervals
        if not bool(ok.any()):
            return t, q
        p = self.in_cone_frac
        w = width.clamp_min(1e-6).clamp_max(1.0 - 1e-6)
        in_arc = torch.rand(n, generator=g, device=dev) < p
        ti = t_lo + torch.rand(n, generator=g, device=dev) * width        # uniform inside [t_lo, t_hi]
        out_w = (1.0 - width).clamp_min(1e-6)
        s = torch.rand(n, generator=g, device=dev) * out_w                 # uniform over [0,t_lo) U (t_hi,1]
        to = torch.where(s < t_lo, s, s + width)
        tm = torch.where(in_arc, ti, to)
        qm = torch.where(in_arc, p / w, (1.0 - p) / out_w)
        t = torch.where(ok, tm, t)
        q = torch.where(ok, qm, q)
        self.last_tmix = dict(active=float(ok.float().mean()),
                              width=float((width * ok).sum() / ok.sum().clamp_min(1)))
        return t, q

    def _vertex_term(self, renderer, sp, lb, hit, ray_o, ray_d, w3, opt, depth, g, eps, seed, ray_delta=None, moving=None):
        """Shadow-edge surrogate at surface points sp (one picked edge each). w3 (n,3): adjoint x pixel density x
        throughput arriving at the point; ray_o / ray_d: the ray that produced the point (the point follows its own
        surface through its re-intersection; ray_delta: the differentiable displacement of the ray origin)."""
        from dataclasses import replace
        sc = renderer.scene
        V = sc.verts
        n_points = sp.P.shape[0]
        dev = V.device
        with torch.no_grad():
            x, ei, pe, okp = self._pick(renderer, sp, hit, g, moving)
            # everything below only matters for points that hit a surface and got an edge (8 % of a portrait's samples):
            # trace, evaluate and weigh only those; the surrogate is a plain sum, so no scatter back is needed
            vi = torch.nonzero(hit & okp).squeeze(1)
            if vi.numel() == 0:
                return V.sum() * 0.0, dict(valid=0.0)
            sp, lb = _take(sp, vi), _take(lb, vi)
            x, ei, pe, w3, ray_o, ray_d = x[vi], ei[vi], pe[vi], w3[vi], ray_o[vi], ray_d[vi]
            ray_delta = None if ray_delta is None else ray_delta[vi]
            hit, okp = hit[vi], okp[vi]
            n_points = vi.numel()
            e = self.edges[ei]
            Vd = V.detach()
            v0, v1 = Vd[e[:, 0]], Vd[e[:, 1]]
            t, q_t = self._edge_t(renderer, x, v0, v1, g)              # in-cone mixture; weight divides by q_t
            p = v0 + t[:, None] * (v1 - v0)
            dv = p - x
            dist = dv.norm(dim=-1).clamp_min(1e-12)
            w_dir = dv / dist[:, None]
            m = torch.cross(v0 - x, v1 - x, dim=-1)
            m = m / m.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            ev = v1 - v0
            jac = (ev - (ev * w_dir).sum(-1, keepdim=True) * w_dir).norm(dim=-1) / dist
            front = ((w_dir * sp.Ng).sum(-1) > 0) & ((w_dir * sp.Ns).sum(-1) > 0)
            o_sh = x
            sh = rt.make_rays(o_sh, w_dir, 0.0, 1.0)
            sh[:, 7] = dist * (1 - 1e-3)                                       # stop short of the edge
            valid = hit & okp & front & ~renderer.rt_scene.occluded(sh)
            # incoming radiance just on either side of the edge (rotate by +-eps about the arc normal)
            wp = w_dir + eps * m
            wm = w_dir - eps * m
            wp, wm = wp / wp.norm(dim=-1, keepdim=True), wm / wm.norm(dim=-1, keepdim=True)
            dirs = torch.cat([wp, wm])
            rays = rt.make_rays(torch.cat([o_sh, o_sh]), dirs, 0.0, opt.tmax)
            rays[:, 7] = torch.where(torch.cat([valid, valid]), rays[:, 7], torch.zeros_like(rays[:, 7]))
            sub = replace(opt, max_depth=max(0, opt.max_depth - 1 - depth), film_transparent=False)   # not camera rays
            renderer._wave = (2 * n_points, 1)
            gp = torch.Generator(device=dev)
            gp.manual_seed((int(seed) * 131 + 7 + 1009 * depth) & 0x7FFFFFFF)
            Lin, _ = renderer.trace_paths(rays, gp, sub)
            fpl, _ = openpbr.eval_bsdf(lb, sp.Ns, sp.wo, wp, return_pdf=False)
            fmi, _ = openpbr.eval_bsdf(lb, sp.Ns, sp.wo, wm, return_pdf=False)
            gplus = fpl * (sp.Ns * wp).sum(-1).clamp_min(0)[:, None] * Lin[:n_points]
            gminus = fmi * (sp.Ns * wm).sum(-1).clamp_min(0)[:, None] * Lin[n_points:]
            jump = gminus - gplus
            wgt = (w3 * jump).sum(-1) * jac / pe.clamp_min(1e-30) / q_t
            wgt = torch.where(valid, wgt, torch.zeros_like(wgt))
            if getattr(self, 'debug', False):
                self.last = dict(wgt=wgt, x=x, p=p, ei=ei, prim=sp.prim, gplus=gplus, gminus=gminus, depth=depth)
        # differentiable direction to the edge point. The shading point follows the surface like the interior term
        # does (fixed ray re-intersected with the moving triangle): when the receiver moves with the occluder
        # (self-shadowing, attached shadows) the relative motion, not the occluder's alone, moves the boundary.
        pq = V[e[:, 0]] + t[:, None] * (V[e[:, 1]] - V[e[:, 0]])
        xq = x
        if V.requires_grad:
            tri = V[sc.faces[sp.prim.clamp_min(0)]]
            _, um, vm, okm = interp.moller_trumbore(ray_o if ray_delta is None else ray_o + ray_delta, ray_d, tri)
            bw = interp.bary(torch.where(okm, um, um.detach()), torch.where(okm, vm, vm.detach()))
            Pq = (bw[..., None] * tri).sum(1)
            xq = x + torch.where((valid & okm)[:, None], Pq - Pq.detach(), torch.zeros_like(Pq))
        dq = pq - xq
        wq = dq / dq.norm(dim=-1, keepdim=True)
        surrogate = (wgt * (m * wq).sum(-1)).sum()
        return surrogate, dict(valid=float(valid.float().mean()))


def _take(obj, idx):
    """Rows idx of a dataclass of per-point tensors (SurfacePoint, Lobes); other fields are kept."""
    import dataclasses
    return type(obj)(**{f.name: (getattr(obj, f.name)[idx] if torch.is_tensor(getattr(obj, f.name)) else getattr(obj, f.name))
                        for f in dataclasses.fields(obj)})


def secondary_backward(renderer, view, grad_image, n_points=20000, opt=None, seed=0,
                       sampler: SecondaryEdgeSampler | None = None, retain_graph=False, bounces=0):
    """Accumulate the secondary-visibility (shadow / occlusion edge) term of d(loss)/d(verts)."""
    from .integrator import RenderOptions
    sampler = sampler or SecondaryEdgeSampler(renderer.scene.faces)
    opt = opt or RenderOptions(max_depth=2)
    sur, info = sampler.sample(renderer, view, grad_image, n_points, opt, seed, bounces=bounces)
    if sur is not None and sur.requires_grad:
        sur.backward(retain_graph=retain_graph)
    return info
