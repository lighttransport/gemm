"""Move a fitted GNM Body onto the outline of its picture. Needs PyTorch and OpenCV.

For tight clothes or bare skin only: the whole outline is matched, so loose clothes, a coat or a
wide hair style would make the body larger. SAM 3D Body's 2D keypoints are its 3D keypoints
projected, so the outline is the evidence in the picture that the estimate has not used.
The estimate is the prior. On 32 rendered bodies with known truth, joints after alignment went
from 26 to 22 mm, and shape at a known height from 13 to 10 mm (ESTIMATION_PLAN.md).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

FLIP = np.array([1., -1., -1.])   # y-up to SAM 3D Body camera axes
# Scales of one "sigma": outline pixels, joint rotation (rad), shape latent, translation (m).
PIXEL, TURN, SHAPE, MOVE = 2., .12, 3., .1
REACH = 25.                        # farthest outline match, pixels
ROUNDS, STEPS = 6, 2


def latent(fit, identity) -> np.ndarray:
    """The fitter's latent [269] behind an identity [352]."""
    values = np.asarray(identity, np.float64)[fit.ids]
    mapping = fit.g.data["skeletal_pca_mapping"].astype(np.float64)
    bones = np.linalg.lstsq(mapping.T, values[:fit.skel], rcond=None)[0]
    return np.concatenate([bones, values[fit.skel:]])


def project(vertices, camera: dict) -> np.ndarray:
    """Pixels [V,2] of y-up vertices for {focal_px, cam_t, size: (width, height)}."""
    v = vertices * FLIP + np.asarray(camera["cam_t"], np.float64)
    return camera["focal_px"] * v[:, :2] / v[:, 2:] + np.asarray(camera["size"], np.float64) / 2


def silhouette(points, tris, size) -> np.ndarray:
    mask = np.zeros((size[1], size[0]), np.uint8)
    fixed = np.round(points * 8).astype(np.int32)
    for triangle in tris:
        cv2.fillConvexPoly(mask, fixed[triangle], 1, 8, 3)
    return mask


def overlap(a, b) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def _rim(mask):
    """Boundary pixels (x, y) and their outward unit normals."""
    y, x = np.nonzero(mask & ~cv2.erode(mask, np.ones((3, 3), np.uint8)))
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)
    g = np.stack([cv2.Sobel(soft, cv2.CV_32F, 1, 0)[y, x], cv2.Sobel(soft, cv2.CV_32F, 0, 1)[y, x]], 1)
    return np.stack([x, y], 1).astype(np.float64), -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def _match(a, normals_a, b, normals_b):
    """For each point of a: the nearest point of b that faces the same way, or -1."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(b).query(a, k=8, distance_upper_bound=REACH)
    ok = np.isfinite(d) & ((normals_b[np.minimum(i, len(b) - 1)] * normals_a[:, None]).sum(-1) > .5)
    return np.where(ok.any(1), i[np.arange(len(a)), ok.argmax(1)], -1)


def fit_outline(fit, identity, rotations, translation, alpha, camera: dict):
    """(identity [352], rotations [64,3], translation [3], report) that agree better with ``alpha`` [H,W].

    ``camera`` is {focal_px, cam_t, size}; y-up vertices go through it as SAM 3D Body's do.
    """
    from scipy.spatial import cKDTree
    g, tris = fit.g, fit.g.data["triangles"]
    alpha = (np.asarray(alpha) > 0).astype(np.uint8)
    size = (alpha.shape[1], alpha.shape[0])
    if tuple(camera["size"]) != size:
        raise ValueError("outline and camera have different picture sizes")
    goal, goal_n = _rim(alpha)
    if len(goal) < 100:
        raise ValueError("the outline is too small to fit to")
    full = g.evaluator(identity_ids=fit.ids)
    free, k = torch.as_tensor(fit.free, device=g.device), len(fit.free)
    z = latent(fit, identity)
    rot, t = np.array(rotations, np.float64), np.array(translation, np.float64)
    z0, rot0, t0 = g.array(z), g.array(rot), g.array(t)
    cam, flip = g.array(camera["cam_t"]), g.array(FLIP)
    centre = g.array(np.asarray(size, np.float64) / 2)

    def shown(z, rot, t):
        with torch.no_grad():
            v = full(fit.shape(g.array(z)), g.array(rot)[None], g.array(t)[None])[0][0].cpu().numpy()
        return project(v.astype(np.float64), camera)

    before = None
    for _ in range(ROUNDS):
        points = shown(z, rot, t)
        mask = silhouette(points, tris, size)
        before = overlap(mask, alpha) if before is None else before
        edge, edge_n = _rim(mask)
        if not len(edge):
            raise ValueError("the body is not in the picture")
        near = cKDTree(points).query(edge)[1]           # the vertex that draws each boundary pixel
        out = _match(edge, edge_n, goal, goal_n)        # body outline -> picture
        back = _match(goal, goal_n, edge, edge_n)       # picture outline -> body
        ids = np.concatenate([near[out >= 0], near[back[back >= 0]]])
        if len(ids) < 100:
            raise ValueError("the body and the outline do not overlap enough to fit")
        ids, index = np.unique(ids, return_inverse=True)
        part = g.evaluator(ids, identity_ids=fit.ids)
        target = g.array(np.concatenate([goal[out[out >= 0]], goal[back >= 0]]))
        normal = g.array(np.concatenate([goal_n[out[out >= 0]], goal_n[back >= 0]]))
        index = torch.as_tensor(index, device=g.device)
        zg, rg, tg = g.array(z), g.array(rot), g.array(t)

        def residual(x):
            r = rg.index_add(0, free, x[3:3 + 3 * k].reshape(k, 3))
            tt, zz = tg + x[:3], zg + x[3 + 3 * k:]
            q = part(fit.shape(zz), r[None], tt[None])[0][0] * flip + cam
            q = camera["focal_px"] * q[:, :2] / q[:, 2:] + centre
            off = ((q[index] - target) * normal).sum(-1) / PIXEL
            off = off / torch.sqrt(1 + (off / 4) ** 2).detach()     # far matches count less
            return torch.cat([off / len(off) ** .5, ((r - rot0)[free] / TURN).reshape(-1) / (3 * k) ** .5,
                              (zz - z0) / SHAPE / len(zz) ** .5, (tt - t0) / MOVE / 3 ** .5])

        x = g.array(np.zeros(3 + 3 * k + len(z)))
        eye, damp = torch.eye(len(x), dtype=x.dtype, device=x.device), 1e-3
        for _ in range(STEPS):
            r = residual(x)
            cost = float(r @ r)
            J = torch.func.vmap(lambda e: torch.func.jvp(residual, (x,), (e,))[1], chunk_size=64)(eye).T.double()
            A, b = J.T @ J, J.T @ r.double()
            for _ in range(4):
                dx = torch.linalg.solve(A + damp * torch.diag(torch.diagonal(A) + 1e-9), -b).to(x.dtype)
                r2 = residual(x + dx)
                if float(r2 @ r2) < cost:
                    x, damp = x + dx, max(damp / 5, 1e-6)
                    break
                damp *= 10
        x = x.cpu().numpy().astype(np.float64)
        t = t + x[:3]
        rot[fit.free] += x[3:3 + 3 * k].reshape(k, 3)
        z = z + x[3 + 3 * k:]
    after = overlap(silhouette(shown(z, rot, t), tris, size), alpha)
    return fit.identity(z), rot, t, {"outline_iou_before": round(before, 4), "outline_iou_after": round(after, 4)}
