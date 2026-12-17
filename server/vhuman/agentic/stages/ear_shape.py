"""Stage 3a: gradient-free ear shape refit (CMA-ES over a small typed vector per ear).

Parameters per side (ear frame: anterior a, up u, lateral n): length / width stretch about the lobule,
protrusion and flare (hinge rotation about the root, radians), shift (a, u, n in mm). Deformation is
ear_mesh.global_deform, feathered to 0 at the ear root, so the head stays fixed.

Objective (lower is better), all forward renders with the conditioning rasterizer (orthographic):
    (1 - IoU(rendered ear, target ear mask)) on each side view with a target
  + w_front * (1 - IoU(front ear silhouette, the initial front silhouette))   # frontal lock: the portrait fit is
                                                                             # evidence, the ear must not move there
  + w_prior * |params - defaults|^2 (normalized)
Targets: ear masks parsed from side views (BiSeNet left_ear/right_ear), aggregated as a per-pixel median over
several sources; generated sources are soft targets (their IoU term gets weight `generated_weight`).
"""
import numpy as np

from ...reconstruction.ear_mesh import global_deform, smoothstep
from ...reconstruction.mv_conditioning import Frame, ortho_camera
from ...reconstruction.reference import rasterize

PARAMS = [('length', .8, 1.25, 1.), ('width', .8, 1.25, 1.), ('protrusion', -.35, .35, 0.), ('flare', -.3, .3, 0.),
          ('shift_a', -4, 4, 0.), ('shift_u', -4, 4, 0.), ('shift_n', -3, 3, 0.)]


def spec_json(side):
    return {'stage': f'ear_shape_{side}', 'params': [
        {'name': n, 'lo': lo, 'hi': hi, 'default': d, 'region': f'ear_{side}'} for n, lo, hi, d in PARAMS]}


def ear_setup(points, triangles, ear_vertex_mask, side_sign, feather_m=.008):
    """Ear frame and root feather for one side (side_sign: +1 = +x in the head frame)."""
    ear = ear_vertex_mask & (np.sign(points[:, 0] - np.median(points[:, 0])) == side_sign)
    idx = np.nonzero(ear)[0]
    # Root = ear vertices sharing a triangle with a non-ear vertex.
    t = triangles
    mixed = ear[t].any(1) & ~ear[t].all(1)
    root = np.zeros(len(points), bool)
    root[np.unique(t[mixed])] = True
    root &= ear
    p = points[idx]
    origin = points[root].mean(0) if root.any() else p.mean(0)
    lateral = np.array([side_sign, 0., 0.])
    up = np.array([0., 1., 0.])
    up = up - lateral * (up @ lateral)
    up /= np.linalg.norm(up)
    ant = np.cross(up, lateral) * side_sign
    # Anterior must point to the face (+z in the head frame used by the fit); flip if needed.
    if ant[2] < 0:
        ant = -ant
    axes = np.stack([ant, up, lateral], 1)
    from scipy.spatial import cKDTree
    d = cKDTree(points[root]).query(p)[0] if root.any() else np.zeros(len(idx))
    feather = smoothstep(np.clip(d / feather_m, 0, 1))
    return dict(idx=idx, origin=origin, axes=axes, hinge=up, feather=feather, side=side_sign)


def deform(points, setup, v):
    out = points.copy()
    frame = dict(origin=setup['origin'], axes=setup['axes'], hinge=setup['hinge'])
    p = points[setup['idx']]
    shift = np.array([v['shift_a'], v['shift_u'], v['shift_n']]) * 1e-3
    out[setup['idx']] = global_deform(p, frame, setup['feather'], length=v['length'], width=v['width'],
                                      protrusion=v['protrusion'], flare=v['flare'], shift=shift)
    return out


def ear_silhouette(points, triangles, ear_tri, frame, camera, res):
    """Boolean mask of pixels whose visible triangle is an ear triangle."""
    ids, _, _ = rasterize(frame(points), triangles, camera, (res, res))
    m = ids >= 0
    out = np.zeros((res, res), bool)
    out[m] = ear_tri[ids[m]]
    return out


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def median_mask(masks):
    """Per-pixel median vote of several binary target masks (aggregated soft target)."""
    return np.median(np.stack(masks).astype(float), 0) >= .5


class EarObjective:
    """Callable for the Stage 0 loop: render(values) -> dict of IoUs; metric(dict) -> scalar."""

    def __init__(self, points, triangles, ear_vertex_mask, side_sign, targets, *, res=384, w_front=1.,
                 w_prior=.05, generated_weight=.5):
        """targets: list of (view_name, mask [res,res] bool, is_generated)."""
        self.points, self.tri, self.res = points, triangles, res
        self.frame = Frame.fit(points)
        self.setup = ear_setup(points, triangles, ear_vertex_mask, side_sign)
        sel = np.zeros(len(points), bool)
        sel[self.setup['idx']] = True
        self.ear_tri = sel[triangles].all(1)
        # Mixed root faces move with the flap and must take part in occlusion.
        moved = sel[triangles].any(1)
        self.dynamic = np.flatnonzero(moved)
        self.fixed = np.flatnonzero(~moved)
        self.background = {}
        from ...reconstruction.mv_conditioning import VIEWS
        cams = {n: ortho_camera(e, a, res) for n, e, a in VIEWS}
        self.cams = cams
        self.targets = targets
        self.front0 = self.silhouette(points, 'front')
        self.w_front, self.w_prior, self.gw = w_front, w_prior, generated_weight

    def silhouette(self, points, name):
        camera = self.cams[name]
        size = (self.res, self.res)
        if name not in self.background:
            ids, _, z = rasterize(self.frame(self.points), self.tri[self.fixed], camera, size)
            fixed_ids = np.full(size, len(self.tri), np.int32)
            hit = ids >= 0
            fixed_ids[hit] = self.fixed[ids[hit]]
            self.background[name] = fixed_ids, z
        fixed_ids, depth = self.background[name]
        ids, _, z = rasterize(self.frame(points), self.tri[self.dynamic], camera, size)
        hit = ids >= 0
        faces = self.dynamic[ids[hit]]
        # Reference rasterizer keeps the first triangle on exact depth ties.
        hit[hit] = self.ear_tri[faces] & ((z[hit] < depth[hit]) |
                                         ((z[hit] == depth[hit]) & (faces < fixed_ids[hit])))
        return hit

    def render(self, v):
        p = deform(self.points, self.setup, v)
        out = {}
        for name, mask, _ in self.targets:
            out[name] = iou(self.silhouette(p, name), mask)
        out['front_lock'] = iou(self.silhouette(p, 'front'), self.front0)
        out['_prior'] = float(sum(((v[n] - d) / (hi - lo)) ** 2 for n, lo, hi, d in PARAMS))
        return out

    def metric(self, r):
        num = den = 0.
        for name, _, gen in self.targets:
            w = self.gw if gen else 1.
            num += w * (1 - r[name])
            den += w
        return num / max(den, 1e-9) + self.w_front * (1 - r['front_lock']) + self.w_prior * r['_prior']
