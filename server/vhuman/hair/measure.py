"""How close grown strands are to the true ones."""
import numpy as np
from scipy.spatial import cKDTree

from ..reconstruction.reference import Camera
from . import strands
from .grow import _blur, overlap
from .preview import coverage


def pieces(points):
    """Middle and unit direction of every segment, root to tip."""
    d = np.diff(points, axis=1).reshape(-1, 3); m = ((points[:, 1:]+points[:, :-1])/2).reshape(-1, 3); n = np.linalg.norm(d, axis=1); keep = n > 1e-7
    return m[keep], d[keep]/n[keep][:, None]


def direction(true, made, *, near=1.5e-3, k=6):
    """Degrees between true hairs and the made hairs around them (metres apart at most `near`): the local mean directions are compared, as single hairs differ
    even within one brow. `lines` ignores which end is the root. matched: share of true pieces with made hair near them."""
    a, da = pieces(true); b, db = pieces(made); ta, tb = cKDTree(a), cKDTree(b); pick = np.random.default_rng(0).choice(len(a), min(len(a), 3000), replace=False)

    def mean(tree, d, p, signed):
        dist, i = tree.query(p, k=k, distance_upper_bound=near); ok = np.isfinite(dist); v = d[np.minimum(i, len(d)-1)]*ok[..., None]
        if not signed:
            v = v*np.where((v*v[:, :1]).sum(-1, keepdims=True) < 0, -1, 1)
        v = v.sum(1); return v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9), ok.any(1)
    out = {}
    for name, signed in (('direction_deg', True), ('lines_deg', False)):
        u, ok = mean(ta, da, a[pick], signed); v, there = mean(tb, db, a[pick], signed); c = (u*v).sum(1)[ok & there]; out[name] = round(float(np.degrees(np.arccos(np.clip(c if signed else abs(c), -1, 1))).mean()), 1)
    return dict(out, matched=round(float(there.mean()), 3))


def look(centre, yaw, *, focal=3187., distance=1.12, size=(512, 512)):
    """A camera that sees the point from `yaw` degrees to the side (positive: from x > 0), at the scale of the 1024 pixel portraits."""
    a = np.radians(yaw); back = np.array([np.sin(a), 0, np.cos(a)]); right = np.array([np.cos(a), 0, -np.sin(a)])
    return Camera(focal, size[0]/2, size[1]/2, np.asarray(centre)+back*distance, np.stack([right, [0, 1, 0], back])), size


def picture(points, width, camera, size, blur_mm=.5):
    """Coverage of strands seen by a camera, softened."""
    xy, z = camera.project(points); scale = camera.focal/float(np.median(z)); return _blur(coverage(lambda p: ((lambda q: (q[0], -q[1]))(camera.project(p))), points, width, size, scale=scale), blur_mm*1e-3*scale)


def compare(true, true_width, made, made_width, vertices, triangles, *, side=1, yaws=(0, 45, 75)):
    """Report for one brow. The front view (0 degrees) is what the strands were fitted to; the others were not used."""
    c = true[:, 0].mean(0); near = triangles[np.linalg.norm(vertices[triangles].mean(1)-c, axis=1) < .05]; L, M = strands.lengths(true)*1e3, strands.lengths(made)*1e3
    out = dict(direction(true, made), length_mm_true=round(float(np.median(L)), 1), length_mm_made=round(float(np.median(M)), 1), hairs_true=len(true), hairs_made=len(made))
    t, d = cKDTree(true[:, 0]), cKDTree(made[:, 0]).query(true[:, 0], k=8)[1]; i = t.query(true[:, 0], k=8)[1]
    out['length_error'] = round(float(np.median(abs(M[d].mean(1)/L[i].mean(1)-1))), 3)
    for yaw in yaws:
        cam, size = look(c, side*yaw); out[f'overlap_{yaw}'] = round(overlap(picture(true, true_width, cam, size), picture(made, made_width, cam, size)), 3)
    for name, q in (('true', true), ('made', made)):
        h = strands.height(q[::max(len(q)//400, 1), 1:], vertices, near); out[f'inside_{name}'] = round(float((h < 0).mean()), 4); out[f'height_mm_{name}'] = round(float(np.median(h)*1e3), 2)
    return out
