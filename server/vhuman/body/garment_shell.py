"""Trousers grown from the body's own legs, coloured by the picture.

Legs overlap in many pictures and long coats, swords or hands hide parts of them, so an
isolated Pixal3D mesh joins the legs with sheets of cloth or tears. The body already has
two separate, closed legs: its surface is moved outward to the outline seen in the picture.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .garment_back import cloth_texture
from .garment_fit import depth_layers, weld, welded_normals

LEGGED = ("pants", "trousers", "jeans", "shorts", "leggings", "slacks", "chinos", "breeches", "sweatpants", "joggers")
MAX_LOOSE = .05


@dataclass
class Limbs:
    """Share of each body vertex that follows a kind of joint."""
    left_leg: np.ndarray
    right_leg: np.ndarray
    foot: np.ndarray
    arm: np.ndarray
    hips: np.ndarray
    head: np.ndarray
    left_hand: np.ndarray
    right_hand: np.ndarray

    @classmethod
    def from_names(cls, names, joints, weights):
        def share(test):
            return (weights * np.array([bool(test(n.casefold())) for n in names])[joints]).sum(1)
        foot = lambda n: re.search(r"foot|ankle|toe|ball|talocrural|subtalar|tarsal", n)
        leg = lambda n: re.search(r"leg|knee|thigh|shin|calf", n) and not foot(n)
        left = lambda n: re.search(r"left|(^|_)l_", n)
        arm = lambda n: re.search(r"arm|elbow|hand|wrist|thumb|index|middle|ring|pinky|finger", n)
        hand = lambda n: re.search(r"hand|wrist|thumb|index|middle|ring|pinky|finger", n) and "twist" not in n
        return cls(share(lambda n: leg(n) and left(n)), share(lambda n: leg(n) and not left(n)), share(foot), share(arm),
                   share(lambda n: re.search(r"hip|pelvis|(^|_)root$", n)),
                   share(lambda n: re.search(r"neck|head|jaw|eye|teeth|tongue", n)),
                   share(lambda n: hand(n) and left(n)), share(lambda n: hand(n) and not left(n)))

    @property
    def leg(self):
        return self.left_leg + self.right_leg


def is_legged(prompt: str) -> bool:
    words = prompt.casefold().split()
    return bool(words) and words[-1] in LEGGED


def _bands(y, values, at, width=.03):
    """Median of ``values`` along height, evaluated at ``at``."""
    from scipy.ndimage import gaussian_filter1d
    grid = np.arange(at.min() - width, at.max() + 2 * width, width)
    which = np.digitize(y, grid)
    known = [i for i in range(len(grid)) if (which == i).sum() >= 3]
    if not known:
        return np.zeros(len(at))
    line = np.interp(grid, grid[known], [np.median(values[which == i]) for i in known])
    return np.interp(at, grid, gaussian_filter1d(line, 2, mode="nearest"))


def _subdivide(points, faces, weights):
    """Split every triangle into four."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    edges, index = np.unique(edges, axis=0, return_inverse=True)
    ab, bc, ca = index.reshape(3, -1) + len(points)
    a, b, c = faces.T
    faces = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))])
    middle = lambda x: np.concatenate([x, x[edges].mean(1)])
    return middle(points), faces, middle(weights)


def _spread(image, mask):
    """The picture inside ``mask`` continued beyond it."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    index = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    near = image[tuple(index)].astype(np.float64)
    soft = np.stack([gaussian_filter(near[..., c], 4) for c in range(3)], -1)
    return np.where(mask[..., None], near, soft)


def below_coat(coat, metres):
    """Pixels that a ``coat`` mask leaves to the trousers: under its hem, column by column, with 1 cm to spare."""
    rows = np.arange(coat.shape[0])[:, None]
    hem = np.where(coat.any(0), coat.shape[0] - 1 - np.argmax(coat[::-1], axis=0), -1)
    return rows > hem - .01 / metres


def build(vertices, faces, joints, weights, limbs: Limbs, mask, image, project, metres, gap, coat=None):
    """[(name, positions, normals, uv, faces, joints4, weights4, texture)] for front and back, and a report.

    ``coat`` is the mask of the garments worn over the trousers."""
    from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
    shape = mask.shape
    pixels = project(vertices)
    ix = np.clip(np.rint(pixels[:, 0]).astype(int), 0, shape[1] - 1)
    iy = np.clip(np.rint(pixels[:, 1]).astype(int), 0, shape[0] - 1)
    inner = distance_transform_edt(mask) * metres
    outer = distance_transform_edt(~mask) * metres
    seen = outer[iy, ix] < .015
    # Edges of the picture's cloth that are cut off by something in front do not count, only the outline does.
    y = vertices[:, 1]
    cloth_part = (limbs.leg + limbs.hips + limbs.foot > .5) & (limbs.arm < .1)
    if (seen & cloth_part & (limbs.leg > .5)).sum() < 100:
        raise ValueError("trouser mask does not overlap the legs")
    top = float(np.quantile(y[seen & cloth_part], .995))
    hip = float(np.quantile(y[limbs.leg > .5], .98))
    hem = {}
    for side in ("left_leg", "right_leg"):
        own = getattr(limbs, side) + limbs.foot * (_side_of_foot(vertices, limbs, side))
        shin = (getattr(limbs, side) > .5)
        ankle = float(y[shin].min())
        visible = y[shin & seen]
        low = float(np.quantile(visible, .01)) if len(visible) > 30 else None
        hem[side] = (own, ankle, low)
    lows = [h[2] - h[1] for h in hem.values() if h[2] is not None]
    normal = welded_normals(vertices, faces, weld(vertices))
    towards = -np.sign(project(vertices[:1] + [[0, 0, .01]])[0, 2] - project(vertices[:1])[0, 2])  # +z faces the camera
    facing = normal[:, 2] * towards
    # A coat hides the upper part; behind, the trousers go on a little below it. More would poke through in a stride.
    ceiling = np.where(facing < 0, max(top, min(top + .04, hip + .08)), top)
    floor = np.full(len(y), -np.inf)
    for own, ankle, low in hem.values():
        above = (low - ankle) if low is not None else float(np.median(lows))
        # Hems close to the ankle fall onto the shoe.
        floor[own > .5] = ankle + (above if above > .12 else -.045)
    inside = cloth_part & (y >= floor) & (y <= ceiling)
    used = faces[inside[faces].any(1) & cloth_part[faces].all(1)]
    used = used[(y[used] > floor[used] - .06).all(1) & (y[used] < ceiling[used] + .06).all(1)]
    if not len(used):
        raise ValueError("no trouser surface on the body")
    # Room between leg and cloth at the outline, by height and leg.
    loose = np.zeros(len(y))
    flank = np.abs(normal[:, 2]) < .35
    room = np.where(inner[iy, ix] > 0, inner[iy, ix], -outer[iy, ix])
    for side in ("left_leg", "right_leg"):
        leg = getattr(limbs, side) > .5
        at = leg & flank & inside & (np.abs(room) < .07)
        if at.sum() > 20:
            loose[leg] = _bands(y[at], room[at] - gap, y[leg])
    group = weld(vertices)
    offset = gap + np.clip(loose, 0, MAX_LOOSE)
    for _ in range(12):
        offset = _step(offset, used, group)
        normal = _step(normal, used, group)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    points = vertices + normal * offset[:, None]
    points[:, 1] = np.clip(vertices[:, 1], np.where(np.isfinite(floor), floor, -9), ceiling)
    # Compact, joined mesh with dense weights.
    ids, index = np.unique(group[used], return_inverse=True)
    first = np.zeros(group.max() + 1, int)
    first[group[::-1]] = np.arange(len(group))[::-1]
    pick = first[ids]
    dense = np.zeros((len(pick), max(int(joints.max()) + 1, 4)))
    np.add.at(dense, (np.arange(len(pick))[:, None], joints[pick]), weights[pick])
    index = index.reshape(-1, 3)
    index = index[(index[:, 0] != index[:, 1]) & (index[:, 1] != index[:, 2]) & (index[:, 2] != index[:, 0])]
    p, f, w = _subdivide(points[pick], index, dense)
    p[:, [0, 2]] = _step(p, f, np.arange(len(p)))[:, [0, 2]]
    strongest = np.argsort(-w, axis=1)[:, :4]
    w4 = np.take_along_axis(w, strongest, 1)
    w4 /= w4.sum(1, keepdims=True)
    normals = welded_normals(p, f, np.arange(len(p)))
    # The picture colours what the camera sees; the rest gets plain cloth of the same rows.
    q = project(p)
    front, _ = depth_layers(q, f, shape)
    centre = q[f].mean(1)
    cx, cy = (np.clip(np.rint(centre[:, i]).astype(int), 0, shape[1 - i] - 1) for i in (0, 1))
    first_layer = centre[:, 2] < np.nan_to_num(front[cy, cx], nan=np.inf) + .03
    lit = (normals[f].mean(1)[:, 2] * towards > .1) & first_layer & (outer[cy, cx] < .06)
    if coat is not None and coat.any():  # what the coat covers in front would poke through it in a stride
        worn = below_coat(coat, metres)[cy, cx] | (normals[f].mean(1)[:, 2] * towards <= .1)
        f, lit = f[worn], lit[worn]
    lo = np.maximum(np.floor(q[:, :2].min(0)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(q[:, :2].max(0)).astype(int) + 3, shape[::-1])
    plain = cloth_texture(image, mask, (*lo, *hi), 1 / metres)
    clean = binary_erosion(mask, iterations=max(int(.004 / metres), 1))
    picture = _spread(image[..., :3], clean if clean.any() else mask)[lo[1]:hi[1], lo[0]:hi[0]]
    # At its edge the picture turns into its own average, which the back continues; see garment_lining.py.
    even = np.stack([gaussian_filter(picture[..., c].astype(np.float64), .012 / metres) for c in range(3)], -1)
    fade = np.clip(distance_transform_edt(np.pad(np.isfinite(front), 1))[1:-1, 1:-1] * metres / .025, 0, 1)
    fade = fade[lo[1]:hi[1], lo[0]:hi[0], None]
    picture = np.clip(picture * fade + even * (1 - fade), 0, 255).astype(np.uint8)
    uv = (np.clip(q[:, :2], lo, hi - 1) - lo + .5) / (hi - lo)
    out = [(name, p, normals, uv, f[use], strongest, w4, texture)
           for name, use, texture in (("front", lit, picture), ("back", ~lit, plain)) if use.any()]
    return out, {"outline_covered": round(float((np.isfinite(front) & mask).sum() / max(mask.sum(), 1)), 3), "back": "plain cloth", "shape": "body legs",
                 "looseness_m": round(float(np.median(offset[used])), 3)}


def _side_of_foot(vertices, limbs, side):
    """1 for foot vertices closest to this leg's shin."""
    from scipy.spatial import cKDTree
    mine, other = getattr(limbs, side), limbs.right_leg if side == "left_leg" else limbs.left_leg
    a, b = (cKDTree(vertices[x > .5]).query(vertices)[0] for x in (mine, other))
    return (a < b).astype(float)


def _step(values, faces, group):
    from .garment_fit import _average
    return _average(values, faces, group, 1)
