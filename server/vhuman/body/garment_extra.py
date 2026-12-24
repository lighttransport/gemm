"""Photographed clothing that belongs to no garment, such as the shirt in an open coat, a tie, an apron or a sash.

It lies on the body as a thin sheet with the picture mapped straight onto it, and ends where the picture's edges are.
Painted on the body alone it would follow the body's large triangles instead.
"""
from __future__ import annotations

import numpy as np

from .garment_fit import _average, depth_layers, weld, welded_normals
from .garment_shell import _spread

MIN_AREA = .003     # square metres; smaller leftovers are mask edges
UNDER = .03         # how far the sheet goes on below the garments around it, in metres


def _pixels(metres, length):
    return max(int(round(length / metres)), 1)


def leftover(alpha, claimed, arms, head, metres):
    """Pixels of the person that are neither a garment nor near an arm or the head (body outlines in the picture)."""
    from scipy.ndimage import binary_dilation, binary_opening, label
    grown = lambda mask, length: binary_dilation(mask, iterations=_pixels(metres, length)) if mask.any() else mask
    free = alpha & ~grown(claimed, .004) & ~grown(arms, .02) & ~grown(head, .01)
    free = binary_opening(free, iterations=_pixels(metres, .006))
    pieces, count = label(free)
    size = np.bincount(pieces.ravel(), minlength=count + 1) * metres ** 2
    size[0] = 0
    return (size >= MIN_AREA)[pieces]


def build(vertices, faces, pixels, limbs, image, tops, legwear, metres, offset):
    """(positions, normals, uv, faces, body vertex of each, RGBA texture), or None when nothing is left over.

    ``pixels``: x, y, depth of the body in the picture; ``tops``/``legwear``: masks of the accepted garments."""
    from scipy.ndimage import binary_dilation, binary_erosion, label
    from scipy.spatial import cKDTree
    shape = tops.shape
    outline = lambda use: np.isfinite(depth_layers(pixels, faces[use], shape)[0]) if use.any() else np.zeros(shape, bool)
    arms = outline((limbs.arm[faces] > .5).all(1))
    head = outline((limbs.head[faces] > .5).all(1))
    trunk = ((limbs.arm[faces] < .3) & (limbs.head[faces] < .5) & (limbs.foot[faces] < .5)).all(1)
    free = leftover(image[..., 3] > 127, tops | legwear, arms, head, metres) & outline(trunk)
    centre = pixels[faces].mean(1)
    x, y = (np.clip(np.rint(centre[:, i]).astype(int), 0, shape[1 - i] - 1) for i in (0, 1))
    group = weld(vertices)
    normal = welded_normals(vertices, faces, group)
    front = np.nan_to_num(depth_layers(pixels, faces[trunk], shape)[0], nan=np.inf)
    seen = trunk & (normal[faces].mean(1)[:, 2] > .1) & (centre[:, 2] < front[y, x] + .03)
    # A patch right beside an arm is a hand or sleeve that the estimated pose missed.
    pieces, count = label(free)
    reach = binary_dilation(arms, iterations=_pixels(metres, .06)) if arms.any() else arms
    for i in range(1, count + 1):
        if reach[pieces == i].mean() > .5:
            free[pieces == i] = False
    if free.sum() * metres ** 2 < MIN_AREA:
        return None
    near = binary_dilation(free, iterations=_pixels(metres, UNDER))
    use = faces[seen & binary_dilation(near, iterations=_pixels(metres, .015))[y, x]]
    if not len(use):
        return None
    # Under coats and arms the sheet goes on; at skin and trousers it is cut along the picture's edge.
    solid = binary_dilation(free, iterations=_pixels(metres, .007)) & ~head | (near & (tops | arms) & ~legwear)
    clean = binary_erosion(free, iterations=_pixels(metres, .004))
    colour = _spread(image[..., :3], clean if clean.any() else free)
    # It comes down to the skin at the neck.
    neck = vertices[limbs.head > .5]
    height = np.full(len(vertices), float(offset))
    if len(neck):
        height *= np.clip(cKDTree(neck).query(vertices)[0] / .03, .15, 1)
    points = _average(vertices + normal * height[:, None], faces, group, 2)
    lack = height - np.einsum("ij,ij->i", points - vertices, normal)
    points += normal * np.maximum(lack, 0)[:, None]
    ids, index = np.unique(use, return_inverse=True)
    lo = np.maximum(np.floor(pixels[ids, :2].min(0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(pixels[ids, :2].max(0)).astype(int) + 2, shape[::-1])
    box = slice(lo[1], hi[1]), slice(lo[0], hi[0])
    texture = np.dstack([np.clip(colour, 0, 255).astype(np.uint8), np.uint8(255) * solid])[box]
    uv = (np.clip(pixels[ids, :2], lo, hi - 1) - lo + .5) / (hi - lo)
    return points[ids], normal[ids], uv, index.reshape(-1, 3), ids, texture
