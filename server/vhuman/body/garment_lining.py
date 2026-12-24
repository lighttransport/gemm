"""Cloth and colour for the parts of a garment that the photo does not show.

An arm in front of a coat hides part of it, so Pixal3D leaves a hole there that opens when the arm moves. Such places
get a lining: the body's own surface, moved outward to just below the coat. Its colour, and that of plain backs,
continues the photographed cloth next to it and settles to the garment's usual colour further away.
"""
from __future__ import annotations

import numpy as np

from .garment_fit import _average, depth_layers, weld, welded_normals

REACH = .07         # distance over which the photographed brightness fades into the usual one, in metres
SOFT = 8.           # added to colours before taking logarithms, so that black cloth is not all noise


def spread(vertices, faces, known, values, reach=REACH):
    """``values`` [V,C] of the ``known`` vertices continued over the surface, falling to 0 over about ``reach`` metres."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    group = weld(vertices)
    n = group.max() + 1
    count = np.bincount(group, weights=known, minlength=n)
    fixed = np.stack([np.bincount(group, weights=known * v, minlength=n) for v in np.asarray(values, np.float64).T], 1)
    fixed /= np.maximum(count, 1)[:, None]
    on = count > 0
    if not on.any() or on.all():
        return fixed[group]
    centre = np.zeros((n, 3))
    centre[group] = vertices
    g = group[faces]
    e = np.unique(np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    a, b = np.concatenate([e, e[:, ::-1]]).T
    degree = np.maximum(np.bincount(a, minlength=n), 1)
    w = 4 / degree[a] / np.maximum(((centre[a] - centre[b]) ** 2).sum(1), 1e-8)
    links = coo_matrix((w, (a, b)), (n, n)).tocsr()
    system = diags(np.asarray(links.sum(1)).ravel() + 1 / reach ** 2) - links
    free = np.flatnonzero(~on)
    fixed[free] = splu(system[free][:, free].tocsc()).solve(links[free][:, np.flatnonzero(on)] @ fixed[on])
    return fixed[group]


def tones(vertices, faces, near, tris, colours, base):
    """(log ratio [V,3] between the photographed cloth and its ``base`` colour, continued to the unseen side, known).

    ``tris`` are photographed cloth faces with ``colours``; ``near`` is the body vertex that each cloth vertex follows."""
    total, count = np.zeros((len(vertices), 3)), np.zeros(len(vertices))
    for corner in near[tris].T:
        np.add.at(total, corner, colours)
        np.add.at(count, corner, 1)
    known = count > 0
    ratio = np.zeros_like(total)
    ratio[known] = np.log(total[known] / count[known][:, None] + SOFT) - np.log(base[known] + SOFT)
    # Folds and buttons at the edge should not run around the whole person.
    group = weld(vertices)
    share = np.maximum(_average(known.astype(float), faces, group, 5), 1e-6)
    ratio = np.where(known[:, None], _average(ratio, faces, group, 5) / share[:, None], 0)
    return spread(vertices, faces, known, np.clip(ratio, -2.5, 1.5)), known


def shade(texture, uv, ratio, radius):
    """``texture`` with the log ``ratio`` [N,3] given at ``uv``, softened over ``radius`` pixels."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    height, width = texture.shape[:2]
    x = np.clip((uv[:, 0] * width).astype(int), 0, width - 1)
    y = np.clip((uv[:, 1] * height).astype(int), 0, height - 1)
    count = np.zeros((height, width))
    np.add.at(count, (y, x), 1)
    weight = gaussian_filter(count, radius)
    empty = weight < 1e-6 * weight.max()
    nearest = distance_transform_edt(empty, return_distances=False, return_indices=True)
    out = texture.astype(np.float64)
    for c in range(3):
        total = np.zeros((height, width))
        np.add.at(total, (y, x), ratio[:, c])
        field = (gaussian_filter(total, radius) / np.maximum(weight, 1e-30))[tuple(nearest)]
        out[..., c] = (out[..., c] + SOFT) * np.exp(field) - SOFT
    return np.clip(out, 0, 255).astype(np.uint8)


def ruled_out(pixels, faces, facing, arm, mask, alpha, metres):
    """(body vertices that the picture shows without the garment, such as a shirt front inside an open coat;
    those within 6 cm of an arm in the picture, where the first answer may be wrong because the arm is an estimate).

    Vertices behind an arm, or within 2 cm of one in the picture, are not known; ``pixels`` are x, y, depth."""
    from scipy.ndimage import distance_transform_edt, grey_erosion
    shape = mask.shape
    x = np.clip(np.rint(pixels[:, 0]).astype(int), 0, shape[1] - 1)
    y = np.clip(np.rint(pixels[:, 1]).astype(int), 0, shape[0] - 1)
    front = np.nan_to_num(depth_layers(pixels, faces, shape)[0], nan=np.inf)
    limb = np.nan_to_num(depth_layers(pixels, faces[(arm[faces] > .5).all(1)], shape)[0], nan=np.inf)
    size = lambda reach: 2 * max(int(reach / metres), 1) + 1
    behind, beside = ((arm < .5) & (grey_erosion(limb, size=size(reach))[y, x] < pixels[:, 2] - .01) for reach in (.02, .06))
    visible = (pixels[:, 2] < front[y, x] + .03) & (facing > .1) & ~behind
    return visible & alpha[y, x] & (distance_transform_edt(~mask)[y, x] * metres > .012), beside


class Hem:
    """Lowest height of a garment in every direction around the body, sleeves excluded."""

    def __init__(self, cloth, bins=48):
        from scipy.ndimage import gaussian_filter1d, median_filter
        self.centre = (cloth.min(0) + cloth.max(0)) / 2
        self.bins = bins
        which = self._bin(cloth)
        heights = [cloth[which == i, 1] for i in range(bins)]
        low = np.array([np.quantile(h, .02) if len(h) > 3 else np.nan for h in heights])
        known = np.flatnonzero(np.isfinite(low))
        low = np.interp(np.arange(bins), known, low[known], period=bins)
        self.low = gaussian_filter1d(median_filter(low, 3, mode="wrap"), .8, mode="wrap")

    def _bin(self, p):
        angle = np.arctan2(p[:, 0] - self.centre[0], p[:, 2] - self.centre[2]) / (2 * np.pi) % 1
        return (angle * self.bins).astype(int) % self.bins

    def __call__(self, p):
        return self.low[self._bin(p)]


def build(vertices, faces, wanted, covered, offset, tint, base):
    """(positions, normals, uv, faces, body vertex of each, texture) of cloth over the ``wanted`` body vertices.

    Only the surroundings of places not ``covered`` by the garment itself are built. None when there are none."""
    group = weld(vertices)
    open_ = _average((wanted & ~covered).astype(float), faces, group, 4) > .01
    use = faces[(wanted & open_)[faces].all(1)]
    if not len(use):
        return None
    normal = welded_normals(vertices, faces, group)
    # Smoothed, so that cloth spans the small hollows of the body.
    points = _average(vertices + normal * offset, faces, group, 2)
    lack = offset - np.einsum("ij,ij->i", points - vertices, normal)
    points += normal * np.maximum(lack, 0)[:, None]
    ids, index = np.unique(use, return_inverse=True)
    index = index.reshape(-1, 3)
    # The texture is a chart of colours: brightness to the right, height of the body downwards.
    y = vertices[ids, 1]
    low, high = y.min(), y.max() + 1e-6
    level = tint[ids].mean(1)
    size, limit = 64, 2.5
    rows = np.linspace(high, low, size)
    order = np.argsort(y)
    line = np.stack([np.interp(rows, y[order], base[ids][order, c]) for c in range(3)], 1)
    chart = (line[:, None] + SOFT) * np.exp(np.linspace(-limit, limit, 256))[None, :, None] - SOFT
    uv = np.column_stack([(np.clip(level, -limit, limit) + limit) / (2 * limit) * 255 / 256 + .5 / 256,
                          (high - y) / (high - low) * (size - 1) / size + .5 / size])
    return points[ids], normal[ids], uv, index, ids, np.clip(chart, 0, 255).astype(np.uint8)
