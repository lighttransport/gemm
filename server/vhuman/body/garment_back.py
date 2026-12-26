"""Plain back panels for coats, and for garments whose back Pixal3D copied from the front or left open.

One picture never shows the back. Pixal3D often repeats the front there, lapels and
buttons included, and leaves an opening behind an open coat. Such backs, and by default
those of all coats and jackets, are replaced by a panel over the body's back, coloured with the garment's own cloth.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

# Garments that close across the back between their outermost edges, neckline included.
TOPS = ("coat", "jacket", "blazer", "cardigan", "hoodie", "robe", "cape", "vest", "waistcoat", "overcoat", "suit",
        "shirt", "t-shirt", "tshirt", "tee", "blouse", "sweater", "jumper", "pullover", "sweatshirt", "top", "tunic",
        "dress", "gown", "uniform", "polo", "kimono")
MAX_COPIED = .15
MAX_UNEVEN = .45
MAX_HOLE = .12


def acceptable(copied, uneven, hole) -> bool:
    """Whether Pixal3D's own back can stay."""
    return copied < MAX_COPIED and uneven < MAX_UNEVEN and hole < MAX_HOLE


def _visible(points, faces, values, shape, nearest):
    """Per-pixel value of the nearest or farthest face; NaN where empty."""
    import cv2
    tri = points[faces]
    order = np.argsort(tri[:, :, 2].mean(1))
    out = np.full(shape, -1, np.float32)
    corners = np.rint(tri[:, :, :2] * 16).astype(np.int32)
    for i in (order[::-1] if nearest else order):
        cv2.fillConvexPoly(out, corners[i], float(values[i]), shift=4)
    return np.where(out < 0, np.nan, out)


def judge(points, faces, luminance, shape) -> tuple[float, float]:
    """(share of the back whose fine detail repeats the front at the same place, unevenness of its brightness).

    A back stitched together from invented cloth and pieces of the front has large bright and dark areas."""
    from scipy.ndimage import binary_erosion, gaussian_filter
    layers = [_visible(points, faces, luminance, shape, nearest) for nearest in (True, False)]
    both = np.isfinite(layers[0]) & np.isfinite(layers[1])
    radius = max(shape[0] / 150, 1.)
    weight = gaussian_filter(both.astype(float), radius) + 1e-6
    detail = []
    for layer in layers:
        filled = np.where(both, layer, 0)
        detail.append(gaussian_filter(filled, radius / 5) - gaussian_filter(filled, radius) / weight)
    inner = binary_erosion(both, iterations=max(int(radius / 2), 1))
    if inner.sum() < 500:
        return 0., 0.
    window = lambda a: gaussian_filter(np.where(inner, a, 0), 2 * radius)
    f, b = detail
    match = window(f * b) / np.sqrt(np.maximum(window(f * f) * window(b * b), 1e-9))
    broad = gaussian_filter(np.where(both, layers[1], 0), radius) / weight
    return float((match[inner] > .6).mean()), float(broad[inner].std() / max(broad[inner].mean(), 1))


def region(cloth, on_body, top: bool):
    """Pixels the back must cover: the garment, and for tops everything of the body between its edges."""
    from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening
    if not top:
        return binary_fill_holes(cloth) & (cloth | on_body)
    x = np.arange(cloth.shape[1])
    rows = cloth.any(1)
    left = np.where(rows, np.argmax(cloth, axis=1), cloth.shape[1])
    right = np.where(rows, cloth.shape[1] - 1 - np.argmax(cloth[:, ::-1], axis=1), -1)
    between = (x >= left[:, None]) & (x <= right[:, None])
    return binary_opening(binary_closing(cloth | (between & on_body), iterations=2), iterations=2) | cloth


def raise_collar(cover, shoulders, metres, limit=.14):
    """Extend a top's back over the bare ``shoulders`` (the body without neck and head) above its front."""
    rows = np.flatnonzero(cover.any(1))
    if not len(rows):
        return cover
    start, near = rows[0], int(.06 / metres)
    x = np.flatnonzero(cover[start:start + near + 1].any(0))
    band = slice(max(start - int(limit / metres), 0), start + near + 1), slice(x[0], x[-1] + 1)
    out = cover.copy()
    out[band] |= shoulders[band]
    return out


def level_hem(cover, trunk, arms, metres):
    """Let a coat's back hang to the coat's lowest point: a front that is cut away, or hidden on one side, hangs higher.

    ``trunk`` and ``arms`` are the body's outlines in the picture; sleeves do not count as the lowest point."""
    from scipy.ndimage import binary_dilation, binary_opening
    away = cover & ~binary_dilation(arms, iterations=max(int(.01 / metres), 1)) if arms.any() else cover
    away = binary_opening(away, iterations=max(int(.01 / metres), 1))
    wide = np.flatnonzero(away.sum(1) * metres > .04)
    if not len(wide):
        return cover
    x, y = np.arange(cover.shape[1]), np.arange(cover.shape[0])[:, None]
    rows = trunk.any(1)[:, None]
    between = rows & (x >= np.argmax(trunk, 1)[:, None]) & (x <= (len(x) - 1 - np.argmax(trunk[:, ::-1], 1))[:, None])
    return cover | (between & (y <= wide[-1]) & (y >= np.median(np.flatnonzero(cover.any(1)))))


def cloth_texture(image, mask, box, scale):
    """Backdrop with the garment's colour row by row and the grain of its evenest patch."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter
    x0, y0, x1, y1 = box
    rgb = image[..., :3].astype(np.float64)
    rows = np.flatnonzero(mask.sum(1) >= 8)
    colour = np.array([np.median(rgb[y][mask[y]], axis=0) for y in rows])
    overall = np.median(rgb[mask], axis=0)
    line = np.stack([np.interp(np.arange(y0, y1), rows, colour[:, c]) for c in range(3)], 1)
    line = gaussian_filter1d(line, .08 * scale, axis=0, mode="nearest") * .5 + overall * .5
    smooth = gaussian_filter(rgb, (4, 4, 0))
    grain = (rgb - smooth).mean(2)
    size = max(int(.07 * scale), 12)
    inside = uniform_filter(mask.astype(float), size) > .999
    spread = uniform_filter((smooth.mean(2) - uniform_filter(smooth.mean(2), size)) ** 2, size)
    out = np.repeat(line[:, None], x1 - x0, 1)
    if inside.any():
        cy, cx = np.unravel_index(np.argmin(np.where(inside, spread, np.inf)), mask.shape)
        patch = grain[cy - size // 2:cy - size // 2 + size, cx - size // 2:cx - size // 2 + size]
        tile = np.block([[patch, patch[:, ::-1]], [patch[::-1], patch[::-1, ::-1]]])
        reps = [int(np.ceil(n / t)) for n, t in zip(out.shape[:2], tile.shape)]
        out = out + np.clip(np.tile(tile, reps)[:out.shape[0], :out.shape[1], None], -12, 12)
    return np.clip(out, 0, 255).astype(np.uint8)


def panel(cover, outline, middle, reach, unproject, metres, cell_m=.008, rim=.04):
    """Grid over ``cover`` on the back of the body -> (metres [V,3], faces, pixel xy).

    ``middle`` + ``reach`` is the depth of the back; at the person's ``outline`` the panel
    curves forward to ``middle``, where the garment's front half ends.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates
    step = max(int(round(cell_m / metres)), 2)
    ys, xs = np.nonzero(cover)
    gx, gy = np.arange(xs.min() - step, xs.max() + 2 * step, step), np.arange(ys.min() - step, ys.max() + 2 * step, step)
    centres = [np.clip(g[:-1] + step // 2, 0, n - 1) for g, n in zip((gx, gy), cover.shape[::-1])]
    used = cover[np.ix_(centres[1], centres[0])]
    r, c = np.nonzero(used)
    width = len(gx)
    a = r * width + c
    quads = np.stack([a, a + 1, a + width + 1, a + width], 1)
    ids, inverse = np.unique(quads, return_inverse=True)
    quads = inverse.reshape(-1, 4)
    xy = np.column_stack([gx[ids % width], gy[ids // width]]).astype(np.float64)
    # Seen from behind, so that faces point away from the viewer.
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    xy = smooth_rim(np.column_stack([xy, np.zeros(len(xy))]), faces, np.arange(len(xy)), 6)[:, :2]
    d = distance_transform_edt(np.pad(outline, 1))[1:-1, 1:-1] * metres
    sample = lambda image: map_coordinates(image, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")
    curve = np.sqrt(np.clip(1 - (1 - np.clip(sample(d) / rim, 0, 1)) ** 2, 0, 1))
    return unproject(xy, sample(middle) + curve * sample(reach)), faces, xy


def smooth_rim(points, faces, group, rounds, locked=None):
    """Even out the open edges of a mesh along themselves; everything else stays put."""
    g = group[faces]
    edges = np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    edges = edges[count == 1]
    n = group.max() + 1
    x = np.zeros((n, 3))
    x[group] = points
    degree = np.bincount(edges.ravel(), minlength=n)
    move = degree == 2
    if locked is not None:
        move[group[locked]] = False
    for _ in range(rounds):
        total = np.zeros((n, 3))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(total, edges[:, a], x[edges[:, b]])
        x[move] = .5 * x[move] + .25 * total[move]
    return x[group]


def _edges(g):
    return np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1)


def ears(faces, group, rounds=3):
    """Faces to keep once teeth are gone: triangles that hang on to the rest by one edge only."""
    keep = np.ones(len(faces), bool)
    for _ in range(rounds):
        kept = np.flatnonzero(keep)
        _, index, count = np.unique(_edges(group[faces[kept]]), axis=0, return_inverse=True, return_counts=True)
        open_ = (count[index.reshape(-1)] == 1).reshape(3, -1).sum(0)
        if not (open_ >= 2).any():
            break
        keep[kept[open_ >= 2]] = False
    return keep


def even_rim(points, faces, group, rounds=40):
    """Straighten ragged open edges without shrinking them, and relax the two rings of cloth behind them."""
    edges, count = np.unique(_edges(group[faces]), axis=0, return_counts=True)
    rim = edges[count == 1]
    n = group.max() + 1
    x = np.zeros((n, 3))
    x[group] = points
    move = np.bincount(rim.ravel(), minlength=n) == 2
    for i in range(2 * rounds):
        total = np.zeros((n, 3))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(total, rim[:, a], x[rim[:, b]])
        x[move] += (.5 if i % 2 == 0 else -.52) * (.5 * total[move] - x[move])
    ring = np.bincount(rim.ravel(), minlength=n) > 0
    near = ring.copy()
    for _ in range(2):
        grown = near.copy()
        grown[edges[near[edges[:, 0]], 1]] = True
        grown[edges[near[edges[:, 1]], 0]] = True
        near = grown
    free = near & ~ring
    degree = np.maximum(np.bincount(edges.ravel(), minlength=n), 1)[:, None]
    for _ in range(6):
        total = np.zeros((n, 3))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(total, edges[:, a], x[edges[:, b]])
        x[free] = .5 * x[free] + .5 * (total / degree)[free]
    return x[group]


def unfold(points, faces, group, rounds=30):
    """Relax only the spots where triangles have folded over, which would shade as dark polygons."""
    edges = np.unique(_edges(group[faces]), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    n = group.max() + 1
    x = np.zeros((n, 3))
    x[group] = points
    g = group[faces]
    degree = np.maximum(np.bincount(edges.ravel(), minlength=n), 1)[:, None]
    for _ in range(rounds):
        face = np.cross(x[g[:, 1]] - x[g[:, 0]], x[g[:, 2]] - x[g[:, 0]])
        total = np.zeros((n, 3))
        for c in range(3):
            np.add.at(total, g[:, c], face)
        total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
        face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-12)
        folded = g[((total[g] * face[:, None]).sum(2) < .5).any(1)]
        move = np.zeros(n, bool)
        move[folded] = True
        if not move.any():
            break
        around = np.zeros((n, 3))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(around, edges[:, a], x[edges[:, b]])
        x[move] = .5 * x[move] + .5 * (around / degree)[move]
    return x[group]


def main_pieces(faces, group, share=.01):
    """Faces of connected pieces holding at least ``share`` of all faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(faces):
        return np.zeros(0, bool)
    g = group[faces]
    n = group.max() + 1
    graph = coo_matrix((np.ones(2 * len(g)), (np.r_[g[:, 0], g[:, 1]], np.r_[g[:, 1], g[:, 2]])), (n, n))
    piece = connected_components(graph, directed=False)[1][g[:, 0]]
    return np.bincount(piece)[piece] >= share * len(faces)


def png(image) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return buffer.getvalue()
