"""Strands grown over the hair shell, so that the hair has a loose surface and edge.

Strands are rooted on the fitted scalp and follow a direction field on the shell's crown map (see hair_shell.py). In
the photographed part the directions come from the picture, elsewhere they spread from there and settle to a usual
flow. Photos only show an undirected line, so which end is the root is always a guess.
"""
from __future__ import annotations

import numpy as np

from ..reconstruction.hair_orient import orientation
from .garment_fit import _fill
from .hair_shell import SIZE, Scalp, _bilinear

COUNT = 9000
POINTS = 8
WIDTH = .0011       # of a ribbon at its middle, a small lock and not a single hair
UNDER = .86         # height of the shell that stays below the strands
OVERSHOOT = .003    # how far a strand may grow past the hairline, in metres


def usual_flow(points, scalp: Scalp):
    """Unit directions of short combed hair: back and to one side on top, down at the sides and the back.

    One side for the whole top, because lines in the photo take their sign from here: two sides would part the hair
    in the middle of everybody's forehead."""
    q = (points - scalp.ears) @ scalp.level.T
    right, up, ahead = np.moveaxis(q, -1, 0)
    top = np.clip((up - .07) / .04, 0, 1)
    flow = np.stack([.45 * top + .2 * np.sign(right) * (1 - top),
                     -.25 * top - (1 - top), -top - .35 * (1 - top) * np.clip(ahead / .04 + .5, 0, 1)], -1)
    return flow / np.linalg.norm(flow, axis=-1, keepdims=True) @ scalp.level


def photo_flow(picture, hair_mask, pixels, jacobian):
    """(undirected directions on the map, confidence 0..1) of the hair in the photo.

    ``pixels`` are the photo pixels of the map, ``jacobian`` [.., 2, 2] their change per map pixel."""
    import cv2
    from scipy.ndimage import binary_erosion, gaussian_filter
    # Old and enlarged photos show locks and not hairs, so half the size has all there is to see.
    ys, xs = np.nonzero(hair_mask)
    low = np.maximum(np.array([xs.min(), ys.min()]) - 24, 0)
    part = (slice(low[1], ys.max() + 25), slice(low[0], xs.max() + 25))
    grey = np.log(np.asarray(picture[part][..., :3], np.float32).mean(-1) / 255 + .04)
    size = (max(grey.shape[1] // 2, 1), max(grey.shape[0] // 2, 1))
    grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float64)
    inner = cv2.resize(hair_mask[part].astype(np.float32), size, interpolation=cv2.INTER_AREA) > .99
    pixels = (pixels - low + .5) / 2 - .5
    grey -= gaussian_filter(grey, 8)       # shading is not hair
    inner = binary_erosion(inner, iterations=2)     # nor is the outline
    theta, confidence, _ = orientation(grey - grey.min(), inner, n=24)
    limit = np.percentile(confidence[inner], 90) if inner.any() else 1
    weight = np.clip(confidence / max(limit, 1e-9), 0, 1)
    # Angles repeat after pi: average the doubled ones.
    total = gaussian_filter(weight, 4)
    c, s = (gaussian_filter(weight * f(2 * theta), 4) / np.maximum(total, 1e-6) for f in (np.cos, np.sin))
    c, s, trust = (_bilinear(m, pixels) for m in (c, s, np.hypot(c, s) * gaussian_filter(inner * 1., 2)))
    angle = np.arctan2(s, c) / 2
    det = np.linalg.det(jacobian)
    safe = np.abs(det) > 1e-3
    inverse = np.linalg.inv(np.where(safe[..., None, None], jacobian, np.eye(2)))
    flow = np.einsum("...ij,...j->...i", inverse, np.stack([np.cos(angle), np.sin(angle)], -1))
    return flow, np.clip(trust, 0, 1) * safe


def directions(scalp: Scalp, picture, hair_mask, project):
    """(change of map position per metre of strand [SIZE,SIZE,2], report)."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    surface = scalp.points(1.)
    along = np.stack([np.gradient(surface, axis=1), np.gradient(surface, axis=0)], -1)      # 3 x 2, per map pixel
    q = project(surface.reshape(-1, 3))[:, :2].reshape(SIZE, SIZE, 2)
    jacobian = np.stack([np.gradient(q, axis=1), np.gradient(q, axis=0)], -1)
    usual = usual_flow(surface, scalp)
    lines, trust = photo_flow(picture, hair_mask, q, jacobian)
    lines = np.einsum("...ij,...j->...i", along, lines)
    lines /= np.maximum(np.linalg.norm(lines, axis=-1, keepdims=True), 1e-9)
    usual_side = np.where((lines * usual).sum(-1, keepdims=True) < 0, -1, 1)
    lines = lines * usual_side
    trust = trust * scalp.seen * (scalp.share > .5)
    # Photographed directions reach into the unseen part and fade there.
    near = gaussian_filter(trust, 6)
    spread = np.stack([gaussian_filter(lines[..., i] * trust, 6) for i in range(3)], -1) / np.maximum(near, 1e-6)[..., None]
    fade = np.exp(-distance_transform_edt(trust < .3) / 14) if (trust >= .3).any() else np.zeros_like(trust)
    flow = lines * trust[..., None] + (1 - trust)[..., None] * (spread * fade[..., None] + usual * (1 - fade)[..., None])
    flow = np.stack([gaussian_filter(flow[..., i], 1.5) for i in range(3)], -1)
    # Back to steps on the map, one metre of surface long.
    gram = np.einsum("...ki,...kj->...ij", along, along) + 1e-14 * np.eye(2)
    step = np.einsum("...ij,...kj,...k->...i", np.linalg.inv(gram), along, flow)
    step /= np.maximum(np.linalg.norm(np.einsum("...ij,...j->...i", along, step), axis=-1, keepdims=True), 1e-9)
    # How far the final field is from the lines in the photo.
    drawn = np.einsum("...ij,...j->...i", jacobian, step)
    wanted = np.einsum("...ij,...kj,...k->...i", np.einsum("...ij,...jk->...ik", jacobian, np.linalg.inv(gram)), along, lines)
    cross = np.abs(drawn[..., 0] * wanted[..., 1] - drawn[..., 1] * wanted[..., 0])
    error = np.degrees(np.arctan2(cross, np.abs((drawn * wanted).sum(-1))))
    sure = trust > .3
    shown = (scalp.share > .5) & (scalp.seen > .5)
    report = {"directions_from_photo": round(float(sure[shown].mean()), 2) if shown.any() else 0.}  # of the hair it shows
    if sure.any():
        report["direction_error_deg"] = round(float(np.average(error[sure], weights=trust[sure])), 1)
    return step, report


def grow(scalp: Scalp, step, count=COUNT, seed=0):
    """(points [N,POINTS,3], map positions [N,POINTS,2]): strands from the scalp to just below the shell."""
    from scipy.ndimage import distance_transform_edt
    rng = np.random.default_rng(seed)
    surface = scalp.points(1.)
    area = np.linalg.norm(np.cross(np.gradient(surface, axis=1), np.gradient(surface, axis=0)), axis=-1)
    chance = (area * np.where(scalp.share > .5, 1, 0) * np.clip(scalp.share, 0, 1)).ravel()
    cell = rng.choice(SIZE * SIZE, count, p=chance / chance.sum())
    at = np.column_stack([cell % SIZE, cell // SIZE]) + rng.uniform(-.5, .5, (count, 2))
    pitch = float(np.sqrt(np.median(area[scalp.share > .5])))
    outside = distance_transform_edt(scalp.share <= .5) * pitch
    # Hair that stands higher is longer; at the nape and the temples it is cropped.
    height = _bilinear(scalp.height, at)
    length = np.clip(3.2 * height + .008, .010, .055) * rng.uniform(.7, 1.15, count)
    # Strands lie through the whole thickness, most of them near the surface. Right on it they would stick out.
    layer = .94 - .44 * rng.random(count) ** 2.5
    fine = 4
    path = [at]
    going = np.ones(count, bool)
    ds = length / ((POINTS - 1) * fine)
    for _ in range((POINTS - 1) * fine):
        here = path[-1]
        middle = here + .5 * ds[:, None] * _bilinear(step, here)
        ahead = here + ds[:, None] * _bilinear(step, middle)
        going &= _bilinear(outside, ahead) <= OVERSHOOT * rng.uniform(0, 1.3, count)
        path.append(np.where(going[:, None], np.clip(ahead, 0, SIZE - 1), here))
    path = np.stack(path, 1)
    # Strands that were stopped early share their points over what is left of them.
    moved = (np.abs(np.diff(path, axis=1)).sum(-1) > 0).sum(1)
    keep = moved >= 2 * fine
    path, moved, layer = path[keep], moved[keep], layer[keep]
    pick = np.linspace(0, 1, POINTS)[None] * moved[:, None]
    low = np.minimum(pick.astype(int), path.shape[1] - 2)
    rows = np.arange(len(path))[:, None]
    xy = path[rows, low] + (path[rows, low + 1] - path[rows, low]) * (pick - low)[..., None]
    t = np.linspace(0, 1, POINTS)[None]
    rise = layer[:, None] * np.sqrt(1 - (1 - np.clip(t / .4, 0, 1)) ** 2)
    direction = _bilinear(scalp.ray, xy)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    radius = _bilinear(_fill(scalp.skin), xy) + .0002 + _bilinear(scalp.height, xy) * rise
    return scalp.centre + direction * radius[..., None], xy


def ribbons(points, xy, centre, seed=0):
    """(positions, normals, faces, map positions): one tapered strip per strand, nearly flat on the head."""
    rng = np.random.default_rng(seed + 1)
    n, m = points.shape[:2]
    tangent = np.gradient(points, axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)
    out = points - centre
    out -= (out * tangent).sum(-1, keepdims=True) * tangent
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
    roll = rng.uniform(-.7, .7, (n, 1, 1))
    side = np.cross(tangent, out)
    across = np.cos(roll) * side + np.sin(roll) * out
    normal = np.cos(roll) * out - np.sin(roll) * side
    width = WIDTH * rng.uniform(.6, 1.2, (n, 1)) * np.interp(np.linspace(0, 1, m), [0, .3, .7, 1], [.7, 1, .8, .1])[None]
    positions = np.stack([points - across * width[..., None] / 2, points + across * width[..., None] / 2], 2)
    i, k = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    a = (i * m + k).ravel() * 2
    faces = np.concatenate([np.column_stack([a, a + 1, a + 3]), np.column_stack([a, a + 3, a + 2])])
    # A lock takes its colour from one spot next to it, so that neighbours differ a little.
    shift = rng.normal(0, .5, (n, 1, 1, 2))
    flat = np.repeat(xy[:, :, None], 2, 2) + shift
    return positions.reshape(-1, 3), np.repeat(normal[:, :, None], 2, 2).reshape(-1, 3), faces, flat.reshape(-1, 2)


def under_texture(texture, margin=3):
    """The shell's texture with its edge drawn in, where the strands take over."""
    from scipy.ndimage import distance_transform_edt
    alpha = texture[..., 3] > 127
    return np.dstack([texture[..., :3], np.where(distance_transform_edt(alpha) > margin, texture[..., 3], 0)])


def usda(points, colours):
    """The centre lines as a USD BasisCurves prim, in metres."""
    n, m = points.shape[:2]
    rows = lambda v: ", ".join("(%.5f, %.5f, %.5f)" % tuple(p) for p in v)
    widths = np.tile(WIDTH * np.interp(np.linspace(0, 1, m), [0, .3, .7, 1], [.7, 1, .8, .1]), n)
    return ('#usda 1.0\n(\n    defaultPrim = "Hair"\n    metersPerUnit = 1\n    upAxis = "Y"\n)\n\ndef BasisCurves "Hair"\n{\n'
            '    uniform token type = "linear"\n    uniform token wrap = "nonperiodic"\n'
            f"    int[] curveVertexCounts = [{', '.join([str(m)] * n)}]\n    point3f[] points = [{rows(points.reshape(-1, 3))}]\n"
            f'    float[] widths = [{", ".join("%.5f" % w for w in widths)}] (\n        interpolation = "vertex"\n    )\n'
            f'    color3f[] primvars:displayColor = [{rows(colours)}] (\n        interpolation = "uniform"\n    )\n}}\n')
