"""Shape an isolated Pixal3D garment to the body in the photographed pose.

Pixal3D follows a garment's outline in the picture closely, but its depth is a guess:
coats lean, trouser legs splay and open fronts become thin sheets. So the outline is
kept and the depth is replaced. Every vertex goes back on the camera ray of its pixel;
its relative position between the garment's front and back surface then selects a depth
between the front and back of the body, plus clearance.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from ..head.camera import PixalCamera

OUTER = ("coat", "jacket", "blazer", "cardigan", "hoodie", "robe", "cape", "vest", "overcoat", "suit")
FOOTWEAR = ("shoe", "shoes", "boot", "boots", "sneakers", "sandals", "heels", "socks")
MIN_OUTLINE_IOU = .6


def clearance(prompt: str) -> float:
    """Distance to the body in metres: outer layers lie over trousers and shirts."""
    word = prompt.casefold().split()[-1] if prompt.split() else ""
    return .022 if word in OUTER else .008 if word in FOOTWEAR else .012


def in_picture(points, picture, fov_deg=20.):
    """Pixal3D's mesh as pixel x, y and depth in pixels, seen by the camera Pixal3D assumed for the RGBA ``picture``."""
    camera = PixalCamera.from_portrait(Image.fromarray(picture), math.radians(fov_deg))
    per_unit = camera.focal / camera.scale / camera.distance
    return np.column_stack([camera.project(points * [-1, 1, -1]), (camera.distance - points[:, 2]) * per_unit])


def depth_layers(points, faces, shape):
    """(front, back) depth maps of a mesh given as [V,3] pixel x, pixel y, depth; NaN where empty."""
    import cv2
    tri = points[faces]
    order = np.argsort(tri[:, :, 2].mean(1))
    corners = np.rint(tri[:, :, :2] * 16).astype(np.int32)
    # Depth is affine in the pixel position over one triangle.
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    safe = np.where(np.abs(det) < 1e-9, np.inf, det)
    gx = (e1[:, 2] * e2[:, 1] - e2[:, 2] * e1[:, 1]) / safe
    gy = (e2[:, 2] * e1[:, 0] - e1[:, 2] * e2[:, 0]) / safe
    lo, hi = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    out = []
    for sequence in (order[::-1], order):  # the last one painted wins
        ids = np.full(shape, -1, np.int32)
        for i in sequence:
            cv2.fillConvexPoly(ids, corners[i], int(i), shift=4)
        t = np.maximum(ids, 0)
        depth = tri[t, 0, 2] + gx[t] * (xx - tri[t, 0, 0]) + gy[t] * (yy - tri[t, 0, 1])
        out.append(np.where(ids >= 0, np.clip(depth, lo[t], hi[t]), np.nan))
    return out


def _fill(values):
    """Extend a map with NaN holes by the nearest known value."""
    from scipy.ndimage import distance_transform_edt
    index = distance_transform_edt(np.isnan(values), return_distances=False, return_indices=True)
    return values[tuple(index)]


def _blur(values, mask, sigma):
    from scipy.ndimage import gaussian_filter
    weight = gaussian_filter(mask.astype(np.float64), sigma)
    return gaussian_filter(np.where(mask, values, 0.), sigma) / np.maximum(weight, 1e-6)


def _sample(image, xy):
    from scipy.ndimage import map_coordinates
    return map_coordinates(image, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")


def weld(points):
    """Vertex ids after joining the duplicates that texture seams create."""
    return np.unique(np.round(points / max(np.ptp(points, axis=0).max(), 1e-9) * 1e5).astype(np.int64),
                     axis=0, return_inverse=True)[1].reshape(-1)


def welded_normals(points, faces, group):
    normal = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    total = np.zeros((group.max() + 1, 3))
    for c in range(3):
        np.add.at(total, group[faces[:, c]], normal)
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12))[group]


def _large(mask, share=.02):
    """The mask without specks smaller than ``share`` of it."""
    from scipy.ndimage import label
    pieces, count = label(mask)
    size = np.bincount(pieces.ravel())
    size[0] = 0
    return (size >= share * mask.sum())[pieces] if count else mask


def _widen(cloth, body, xy, metres, reach=.10, blend=.12):
    """Horizontal shift in pixels that carries cloth ending just inside the body's outline to that outline."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    height, width = cloth.shape
    limit = reach / metres
    shift = np.zeros(len(xy))
    amount = blend / metres
    for sign in (1, -1):
        c, b = cloth[:, ::sign], body[:, ::sign]
        x = xy[:, 0] if sign == 1 else width - 1 - xy[:, 0]
        # Outermost cloth and, going outward from there, the end of that run of body.
        end = np.where(c.any(1), width - 1 - np.argmax(c[:, ::-1], axis=1), -1)
        missing = np.zeros(height)
        for y in np.flatnonzero(end >= 0):
            row = b[y, end[y]:]
            run = len(row) if row.all() else int(np.argmin(row))
            missing[y] = run if run <= limit else 0
        known = end >= 0
        rows = np.arange(height)
        smooth = max(.02 / metres, 1)
        missing = gaussian_filter1d(median_filter(missing, size=int(2 * smooth) | 1), smooth)
        ends = np.interp(rows, rows[known], end[known])
        y = np.clip(np.rint(xy[:, 1]).astype(int), 0, height - 1)
        fall = np.clip(1 - (ends[y] - x) / amount, 0, 1)
        shift += sign * missing[y] * fall * fall * (3 - 2 * fall)
    return shift


def _average(values, faces, group, rounds):
    """Laplacian smoothing of per-vertex values over the welded mesh."""
    from scipy.sparse import coo_matrix
    g = group[faces]
    a, b = np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]).T
    n = group.max() + 1
    m = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
    degree = np.maximum(np.asarray(m.sum(1)).ravel(), 1)
    x = np.zeros((n,) + values.shape[1:])
    x[group] = values
    for _ in range(rounds):
        y = m @ x
        x = .5 * x + .5 * (y.T / degree).T
    return x[group]


def hang(back, metres, slope=.12, across=.24):
    """Depth of cloth that hangs from whatever sticks out above it instead of following every hollow.

    ``back`` grows away from the wearer; NaN where there is no body. ``slope`` is how fast the cloth may
    fall back towards the body and ``across`` the width of the hollows it spans sideways, in metres."""
    from scipy.ndimage import gaussian_filter, grey_closing
    known = np.isfinite(back)
    if not known.any():
        return back
    low = np.nanmin(back)
    depth = grey_closing(np.where(known, back, low), size=(1, max(int(across / metres), 1)))
    for y in range(1, len(depth)):
        depth[y] = np.maximum(depth[y], depth[y - 1] - slope * metres * (depth[y - 1] > low))
    depth = gaussian_filter(depth, .015 / metres)
    return np.where(depth > low, depth, np.nan)


def fit(points, own, faces, mask, body_points, body_faces, gap, unproject, trunk=None):
    """Garment vertices [V,3] (x right, y up, z to the viewer) -> (metres [V,3], kept faces, layout, report).

    ``own`` are the same vertices as pixel x, pixel y and depth in pixels, see ``in_picture``.
    ``body_points`` is the body as pixel x, pixel y, camera depth in metres and
    ``unproject(xy, depth)`` returns body-space positions. ``layout`` holds what a new back needs.
    ``trunk`` selects the body faces without arms; when given, the garment hangs from them like a coat.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_closing
    xy = own[:, :2]
    front, back = depth_layers(own, faces, mask.shape)
    drawn = np.isfinite(front)
    iou = float((drawn & mask).sum() / max((drawn | mask).sum(), 1))
    if iou < MIN_OUTLINE_IOU:
        raise ValueError(f"reconstructed garment does not match its outline (overlap {iou:.2f})")

    b_front, b_back = depth_layers(body_points, body_faces, mask.shape)
    on_body = np.isfinite(b_front)
    if (on_body & mask).sum() < 200:
        raise ValueError("garment mask does not overlap the body surface")
    metres = float(np.median(b_front[on_body & mask])) / unproject.focal  # one pixel at the body
    # The garment spans gaps such as the one between the legs.
    span = (max(int(.02 / metres), 1), max(int(.10 / metres), 1))
    b_front = -grey_closing(-_fill(b_front), size=span)
    b_back = grey_closing(_fill(b_back), size=span)
    sigma = .012 / metres
    b_front, b_back = gaussian_filter(b_front, sigma), gaussian_filter(b_back, sigma)
    if trunk is not None:
        t_front, t_back = depth_layers(body_points, body_faces[trunk], mask.shape)
        b_back = np.fmax(b_back, hang(t_back, metres))
        b_front = np.fmin(b_front, -hang(-t_front, metres, slope=.25))
    # The estimated body can be wider than the clothes in the picture; let their sides reach round it.
    xy = xy + np.column_stack([_widen(drawn, on_body, xy, metres), np.zeros(len(xy))])
    outside = distance_transform_edt(~on_body) * metres
    inside = distance_transform_edt(mask | drawn) * metres
    middle, half = (b_front + b_back) / 2, (b_back - b_front) / 2
    half = np.maximum(half, .03 if gap > .01 else .01)
    # Cloth beyond the body's outline closes in a rounded edge.
    edge = np.sqrt(np.clip(1 - (1 - np.clip(inside / .05, 0, 1)) ** 2, 0, 1))
    loose = np.clip(outside / .02, 0, 1)
    half = half * (1 - loose + loose * edge)

    detail = {}
    for key, layer in (("front", front), ("back", back)):
        filled = _fill(layer)
        detail[key] = np.clip((filled - _blur(filled, drawn, .03 / metres)) * metres, -.008, .008)
    f, b = _sample(_fill(front), own), _sample(_fill(back), own)
    thickness = (b - f) * metres
    side = np.clip((own[:, 2] - f) / np.maximum(b - f, 1e-6), 0, 1)
    # A thin sheet has no usable interior: its two faces are told apart by their direction.
    group = weld(points)
    normal = welded_normals(points, faces, group)
    if _outward(points, faces) < 0:
        normal = -normal
    thin = np.clip((.04 - thickness) / .02, 0, 1)
    side = side * (1 - thin) + np.clip(.5 - 1.5 * normal[:, 2], 0, 1) * thin
    side = np.clip((_average(side, faces, group, 3) - .5) * 1.25 + .5, 0, 1)
    # Where cloth ends in front of the body (an open coat), its rim folds flat onto one face and the
    # strip that joins the two faces is removed: it would run through the person.
    deep = _sample(distance_transform_edt(on_body) * metres, xy) > .035
    side = np.where(deep, np.clip(4 * side - 1.5, 0, 1), side)
    keep = ~(deep[faces].any(1) & (np.ptp(side[faces], axis=1) > .5))
    # Pixal3D bridges openings and gaps with dark cloth that the picture does not show.
    # Beyond the garment's outer edge some slack is left: those faces lead round to its back.
    solid = _large(mask)
    columns = np.arange(mask.shape[1])
    first = np.where(solid.any(1), np.argmax(solid, axis=1), mask.shape[1])[:, None]
    last = np.where(solid.any(1), mask.shape[1] - 1 - np.argmax(solid[:, ::-1], axis=1), -1)[:, None]
    between = (columns > first) & (columns < last)
    seen = distance_transform_edt(~mask) <= np.where(between, 1.5, .02 / metres)
    centre = np.rint(own[faces].mean(1)[:, :2]).astype(int)
    keep &= seen[np.clip(centre[:, 1], 0, mask.shape[0] - 1), np.clip(centre[:, 0], 0, mask.shape[1] - 1)]

    depth = _sample(middle, xy) + (2 * side - 1) * (_sample(half, xy) + gap)
    depth += _sample(detail["front"], own) * (1 - side) ** 2 + _sample(detail["back"], own) * side ** 2
    placed = unproject(xy, depth)
    layout = {"own": own, "xy": xy, "side": side, "on_body": on_body, "middle": middle, "reach": half + gap,
              "metres": metres}
    return placed, keep, layout, {"outline_iou": round(iou, 3), "faces_removed": int((~keep).sum())}


def _outward(points, faces):
    """Sign of the enclosed volume: positive when faces wind outward."""
    p = points - points.mean(0)
    return float(np.einsum("ij,ij->i", p[faces[:, 0]], np.cross(p[faces[:, 1]], p[faces[:, 2]])).sum())


def clear_body(points, faces, group, body, body_normals, tree, gap, rounds=4):
    """Move cloth that is closer than ``gap`` to the body outward, spreading each push over its surroundings."""
    points = points.copy()
    for i in range(rounds):
        _, near = tree.query(points, workers=-1)
        signed = np.einsum("ij,ij->i", points - body[near], body_normals[near])
        lack = np.clip(gap - signed, 0, .06)
        # Only trust the sign close to the surface.
        push = lack[:, None] * body_normals[near]
        if i < rounds - 1:
            push = .5 * push + .5 * _average(push, faces, group, 6)
        points += push
    return points, near


def share_legs(points, vertices, near, left, right, joints, weights):
    """(joints4, weights4) for cloth that hangs around both legs: it follows each leg by its nearness.

    ``left`` and ``right`` are the shares of each body vertex that belong to a leg."""
    from scipy.spatial import cKDTree
    out_j, out_w = joints[near].copy(), weights[near].astype(np.float64)
    legs = [np.flatnonzero(x > .5) for x in (left, right)]
    around = np.flatnonzero((left + right)[near] > .5)
    if not len(around) or not all(len(x) for x in legs):
        return out_j, out_w
    found = [cKDTree(vertices[x]).query(points[around]) for x in legs]
    a, b = (np.maximum(d, 1e-4) ** -2 for d, _ in found)
    share = a / (a + b)
    dense = np.zeros((len(around), max(int(joints.max()) + 1, 4)))
    rows = np.arange(len(around))[:, None]
    for part, (_, index), ids in zip((share, 1 - share), found, legs):
        np.add.at(dense, (rows, joints[ids[index]]), weights[ids[index]] * part[:, None])
    top = np.argsort(-dense, axis=1)[:, :4]
    value = np.take_along_axis(dense, top, 1)
    out_j[around], out_w[around] = top, value / value.sum(1, keepdims=True)
    return out_j, out_w


def exposed(vertices, faces, claimed, cloth, cloth_faces, reach=.12):
    """Share of the ``claimed`` body vertices with no cloth in front of them within ``reach``, seen along their normals."""
    from scipy.spatial import cKDTree
    ids = np.flatnonzero(claimed)
    if not len(ids) or not len(cloth_faces):
        return 1.
    ids = ids[::max(len(ids) // 3000, 1)]
    normal = welded_normals(vertices, faces, weld(vertices))[ids]
    corner = cloth[cloth_faces]
    # Dense enough samples of the cloth: corners, edge middles and centres.
    samples = np.concatenate([corner.reshape(-1, 3), corner.mean(1), (corner[:, [0, 1, 2]] + corner[:, [1, 2, 0]]).reshape(-1, 3) / 2])
    tree = cKDTree(samples)
    covered = np.zeros(len(ids), bool)
    for step in np.arange(0, reach + 1e-9, .01):
        covered |= tree.query(vertices[ids] + normal * step, distance_upper_bound=.012)[0] < np.inf
    return float(1 - covered.mean())


def closed_patch(vertices, faces, covered, reach=.05):
    """``covered`` body vertices plus the slits and small holes between them, up to ``reach`` from cloth on both sides."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    group = weld(vertices)
    n = group.max() + 1
    e = np.unique(np.sort(group[np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])], 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    centre = np.zeros((n, 3))
    centre[group] = vertices
    length = np.maximum(np.linalg.norm(centre[e[:, 0]] - centre[e[:, 1]], axis=1), 1e-9)
    graph = coo_matrix((length, (e[:, 0], e[:, 1])), (n, n)).tocsr()
    on = np.zeros(n, bool)
    on[group[covered]] = True

    def within(seed):
        if not seed.any():
            return np.zeros(n, bool)
        return dijkstra(graph, directed=False, indices=np.flatnonzero(seed), limit=reach, min_only=True) <= reach
    return (~within(~within(on)) | on)[group]


def bridges(near, faces, points, body, body_faces, slack=.08):
    """Faces that join body parts which only touch, such as a sleeve and the side of a coat.

    ``near`` is the body vertex each garment vertex follows. If two corners follow vertices that
    are far apart along the body's surface, the face would be stretched when the limb moves.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    a, b = near[edges].T
    limit = slack + 2 * length
    pairs, which = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0, return_inverse=True)
    allowed = np.zeros(len(pairs))
    np.maximum.at(allowed, which.ravel(), limit)
    # Weld the body so that seams between its parts do not count as gaps.
    group = weld(body)
    first = np.full(group.max() + 1, -1)
    first[group[::-1]] = np.arange(len(body))[::-1]
    e = group[np.concatenate([body_faces[:, [0, 1]], body_faces[:, [1, 2]], body_faces[:, [2, 0]]])]
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    span = np.linalg.norm(body[first[e[:, 0]]] - body[first[e[:, 1]]], axis=1)
    graph = coo_matrix((np.maximum(span, 1e-9), (e[:, 0], e[:, 1])), (len(first), len(first))).tocsr()
    pairs = group[pairs]
    order = np.argsort(pairs[:, 0], kind="stable")
    bad = np.zeros(len(pairs), bool)
    sources, start = np.unique(pairs[order, 0], return_index=True)
    stop = np.append(start[1:], len(order))
    reach = min(float(np.quantile(allowed, .999)) if len(allowed) else slack, .2)
    for i in range(0, len(sources), 256):
        d = dijkstra(graph, directed=False, indices=sources[i:i + 256], limit=reach)
        for row, (s, t) in enumerate(zip(start[i:i + 256], stop[i:i + 256])):
            ids = order[s:t]
            bad[ids] = d[row, pairs[ids, 1]] > np.minimum(allowed[ids], reach)
    return bad[which.ravel()].reshape(3, -1).any(0)
