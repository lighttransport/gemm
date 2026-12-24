"""Scalp hair as a closed shell over the fitted head, shaped by Pixal3D's whole-body mesh.

Pixal3D models the hair of a photographed person well, but its head is not the fitted head. So the hair is measured
as a height above the fitted scalp. Heights live on a flat map around the crown: a pixel is a direction from the middle
of the head, its distance from the map's centre is the angle to the crown. The map is also the texture.

Where the photo shows the head, its hair mask decides what is hair; behind that, a usual hairline around the ears and
the nape does. Hair longer than the nape does not fit this form and is refused.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .garment_fit import _blur, _fill, _large, depth_layers, in_picture  # noqa: F401

SIZE = 224          # map pixels, about 2 mm on the scalp
REACH = 2.25        # angle from the crown at the map's edge
TEXTURE = 1024
MIN_HEIGHT, MAX_HEIGHT = .0012, .07
MIN_OUTLINE_IOU = .6
MAX_LENGTH = .06     # how far below the ears photographed hair may reach, in metres


@dataclass
class Frame:
    """Head axes: rows are right (+x of the person's picture), up and forward through the crown map."""
    centre: np.ndarray
    axes: np.ndarray       # rows: right, crown-forward, crown
    level: np.ndarray      # rows: right, up, forward, level with ears and eyes
    ears: np.ndarray       # point between the ears

    @classmethod
    def from_landmarks(cls, ear_a, ear_b, eyes, tilt=.30):
        """``ear_a`` has the larger x. The crown lies ``tilt`` radians behind the top of the head."""
        unit = lambda v: v / np.linalg.norm(v)
        ears = (ear_a + ear_b) / 2
        right = unit(ear_a - ear_b)
        forward = eyes - ears
        forward = unit(forward - right * (forward @ right))
        up = np.cross(forward, right)
        up *= np.sign(up[1])
        crown = np.cos(tilt) * up - np.sin(tilt) * forward
        ahead = np.cos(tilt) * forward + np.sin(tilt) * up
        half = np.linalg.norm(ear_a - ear_b) / 2
        return cls(ears + up * .45 * half, np.stack([right, ahead, crown]), np.stack([right, up, forward]), ears)

    def flatten(self, points):
        """Points -> map x, map y (pixels), distance from the centre. The face is at the bottom of the map."""
        q = (points - self.centre) @ self.axes.T
        r = np.linalg.norm(q, axis=1)
        angle = np.arccos(np.clip(q[:, 2] / np.maximum(r, 1e-9), -1, 1))
        flat = np.maximum(np.hypot(q[:, 0], q[:, 1]), 1e-9)
        s = angle / REACH * (SIZE - 1) / 2
        return np.column_stack([q[:, 0] / flat * s + (SIZE - 1) / 2, q[:, 1] / flat * s + (SIZE - 1) / 2, r])

    def directions(self, xy):
        d = (xy - (SIZE - 1) / 2) / ((SIZE - 1) / 2) * REACH
        angle = np.linalg.norm(d, axis=-1)
        flat = np.sin(angle) / np.maximum(angle, 1e-9)
        return np.stack([d[..., 0] * flat, d[..., 1] * flat, np.cos(angle)], -1) @ self.axes


@dataclass
class Scalp:
    """The shell as maps of [SIZE, SIZE]; ``share`` is how much of a pixel is hair."""
    centre: np.ndarray
    ray: np.ndarray
    skin: np.ndarray        # distance of the scalp from the centre
    height: np.ndarray      # of the shell above it
    share: np.ndarray
    seen: np.ndarray        # how squarely the photo shows it, 0..1
    level: np.ndarray       # rows: right, up, forward
    ears: np.ndarray

    def points(self, share_of_height):
        return self.centre + self.ray * (self.skin + self.height * share_of_height)[..., None]

    def sink(self, positions, uv, factor):
        """Shell vertices moved towards the scalp, to ``factor`` of their height."""
        q = positions - self.centre
        r = np.linalg.norm(q, axis=1)
        skin = _bilinear(self.skin, uv * SIZE - .5)
        return self.centre + q * ((skin + (r - skin) * factor) / r)[:, None]


def heights(frame: Frame, points, faces):
    """Distance of the outermost surface from the centre for every map pixel; NaN where there is none."""
    flat = frame.flatten(points)
    tri = flat[faces]
    span = np.maximum(np.ptp(tri[:, :, 0], axis=1), np.ptp(tri[:, :, 1], axis=1))
    faces = faces[(span < SIZE / 8) & (np.hypot(*(tri[:, :, :2].mean(1) - (SIZE - 1) / 2).T) < SIZE * .72)]
    flat[:, 2] *= -1
    return -depth_layers(flat, faces, (SIZE, SIZE))[0]


class Crop:
    """A square enlarged part of the body image: ``box`` is left, top, side in its pixels and ``size`` the side of the crop.

    ``project`` and ``unproject`` are those of the body image. Calling it is the inverse of its own ``project``."""

    def __init__(self, box, size, project, unproject):
        self.corner, self.scale = np.asarray(box[:2], np.float64), size / box[2]
        self._project, self._unproject = project, unproject
        self.focal = unproject.focal * self.scale

    def project(self, points):
        q = self._project(points)
        q[:, :2] = (q[:, :2] - self.corner + .5) * self.scale - .5
        return q

    def shift(self, points):
        """Body-image pixel x, y and depth in pixels -> the same in the crop."""
        return np.column_stack([(points[:, :2] - self.corner + .5) * self.scale - .5, points[:, 2] * self.scale])

    def __call__(self, xy, depth):
        return self._unproject((xy + .5) / self.scale - .5 + self.corner, depth)


def place(own, faces, head_points, head_faces, face_mask, unproject):
    """Pixal3D's mesh (see ``in_picture``) in the camera of the photo, its depth matched to the front of the fitted head.

    ``face_mask`` is the bare skin of the head in the photo; ``head_points`` are pixel x, y, depth."""
    xy = own[:, :2]
    box = np.flatnonzero(face_mask.any(1))
    near = faces[(own[faces][:, :, 1] < box[-1] + 5).all(1)]
    theirs = depth_layers(own, near, face_mask.shape)[0]
    ours = depth_layers(head_points, head_faces, face_mask.shape)[0]
    use = face_mask & np.isfinite(theirs) & np.isfinite(ours)
    if use.sum() < 150:
        raise ValueError("the face is too small in the photo to place the hair")
    metres = float(np.median(ours[use])) / unproject.focal
    y, x = np.nonzero(use)
    rest = ours[use] - theirs[use] * metres
    # Pixal3D leans whole figures a little: allow a tilt, fitted without the outliers around nose and beard.
    A = np.column_stack([np.ones(len(y)), y - y.mean(), x - x.mean()])
    keep = np.ones(len(y), bool)
    for _ in range(4):
        c = np.linalg.lstsq(A[keep], rest[keep], rcond=None)[0]
        error = np.abs(A @ c - rest)
        keep = error <= max(2 * np.median(error), 1e-4)
    c[1:] = np.clip(c[1:], -.35 * metres, .35 * metres)
    depth = own[:, 2] * metres + c[0] + c[1] * (xy[:, 1] - y.mean()) + c[2] * (xy[:, 0] - x.mean())
    return unproject(xy, depth), {"face_depth_error_m": round(float(np.median(error[keep])), 4)}


def usual_hair(level):
    """1 where people have scalp hair, 0 elsewhere, with soft edges; ``level`` is right, up, forward from the ears."""
    _, up, ahead = np.moveaxis(level, -1, 0)
    soft = lambda v, w=.006: np.clip(.5 + v / w, 0, 1)
    # Generous above the temples: the photo shows the real hairline there.
    temple = np.interp(up, [-.05, .0, .02, .04, .07], [-.030, -.022, .012, .050, .090])
    return soft(temple - ahead) * soft(up + .028)


def streaks(size, seed=0):
    """Zero-mean strand pattern running away from the map's centre, standard deviation 1."""
    from scipy.ndimage import gaussian_filter1d, map_coordinates
    rng = np.random.default_rng(seed)
    around, along = 1400, 256
    total = np.zeros((size, size))
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    rho = np.hypot(xx, yy) / (size / 2)
    phi = np.arctan2(yy, xx) / (2 * np.pi) + .5 + .05 * rho + .012 * np.sin(9 * rho + 2)
    for scale, weight in ((1.2, .7), (3, .5), (9, .25)):
        noise = gaussian_filter1d(rng.standard_normal((along, around)), scale, axis=1, mode="wrap")
        noise = gaussian_filter1d(noise, 14, axis=0)
        noise /= noise.std()
        total += weight * map_coordinates(noise, [rho * (along - 1) / 1.5, phi % 1 * around], order=1, mode="wrap")
    return total / total.std()


def _bilinear(image, xy):
    from scipy.ndimage import map_coordinates
    image = np.asarray(image, np.float64)
    planes = image[..., None] if image.ndim == 2 else image
    out = np.stack([map_coordinates(planes[..., c], [xy[..., 1], xy[..., 0]], order=1, mode="nearest")
                    for c in range(planes.shape[2])], -1)
    return out[..., 0] if image.ndim == 2 else out


def too_long(hair_mask, project, frame: Frame):
    """True when the photographed hair hangs well below the ears, which a shell on the scalp cannot show."""
    limit = project((frame.ears - frame.level[1] * MAX_LENGTH)[None])[0, 1]
    return hair_mask[max(int(limit), 0):].sum() > .03 * hair_mask.sum()


def follow_outline(height, surface, ray, project, focal, hair_mask, person, middle, towards, hairy, rounds=3,
                   limit=.02):
    """``height`` changed near the silhouette so that the shell ends where the photographed hair meets the background.

    Pixal3D's hair is a few millimetres off, and smoothing flattens raised hair. ``middle`` is the centre of the head,
    ``hairy`` marks the map pixels that may be hair."""
    from scipy.ndimage import gaussian_filter1d
    bins = 180
    cx, cy, depth = project(middle[None])[0]
    pixel = depth / focal  # metres
    turn = lambda x, y: ((np.arctan2(y - cy, x - cx) / (2 * np.pi) + 1) % 1 * bins).astype(int) % bins

    def outermost(values, where):
        out = np.full(bins, -np.inf)
        np.maximum.at(out, where, values)
        return out
    ys, xs = np.nonzero(person)
    edge = outermost(np.hypot(xs - cx, ys - cy), turn(xs, ys))
    # Only directions in which the outermost thing is hair; elsewhere an ear or the neck is the outline.
    ys, xs = np.nonzero(hair_mask)
    wanted = outermost(np.hypot(xs - cx, ys - cy), turn(xs, ys))
    wanted[wanted < edge - .0035 / pixel] = -np.inf
    side = np.exp(-(ray @ towards / .45) ** 2)
    for _ in range(rounds):
        q = project(surface(height).reshape(-1, 3)).reshape(*height.shape, 3)
        where = turn(q[..., 0], q[..., 1])
        have = outermost(np.hypot(q[..., 0] - cx, q[..., 1] - cy)[hairy], where[hairy])
        known = np.isfinite(wanted) & np.isfinite(have)
        if known.sum() < 5:
            break
        change = np.where(known, wanted + .5 - np.where(known, have, 0), 0)
        weight = gaussian_filter1d(known.astype(float), 2.5, mode="wrap")
        change = gaussian_filter1d(np.where(known, np.clip(change, -.06 / pixel, .06 / pixel), 0), 2.5, mode="wrap") / np.maximum(weight, 1e-3)
        change *= np.clip(weight * 2, 0, 1)
        height = np.clip(height + np.clip(change * pixel, -limit, limit)[where] * side, MIN_HEIGHT, MAX_HEIGHT)
    return height


def build(frame: Frame, head, head_faces, ear_faces, source, source_faces, photo, hair_mask, project, focal, towards):
    """(positions, faces, uv, RGBA texture, report, the maps they were made from).

    ``head`` and ``source`` (Pixal3D, already placed) share one space. ``project`` maps it to photo pixels and depth, ``focal`` is in the same pixels;
    ``towards`` is the direction to the camera. ``ear_faces`` marks the head faces that belong to the ears."""
    from scipy.ndimage import (binary_closing, binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter,
                               grey_closing, zoom)
    # Shoulders and collars lie in the same directions as the nape.
    above = lambda points, f: f[(((points - frame.ears) @ frame.level[1])[f] > -.075).all(1)]
    head_faces, ear_faces = (above(head, f) for f in (head_faces[~ear_faces], head_faces[ear_faces]))
    source_faces = above(source, source_faces)
    metres = float(np.median(np.linalg.norm(head[head_faces[:, 0]] - frame.centre, axis=1))) * 2 * REACH / SIZE
    grid = np.stack(np.meshgrid(np.arange(SIZE), np.arange(SIZE)), -1).astype(np.float64)
    ray = frame.directions(grid)
    inside = np.hypot(*(np.moveaxis(grid, -1, 0) - (SIZE - 1) / 2)) < (SIZE - 1) / 2
    skin = _fill(heights(frame, head, head_faces))
    ears = np.isfinite(heights(frame, head, ear_faces))
    theirs = heights(frame, source, source_faces)
    known = np.isfinite(theirs) & inside
    height = np.where(known, np.clip(theirs - skin, MIN_HEIGHT, MAX_HEIGHT), MIN_HEIGHT)
    # Pixal3D digs a valley between a raised front and the crown.
    height = np.maximum(height, grey_closing(height, size=max(int(.04 / metres), 1)) - .002)
    height = _blur(height, known, .003 / metres)
    # Short hair ends flat on the neck, and Pixal3D makes the unseen back of a small head too thick there.
    _, up, ahead = np.moveaxis((frame.centre + ray * skin[..., None] - frame.ears) @ frame.level.T, -1, 0)
    flat = np.interp(up, [-.03, .0, .03, .06, .10, .14], [.002, .004, .007, .011, .020, MAX_HEIGHT])
    height = np.minimum(height, flat + (MAX_HEIGHT - flat) * np.clip((ahead + .03) / .03, 0, 1))  # curls beside the ears stay
    height = gaussian_filter(height, .004 / metres)

    def surface(h):
        return frame.centre + ray * (skin + h)[..., None]
    level = (surface(height) - frame.ears) @ frame.level.T
    hairy = inside & (usual_hair(level) > .5) | inside & (level[..., 2] > 0) & (level[..., 1] > 0)
    height = follow_outline(height, surface, ray, project, focal, hair_mask, photo[..., 3] > 127, frame.centre,
                            towards, hairy)
    height = gaussian_filter(height, .002 / metres)
    # Just outside the person the nearest part of the person decides.
    nearest = distance_transform_edt(photo[..., 3] <= 127, return_distances=False, return_indices=True)
    ears = binary_dilation(ears, iterations=max(int(.003 / metres), 1))
    reach = max(int(.010 / metres), 1)
    disc = np.hypot(*np.mgrid[-reach:reach + 1, -reach:reach + 1]) <= reach

    def look_up(points):
        """Photo pixels of a surface and how squarely it faces the camera."""
        normal = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
        normal *= np.sign((normal * ray).sum(-1, keepdims=True))
        return project(points.reshape(-1, 3)).reshape(SIZE, SIZE, 3), normal @ towards
    # Hair grows from the scalp, so the hairline is read there and not on the raised shell.
    scalp = surface(np.full((SIZE, SIZE), MIN_HEIGHT))
    pixels, facing = look_up(scalp)
    decided = np.clip((facing + .10) / .15, 0, 1)
    prior = usual_hair((scalp - frame.ears) @ frame.level.T) * ~ears
    share = np.where(inside, _bilinear(hair_mask[tuple(nearest)], pixels[..., :2]) * decided + prior * (1 - decided), 0)
    # The two halves may miss each other by a few millimetres at the edge of the photographed side.
    share = np.maximum(share, binary_closing(share > .5, disc) & ~ears & (decided < .9) & inside)
    holes = binary_fill_holes(share > .5) & ~(share > .5)
    share = np.where(holes & ~_large(holes, .0003 / metres ** 2 / max(holes.sum(), 1)), 1, share)
    share = gaussian_filter(share, .002 / metres)
    region = _large(share > .5, .05)
    if region.sum() * metres ** 2 < .004:
        raise ValueError("too little hair to build a shell")
    # A tapered rim lies on the skin, so that no gap shows below it.
    rim = np.clip(distance_transform_edt(region) * metres / .009, 0, 1)
    height = MIN_HEIGHT * .6 + (np.maximum(height, .003) - MIN_HEIGHT * .6) * np.sqrt(1 - (1 - rim) ** 2)
    outer = surface(height)
    pixels, facing = look_up(outer)
    seen = np.clip((facing - .10) / .25, 0, 1)

    wide = binary_dilation(region, iterations=2)
    index = np.full((SIZE, SIZE), -1)
    corner = np.stack([wide[:-1, :-1], wide[:-1, 1:], wide[1:, 1:], wide[1:, :-1]]).all(0)
    y, x = np.nonzero(corner)
    used = np.zeros_like(wide)
    for dy, dx in ((0, 0), (0, 1), (1, 1), (1, 0)):
        used[y + dy, x + dx] = True
    index[used] = np.arange(used.sum())
    a, b, c, d = index[y, x], index[y, x + 1], index[y + 1, x + 1], index[y + 1, x]
    faces = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    positions = outer[used].astype(np.float64)
    tri = positions[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if ((tri.mean(1) - frame.centre) * n).sum() < 0:
        faces = faces[:, [0, 2, 1]]
    uv = (grid[used] + .5) / SIZE

    # Texture: the photo where the hair faces the camera, strands of its colour elsewhere.
    k = TEXTURE / SIZE
    big = lambda m: zoom(m, (k, k) + (1,) * (m.ndim - 2), order=1, grid_mode=True, mode="nearest")
    where, look, cover, shown = big(pixels[..., :2]), big(seen), big(share), big(decided)
    rgb = _bilinear(photo[..., :3][tuple(nearest)], where)
    solid = distance_transform_edt(hair_mask) > .002 * focal / project(frame.centre[None])[0, 2]
    look = look * np.clip(_bilinear(solid.astype(np.float64), where) * 2 - 1, 0, 1)
    look = gaussian_filter(look, 4) * (look > 0)
    pixels_of_hair = photo[..., :3][solid].astype(np.float64)
    if len(pixels_of_hair) < 60:
        raise ValueError("too little hair is visible in the photo")
    light = pixels_of_hair.mean(1)
    middle = np.median(pixels_of_hair, 0)
    spread = np.clip(.6 * np.std(np.log(light + 4)), .04, .16)
    pattern = streaks(TEXTURE)
    plain = middle * np.exp(spread * pattern)[..., None]
    near = look > .5
    if near.any():  # start from the brightness next to the photographed part and settle to the usual one
        tone = _blur(np.log(rgb.mean(-1) + 4), near, 40)
        away = np.exp(-distance_transform_edt(~near) / 90)
        plain *= np.exp(away * (np.clip(tone - np.log(middle.mean() + 4), -.7, .7)))[..., None]
    colour = rgb * look[..., None] + plain * (1 - look[..., None])
    # Strands make a guessed hairline less stiff; the photographed one is taken as it is.
    alpha = np.clip((cover - .42 * shown - (.52 - .04 * pattern) * (1 - shown)) * 8 + .5, 0, 1)
    # Faces outside the hairline must not bleed another colour into it.
    texture = np.dstack([np.clip(colour, 0, 255), alpha * 255]).astype(np.uint8)
    spots = region & (height > MIN_HEIGHT)
    report = {"area_cm2": round(float(region.sum() * metres ** 2 * 1e4)), "height_mean_m": round(float(height[spots].mean()), 4),
              "height_max_m": round(float(height[region].max()), 4), "seen_in_photo": round(float((seen[region] > .5).mean()), 2)}
    maps = Scalp(frame.centre, ray, skin, height, np.where(region, share, 0), seen, frame.level, frame.ears)
    return positions, faces, uv, texture, report, maps


def tidy(mask, radius):
    """A cut-out without the nicks and crumbs that a dark background leaves along its edge."""
    from scipy.ndimage import distance_transform_edt
    grow = lambda m, r: distance_transform_edt(~m) <= r
    pad = int(radius) + 2
    m = np.pad(mask, pad, mode="edge")
    m = ~grow(~grow(m, radius), radius)
    m = grow(~grow(~m, radius), radius)
    return m[pad:-pad, pad:-pad]


def outline_iou(positions, faces, uv, texture, blockers, blocker_faces, hair_mask, project, zoom=1, strands=None):
    """Overlap of the shell and the ``strands`` (positions, faces), as far as the head does not hide them, with the
    hair in the photo. Drawn ``zoom`` times larger."""
    import cv2
    ys, xs = np.nonzero(hair_mask)
    low = np.array([xs.min(), ys.min()]) - 12
    size = np.array([xs.max(), ys.max()]) + 13 - low
    grid = np.stack(np.meshgrid(*(np.arange(n * zoom) for n in size)), -1) / zoom + low
    wanted = cv2.remap(hair_mask.astype(np.float32), grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32),
                       cv2.INTER_LINEAR) > .5
    centre = uv[faces].mean(1)
    n = texture.shape[0]
    opaque = texture[np.minimum((centre[:, 1] * n).astype(int), n - 1),
                     np.minimum((centre[:, 0] * n).astype(int), n - 1), 3] > 127

    def draw(points, f):
        p = project(points)
        p[:, :2] = (p[:, :2] - low) * zoom
        near = ((p[f][:, :, :2] > -50).all(-1) & (p[f][:, :, :2] < size * zoom + 50).all(-1)).any(1)
        return depth_layers(p, f[near], wanted.shape)[0]
    shell, head = draw(positions, faces[opaque]), draw(blockers, blocker_faces)
    if strands is not None:
        shell = np.fmin(shell, draw(*strands))
    drawn = np.isfinite(shell) & ~(head < shell)
    return float((drawn & wanted).sum() / max((drawn | wanted).sum(), 1))
