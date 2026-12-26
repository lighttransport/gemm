"""A plain collar band in place of the neckline that Pixal3D models, which looks torn once it is trimmed to the body.

The band stands up from where the body's skinning turns from torso into neck and ends in a short lip over the coat. It is left open where the coat itself has nothing at the neck, as above the lapels of an open coat.
"""
from __future__ import annotations

import numpy as np

BINS = 72
HEIGHT = .028       # how far the band stands above the base of the neck, in metres
WIDTH = .06         # the modelled collar is cleared this far out from the neck
LIP = .068          # how far the band lies out over the coat


def neckline(vertices, neck):
    """(centre [x,z], radius per direction, height per direction) of the neck's base.

    ``neck`` is the share of every body vertex that follows the neck or head joints."""
    from scipy.ndimage import gaussian_filter1d
    ring = (neck > .3) & (neck < .7)
    if ring.sum() < 12:
        return None
    centre = (vertices[ring][:, [0, 2]].min(0) + vertices[ring][:, [0, 2]].max(0)) / 2
    offset = vertices[ring][:, [0, 2]] - centre
    which = _bin(offset)
    radius, height = np.linalg.norm(offset, axis=1), vertices[ring, 1]
    known = np.unique(which)
    out = []
    for values in (radius, height):
        line = np.interp(np.arange(BINS), known, [np.median(values[which == i]) for i in known], period=BINS)
        out.append(gaussian_filter1d(line, 2, mode="wrap"))
    return centre, out[0], out[1]


def _bin(offset):
    return (np.arctan2(offset[:, 0], offset[:, 1]) / (2 * np.pi) % 1 * BINS).astype(int) % BINS


def replaced(points, line):
    """Which cloth ``points`` the band takes the place of: what stands up from the base of the neck."""
    centre, radius, height = line
    offset = points[:, [0, 2]] - centre
    which = _bin(offset)
    return (np.linalg.norm(offset, axis=1) < radius[which] + WIDTH) & (points[:, 1] > height[which] - .006)


def band(vertices, line, cloth, gap):
    """(positions, faces) of the collar; ``cloth`` are the coat's points, ``gap`` its distance from the skin.

    None when the coat has nothing at the neck."""
    from scipy.ndimage import binary_closing, binary_opening
    centre, radius, height = line
    there = np.bincount(_bin(cloth[replaced(cloth, line)][:, [0, 2]] - centre), minlength=BINS) >= 2
    wrapped = np.tile(there, 3)
    there = binary_opening(binary_closing(wrapped, iterations=3), iterations=2)[BINS:2 * BINS]
    if not there.any():
        return None
    angle = (np.arange(BINS) + .5) / BINS * 2 * np.pi
    direction = np.column_stack([np.sin(angle), np.cos(angle)])
    # (beyond the neck, above its base): the stand, and a lip over the cut edge of the coat.
    rows = [(gap, HEIGHT), (gap, .004), (gap + .014, .0), (LIP, -.012)]
    out = [radius + beyond for beyond, _ in rows]
    up = [height + above for _, above in rows]
    grid = np.stack([np.column_stack([centre[0] + direction[:, 0] * r, y, centre[1] + direction[:, 1] * r])
                     for r, y in zip(out, up)])           # [rows, BINS, 3]
    n = len(out)
    faces = []
    for i in np.flatnonzero(there):
        j = (i + 1) % BINS
        if not there[j]:
            continue
        for k in range(n - 1):
            a, b, c, d = k * BINS + i, k * BINS + j, (k + 1) * BINS + j, (k + 1) * BINS + i
            faces += [[a, c, b], [a, d, c]]
    if not faces:
        return None
    ids, index = np.unique(np.array(faces), return_inverse=True)
    return grid.reshape(-1, 3)[ids], index.reshape(-1, 3)
