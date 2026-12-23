"""Eyelid shapes built on an imported face model's own lids.

Copying lid motion from the procedural template by nearest surface point fails as soon as the two eye openings are not
in the same place: a vertex of the upper lid then picks up the lower lid's motion, or none, and a full blink stays
open. The lids are therefore moved with the template's rules (expressions.lid_shapes) on the model's own margins, and
only the motion outside the lids is copied.
"""
from __future__ import annotations

import numpy as np

from .common import edges, rotation, smoothstep


def margins(triangles, pos, centre, reach=.03):
    """(upper, lower) margin vertices of the eye opening nearest ``centre``, both from low to high x, corners left out."""
    e = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1)
    e, count = np.unique(e, axis=0, return_counts=True)
    links = {}
    for a, b in e[count == 1].tolist():
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    best, left = None, set(links)
    while left:
        loop, previous = [left.pop()], None
        while True:
            following = [v for v in links[loop[-1]] if v != previous and v in left]
            if not following:
                break
            previous = loop[-1]
            loop.append(following[0])
            left.discard(following[0])
        distance = np.linalg.norm(pos[loop] - centre, axis=1).mean()     # not of the loop's centre: larger edges surround it
        if len(loop) >= 12 and distance < reach and (best is None or distance < best[0]):
            best = distance, np.array(loop)
    if best is None:
        raise ValueError("the face model has no eye opening near the fitted eye")
    loop = np.roll(best[1], -int(np.argmin(pos[best[1], 0])))
    corner = int(np.argmax(pos[loop, 0]))
    one, two = loop[1:corner], loop[:corner:-1]
    if min(len(one), len(two)) < 3:
        raise ValueError("the eye opening has no two lids")
    return (one, two) if pos[one, 1].mean() > pos[two, 1].mean() else (two, one)


class Lids:
    """Lid coordinates of one eye: which lid a vertex belongs to, where along the margin, and how far from it."""

    def __init__(self, pos, triangles, eye, profile):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        self.pos = np.asarray(pos, np.float64)
        self.centre, self.axes = np.asarray(eye["center"], np.float64), np.asarray(eye["rotation"], np.float64)
        self.margins = upper, lower = margins(triangles, self.pos, self.centre)
        n, E = len(self.pos), edges(triangles)
        length = np.linalg.norm(self.pos[E[:, 0]] - self.pos[E[:, 1]], axis=1)
        graph = coo_matrix((length, (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
        reach = max(d[-1] for d, _ in profile.values())
        self.along = np.zeros(n)
        self.weight = {}
        distance = []
        for rim in (upper, lower):
            d, _, source = dijkstra(graph, directed=False, indices=rim, limit=reach, min_only=True,
                                    return_predecessors=True)
            distance.append((d, source))
        first = distance[0][0] <= distance[1][0]
        at = np.zeros(n)
        for rim, (_, source), mine in zip((upper, lower), distance, (first, ~first)):
            place = np.zeros(n)
            place[rim] = self.place(len(rim))
            m = mine & (source >= 0)
            at[m] = place[source[m]]
        near = np.isfinite(np.minimum(distance[0][0], distance[1][0]))
        rims = np.concatenate([upper, lower])
        self.along = _relax(at, E, n, near, rims, 6)
        for up, (d, _), mine in ((True, distance[0], first), (False, distance[1], ~first)):
            r, w = profile[up]
            self.weight[up] = np.where(mine & np.isfinite(d), np.interp(np.where(np.isfinite(d), d, r[-1]), r, w), 0.)
        self.near, self.edges, self.rims = near, E, rims

    @staticmethod
    def place(n):
        return np.arange(1, n + 1) / (n + 1)

    def closing(self):
        """Angle by place along the margin that turns the upper margin onto the lower one."""
        c, ax = self.centre, self.axes[:, 0]
        s = self.place(33)
        a, b = (np.stack([np.interp(s, self.place(len(r)), self.pos[r, i]) for i in range(3)], 1) - c for r in self.margins)
        a, b = a - np.outer(a @ ax, ax), b - np.outer(b @ ax, ax)
        angle = np.arctan2(np.cross(a, b) @ ax, (a * b).sum(1))
        return np.r_[0., s, 1.], np.r_[0., angle, 0.]

    def rotate(self, upper, angle, axis=0):
        """Displacement that turns one lid about the eye; ``angle`` is a number or a (place, angle) curve."""
        w = self.weight[upper]
        i = np.flatnonzero(w)
        t = self.along[i]
        if isinstance(angle, tuple):
            a = np.interp(t, *angle)
        else:                                                                    # the corners stay where they are
            a = angle * smoothstep(0., .15, t) * smoothstep(1., .85, t)
        p = self.pos[i] - self.centre
        d = np.zeros_like(self.pos)
        d[i] = np.einsum("nij,nj->ni", rotation(self.axes[:, axis], a * w[i]), p) - p
        return d

    def finish(self, d, close=False):
        """Smooth the lid skin; for a blink, also bring the two margins exactly together."""
        d = np.stack([_relax(d[:, i], self.edges, len(d), self.near, self.rims, 4) for i in range(3)], 1)
        if close:
            upper, lower = self.margins
            end = self.pos + d
            pu, pl = self.place(len(upper)), self.place(len(lower))
            for rim, own, other, theirs, up in ((upper, pu, lower, pl, True), (lower, pl, upper, pu, False)):
                gap = np.stack([np.interp(own, theirs, end[other, i]) for i in range(3)], 1) - end[rim]
                w = self.weight[up] ** 2
                i = np.flatnonzero(w)
                t = self.along[i]
                curve = np.stack([np.interp(t, np.r_[0., own, 1.], np.r_[0., gap[:, k], 0.]) for k in range(3)], 1)
                d[i] += .5 * w[i, None] * curve
        return d


def _relax(values, E, n, near, hold, steps):
    """Average each vertex near the eye with its neighbours; the margins keep their values."""
    count = np.maximum(np.bincount(E.reshape(-1), minlength=n), 1)
    move = near.copy()
    move[hold] = False
    v = np.asarray(values, np.float64).copy()
    for _ in range(steps):
        total = np.bincount(E[:, 0], v[E[:, 1]], n) + np.bincount(E[:, 1], v[E[:, 0]], n)
        v = np.where(move, .5 * v + .5 * total / count, v)
    return v


def build(pos, triangles, eyes, profile):
    """{shape name: displacement} of all lid motion, for both eyes."""
    from .expressions import lid_shapes
    out = {}
    for eye in eyes:
        side = eye["side"]
        lids = Lids(pos, triangles, eye, profile[side])
        for name, d in lid_shapes(side, lids.rotate, _Curve(lids.closing())).items():
            out[name] = lids.finish(d, close=name.startswith("eyeBlink"))
    return out


class _Curve(tuple):
    """(place, angle) that can be scaled like the template's array of angles."""

    def __mul__(self, k):
        return _Curve((self[0], self[1] * k))

    __rmul__ = __mul__
