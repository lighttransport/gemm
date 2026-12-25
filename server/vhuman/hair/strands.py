"""One format for every kind of strand hair, bound to the GNM head.

A strand hangs on one skin triangle: the triangle's corners, the root's weights on them, and its points in a frame that turns with
that triangle. Posing the head therefore moves the hair, and the same hair can be put on any other GNM head.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..metahuman.register import MeshQuery

FORMAT = 'vhuman.strands.v1'
OWN, EPIC = 'grown from the photo', 'MetaHuman groom (Epic): measuring only, never ship'


@dataclass
class Strands:
    corners: np.ndarray             # (S, 3) GNM vertex numbers of the root triangle
    weights: np.ndarray             # (S, 3) of the root on them
    local: np.ndarray               # (S, P, 3) metres in the root frame: along the skin, along the skin, out of it; root first
    width: np.ndarray               # (S, P) metres
    colour: np.ndarray              # (S, 3) linear
    observed: np.ndarray            # (S,) bool: the photo shows this hair; otherwise it is a guess
    kind: str = 'brow'
    source: str = OWN

    def __len__(self):
        return len(self.local)

    def take(self, rows):
        return replace(self, **{k: getattr(self, k)[rows] for k in ('corners', 'weights', 'local', 'width', 'colour', 'observed')})

    def save(self, path):
        np.savez_compressed(path, format=FORMAT, kind=self.kind, source=self.source, corners=self.corners.astype(np.int32), weights=self.weights.astype(np.float32),
                            local=self.local.astype(np.float32), width=self.width.astype(np.float32), colour=self.colour.astype(np.float32), observed=self.observed)


def load(path):
    z = np.load(Path(path))
    if str(z['format']) != FORMAT:
        raise ValueError(f'{path} is not a {FORMAT} file')
    return Strands(*(z[k] for k in ('corners', 'weights', 'local', 'width', 'colour', 'observed')), str(z['kind']), str(z['source']))


def frames(vertices, corners):
    """(S, 3, 3): rows are two directions along each triangle and its normal."""
    a, b, c = (vertices[corners[:, i]] for i in range(3)); n = np.cross(b-a, c-a); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    t = (b-a)-((b-a)*n).sum(1, keepdims=True)*n; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-15)
    return np.stack([t, np.cross(n, t), n], 1)


def anchors(vertices, corners, weights):
    return (vertices[corners]*weights[..., None]).sum(1)


def bind(points, vertices, triangles, *, seat=False, **more):
    """Strands from (S, P, 3) points on a head. seat: move each root onto the skin along the normal (another mesh of the same head is up to .5 mm off)."""
    _, _, tri, weights = MeshQuery(vertices, triangles).query(points[:, 0]); corners = np.asarray(triangles)[tri]
    return attach(points, vertices, corners, weights, seat=seat, **more)


def attach(points, vertices, corners, weights, *, seat=False, width=7e-5, colour=(.03, .02, .012), observed=True, **more):
    s, p = points.shape[:2]
    local = np.einsum('sij,spj->spi', frames(vertices, corners), points-anchors(vertices, corners, weights)[:, None])
    if seat:
        local = local-local[:, :1]
    fill = lambda v, shape: np.broadcast_to(np.asarray(v, float), shape).copy()
    return Strands(np.asarray(corners), np.asarray(weights), local, fill(width, (s, p)), fill(colour, (s, 3)), np.broadcast_to(observed, s).copy(), **more)


def pose(strands, vertices):
    """(S, P, 3) points of the strands on a head with these GNM vertices."""
    return anchors(vertices, strands.corners, strands.weights)[:, None]+np.einsum('sij,spi->spj', frames(vertices, strands.corners), strands.local)


def resample(points, start, count, many):
    """(S, many, 3): strands of any number of points as equally spaced ones."""
    step = np.linalg.norm(np.diff(points, axis=0), axis=1); step = np.append(step, 0); step[start+count-1] = 0
    along = np.cumsum(np.r_[0, step])[:-1]; begin = along[start]; total = along[start+count-1]-begin
    want = begin[:, None]+total[:, None]*np.linspace(0, 1, many)
    # the running length repeats from one strand to the next, so the search stays inside each strand
    k = np.clip(np.searchsorted(along, want.ravel(), 'right').reshape(want.shape)-1, start[:, None], (start+np.maximum(count-2, 0))[:, None])
    after = np.minimum(k+1, (start+count-1)[:, None]); gap = along[after]-along[k]
    f = np.clip((want-along[k])/np.where(gap > 0, gap, 1), 0, 1)[..., None]
    return points[k]*(1-f)+points[after]*f


def height(points, vertices, triangles):
    """(...,) metres above the skin, negative inside. Next to an edge the nearest triangle decides the side."""
    p = np.asarray(points).reshape(-1, 3); query = MeshQuery(vertices, triangles); q, d, tri, _ = query.query(p)
    return (np.where(((p-q)*query.fn[tri]).sum(1) < 0, -d, d)).reshape(np.shape(points)[:-1])


def lengths(points):
    return np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(1)
