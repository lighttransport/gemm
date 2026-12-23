"""Which light reaches which part of the face: shadows the fitted head casts on itself."""
import numpy as np


def cover(vertices, triangles, *, step=.0016):
    """Points (N, 3) that cover the surface about `step` metres apart."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3)); long = np.max([np.linalg.norm(x, axis=1) for x in (a-b, b-c, c-a)], 0); parts = np.clip(np.ceil(long/step), 1, 40).astype(int); out = []
    for k in np.unique(parts):
        i, j = np.mgrid[:k+1, :k+1]; ok = i+j <= k; u, v = i[ok]/k, j[ok]/k; m = parts == k
        out.append((a[m, None]*(1-u-v)[None, :, None]+b[m, None]*u[None, :, None]+c[m, None]*v[None, :, None]).reshape(-1, 3))
    return np.concatenate(out).astype(np.float32)


def _map(points, direction, cell):
    """Height of the surface along `direction` on a grid across it."""
    side = np.cross(direction, [0, 1, 0] if abs(direction[1]) < .9 else [1, 0, 0]); side = side/np.linalg.norm(side); up = np.cross(side, direction)
    u, v, h = points@side, points@up, points@direction; lo = np.array([u.min(), v.min()])-2*cell; size = np.ceil((np.array([u.max(), v.max()])-lo)/cell).astype(int)+3
    top = np.full(size[0]*size[1], -np.inf, np.float32); np.maximum.at(top, ((u-lo[0])/cell).astype(int)*size[1]+((v-lo[1])/cell).astype(int), h); return side, up, lo, size, top


def visible(surface, points, normals, directions, *, cell=.0025, lift=.004):
    """(N points, M directions) 1 where the light of a direction reaches a point, 0 where the head is in its way, soft over one cell."""
    start = (points+lift*normals).astype(np.float32); out = np.zeros((len(points), len(directions)), np.float32)
    for m, d in enumerate(np.asarray(directions, np.float32)):
        side, up, lo, size, top = _map(surface, d, cell); h = start@d; x, y = (start@side-lo[0])/cell-.5, (start@up-lo[1])/cell-.5; i, j = np.floor(x).astype(int), np.floor(y).astype(int); a, b = x-i, y-j; free = 0
        cos = normals@d; steep = .5*lift+1.5*cell*np.minimum(np.sqrt(np.clip(1-cos**2, 0, 1))/np.maximum(cos, .12), 6.)            # a slope rises within one cell: that is no shadow
        for di, wi in ((0, 1-a), (1, a)):
            for dj, wj in ((0, 1-b), (1, b)):
                p, q = np.clip(i+di, 0, size[0]-1), np.clip(j+dj, 0, size[1]-1); free = free+wi*wj*(top[p*size[1]+q] < h+steep)
        out[:, m] = free
    return out


def positions(vertices, triangles, camera, shape):
    """World point (H, W, 3) each pixel of the view shows, nan off the head. camera: dict of reference.Camera."""
    from ..reconstruction.reference import Camera, rasterize
    who, weight, _ = rasterize(vertices, triangles, Camera.from_dict(camera), (shape[1], shape[0])); out = np.einsum('hwk,hwkc->hwc', weight, vertices[triangles[np.maximum(who, 0)]]); out[who < 0] = np.nan; return out


def patches(photo, albedo, normal, position, weight, *, size=12, least=.35):
    """(shading, normal, position, weight) of squares of bare skin `size` pixels wide: like fit.samples, but each at one place on the head."""
    ok = (weight > .5) & (albedo.min(-1) > .004) & np.isfinite(position).all(-1) & np.isfinite(normal).all(-1) & (abs(normal).sum(-1) > .1) & np.isfinite(photo).all(-1); y, x = np.nonzero(ok)
    key = y//size*(ok.shape[1]//size+1)+x//size; order = np.argsort(key, kind='stable'); s, n, p = photo[ok]/albedo[ok], normal[ok], position[ok]; out = []
    for i in np.split(order, np.flatnonzero(np.diff(key[order]))+1):
        if len(i) >= least*size*size:
            m = n[i].mean(0); q = np.median(p[i], 0); out.append((np.median(s[i], 0), m/max(np.linalg.norm(m), 1e-6), p[i][np.argmin(((p[i]-q)**2).sum(1))], np.sqrt(len(i))))
    return tuple(np.array(v) for v in zip(*out)) if out else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))


def watcher(vertices, triangles, points, normals):
    """`seen` of fit.solve for these points; directions asked before are remembered."""
    surface = cover(vertices, triangles); known = {}
    def seen(directions):
        key = [tuple(np.round(d, 5)) for d in directions]; new = [i for i, k in enumerate(key) if k not in known]
        if new:
            got = visible(surface, points, normals, np.asarray(directions)[new])
            for j, i in enumerate(new):
                known[key[i]] = got[:, j]
        return np.stack([known[k] for k in key], 1)
    return seen
