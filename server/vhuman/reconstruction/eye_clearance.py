"""Sample packed P3 skin height fields and tapered lash segments."""
import numpy as np


def sample(image, uv, channel=0):
    w, h = image.size
    data = np.empty(w*h*4, np.float32)
    image.pixels.foreach_get(data)
    plane = data.reshape(h, w, 4)[..., channel]
    xy = uv*[w, h]-.5
    x, y = np.floor(xy).astype(int).T
    a, b = (xy-np.floor(xy)).T
    return ((1-b)*((1-a)*plane[y % h, x % w]+a*plane[y % h, (x+1) % w])
            + b*((1-a)*plane[(y+1) % h, x % w]+a*plane[(y+1) % h, (x+1) % w]))


def tube(points, radii):
    """Include roots and quarter-segment samples with interpolated radii."""
    def interpolate(data):
        left, right = data[:, :-1], data[:, 1:]
        return np.concatenate([data[:, -1:]]+[left+(right-left)*t
                                               for t in (0., .25, .5, .75)], axis=1)
    return interpolate(points.reshape(-1, 10, 3)).reshape(-1, 3), interpolate(radii.reshape(-1, 10)).ravel()


class Relief:
    def __init__(self, mesh, outside, nodes):
        loops = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get('vertex_index', loops)
        rest = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.attributes['Rest orbital coordinates'].data.foreach_get('vector', rest.ravel())
        orbital = (abs(rest[:, 1]-.5) < .36) & (rest[:, 2] > 0.)
        triangles = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get('loops', triangles.ravel())
        triangles = triangles[(outside & orbital)[loops[triangles]].all(1)]
        # Include isolated boundary corners and split UVs as well as face interiors.
        corners = np.flatnonzero((outside & orbital)[loops])
        indices = np.vstack((np.repeat(corners[:, None], 3, axis=1), triangles))
        # Preserve both sides of split UV seams when sampling edge midpoints.
        edges = np.vstack([triangles[:, [k, (k+1)%3]] for k in range(3)])
        self.tri_indices = np.searchsorted(corners, triangles)
        self.ids = loops[indices]
        self.edge_ids = loops[edges]
        uv = np.empty((len(loops), 2), np.float32)
        mesh.uv_layers.active.data.foreach_get('uv', uv.ravel())
        coords = np.vstack((uv[indices].mean(1), uv[edges].mean(1)))
        packed = self.interpolate(rest)
        images = {n.image.name: n.image for n in nodes if n.type == 'TEX_IMAGE' and n.image}
        self.scale = 1-packed[:, 2]*sample(images['Orbital attenuation and grain'], packed[:, :2], 1)
        self.base = sample(images['skin_height_metres'], coords)
        self.dynamic = {name.replace('height_', ''): sample(image, coords)
                        for name, image in images.items() if name.startswith('wrinkle_height_')}
        disp = next(n for n in nodes if n.type == 'DISPLACEMENT')
        self.scale *= disp.get('macro_relief', 1.)
        if "Regional finish" in mesh.attributes:
            finish = np.empty_like(rest)
            mesh.attributes["Regional finish"].data.foreach_get("vector", finish.ravel())
            self.scale *= self.interpolate(finish)[:, 0]
        clamp = disp.inputs['Height'].links[0].from_node
        self.bounds = [clamp.inputs[k].default_value for k in ('Min', 'Max')]
        print('Relief samples', len(self.base), 'dynamic maps', len(self.dynamic), flush=True)

    def interpolate(self, data):
        # Gather rows directly. Avoid constructing and reducing an Nx3x3 array.
        a, b, c = self.ids.T
        i, j = self.edge_ids.T
        return np.vstack(((data[a]+data[b]+data[c])/3, (data[i]+data[j])*.5))

    def points(self, scene, obj, xyz):
        height = self.base.copy()
        for name, values in self.dynamic.items():
            height += scene[name]*values
        displacement = self.scale*np.clip(height, *self.bounds)
        normals = np.empty(xyz.shape, np.float32)
        obj.data.vertices.foreach_get('normal', normals.ravel())
        direction = self.interpolate(normals)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
        direction = direction@np.array(obj.matrix_world.to_3x3()).T
        return self.interpolate(xyz)+direction*displacement[:, None]


class Sweep:
    """Conservative shell bound for a linear segment in rotating eye coordinates."""
    def __init__(self, angles, radii, bins=4096):
        self.step = np.pi/bins
        edges = np.linspace(0., np.pi, bins+1)
        r = np.interp(edges, angles, radii)
        self.maximum = np.maximum(r[:-1], r[1:])
        np.maximum.at(self.maximum, np.clip((angles/self.step).astype(int), 0, bins-1), radii)
        self.peak = self.maximum.max()

    def unresolved(self, a, b, widths, depth=9):
        # Bound the capsule by a ball about the midpoint. Recursively test
        # long segments whose ball overlaps the angular shell envelope.
        mid = (a+b)*.5
        radius = np.sqrt(np.einsum("ij,ij->i", mid, mid))
        delta = b-a
        span = np.sqrt(np.einsum("ij,ij->i", delta, delta))*.5+widths
        near = radius-span <= self.peak
        if not near.any():
            return 0
        r, d = radius[near], span[near]
        ids = np.flatnonzero(near)[self.overlap(mid[near], r, d, r-d)]
        if not len(ids) or depth == 0:
            return len(ids)
        hit = self.unresolved(a[ids], mid[ids], widths[ids], depth-1)
        return hit+self.unresolved(mid[ids], b[ids], widths[ids], depth-1)

    def triangles(self, a, b, depth=16):
        """Certify the convex hull of each linearly swept triangle in eye space."""
        if not len(a):
            return 0
        center = (a+b).mean(1)*.5
        radius = np.linalg.norm(center, axis=1)
        axis = center/np.maximum(radius, 1e-12)[:, None]
        # The supporting plane bounds the distance of every convex combination.
        lower = np.minimum(np.einsum('ijk,ik->ij', a, axis),
                           np.einsum('ijk,ik->ij', b, axis)).min(1)
        keep = lower <= self.peak
        if not keep.any():
            return 0
        a, b, center, lower = a[keep], b[keep], center[keep], lower[keep]
        radius = radius[keep]
        size = np.maximum(((a-center[:, None])**2).sum(2),
                          ((b-center[:, None])**2).sum(2)).max(1)**.5
        ids = self.overlap(center, radius, size, lower)
        if not len(ids) or depth == 0:
            return len(ids)
        a, b = a[ids], b[ids]
        def edges(p):
            return ((p-np.roll(p, -1, axis=1))**2).sum(2)
        edge = np.maximum(edges(a), edges(b))
        time = ((a-b)**2).sum(2).max(1) > edge.max(1)
        left, right = a.copy(), b.copy()
        left[time] = right[time] = .5*(a[time]+b[time])
        rows = np.flatnonzero(~time)
        i = edge[rows].argmax(1)
        j = (i+1)%3
        a2, b2 = a.copy(), b.copy()
        for first, second in [(left, a2), (b2, right)]:
            mid = .5*(first[rows, i]+first[rows, j])
            first[rows, i] = second[rows, j] = mid
        # For time splits use [a,mid] and [mid,b], spatial splits use
        # the same edge at both endpoints.
        return self.triangles(np.concatenate([a2, left]), np.concatenate([right, b2]), depth-1)

    def overlap(self, mid, r, d, lower):
        theta = np.arccos(np.clip(mid[:, 2]/np.maximum(r, 1e-12), -1., 1.))
        half = np.where(d >= r, np.pi, np.arcsin(np.minimum(1., d/np.maximum(r, 1e-12))))
        lo = np.clip(((theta-half)/self.step).astype(int), 0, len(self.maximum)-1)
        hi = np.minimum(len(self.maximum)-1, ((theta+half)/self.step).astype(int))
        # Sparse range maximum via a table of overlapping power-of-two windows.
        if not hasattr(self, 'table'):
            table = [self.maximum]
            k = 1
            while k < len(self.maximum):
                table.append(np.maximum(table[-1], np.roll(table[-1], -k)))
                k *= 2
            self.table = np.array(table)
        level = np.floor(np.log2(hi-lo+1)).astype(int)
        peak = np.maximum(self.table[level, lo], self.table[level, hi+1-(1 << level)])
        return np.flatnonzero(lower <= peak)
