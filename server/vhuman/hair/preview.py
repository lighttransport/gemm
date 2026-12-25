"""Quick pictures of strands on a head, on the CPU: flat shading, thin lines, hidden parts left out. For checking, not for judging realism."""
import cv2
import numpy as np

FINE = 3        # lines are drawn this many times larger and averaged down


class View:
    """Parallel projection, seen from `yaw` degrees to the side of the face (positive: from the viewer's right) and `pitch` above."""

    def __init__(self, centre, mm, size=(480, 480), yaw=0., pitch=0.):
        a, b = np.radians([yaw, pitch]); self.size, self.scale, self.centre = size, size[0]/(mm*1e-3), np.asarray(centre, float)
        self.turn = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])@np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])

    def project(self, p):
        q = (np.asarray(p)-self.centre)@self.turn.T
        return np.stack([q[..., 0]*self.scale+self.size[0]/2, self.size[1]/2-q[..., 1]*self.scale], -1), q[..., 2]


def surface(view, vertices, triangles, colour=(.78, .70, .66), *, corner_colour=None):
    """(picture (H, W, 3) 0..1, depth (H, W)) of a head, drawn from back to front."""
    tri = np.asarray(triangles); tri = tri[np.isfinite(vertices[tri]).all((1, 2))]; xy, z = view.project(vertices[tri]); w, h = view.size
    n = np.cross(vertices[tri[:, 1]]-vertices[tri[:, 0]], vertices[tri[:, 2]]-vertices[tri[:, 0]])@view.turn.T; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    keep = np.flatnonzero((n[:, 2] > 0) & (xy.max(1) > 0).all(1) & (xy[..., 0].min(1) < w) & (xy[..., 1].min(1) < h)); keep = keep[np.argsort(z[keep].mean(1))]
    shade = .35+.65*np.clip(n@[.3, .45, .84], 0, 1); picture = np.full((h, w, 3), .93, np.float32); depth = np.full((h, w), -np.inf, np.float32)
    base = np.broadcast_to(colour, (len(tri), 3)) if corner_colour is None else np.asarray(corner_colour)
    points = np.rint(xy*16).astype(np.int32)-8
    for i in keep:
        cv2.fillConvexPoly(picture, points[i], tuple(float(c) for c in base[i]*shade[i]), cv2.LINE_8, 4); cv2.fillConvexPoly(depth, points[i], float(z[i].max()), cv2.LINE_8, 4)
    return picture, depth


def coverage(project, points, width, size, *, depth=None, slack=.0015, scale=None):
    """(H, W) share of each pixel under strands. project: points -> pixels, depth towards the viewer; width (S, P) metres; scale: pixels per metre.
    Lines are at least one fine pixel wide; thinner hair is drawn fainter instead."""
    xy, z = project(points); w, h = size; out = np.zeros((h, w), np.float32); a, b = xy[:, :-1].reshape(-1, 2), xy[:, 1:].reshape(-1, 2); near = ((z[:, 1:]+z[:, :-1])/2).ravel()
    wide = ((width[:, 1:]+width[:, :-1])/2).ravel()*scale*FINE; mid = np.rint((a+b)/2-.5).astype(int)
    seen = (mid >= 0).all(1) & (mid[:, 0] < w) & (mid[:, 1] < h)
    if depth is not None:
        seen[seen] = near[seen] > depth[mid[seen, 1], mid[seen, 0]]-slack
    keep = np.flatnonzero(seen)
    if not len(keep):
        return out
    # only the part of the picture that has hair in it
    both = np.concatenate([a[keep], b[keep]]); low = np.clip(np.floor(both.min(0)).astype(int)-2, 0, [w, h]); high = np.clip(np.ceil(both.max(0)).astype(int)+3, 0, [w, h]); cw, ch = high-low
    fine = np.ones((ch*FINE, cw*FINE), np.float32); line = np.zeros_like(fine, np.uint8)
    # strands of like faintness go onto one sheet; sheets are laid over each other
    level = np.clip(np.ceil(np.clip(wide[keep], .05, 1)*8), 1, 8).astype(int); order = np.random.default_rng(0).permutation(len(keep)) % 4
    A, B = (np.rint(((v-low)*FINE)*16-8).astype(np.int32) for v in (a, b))
    for l in np.unique(level):
        for sheet in range(4):
            rows = keep[(level == l) & (order == sheet)]
            if not len(rows):
                continue
            line[:] = 0; thick = np.maximum(np.rint(wide[rows]), 1).astype(int)
            for t in np.unique(thick):
                r = rows[thick == t]; cv2.polylines(line, np.stack([A[r], B[r]], 1), False, 1, int(t), cv2.LINE_8, 4)
            fine *= 1-line*np.float32(l/8)          # what still shows between the hairs
    out[low[1]:high[1], low[0]:high[0]] = cv2.resize(1-fine, (int(cw), int(ch)), interpolation=cv2.INTER_AREA); return out


def hair(picture, depth, view, points, width, colour=(.10, .07, .05), shine=.35):
    """The picture with strands on it, lit along their length like fibres."""
    a = coverage(view.project, points, width, view.size, depth=depth, scale=view.scale)
    t = np.diff(points, axis=1)@view.turn.T; t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12); light = np.array([.3, .45, .84])
    bright = float(np.sqrt(np.clip(1-(t@light)**2, 0, 1)).mean())
    return picture*(1-a[..., None])+a[..., None]*np.asarray(colour)*(1+shine*bright)


def caption(picture, lines, height=None):
    """The picture with a legend under it."""
    p = np.uint8(np.clip(picture, 0, 1)*255+.5) if picture.dtype != np.uint8 else picture; lines = [lines] if isinstance(lines, str) else lines
    bar = np.full((height or 8+18*len(lines), p.shape[1], 3), 255, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(bar, text, (6, 17+18*i), cv2.FONT_HERSHEY_SIMPLEX, .42, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([p, bar])


def sheet(rows):
    """Rows of captioned pictures as one image."""
    wide = max(sum(p.shape[1]+6 for p in r) for r in rows); out = []
    for r in rows:
        high = max(p.shape[0] for p in r); line = np.full((high+6, wide, 3), 255, np.uint8); x = 0
        for p in r:
            line[:p.shape[0], x:x+p.shape[1]] = p; x += p.shape[1]+6
        out.append(line)
    return np.concatenate(out)
