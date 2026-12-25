"""Eyebrow strands grown from what one photo shows: how much hair covers each pixel, and which way it runs.

Coverage says where hair is, not where it is rooted, so root density is solved: strands are grown, drawn, compared with the photo's
coverage, and roots move to where hair is missing. A line in a photo has no root end; which end it is, how long the hairs are and how
far they stand off the skin come from general anatomy (the tables below). These are our own round numbers. Do not tune them to
MetaHuman grooms: those only measure the result.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from ..reconstruction.hair_orient import orientation
from ..reconstruction.reference import Camera, rasterize
from . import strands
from .preview import coverage

POINTS = 10
STEP = 4e-4             # metres between points while tracing
WIDTH = 7e-5            # of a brow hair near its root
ALONG = (0., .15, .4, .7, 1.)           # inner end of the brow .. outer end
RISE = (75., 50., 25., 5., -20.)        # degrees above the outward direction in which hairs run there
FAN = 18.               # degrees by which the lower hairs point up and the upper hairs point down, towards each other
LENGTH = (6., 7.5, 8.5, 8., 6.)         # millimetres
STAND = .11             # height over length of a hair halfway along; differs from hair to hair
STRAY = 5.              # degrees by which single hairs leave the common direction
MOST = 1400             # hairs on one brow
PHOTO_AMOUNT = .45      # `amount` for a coverage matted from a photo. Fitted to the brow darkening of three photos in Cycles (0.38-0.56 by brow)


@dataclass
class Patch:
    """A piece of the photo, `up` times enlarged, with the skin behind each of its pixels."""
    camera: Camera
    size: tuple
    point: np.ndarray           # (H, W, 3) on the skin
    normal: np.ndarray          # (H, W, 3)
    corners: np.ndarray         # (H, W, 3) GNM vertex numbers
    weights: np.ndarray         # (H, W, 3)
    skin: np.ndarray            # (H, W) bool: skin that faces the camera; the maps are only extended elsewhere
    low: np.ndarray             # photo pixel of the patch's corner
    up: float

    @property
    def scale(self):
        """Pixels per metre at the skin."""
        return self.camera.focal/float(np.median(self.camera.project(self.point[self.skin])[1]))

    def project(self, p):
        xy, z = self.camera.project(p); return xy, -z

    def cut(self, image):
        """The same piece of a photo-sized image."""
        w, h = self.size; m = np.float32([[1/self.up, 0, self.low[0]+.5/self.up-.5], [0, 1/self.up, self.low[1]+.5/self.up-.5]])
        return cv2.warpAffine(np.asarray(image, np.float32), m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def smooth_normals(vertices, triangles):
    n = np.cross(vertices[triangles[:, 1]]-vertices[triangles[:, 0]], vertices[triangles[:, 2]]-vertices[triangles[:, 0]]); out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, triangles[:, k], n)
    return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-15)


def patch(camera, vertices, triangles, centre, reach, *, up=2.):
    """The photo around a 3D point, `reach` = (sideways, up and down) metres to each side."""
    from scipy.ndimage import distance_transform_edt
    mid, z = camera.project(np.asarray(centre)[None]); half = np.array(reach)*camera.focal/z[0]; low = np.floor(mid[0]-half); w, h = (np.ceil(2*half)*up).astype(int)
    c = camera.scaled(up); c = Camera(c.focal, c.cx-low[0]*up, c.cy-low[1]*up, c.origin, c.rotation, c.focal_y, c.skew)
    near = triangles[(np.linalg.norm(vertices[triangles].mean(1)-centre, axis=1) < 1.5*max(reach))]; n = smooth_normals(vertices, near)
    tid, bary, _ = rasterize(vertices, near, c, (w, h)); hit = tid >= 0
    if hit.sum() < 50:
        raise ValueError('the photo does not show this part of the skin')
    at = tuple(distance_transform_edt(~hit, return_distances=False, return_indices=True)); corners, weights = near[tid[at]], bary[at].astype(float)
    mix = lambda v: (v[corners]*weights[..., None]).sum(-2); point, normal = mix(vertices), mix(n); normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    away = np.asarray(c.origin)-point; facing = (normal*away).sum(-1)/np.linalg.norm(away, axis=-1)
    return Patch(c, (w, h), point, normal, corners, weights, hit & (facing > .15), low, up)


def _blur(x, sigma):
    return cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), max(float(sigma), .3), borderType=cv2.BORDER_REPLICATE)


def _at(field, xy):
    """Bilinear values of (H, W[, C]) at (N, 2) pixels. Pixel k is centred on k + .5."""
    m = np.asarray(xy, np.float32)-.5; out = []
    for k in range(0, len(m), 30000):           # remap takes no longer lists
        part = m[k:k+30000]; out.append(cv2.remap(np.asarray(field, np.float32), part[:, 0][None], part[:, 1][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0])
    return np.concatenate(out).astype(float)


def brow_only(mask, area, *, off=.2, full=.45):
    """Weight per pixel that keeps the eyebrow and drops creases and shadows around the eye, which a matte takes for thin hair. mask: soft hair mask of the skin
    estimator, strong on the brow and faint on creases; area: 1 where the head has its brow."""
    inside = mask[area > .5]; peak = np.percentile(inside, 97) if inside.size else 0.
    if peak < .06:                      # no brow here
        return np.zeros(mask.shape)
    t = np.clip((mask/peak-off)/(full-off), 0, 1); return t*t*(3-2*t)


def place(p, cover, side):
    """(along, across): position along the brow, 0 inner end .. 1 outer end, and -1 lower .. 1 upper edge, per pixel. side: 1 for the brow at x > 0."""
    x = side*p.point[..., 0]; w = np.where(p.skin, cover, 0); order = np.argsort(x.ravel()); total = np.cumsum(w.ravel()[order]); total /= total[-1]
    inner, outer = (x.ravel()[order][np.searchsorted(total, q)] for q in (.02, .98)); along = np.clip((x-inner)/max(outer-inner, .01), 0, 1)
    bins = np.clip((along*11.999).astype(int), 0, 11).ravel(); y = p.point[..., 1]; m = np.bincount(bins, w.ravel(), 12); fill = lambda v: np.interp(np.arange(12), np.flatnonzero(m > 1e-3*m.max()), v[m > 1e-3*m.max()])
    mean = fill(np.bincount(bins, (w*y).ravel(), 12)/np.maximum(m, 1e-9)); wide = fill(np.sqrt(np.bincount(bins, (w*(y-mean[bins].reshape(y.shape))**2).ravel(), 12)/np.maximum(m, 1e-9)))
    smooth = lambda v: np.interp(along*12-.5, np.arange(12), np.convolve(np.pad(v, 1, 'edge'), [.25, .5, .25], 'valid')); return along, np.clip((y-smooth(mean))/(1.7*np.maximum(smooth(wide), 1e-3)), -1, 1)


def usual(p, along, across, side):
    """(H, W, 3) unit directions of brow hairs, root to tip, lying on the skin."""
    out = np.zeros(3); out[0] = side; o = out-(p.normal@out)[..., None]*p.normal; o /= np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-9); u = np.cross(p.normal, o)*side
    a = np.radians(np.interp(along, ALONG, RISE)-FAN*across)[..., None]
    return np.cos(a)*o+np.sin(a)*u


def flow(p, cover, guess, *, detail=1., trust=1., spread=.8):
    """(H, W, 2) unit pixel directions, root to tip, and how far each comes from the photo (0..1).

    detail: size at which lines are looked for, in photo pixels; spread: smoothing in millimetres."""
    ahead, _ = p.camera.project(p.point+guess*1e-3); here, _ = p.camera.project(p.point); g = ahead-here; g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)
    if trust <= 0:
        return g, np.zeros(cover.shape)
    k = p.up/detail; w, h = p.size; small = cv2.resize(cover.astype(np.float32), (max(int(w/k), 8), max(int(h/k), 8)), interpolation=cv2.INTER_AREA) if k != 1 else cover
    small = small-_blur(small, 5); theta, sure, _ = orientation(small-small.min(), n=24)
    inside = cv2.resize(_blur(cover, 2*p.up), small.shape[::-1], interpolation=cv2.INTER_AREA); sure = np.clip(sure/max(np.percentile(sure[inside > .15], 85) if (inside > .15).any() else 1, 1e-9), 0, 1)*np.clip(inside/.15, 0, 1)
    s = spread*1e-3*p.scale/k; m = _blur(sure, s); c2, s2 = (_blur(sure*f(2*theta), s)/np.maximum(m, 1e-6) for f in (np.cos, np.sin))
    c2, s2, m = (cv2.resize(np.float32(v), (w, h), interpolation=cv2.INTER_LINEAR) for v in (c2, s2, m)); a = np.arctan2(s2, c2)/2
    line = np.stack([np.cos(a), np.sin(a)], -1); line *= np.where((line*g).sum(-1, keepdims=True) < 0, -1, 1)
    share = np.clip(trust*np.hypot(c2, s2)*np.clip(m/.35, 0, 1), 0, 1); f = line*share[..., None]+g*(1-share)[..., None]
    f = np.stack([_blur(f[..., i], .3e-3*p.scale) for i in (0, 1)], -1)
    return f/np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-9), share


def trace(p, field, cover, start, length, rng, *, points=POINTS, stray=STRAY):
    """(pixels (S, points, 2), metres run (S,)) of hairs that start at pixels and follow the field until their length is used up or the hair in the photo ends."""
    dx, dy = np.gradient(p.point, axis=1), np.gradient(p.point, axis=0); pace = np.linalg.norm(dx*field[..., :1]+dy*field[..., 1:], axis=-1)      # metres of skin per pixel
    n = int(np.ceil(length.max()/STEP)); path = [start]; run = np.zeros(len(start)); going = np.ones(len(start), bool); patience = rng.uniform(.3e-3, 1.5e-3, len(start)); bare = np.zeros(len(start))
    soft = _blur(cover, .3e-3*p.scale); a = np.radians(rng.normal(0, stray, len(start))); cos, sin = np.cos(a), np.sin(a)
    for _ in range(n):
        here = path[-1]; d = _at(field, here); d = np.stack([cos*d[:, 0]-sin*d[:, 1], sin*d[:, 0]+cos*d[:, 1]], 1); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        bare = np.where(_at(soft, here) < .05, bare+STEP, 0); going &= (run < length) & (bare < patience)
        step = np.where(going, np.minimum(STEP, np.maximum(length-run, 0)), 0); run = run+step
        path.append(here+d*(step/np.maximum(_at(pace, here), 1e-7))[:, None])
    path = np.stack(path, 1); s = np.linspace(0, 1, points)*run[:, None]/STEP; k = np.minimum(s.astype(int), path.shape[1]-2); rows = np.arange(len(path))[:, None]
    return path[rows, k]*(1-(s-k))[..., None]+path[rows, k+1]*(s-k)[..., None], run


def raise_(p, pixels, run, stand):
    """(S, P, 3): traced pixels lifted off the skin, the root on it."""
    s, n = pixels.shape[:2]; flat = pixels.reshape(-1, 2); q = _at(p.point, flat).reshape(s, n, 3); up = _at(p.normal, flat).reshape(s, n, 3); up /= np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-9)
    t = np.linspace(0, 1, n); lift = run[:, None]*stand[:, None]*4*t*(1-.62*t)/1.38       # 1 halfway along; leaves the skin at about 18 degrees
    lift[:, 1:] = np.maximum(lift[:, 1:], 4e-5); return q+up*lift[..., None]


def taper(run, points, width=WIDTH):
    t = np.linspace(0, 1, points); return np.repeat((width*np.interp(t, [0, .5, 1], [1, .95, .25]))[None], len(run), 0)


def brow(p, cover, vertices, triangles, side, *, colour=None, seed=0, rounds=4, trust=1., detail=1., spread=1.5, stray=STRAY, most=MOST, amount=1.):
    """(strands, report) of one eyebrow. cover: (H, W) share of the patch pixels hidden by brow hair; colour: (H, W, 3) linear hair colour.
    vertices: the head as the photo shows it, with its pose and expression (full_captured of a reconstruction); the strands then follow it to any other pose.
    amount: share of the coverage to make from hair; under 1 where the coverage also holds the hairs' shadows, which a renderer casts again."""
    rng = np.random.default_rng(seed); cover = np.clip(cover, 0, 1)*p.skin; pixel = 1/p.scale**2*1e6           # mm2 of a pixel seen from the front
    if cover.sum()*pixel < 4:
        return None, dict(status='no eyebrow in the photo', area_mm2=round(float(cover.sum()*pixel), 1))
    along, across = place(p, cover, side); field, share = flow(p, cover, usual(p, along, across, side), trust=trust, detail=detail, spread=spread)
    size = p.size; goal = _blur(cover, .35e-3*p.scale); roots = np.where(_blur(cover, .5e-3*p.scale) > .04, goal, 0); many = 1500
    draw = lambda q, w: coverage(p.project, q, w, size, scale=p.scale)

    def grow(n, chance, rng):
        cell = rng.choice(chance.size, n, p=(chance/chance.sum()).ravel()); start = np.column_stack([cell % size[0], cell//size[0]])+rng.random((n, 2))
        length = np.interp(_at(along, start), ALONG, LENGTH)*1e-3*np.exp(rng.normal(0, .2, n)); px, run = trace(p, field, cover, start, length, rng, stray=stray); keep = run > 1.2e-3
        return start[keep], px[keep], run[keep], raise_(p, px[keep], run[keep], STAND*np.exp(rng.normal(0, .35, keep.sum())))
    for _ in range(rounds):
        start, px, run, q = grow(many, roots, rng); have = _blur(draw(q, taper(run, POINTS)), .35e-3*p.scale); have *= goal.sum()/max(have.sum(), 1e-9)
        need = _at(np.clip((goal+.02)/(have+.02), .2, 5), px.reshape(-1, 2)).reshape(len(px), -1).mean(1); m = np.zeros(cover.shape); n = m.copy(); ij = tuple(np.clip(start.astype(int), 0, np.array(size)-1).T[::-1])
        np.add.at(m, ij, need); np.add.at(n, ij, 1.); s = .7e-3*p.scale; roots = roots*np.where(_blur(n, s) > 1e-6, _blur(m, s)/np.maximum(_blur(n, s), 1e-6), 1)
    start, px, run, q = grow(3*most, roots, rng); width = WIDTH; cover = cover*amount; want = float(cover.sum()); drawn_by = lambda rows, w: float(draw(q[rows], taper(run[rows], POINTS, w)).sum())
    low, high = 1, min(most, len(q))
    if drawn_by(np.arange(high), width) < want:           # even all hairs leave it too thin: thicker ones, within reason
        width *= min(want/max(drawn_by(np.arange(high), width), 1e-9), 1.5); low = high
    while high-low > 20:
        mid = (low+high)//2; low, high = (mid, high) if drawn_by(np.arange(mid), width) < want else (low, mid)
    used = choose(p, px, q, taper(run, POINTS, width), cover, high, draw); start, px, run, q = start[used], px[used], run[used], q[used]; at = np.clip(start.astype(int), 0, np.array(size)-1); ij = (at[:, 1], at[:, 0])
    tone = np.broadcast_to((.03, .02, .012), (len(q), 3)) if colour is None else _at(colour, px[:, POINTS//2]); tone = np.clip(tone*np.exp(rng.normal(0, .15, (len(q), 1))), 0, 1)
    out = strands.attach(q, vertices, p.corners[ij], p.weights[ij], width=taper(run, POINTS, width), colour=tone); q, deep = clear(q, vertices, triangles)
    out.local = strands.attach(q, vertices, out.corners, out.weights).local; drawn = _blur(draw(q, out.width), .35e-3*p.scale)
    return out, dict(status='grown', hairs=len(out), width_um=round(width*1e6, 1), area_mm2=round(want*pixel, 1), coverage_fitted_to=round(overlap(drawn, goal), 3),
                     direction_from_photo=round(float((share*cover).sum()/cover.sum()), 2), pushed_out=deep)


def choose(p, px, q, width, cover, n, draw, *, rounds=14, detail=.2e-3):
    """Row numbers of about n hairs that together explain the photo's coverage best. In every round, hairs that lie where there is too much
    hair make room for others that lie where some is missing."""
    goal = _blur(cover, detail*p.scale); used = np.arange(len(q)) < n; best, found = -1., used.copy(); n = min(n, len(q))
    if n == len(q):
        return np.arange(n)
    for k in range(rounds):
        have = _blur(draw(q[used], width[used]), detail*p.scale); fit = overlap(have, goal)
        if fit > best:
            best, found = fit, used.copy()
        score = _at(goal-have, px.reshape(-1, 2)).reshape(len(px), -1).mean(1); swap = max(int(n*.22*(1-k/rounds)), 1); more = 1 if have.sum() < goal.sum() else -1; extra = int(.02*n)*more
        inside, outside = np.flatnonzero(used), np.flatnonzero(~used); used[inside[np.argsort(score[inside])[:max(swap-min(extra, 0), 0)]]] = False
        used[outside[np.argsort(-score[outside])[:swap+max(extra, 0)]]] = True
    return np.flatnonzero(found)


def clear(q, vertices, triangles, least=3e-5, reach=.06):
    """(points, share that was moved): no point but the root is lower than `least` above the skin. reach: how far from the middle
    of the roots skin is looked at; it must cover every hair, or far ones are thrown to the edge of what was looked at."""
    near = triangles[np.linalg.norm(vertices[triangles].mean(1)-q[:, 0].mean(0), axis=1) < reach]; moved = 0.
    for k in range(3):
        h = strands.height(q[:, 1:], vertices, near); low = h < least; moved = max(moved, float(low.mean()))
        if not low.any():
            break
        n = smooth_normals(vertices, near); from_tree = strands.MeshQuery(vertices, near).query(q[:, 1:][low]); face = near[from_tree[2]]; up = (n[face]*from_tree[3][..., None]).sum(1); up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
        part = q[:, 1:].copy(); part[low] += up*(least*1.5-h[low])[:, None]; q = np.concatenate([q[:, :1], part], 1)
    return q, round(moved, 4)


def overlap(a, b):
    """Soft intersection over union of two coverage maps."""
    return float(np.minimum(a, b).sum()/max(np.maximum(a, b).sum(), 1e-9))
