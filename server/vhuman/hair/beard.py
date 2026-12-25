"""Moustache and beard strands from the facial hair layer of a reconstruction.

The layer (reconstruction/facial_hair.py) says where the hair is and what colour it has, on the head's own UV layout, with the unseen
side already mirrored. Where it covers enough of the skin, strands are grown; stubble stays in the texture. Stubble is told apart from a
grown beard by how little of its area is dense, moustache and the rest each on their own (the limit is set on three faces). Length, lift and
direction come from general anatomy (our own round numbers): one photo shows none of them well.
"""
import numpy as np
from scipy.spatial import cKDTree

from . import strands
from .grow import clear, smooth_normals

POINTS = 8
WIDTH = 9e-5            # of a beard hair near its root
DENSE = (.2, .45)       # mean coverage within 3 mm: under the first it stays texture, over the second it is all strands
STUBBLE = (.5, .25)     # a part stays texture if under this share of its hairy area (mean coverage over .2) is denser than this coverage
AMOUNT = .8             # share of the layer's coverage made from hair
LONG = dict(moustache=8e-3, beard=6e-3)
MOST = 30000
TONES = 4               # hairs of a greying beard differ; one material each


def mouth(vertices, lips):
    """(height of the lip line, half width of the mouth). lips: (upper, lower) vertex numbers."""
    upper, lower = vertices[lips[0]], vertices[lips[1]]; mid = lambda p: p[np.abs(p[:, 0]) < .004]
    return float((mid(upper)[:, 1].min()+mid(lower)[:, 1].max())/2), float(np.abs(upper[:, 0]).max())


def lip_groups():
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); return tuple(np.flatnonzero(model.group(f'{n}_lip') & model.group('skin_exterior')) for n in ('upper', 'lower'))


def samples(vertices, triangles, many, rng):
    """(rows of triangles, weights) of points spread evenly over the triangles, and the m2 each stands for."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3)); area = np.linalg.norm(np.cross(b-a, c-a), axis=1)/2
    rows = rng.choice(len(triangles), many, p=area/area.sum()); u, v = rng.random((2, many)); u = np.sqrt(u)
    return rows, np.stack([1-u, u*(1-v), u*v], 1), float(area.sum()/many)


def grow(layer, vertices, triangles, uvs, lips, *, top=None, seed=0, amount=AMOUNT, many=250000):
    """(strands or None, weight per vertex of the layer the strands replace, report).

    layer: (H, W, 4) uint8 sRGB facial hair layer; triangles, uvs (T, 3, 2): face skin; vertices: the head as the photo shows it;
    top: nothing grows above this height (default: a little under the nose)."""
    from ..reconstruction.reference import srgb_to_linear
    rng = np.random.default_rng(seed); seam, half = mouth(vertices, lips); top = seam+.028 if top is None else top
    use = vertices[triangles][..., 1].max(1) < top; tri, uv = triangles[use], uvs[use]; h, w = layer.shape[:2]
    rows, bary, each = samples(vertices, tri, many, rng); root = (vertices[tri[rows]]*bary[..., None]).sum(1); at = (uv[rows]*bary[..., None]).sum(1)*[w, h]
    at = np.clip(at.astype(int), 0, [w-1, h-1]); texel = layer[at[:, 1], at[:, 0]].astype(float)/255; cover = texel[:, 3]
    tree = cKDTree(root); near = tree.query_ball_point(root[::20], 3e-3); local = np.array([cover[n].mean() for n in near])
    gate = np.clip((local-DENSE[0])/(DENSE[1]-DENSE[0]), 0, 1); gate = (gate*gate*(3-2*gate))[cKDTree(root[::20]).query(root)[1]]
    front = vertices[lips[0]][:, 2].max()-.03; over_lip = lambda p: (p[:, 1] > seam) & (np.abs(p[:, 0]) < half*1.5) & (p[:, 2] > front)
    upper = over_lip(root); density = local[cKDTree(root[::20]).query(root)[1]]
    for part in (upper, ~upper):
        hairy = density[part] > .2
        if hairy.any() and (density[part][hairy] > STUBBLE[0]).mean() < STUBBLE[1]:
            gate[part] = 0
    weight = np.zeros(len(vertices)); used = np.unique(tri); weight[used] = gate[tree.query(vertices[used])[1]]

    long = np.where(upper, LONG['moustache'], LONG['beard']); thin = WIDTH*.8
    per_m2 = -np.log(1-np.minimum(amount*cover, .85))/(long*thin)*gate; chance = per_m2*each
    if chance.sum() < 30:
        return None, weight*0, dict(status='only stubble or no beard: left in the texture', hairs=0)
    chance *= min(MOST/chance.sum(), 1); keep = np.flatnonzero(rng.random(many) < chance); n = len(keep)
    root, upper, texel = root[keep], upper[keep], texel[keep]; corners, bary = tri[rows[keep]], bary[keep]
    normals = smooth_normals(vertices, triangles); up = (normals[corners]*bary[..., None]).sum(1); up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)

    side = np.where(root[:, 0] < 0, -1., 1.); out = np.clip(np.abs(root[:, 0])/half, 0, 1); a = np.radians(65-40*out)
    wanted = np.where(upper[:, None], np.stack([side*np.cos(a), -np.sin(a), 0*a], 1), np.stack([side*.15, -np.ones(n), np.full(n, -.1)], 1))
    under = np.clip(-up[:, 1], 0, 1); wanted[:, 2] -= under                                  # under the chin, down means back
    along = wanted-(wanted*up).sum(1, keepdims=True)*up; along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    along += rng.normal(0, .18, (n, 3)); along /= np.linalg.norm(along, axis=1, keepdims=True)
    length = np.where(upper, LONG['moustache'], LONG['beard'])*np.exp(rng.normal(0, .2, n)); stand = np.radians(np.clip(rng.normal(28, 9, n), 8, 55))
    direction = along*np.cos(stand)[:, None]+up*np.sin(stand)[:, None]
    # a moustache ends at the lips, it does not fill the mouth
    tip = root+direction*length[:, None]; low = seam-.0015; over = upper & (np.abs(tip[:, 0]) < half) & (tip[:, 1] < low)
    length = np.where(over, length*np.clip((root[:, 1]-low)/np.maximum(root[:, 1]-tip[:, 1], 1e-9), .15, 1), length)
    t = np.linspace(0, 1, POINTS); points = root[:, None]+direction[:, None]*(length[:, None]*t)[..., None]
    points[..., 1] -= length[:, None]*.18*t**2                                              # weight bends the ends down
    points, deep = clear(points, vertices, triangles, reach=.2)          # a beard is wider than a brow
    # a hair still thrown far from its root had nowhere sound to go: leave it out
    sound = np.linalg.norm(points-points[:, :1], axis=-1).max(1) < 1.3*length
    points, corners, bary, texel, upper, n = points[sound], corners[sound], bary[sound], texel[sound], upper[sound], int(sound.sum())
    width = np.repeat((WIDTH*np.interp(t, [0, .5, 1], [1, .9, .25]))[None], n, 0)
    colour = srgb_to_linear(texel[:, :3])
    s = strands.attach(points, vertices, corners, bary, width=width, colour=colour, observed=True, kind='beard')
    return s, weight, dict(status='grown', hairs=n, moustache=int(upper.sum()), pushed_out=deep, shape='guessed from anatomy, not observed')


def tones(s, count=TONES):
    """[strands] split by brightness, so that each part can carry one colour."""
    y = s.colour@[.2126, .7152, .0722]; return [s.take(rows) for rows in np.array_split(np.argsort(y), count) if len(rows)]
