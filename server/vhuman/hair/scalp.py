"""Scalp strands from one portrait: grown from the fitted head's skin inside the hair shape of a mesh of the same photo.

Inputs: the pipeline's candidate folder (fitted GNM head and camera, learnt hair layer, portrait). `grow` makes the cut-out
of the person (BiRefNet, CPU) and Pixal3D's mesh of it (GPU, waits for the lock) unless they are given, and keeps both for
the next run; making the cut-out needs torchvision (tmp/vhuman-rocm-venv). Steps: place the mesh by the depth of the bare face; decide which of its surface is hair;
fill that shape inwards towards the skin; estimate the hair length from it; grow strands away from the crown and down.

Loose hair only. Updos, ponytails, braids and curls are not modelled, and the direction is a rule, not read from the photo.

    python -m server.vhuman.hair.scalp fit                      # length model from the installed MetaHuman grooms (local)
    python -m server.vhuman.hair.scalp grow CANDIDATE -o strands.npz          # inputs kept in strands.work/
    #   when it makes them: LD_LIBRARY_PATH=$(tmp/vhuman-rocm-venv/bin/python -m server.vhuman.rocm_runtime), same python
    python -m server.vhuman.hair.scalp grow CANDIDATE MESH.glb CUTOUT.png -o strands.npz
"""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..body import hair_shell as hs
from ..metahuman.register import OUT_DIR, load_gnm
from ..reconstruction.reference import Camera
from . import strands

V = .003                # voxel size, metres
STEP = .004             # growth step
THICK = .04             # how far the hair shape is filled inwards from its surface
POINTS = 24             # per strand
LENGTH_RANGE = (.01, .40)
FEATURES = ('h50', 'h90', 'drop')
# Fitted on MetaHuman grooms, so it stays with the other local model files and out of the repository.
LENGTH_MODEL = OUT_DIR/'hair_length.json'

unit = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def surface_samples(vertices, triangles, many=300000):
    """(points, normals) spread evenly over a mesh."""
    t = vertices[triangles]; n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); area = np.linalg.norm(n, axis=1); n = unit(n)
    rng = np.random.default_rng(1); i = rng.choice(len(triangles), many, p=area/area.sum()); b = rng.random((many, 2)); f = b.sum(1) > 1; b[f] = 1-b[f]
    return (t[i]*np.c_[1-b.sum(1), b][..., None]).sum(1), n[i]


class Head:
    """Voxels around a head: distance to the skin, which are inside it, and the nearest skin normal."""

    def __init__(self, vertices, triangles, low, high):
        self.low, self.shape = low, np.ceil((high-low)/V).astype(int)+1
        self.q, self.n = surface_samples(vertices, triangles); tree = cKDTree(self.q)
        centres = self.centres(); d, i = tree.query(centres, workers=2); inside = ((centres-self.q[i])*self.n[i]).sum(1) < 0
        self.out = d.reshape(self.shape); self.inside = (inside & (d < .05)).reshape(self.shape); self.normal = self.n[i].reshape(*self.shape, 3)

    def centres(self):
        return self.low+np.indices(self.shape).reshape(3, -1).T*V

    def at(self, p):
        return tuple(np.clip(np.rint((p-self.low)/V).astype(int), 0, self.shape-1).T)


def _radial(p, centre):
    """Direction bin and distance: rays from the skull centre above it, level rays from the upright axis below it."""
    u = p-centre; below = u[..., 1] < 0; y = u[..., 1].copy(); u = u.copy(); u[..., 1] = np.where(below, 0, u[..., 1])
    r = np.linalg.norm(u, axis=-1)
    azimuth = np.arctan2(u[..., 0], u[..., 2]); elevation = np.where(below, y/.1, np.arcsin(np.clip(u[..., 1]/np.maximum(r, 1e-9), -1, 1)))
    a = ((azimuth+np.pi)/(2*np.pi)*100).astype(int) % 100; e = np.clip(((elevation+3.)/.06).astype(int), 0, 79)
    return a, e, r


def filled(head, surface, centre):
    """The voxels of the hair: from the outer surface points inwards, without the head itself."""
    a, e, r = _radial(surface, centre); order = np.argsort(r); outer = np.zeros((80, 100)); outer[e[order], a[order]] = r[order]
    count = np.zeros((80, 100)); np.add.at(count, (e, a), 1)
    # Towards the crown the direction bins get narrow and nearly empty: pool them around the axis.
    for row in range(80):
        elevation = (row+.5)*.06-3.
        k = int(min(99, round(1/max(np.cos(min(max(elevation, 0), np.pi/2)), .01))))
        if k > 1:
            outer[row] = nd.maximum_filter1d(outer[row], k, mode='wrap'); count[row] = nd.uniform_filter1d(count[row], k, mode='wrap')*k
    outer[count < 4] = 0
    closed = nd.grey_closing(np.pad(outer, 2, mode='wrap'), size=(3, 3))[2:-2, 2:-2]
    a, e, r = _radial(head.centres(), centre); o = closed[e, a]
    # A mesh's surface can lie a few mm inside the skull: where it shows hair, keep a thin layer over the skin.
    layer = (head.out.reshape(-1) <= .008) & (r <= o+.015)
    volume = (((r <= o+V) | layer) & (r >= o-THICK) & (o > 0)).reshape(head.shape)
    return volume & ~head.inside


TOP_REACH = .022                # how far above the skin the top of combed hair may reach (m); chosen by eye
PART_AT = .03                   # the parting: metres from the middle of the head to the parted side
BRIDGE = .025                   # this close to the parting the top hair lifts and runs back, so no notch opens (m); by eye
NAPE = -.028                    # lower end of the usual scalp area, metres above ear level (`hair_shell.usual_hair`)
PARTS = dict(left=1., right=-1.)    # the person's own left and right; the head faces +z, so their left is +x


def on_top(normals):
    """0 on the sides and back of the head, 1 on top, from the skin normal."""
    t = np.clip((normals[:, 1]-.4)/.35, 0, 1)
    return t*t*(3-2*t)


def combed(points, normals, side, middle, ragged=0.):
    """Direction along the skin of parted hair: the top lies away from the parting and back, the rest is combed down and back."""
    # the parting is on top of the head: it ends where the skin turns to face backwards, or it splits the crown all the way down
    top = (on_top(normals)*np.clip((normals[:, 2]+.45)/.3, 0, 1))[:, None]; beyond = (side*(points[:, 0]-middle)+ragged > PART_AT)[:, None]
    over = np.where(beyond, [.6*side, -.7, -.4], [-side, 0., -.6])
    flow = unit(over)*top+unit(np.array([0., -.6, -.8]))*(1-top)
    near = np.clip(1-np.abs(side*(points[:, 0]-middle)-PART_AT)/BRIDGE, 0, 1)[:, None]*top
    flow = unit(flow*(1-near)+near*np.array([0., 1., -.8]))
    return unit(flow-normals*(flow*normals).sum(1, keepdims=True))


def nape_taper(up):
    """(share of roots, share of length) near the lower edge of the scalp; `up` in metres above ear level."""
    return np.clip((up-NAPE)/.02, .08, 1.), np.clip((up-NAPE)/.035, .3, 1.)


def grow(head, volume, roots, normals, crown, length, rng, *, part=None):
    """(S, POINTS, 3): all strands step together, away from the crown and down, each keeping its own depth in the hair shape.

    A strand ends at `length` metres (one value, or one per root) or where it leaves the shape.
    part: 'left' or 'right' combs the hair from a parting on that side instead."""
    far = nd.distance_transform_edt(volume | head.inside)*V          # to the outer boundary
    pull = np.stack(np.gradient(nd.gaussian_filter(volume.astype(float), 1.5), V), -1)
    middle = np.median(head.q[:, 0]) if part else 0.
    # an uneven parting: strands of both sides cross the line and cover it
    ragged = np.random.default_rng(6).normal(0, .003, len(roots)) if part else 0.
    depth = rng.uniform(.05, .6 if part else 1., len(roots)); p = roots.copy()
    lift = on_top(normals) if part else 0.                       # combed hair stands higher on top
    depth = depth+.4*lift
    # combed hair leaves the skin lying nearly flat; hanging hair leaves it along the normal
    d = unit((.25+.25*np.reshape(lift, (-1, 1)))*normals+.75*combed(roots, normals, PARTS[part], middle, ragged)) if part else normals.copy(); alive = np.ones(len(p), bool); out = [p.copy()]
    for k in range(int(.45/STEP)):
        at = head.at(p); n = head.normal[at]
        away = p-crown; flow = combed(p, n, PARTS[part], middle, ragged) if part else unit(away-n*(away*n).sum(1, keepdims=True))+np.array([0, -1.2, 0])
        flow = unit(flow-n*np.minimum((flow*n).sum(1, keepdims=True), 0)*(head.out[at] < .012)[:, None])
        near = head.out[at]; relative = near/np.maximum(near+far[at], V)
        steer = n*(np.clip(depth-relative, -1, 1)*1.2)[:, None]
        d = unit(.45*d+.55*unit(flow+steer)); q = p+d*STEP
        at = head.at(q); lost = ~volume[at]
        q[lost] += unit(pull[at][lost])*STEP*.8
        at = head.at(q); low = head.inside[at] | (head.out[at] < .0015)
        q[low] += head.normal[at][low]*np.maximum(.0015-np.where(head.inside[at], -head.out[at], head.out[at])[low], 0)[:, None]
        step = q-p; q = p+unit(step)*STEP; d = unit(step)
        alive &= volume[head.at(q)] | (head.out[head.at(q)] < .006)
        alive &= (k+1)*STEP <= length
        p = np.where(alive[:, None], q, p); out.append(p.copy())
        if not alive.any():
            break
    path = np.stack(out, 1); count = path.shape[1]
    return strands.resample(path.reshape(-1, 3), np.arange(len(path))*count, np.full(len(path), count), POINTS)


def features(head, surface):
    """What the outer shape says about length: its height above the skin and how far below the top of the head it hangs."""
    h = head.out[head.at(surface)]
    return dict(h50=float(np.percentile(h, 50)), h90=float(np.percentile(h, 90)),
                drop=float(max(0, head.q[:, 1].max()-np.percentile(surface[:, 1], 2))))


def _row(f):
    return [1.]+[float(np.log(max(f[k], .002))) for k in FEATURES]


def fit_length(rows):
    """Coefficients of log length on the log features; rows: dicts with the features and `length` in metres."""
    if len(rows) <= len(FEATURES):
        raise ValueError('too few styles to fit the length')
    c = np.linalg.lstsq(np.array([_row(r) for r in rows]), np.log([r['length'] for r in rows]), rcond=None)[0]
    return dict(features=list(FEATURES), coefficients=c.tolist(), styles=len(rows))


def estimate_length(f, model):
    if model['features'] != list(FEATURES):
        raise ValueError('the length model was fitted on other features; run `fit` again')
    return float(np.clip(np.exp(np.dot(model['coefficients'], _row(f))), *LENGTH_RANGE))


def hair_points(placed, faces, points, colours, camera, hair_mask, person_mask):
    """Which surface points of the mesh are hair: seen ones take the photo's mask, hidden ones follow colour and neighbours."""
    size = np.array(hair_mask.shape[::-1])
    xy, z = camera.project(points); ij = np.clip(np.rint(xy).astype(int), 0, size-1)
    mxy, mz = camera.project(placed); front = hs.depth_layers(np.column_stack([mxy, mz]), faces, hair_mask.shape)[0]
    seen = z < np.nan_to_num(front, nan=np.inf)[ij[:, 1], ij[:, 0]]+.006
    label = hair_mask[ij[:, 1], ij[:, 0]]; use = seen & person_mask[ij[:, 1], ij[:, 0]]
    if not (use & label).any():
        raise ValueError('the photo shows no hair on the mesh')
    import cv2
    lab = cv2.cvtColor(colours[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(float)
    feat = np.c_[lab*[.6, 1., 1.], points*80.]            # colour, and a little position
    train = np.flatnonzero(use); train = np.random.default_rng(4).choice(train, min(len(train), 60000), replace=False)
    _, nn = cKDTree(feat[train]).query(feat, k=15, workers=4)
    hair = label[train][nn].mean(1) > .5; hair[use] = label[use]
    # Hidden hair does not hang lower than the hair in the photo (true for loose hair seen from the front).
    return hair & (use | (points[:, 1] > np.percentile(points[use & label, 1], 1)-.02))


def head_frame(vertices):
    """Ears-and-eyes axes of a head in GNM vertex order."""
    g = load_gnm()['groups']; finite = np.isfinite(vertices).all(1); ear = g['ears'] & finite; middle = np.median(vertices[ear, 0])
    near = (g['left_orbital_region'] | g['right_orbital_region']) & finite
    return hs.Frame.from_landmarks(vertices[ear & (vertices[:, 0] > middle)].mean(0), vertices[ear & (vertices[:, 0] <= middle)].mean(0), vertices[near].mean(0))


def _visible(vertices, triangles, camera, points, shape):
    xy, z = camera.project(vertices); head = np.column_stack([xy, z]); head[~np.isfinite(head)] = 0
    front = hs.depth_layers(head, triangles, shape)[0]
    at, depth = camera.project(points); ij = np.clip(np.rint(at).astype(int), 0, np.array(shape[::-1])-1)
    return depth < np.nan_to_num(front, nan=np.inf)[ij[:, 1], ij[:, 0]]+.002


OVERHANG = .03                  # how far beyond the usual scalp area the photo may plant roots (m); see the research note
PART_LONGEST = .07              # combing from a parting is for short hair; longer is refused (m)


def joined(roots, near=.006, least=8):
    """Bool per root: False for the few that stand apart, which paint a dark spot on bare skin. A group is kept when it has
    `least` roots, or is the largest; roots are one group when closer than `near` (more when roots are sparse)."""
    tree = cKDTree(roots)
    near = max(near, 4*float(np.median(tree.query(roots, 2)[0][:, 1])))
    pairs = tree.query_pairs(near, output_type='ndarray')
    group = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(roots),)*2), directed=False)[1]
    size = np.bincount(group)
    return (size[group] >= least) | (group == size.argmax())


def root_area(head, volume, prior, shown, hair, ears):
    """(volume, bool per surface sample: may grow a root). Where the photo shows the scalp (`shown`) its hair mask (`hair`)
    decides, so the hairline is the photo's; elsewhere the usual scalp area does. A thin layer is added to the hair shape
    over hair the photo shows, where the mesh left none. Hair in the photo far from the usual area is hair hanging over
    the face, neck or shoulders, not growing there."""
    near_ear = cKDTree(ears).query(head.q)[0] < .006
    seen = shown & hair & ~near_ear
    if prior.any():
        seen &= cKDTree(head.q[prior]).query(head.q, distance_upper_bound=OVERHANG)[0] <= OVERHANG
    if seen.any():
        low = np.flatnonzero((head.out.reshape(-1) <= .006) & ~head.inside.reshape(-1))
        d, _ = cKDTree(head.q[seen]).query(head.centres()[low], distance_upper_bound=.007)
        volume = volume.copy(); volume.reshape(-1)[low[np.isfinite(d)]] = True
    return volume, np.where(shown, seen, prior) & volume[head.at(head.q+head.n*.006)]


def mirrored(local, shown, hair, within=.006):
    """(shown, hair) where skin the photo does not show takes what it shows on the other side of the head (a symmetric
    hairline is assumed). local: points in the head's axes, x from side to side."""
    d, i = cKDTree(local).query(local*[-1, 1, 1])
    take = ~shown & shown[i] & (d < within)
    return shown | take, np.where(take, hair[i], hair)


def from_shape(vertices, triangles, frame, surface, *, model=None, length=None, count=6000, part=None, side_length=None, photo=None):
    """Strands inside the shape whose outer hair surface points are `surface`. Give `length` in metres or a length `model`.

    vertices: (N, 3), NaN where not skin. photo: a function (points, normals) -> (bool shown, bool hair) per point, for
    roots along the photo's hairline. Returns (strands (count, POINTS, 3), report)."""
    if length is None and model is None:
        raise ValueError('give a hair length or a length model')
    skin = vertices[np.unique(triangles)]; centre = skin.mean(0)
    low = np.minimum(surface.min(0), centre-.14)-.02; high = np.maximum(surface.max(0), centre+.14)+.02
    head = Head(vertices, triangles, low, high)
    surface = surface[head.out[head.at(surface)] < .08]                  # stray surface far from the head
    volume = filled(head, surface, frame.centre)
    estimated = length is None
    if estimated:
        length = estimate_length(features(head, surface[::max(1, len(surface)//40000)]), model)
    if part and max(length, side_length or 0) > PART_LONGEST:
        raise ValueError(f'a parting is for short hair (up to {PART_LONGEST*100:g} cm); this is '
                         f'{max(length, side_length or 0)*100:.1f} cm{" (estimated)" if estimated else ""}: drop --part')
    crown = np.array([centre[0], head.q[:, 1].max(), centre[2]-.03])
    prior = hs.usual_hair((head.q-frame.ears)@frame.level.T) > .5
    if photo is None:
        allowed = prior & volume[head.at(head.q+head.n*.006)]
    else:
        g = load_gnm()['groups']['ears']; ears = vertices[g & np.isfinite(vertices).all(1)]
        seen = mirrored((head.q-frame.ears)@frame.level.T, *photo(head.q, head.n))
        volume, allowed = root_area(head, volume, prior, *seen, ears)
        on_ear = cKDTree(ears).query(head.q)[0] < .006      # also where the photo does not show the ear
        allowed = allowed & ~on_ear
        if part:    # the mesh can end below the photo's hair outline: over the top, the shape may reach up to it
            above = np.flatnonzero((head.out.reshape(-1) <= TOP_REACH) & ~head.inside.reshape(-1) & (head.normal.reshape(-1, 3)[:, 1] > .6))
            volume.reshape(-1)[above[photo(head.centres()[above], head.normal.reshape(-1, 3)[above])[1]]] = True
    nape = np.zeros(len(head.q), bool)
    if part and side_length is not None and photo is not None:
        # Short hair: neither the photo nor the mesh shows the back of the neck, so it is guessed: the usual scalp area,
        # thinning and getting shorter towards its lower edge.
        behind = (((head.q-frame.ears)@frame.level.T)[:, 2] < -.02) | (head.n[:, 2] < -.15)     # the mesh can sink into the crown too
        nape = prior & ~seen[0] & behind & ~allowed & ~on_ear
        low = np.flatnonzero((head.out.reshape(-1) <= .006) & ~head.inside.reshape(-1))
        d, _ = cKDTree(head.q[nape]).query(head.centres()[low], distance_upper_bound=.007) if nape.any() else (np.full(len(low), np.inf), None)
        volume.reshape(-1)[low[np.isfinite(d)]] = True
        allowed = allowed | nape
    under = np.flatnonzero(allowed)
    if not len(under):
        raise ValueError('no scalp lies under the hair shape')
    often = np.ones(len(under))
    if part:        # short sides: sideburns (side-facing skin in front of and level with the ears) get more roots to read as hair
        local = (head.q[under]-frame.ears)@frame.level.T
        often[(np.abs(head.n[under, 0]) > .6) & (local[:, 2] > 0) & (local[:, 1] < .03)] = 2.5
    ups = ((head.q[under]-frame.ears)@frame.level.T)[:, 1]
    if part:
        often[nape[under]] *= nape_taper(ups[nape[under]])[0]
    pick = np.random.default_rng(3).choice(under, count, p=often/often.sum())
    pick = pick[joined(head.q[pick])]
    top = on_top(head.n[pick]); short = length if side_length is None else side_length
    lengths = short+(length-short)*top
    if part:
        lengths = np.where(nape[pick], short*nape_taper(((head.q[pick]-frame.ears)@frame.level.T)[:, 1])[1], lengths)
    made = grow(head, volume, head.q[pick], head.n[pick], crown, lengths, np.random.default_rng(5), part=part)
    return made, dict(length_m=round(float(length), 4), length_estimated=estimated, strands=len(pick),
                      side_length_m=None if side_length is None else round(float(side_length), 4), part=part)


def mesh_points(glb, placed, faces, many=600000):
    """Surface samples of the placed mesh and their base colour from its GLB."""
    from PIL import Image
    from ..body.garments import _source_parts
    parts = list(_source_parts(Path(glb))); offsets = np.cumsum([0]+[len(p[0]) for p in parts])
    ends = np.cumsum([0]+[len(p[3]) for p in parts]); rng = np.random.default_rng(2)
    areas = [np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1) for t in (placed[faces[a:b]] for a, b in zip(ends, ends[1:]))]
    total = sum(a.sum() for a in areas); points, colours = [], []
    for (_, _, uv, f, material, images), offset, area in zip(parts, offsets, areas):
        texture = np.asarray(Image.open(io.BytesIO(images[material['pbrMetallicRoughness']['baseColorTexture']['index']])).convert('RGB'))
        n = int(many*area.sum()/total); i = rng.choice(len(f), n, p=area/area.sum()); b = rng.random((n, 2)); flip = b.sum(1) > 1; b[flip] = 1-b[flip]
        w = np.c_[1-b.sum(1), b][..., None]; points.append((placed[f[i]+offset]*w).sum(1)); t = (uv[f[i]]*w).sum(1)
        x = np.clip((t[:, 0] % 1*texture.shape[1]).astype(int), 0, texture.shape[1]-1); y = np.clip((t[:, 1] % 1*texture.shape[0]).astype(int), 0, texture.shape[0]-1)
        colours.append(texture[y, x])
    return np.concatenate(points), np.concatenate(colours)


def from_photo(vertices, triangles, camera, glb, cutout, hair_mask, face_mask, **kw):
    """Scalp strands bound to the head (`strands.Strands`) and a report.

    cutout: (H, W, 4) uint8 photo with the person in alpha; hair_mask, face_mask: (H, W) bool of the same photo."""
    from ..body.garment_fit import in_picture
    from ..body.garments import _source_parts
    parts = list(_source_parts(Path(glb))); start = np.cumsum([0]+[len(p[0]) for p in parts])
    own = in_picture(np.concatenate([p[0] for p in parts]), cutout); faces = np.concatenate([p[3]+o for p, o in zip(parts, start)])
    xy, z = camera.project(vertices); head = np.column_stack([xy, z]); head[~np.isfinite(head)] = 0
    face = face_mask & np.isfinite(hs.depth_layers(head, triangles, hair_mask.shape)[0])
    rows = np.flatnonzero(face.any(1))
    if not len(rows):
        raise ValueError('no bare face to place the mesh on')
    face[int(rows[0]+.6*(rows[-1]-rows[0])):] = False                    # the upper face moves least

    def unproject(at, depth):
        q = np.column_stack([(at[:, 0]-camera.cx)/camera.focal*depth, -(at[:, 1]-camera.cy)/camera.focal*depth, -depth])
        return q@camera.rotation+camera.origin
    unproject.focal = camera.focal
    placed, fit = hs.place(own, faces, head, triangles, face, unproject)
    points, colours = mesh_points(glb, placed, faces)
    hair = hair_points(placed, faces, points, colours, camera, hair_mask, cutout[..., 3] > 127)
    def photo(at, normals):
        toward = camera.origin-at; toward = toward/np.linalg.norm(toward, axis=1, keepdims=True)
        shown = ((normals*toward).sum(1) > .25) & _visible(vertices, triangles, camera, at, hair_mask.shape)
        ij = np.clip(np.rint(camera.project(at)[0]).astype(int), 0, np.array(hair_mask.shape[::-1])-1)
        return shown, hair_mask[ij[:, 1], ij[:, 0]]

    made, report = from_shape(vertices, triangles, head_frame(vertices), points[hair], photo=photo, **kw)
    bound = strands.bind(made, np.nan_to_num(vertices), triangles, kind='scalp',
                         observed=_visible(vertices, triangles, camera, made[:, 0], hair_mask.shape))
    return bound, dict(report, face_depth_error_m=fit['face_depth_error_m'], hair_share_of_mesh=round(float(hair.mean()), 3))


def load_candidate(folder):
    """(vertices with NaN off the skin, skin triangles, camera, hair mask, face mask) of a reconstruction's candidate folder."""
    from PIL import Image
    folder = Path(folder); z = np.load(folder/'geometry.npz'); v = z['full_captured'][0].astype(float)
    names = [str(x) for x in z['component_names']]; triangles = z['full_triangles'][z['full_component_ids'] == names.index('skin')]
    used = np.zeros(len(v), bool); used[triangles] = True; v = np.where(used[:, None], v, np.nan)
    cam = json.loads((folder/'manifest.json').read_text())['geometry']['fitted_cameras'][0]
    camera = Camera(cam['focal'], cam['cx'], cam['cy'], np.array(cam['origin']), np.array(cam['rotation']))
    layer = np.asarray(Image.open(folder/'learned_hair_0.png').convert('RGB'))/255.
    silhouette = np.asarray(Image.open(folder/'parsing_0_silhouette.png').convert('L'))/255.
    # The layer's green is scalp hair and its red facial hair.
    return v, triangles, camera, layer[..., 1] > .5, (silhouette > .9) & (layer[..., 0] < .1) & (layer[..., 1] < .1)


def groom_row(style, most=6000):
    """Length-model row of one installed MetaHuman style: the features of the shape its strands fill."""
    from . import groom_asset, transfer
    g = groom_asset.load(style); rows = np.flatnonzero(~g.guide & (g.count > 1))
    if len(rows) > most:
        rows = np.sort(np.random.default_rng(0).choice(rows, most, replace=False))
    g = g.subset(rows); v, triangles = transfer.gnm_on(g.head); p = strands.resample(g.points, g.start, g.count, 48)
    triangles = triangles[np.isfinite(v[triangles]).all((1, 2))]; centre = v[np.unique(triangles)].mean(0)
    low = np.minimum(p.reshape(-1, 3).min(0), centre-.14)-.02; high = np.maximum(p.reshape(-1, 3).max(0), centre+.14)+.02
    head = Head(v, triangles, low, high)
    fine = strands.resample(p.reshape(-1, 3), np.arange(len(p))*48, np.full(len(p), 48), 96)
    volume = np.zeros(head.shape, bool); volume[head.at(fine.reshape(-1, 3))] = True
    volume = nd.binary_closing(np.pad(volume, 4), iterations=3)[4:-4, 4:-4, 4:-4]
    volume = nd.binary_fill_holes(volume | head.inside) & ~head.inside
    edge = volume & ~nd.binary_erosion(volume) & (head.out > .001)
    return dict(features(head, head.low+np.argwhere(edge)*V), length=float(np.median(strands.lengths(p))))


def matte(portrait, out):
    """The portrait with BiRefNet's person mask as alpha."""
    if importlib.util.find_spec('torchvision') is None:
        raise SystemExit('making the cut-out needs torchvision: run with tmp/vhuman-rocm-venv/bin/python, or give MESH and CUTOUT')
    from PIL import Image
    from ..gpu import MODELS_ROOT
    from ..reconstruction.mv_qwen import _foreground_alpha
    image = Image.open(portrait).convert('RGB')
    alpha = _foreground_alpha(image, f'{MODELS_ROOT}/BiRefNet')
    Image.fromarray(np.dstack([np.asarray(image), np.uint8(alpha*255+.5)])).save(out, format='PNG')


def pixal3d_mesh(cutout, out):
    """Pixal3D's mesh of the cut-out. Holds both GPU locks, so it waits for other GPU jobs."""
    import fcntl
    from .. import baseline, gpu
    from ..skin_estimator.guard import QWEN_LOCK
    QWEN_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with QWEN_LOCK.open('a+') as lock:
        print('waiting for the GPU, then running Pixal3D (some minutes)', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        with gpu.device_session(gpu.PIXAL3D_MIN_FREE_MIB):
            baseline.run_pixal3d(Path(cutout), Path(out), Path(out).parent/'pixal3d', 'preview')


def _made(source, out, make):
    """`out`, made from `source` if it is not there yet; a broken run leaves no `out` behind."""
    if out.is_file():
        return out
    partial = out.with_name('partial-'+out.name)
    partial.unlink(missing_ok=True)
    make(source, partial)
    if not partial.is_file():
        raise RuntimeError(f'nothing was written for {out}')
    partial.replace(out)
    return out


def inputs(candidate, work, mesh=None, cutout=None, *, matte=matte, reconstruct=pixal3d_mesh):
    """(mesh, cutout) paths; what is not given is made in `work`, named by the hash of what it was made from."""
    if mesh is not None and cutout is None:
        raise ValueError('a mesh needs the cut-out it was made from')
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    name = lambda kind, source, suffix: work/f'{kind}-{hashlib.sha256(Path(source).read_bytes()).hexdigest()[:12]}{suffix}'
    if cutout is None:
        portrait = Path(candidate)/'portrait.png'
        cutout = _made(portrait, name('cutout', portrait, '.png'), matte)
    if mesh is None:
        mesh = _made(cutout, name('mesh', cutout, '.glb'), reconstruct)
    return Path(mesh), Path(cutout)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    fit = sub.add_parser('fit'); fit.add_argument('-o', '--out', type=Path, default=LENGTH_MODEL)
    run = sub.add_parser('grow'); run.add_argument('candidate', type=Path); run.add_argument('mesh', type=Path, nargs='?'); run.add_argument('cutout', type=Path, nargs='?')
    run.add_argument('--work', type=Path, help='where the cut-out and mesh are kept; default: next to the output')
    run.add_argument('-o', '--out', type=Path, required=True); run.add_argument('--length', type=float, help='metres; otherwise estimated')
    run.add_argument('--side-length', type=float, help='metres at the sides and back; --length is then the top')
    run.add_argument('--part', choices=sorted(PARTS), help='comb from a parting on the person\'s own left or right')
    run.add_argument('--model', type=Path, default=LENGTH_MODEL)
    args = ap.parse_args(argv)
    if args.command == 'fit':
        from . import groom_asset
        rows = []
        for style in groom_asset.styles('Hair'):
            try:
                rows.append(groom_row(style))
            except Exception as error:     # some installed styles cannot be read
                print(f'skipped {style}: {type(error).__name__}: {error}', flush=True)
                continue
            print(style, flush=True)
        args.out.write_text(json.dumps(fit_length(rows), indent=1))
        print(f'{args.out}: {len(rows)} styles')
        return
    from PIL import Image
    if args.length is None and not args.model.is_file():
        raise SystemExit(f'{args.model} is missing: run `python -m server.vhuman.hair.scalp fit`, or give --length')
    if args.mesh and not args.cutout:
        ap.error('a mesh needs the cut-out it was made from')
    v, triangles, camera, hair_mask, face_mask = load_candidate(args.candidate)
    mesh, cutout_path = inputs(args.candidate, args.work or args.out.with_suffix('.work'), args.mesh, args.cutout)
    cutout = np.asarray(Image.open(cutout_path).convert('RGBA'))
    model = None if args.length else json.loads(args.model.read_text())
    bound, report = from_photo(v, triangles, camera, mesh, cutout, hair_mask, face_mask, model=model, length=args.length,
                               part=args.part, side_length=args.side_length)
    bound.save(args.out)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
