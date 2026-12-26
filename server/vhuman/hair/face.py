"""Brow and lash strands of a finished reconstruction, written for the Cycles scene (reconstruction/offline_render).

    face_hair.npz           {brow_left, brow_right, lash, beard_N}_points (S, P, 3) metres, _width (S, P), _colour (3,) linear
    face_facial_hair.png    the facial hair layer without the parts that are now strands, so no hair is drawn twice

Brows come from the photo (only when the candidate has the learned hair coverage), moustache and beard from the facial hair layer
(their shape is guessed); lashes are guessed from anatomy.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import beard, lash, strands
from .grow import PHOTO_AMOUNT, brow, brow_only, patch

NAME, LAYER = 'face_hair.npz', 'face_facial_hair.png'


def rigid(source, target):
    """(R, t) with source @ R.T + t closest to target."""
    a, b = source-source.mean(0), target-target.mean(0); u, _, vt = np.linalg.svd(b.T@a)
    R = u@np.diag([1, 1, np.linalg.det(u@vt)])@vt
    return R, target.mean(0)-source.mean(0)@R.T


def _balls(z, neutral, triangles):
    names, ids, out = [str(x) for x in z['component_names']], z['full_component_ids'], []
    for k, name in enumerate(names):
        if name.endswith('_eye'):
            p = neutral[np.unique(triangles[ids == k])]; s = np.linalg.lstsq(np.c_[2*p, np.ones(len(p))], (p**2).sum(1), rcond=None)[0]
            out.append((s[:3], float(np.sqrt(s[3]+(s[:3]**2).sum()))))
    return out


def _brows(candidate, z, full, skin, exterior):
    """{side: Strands} grown from the photo, and the report."""
    from ..reconstruction import facial_hair as fh
    from ..reconstruction.reference import Camera, srgb_to_linear
    files = ('view_0.png', 'learned_colour_0.png', 'learned_hair_0.png', fh.NAME)
    if not all((candidate/f).is_file() for f in files):
        return {}, dict(status='no learned hair coverage in the candidate')
    camera = Camera.from_dict(json.loads((candidate/'manifest.json').read_text())['geometry']['fitted_cameras'][0])
    read = lambda f: np.asarray(Image.open(candidate/f).convert('RGB'), np.float32)/255
    photo, bare = srgb_to_linear(read('view_0.png')), srgb_to_linear(read('learned_colour_0.png'))
    facial, scalp, head = np.moveaxis(read('learned_hair_0.png'), -1, 0); colour, alpha = fh.matte(photo, bare, facial, fh.face_seen(facial, scalp, head))
    spread = lambda w: np.bincount(np.flatnonzero(exterior), w, len(full))
    lids = spread(fh.off_lids()); made, report = {}, {}
    for side, label, weight in zip((1, -1), ('left', 'right'), fh.brow_area()):
        area = spread(weight); centre = (full*area[:, None]).sum(0)/area.sum(); p = patch(camera, full, skin, centre, (.036, .021))
        mix = lambda w: (w[p.corners]*p.weights).sum(-1)
        cover = np.clip(p.cut(alpha), 0, 1)*np.clip(mix(area)*2, 0, 1)*mix(lids)*brow_only(np.clip(p.cut(facial), 0, 1), mix(area))
        s, report[label] = brow(p, cover, full, skin, side, colour=np.clip(p.cut(colour), 0, 1), amount=PHOTO_AMOUNT)
        if s is not None:
            made[label] = s
    return made, report


def _palette(candidate, full, skin):
    """(moustache, chin) colours (K, 3) of hair pixels around the mouth in the photo, its light taken out; None where there are too few."""
    from ..reconstruction import facial_hair as fh
    from ..reconstruction.reference import Camera, srgb_to_linear
    if not all((candidate/f).is_file() for f in ('view_0.png', 'learned_colour_0.png', 'learned_hair_0.png')):
        return None, None
    camera = Camera.from_dict(json.loads((candidate/'manifest.json').read_text())['geometry']['fitted_cameras'][0])
    read = lambda f: np.asarray(Image.open(candidate/f).convert('RGB'), np.float32)/255
    photo, bare = srgb_to_linear(read('view_0.png')), srgb_to_linear(read('learned_colour_0.png'))
    facial, scalp, head = np.moveaxis(read('learned_hair_0.png'), -1, 0); seen = fh.face_seen(facial, scalp, head); _, alpha = fh.matte(photo, bare, facial, seen)
    light, _ = fh.shading(np.float64(photo), np.float64(bare), np.clip(fh.blur(facial, 2.), 0, 1), sigma=max(facial.shape)*.012, skin_seen=seen)
    lips = beard.lip_groups(); seam, _ = beard.mouth(full, lips); is_lip = np.zeros(len(full)); is_lip[np.concatenate(lips)] = 1
    try:
        p = patch(camera, full, skin, full[np.concatenate(lips)].mean(0), (.06, .05), up=1.)
    except ValueError:
        return None, None
    hair = (p.cut(alpha) > .5) & ((is_lip[p.corners]*p.weights).sum(-1) < .01) & p.skin; flat = np.clip(p.cut(np.float32(photo/np.exp(light))), 0, 1)
    return tuple(flat[hair & part] if (hair & part).sum() >= 200 else None for part in (p.point[..., 1] > seam, p.point[..., 1] <= seam))


def _beard(candidate, z, full, skin, exterior):
    """(Strands or None, weight per head vertex of the layer they replace, report) from the facial hair layer."""
    from ..reconstruction import facial_hair as fh
    if not (candidate/fh.NAME).is_file():
        return None, None, dict(status='no facial hair layer in the candidate')
    layer = np.array(Image.open(candidate/fh.NAME).convert('RGBA')); triangles = z['full_triangles']; use = exterior[triangles].all(1)
    return beard.grow(layer, full, triangles[use], z['full_triangle_uvs'][use], beard.lip_groups(), palette=_palette(candidate, full, skin))


def _fade(candidate, out, z, exterior, grown, replaced=None):
    """The facial hair layer with the brow areas of the grown sides cleared, and what beard strands replace (weight per vertex)."""
    import cv2
    from ..reconstruction import facial_hair as fh
    layer = np.array(Image.open(candidate/fh.NAME).convert('RGBA')); h, w = layer.shape[:2]
    weight = np.zeros(len(exterior))
    for label, area in zip(('left', 'right'), fh.brow_area()):
        if label in grown:
            weight[exterior] = np.maximum(weight[exterior], np.clip(2*area, 0, 1))
    if replaced is not None:
        weight = np.maximum(weight, replaced)
    triangles, uv = z['full_triangles'], z['full_triangle_uvs']; corner = weight[triangles]; mask = np.zeros((h, w), np.float32)
    for k in np.flatnonzero(corner.max(1) > 0):
        cv2.fillConvexPoly(mask, np.round(uv[k]*[w, h]-.5).astype(np.int32), float(corner[k].mean()))
    mask = cv2.GaussianBlur(mask, (0, 0), w/1024)
    layer[..., 3] = np.round(layer[..., 3]*(1-np.clip(mask, 0, 1))).astype(np.uint8)
    Image.fromarray(layer).save(out/LAYER)


def _arrays(name, points, item):
    return {name+'_points': points.astype(np.float32), name+'_width': item.width.astype(np.float32), name+'_colour': np.median(item.colour, 0).astype(np.float32)}


def build(candidate, out, *, motion=None, frame=1):
    """Writes the files above into `out` (a prepared scene) and returns what was made. motion: a native GNM motion directory; the hair is
    then made for its `frame`, in the scene's rest space, so the scene's own rigid head motion places it."""
    from ..rig.gnm_model import GNMModel, rotation_matrices
    candidate, out = Path(candidate), Path(out); exterior = GNMModel().group('skin_exterior')
    with np.load(candidate/'geometry.npz', allow_pickle=False) as data:
        z = {k: data[k] for k in ('full_neutral', 'full_captured', 'full_triangles', 'full_triangle_uvs', 'full_component_ids', 'component_names', 'rotation')}
    neutral, full, triangles = z['full_neutral'].astype(float), z['full_captured'][0].astype(float), z['full_triangles']
    skin = triangles[exterior[triangles].all(1)]; head = full
    if motion:
        with np.load(Path(motion)/'motion.npz', allow_pickle=False) as m:
            turns, joint, moved = m['rotations'][frame-1].astype(float), m['joints'][frame-1, 1].astype(float), m['vertices'][frame-1].astype(float)
        local = rotation_matrices(turns); R = z['rotation']@(local[0]@local[1])@z['rotation'].T
        with np.load(out/'scene_assets.npz', allow_pickle=False) as scene:
            rest = scene['rest_joints'][1].astype(float)
        head = (moved-(joint-R@rest))@R                                    # undo the turn the scene applies to the whole object

    arrays, grown = {}, {}
    made, report = _brows(candidate, z, full, skin, exterior)
    for label, s in made.items():
        grown[label] = (strands.pose(s, head), s)
    s = lash.lashes(neutral, skin, eyes=_balls(z, neutral, triangles))
    # lash.pose wants both heads in one head pose: take the pose out, judged by the skin above the brows
    top = np.flatnonzero(exterior & (neutral[:, 1] > neutral[lash.openings(neutral, skin)[1, 'upper'], 1].max()+.025))
    R, t = rigid(neutral[top], head[top]); q = lash.pose(s, (head-t)@R, neutral, skin)@R.T+t
    for label, (points, item) in list(grown.items())+[('lash', (q, s))]:
        name = label if label == 'lash' else 'brow_'+label
        arrays.update(_arrays(name, points, item))
    bristles, replaced, chin = _beard(candidate, z, full, skin, exterior)
    for k, part in enumerate(beard.tones(bristles) if bristles is not None else ()):
        arrays.update(_arrays(f'beard_{k}', strands.pose(part, head), part))
    np.savez_compressed(out/NAME, **arrays)
    if made or bristles is not None:
        _fade(candidate, out, z, exterior, made, replaced)
    return dict(beard=chin, brows=report, brow_strands={k: len(v) for k, v in made.items()}, lash_strands=len(s), lash_shape='guessed from anatomy, not observed')
