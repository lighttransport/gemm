"""Brow and lash strands of a finished reconstruction, written for the Cycles scene (reconstruction/offline_render).

    face_hair.npz           {brow_left, brow_right, lash, beard_N}_points (S, P, 3) metres, _width (S, P), _colour (3,) linear
                            and, when a scalp strand file is given, scalp_points, _width, _colour
    face_facial_hair.png    the facial hair layer without the parts that are now strands, so no hair is drawn twice

Brows use learned coverage or optional parsed contrast. Lashes use anatomy with optional
photo measurements per segment. Moustache and beard use the facial hair layer.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import beard, lash, strands
from .grow import PHOTO_AMOUNT, brow, brow_only, patch

NAME, LAYER = 'face_hair.npz', 'face_facial_hair.png'
CHILDREN, SPREAD = 8, .003      # scalp hairs drawn per grown strand and how far around its root (m); chosen by eye
COVER_LENGTH = .025              # strands at least this long (m) get CHILDREN hairs; chosen by eye on one head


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


def brow_fallback(photo, facial):
    """For a legacy skin bake, recover only local hair contrast within parsed brows."""
    import cv2
    luma = np.float32(photo)@np.float32([.2126, .7152, .0722])
    light = cv2.GaussianBlur(luma, (0, 0), max(2., len(photo)*.006))
    relative = luma/np.maximum(light, .025)
    alpha = np.clip((.95-relative)*1.6, 0, .8)*np.clip((facial-.55)*3, 0, 1)
    tone = np.clip(photo/np.maximum(light[..., None], .025)*.14, .01, .35)
    return tone, alpha


def _brows(candidate, z, full, skin, exterior, *, local_density=False):
    """{side: Strands} grown from the photo, and the report."""
    from ..reconstruction import facial_hair as fh
    from ..reconstruction.reference import Camera, srgb_to_linear
    files = ('view_0.png', 'learned_colour_0.png', 'learned_hair_0.png', fh.NAME)
    learned = all((candidate/f).is_file() for f in files)
    if not learned and (not local_density or not (candidate/'portrait.png').is_file()):
        return {}, dict(status='no learned hair coverage in the candidate')
    from ..reconstruction.reference import photo_camera
    camera = Camera.from_dict(photo_camera(candidate))
    read = lambda f: np.asarray(Image.open(candidate/f).convert('RGB'), np.float32)/255
    if learned:
        photo, bare = srgb_to_linear(read('view_0.png')), srgb_to_linear(read('learned_colour_0.png'))
        facial, scalp, head = np.moveaxis(read('learned_hair_0.png'), -1, 0)
        colour, alpha = fh.matte(photo, bare, facial, fh.face_seen(facial, scalp, head))
    else:
        from ..face_parsing import FaceParser
        photo = np.asarray(Image.open(candidate/'portrait.png').convert('RGB'))
        with FaceParser() as parser:
            labels, certainty = parser.predict(photo)
        facial = np.isin(labels, [2, 3])*certainty
        colour, alpha = brow_fallback(srgb_to_linear(np.float32(photo)/255), facial)
    spread = lambda w: np.bincount(np.flatnonzero(exterior), w, len(full))
    lids = spread(fh.off_lids()); made, report = {}, {}
    for side, label, weight in zip((1, -1), ('left', 'right'), fh.brow_area()):
        area = spread(weight); centre = (full*area[:, None]).sum(0)/area.sum(); p = patch(camera, full, skin, centre, (.036, .021))
        mix = lambda w: (w[p.corners]*p.weights).sum(-1)
        cover = np.clip(p.cut(alpha), 0, 1)*np.clip(mix(area)*2, 0, 1)*mix(lids)*brow_only(np.clip(p.cut(facial), 0, 1), mix(area))
        if local_density:
            import cv2
            # Reduce soft coverage from cast shadows, preserve strong local hair evidence.
            matte = np.clip(p.cut(facial), 0, 1)
            level = cv2.GaussianBlur(matte, (0, 0), max(.8, p.scale*.0007))
            cover = np.clip(cover*np.clip(.8+.5*level+.25*(matte-level), .78, 1.22), 0, 1)
        s, report[label] = brow(p, cover, full, skin, side, colour=np.clip(p.cut(colour), 0, 1), amount=PHOTO_AMOUNT)
        if local_density:
            report[label]['coverage_source'] = 'learned' if learned else 'parsed brow contrast'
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
    if (candidate/'lash_replacement.png').exists():
        lash_mask = np.asarray(Image.open(candidate/'lash_replacement.png').convert('L'), np.float32)/255
        mask = np.maximum(mask, lash_mask)
    layer[..., 3] = np.round(layer[..., 3]*(1-np.clip(mask, 0, 1))).astype(np.uint8)
    Image.fromarray(layer).save(out/LAYER)


def _arrays(name, points, item):
    return {name+'_points': points.astype(np.float32), name+'_width': item.width.astype(np.float32), name+'_colour': np.median(item.colour, 0).astype(np.float32)}


def cover(s, full):
    """Hairs to draw per grown strand. Short strands overlap less and let the skin through, so they get up to twice as many."""
    length = np.linalg.norm(np.diff(strands.pose(s, full), axis=1), axis=2).sum(1)
    return np.clip(np.rint(CHILDREN*COVER_LENGTH/np.maximum(length, 1e-6)), CHILDREN, 2*CHILDREN).astype(int)


def thicken(s, children=CHILDREN, spread=SPREAD):
    """The strands with neighbours beside each: the same shape moved along the skin, a little shorter or longer."""
    rng = np.random.default_rng(11); counts = np.broadcast_to(children, len(s)); pick = np.repeat(np.arange(len(s)), counts); n = len(pick)
    radius, turn = spread*np.sqrt(rng.random(n)), 2*np.pi*rng.random(n); scale = rng.uniform(.85, 1.05, n)
    first = np.cumsum(counts)-counts; radius[first], scale[first] = 0, 1                           # one of each stays as grown
    local = s.local[pick]; local = local[:, :1]+(local-local[:, :1])*scale[:, None, None]
    local[:, :, :2] += np.c_[radius*np.cos(turn), radius*np.sin(turn)][:, None]
    return strands.Strands(s.corners[pick], s.weights[pick], local, s.width[pick], s.colour[pick], s.observed[pick], s.kind, s.source)


SCALP_GAIN = 1.5     # fitted by eye and by hair/forehead brightness on one photo


def _scalp_colour(candidate):
    """Median linear colour of the photo's scalp hair pixels, its light left in."""
    from ..reconstruction.reference import srgb_to_linear
    read = lambda f: np.asarray(Image.open(candidate/f).convert('RGB'), np.float32)/255
    hair = read('learned_hair_0.png')[..., 1] > .5
    if not hair.any():
        raise ValueError('the photo shows no scalp hair to take a colour from')
    return np.median(srgb_to_linear(read('view_0.png')[hair]), axis=0)


def undercoat(skin_points, roots, near=.002, far=.006):
    """Weight per skin point of the painted scalp under strands: full next to a root, gone `far` metres from the nearest."""
    d, _ = cKDTree(roots).query(skin_points, distance_upper_bound=far)
    t = np.clip((far-d)/(far-near), 0, 1)
    return t*t*(3-2*t)


def scalp_gain():
    """Brightness of scalp strands against the photo pixels they are coloured from. A lit photo colour comes out darker when
    it is shaded again. The default suits the brown hair it was fitted on; silver hair needed 2.1."""
    gain = float(os.environ.get('VHUMAN_SCALP_HAIR_GAIN', SCALP_GAIN))
    if not 0 < gain < 10:
        raise ValueError(f'VHUMAN_SCALP_HAIR_GAIN must be between 0 and 10, not {gain}')
    return gain


def _scalp_colours(candidate, s, full, gain=SCALP_GAIN):
    """(S, 3) linear colour per scalp strand: one of the photo's hair pixels near the strand, not their middle value, so dark
    and silver hairs stay mixed. Hidden strands take that of a nearby seen one, mirrored side to side (guessed)."""
    from ..reconstruction.reference import Camera, srgb_to_linear
    read = lambda f: np.asarray(Image.open(candidate/f).convert('RGB'), np.float32)/255
    hair = read('learned_hair_0.png')[..., 1] > .5; photo = srgb_to_linear(read('view_0.png'))
    camera = Camera.from_dict(json.loads((candidate/'manifest.json').read_text())['geometry']['fitted_cameras'][0])
    import cv2
    # pixels at the outline take in the background
    inner = cv2.erode(np.uint8(hair), np.ones((5, 5), np.uint8), iterations=max(1, hair.shape[1]//512)) > 0
    if inner.sum() < 100:
        inner = hair
    y, x = np.nonzero(inner); points = strands.pose(s, full); middle = points[:, points.shape[1]//2]
    near_count = min(200, len(x))
    d, near = cKDTree(np.c_[x, y]).query(camera.project(middle)[0], k=np.arange(1, near_count+1))
    rng = np.random.default_rng(12)
    colour = photo[y, x][near[np.arange(len(s)), rng.integers(0, near_count, len(s))]].astype(float)
    seen = s.observed & (d[:, 0] < 4)
    if not seen.any():
        colour = photo[y, x][rng.integers(0, len(x), len(s))].astype(float)
    else:
        mid = np.median(full[np.isfinite(full).all(1), 0]); folded = lambda p: np.c_[np.abs(p[:, 0]-mid), p[:, 1:]]
        roots = points[:, 0]; hidden = int((~seen).sum()); count = min(12, int(seen.sum()))
        _, i = cKDTree(folded(roots[seen])).query(folded(roots[~seen]), k=np.arange(1, count+1))
        colour[~seen] = colour[seen][i[np.arange(hidden), rng.integers(0, count, hidden)]]
    return np.minimum(colour*gain, .8)


def build(candidate, out, *, motion=None, frame=1, scalp=None, eyes_only=False, animate_lashes=False):
    """Writes the files above into `out` (a prepared scene) and returns what was made. motion: a native GNM motion directory; the hair is
    then made for its `frame`, in the scene's rest space, so the scene's own rigid head motion places it.
    scalp: a strand file from `scalp grow` for this candidate."""
    from ..rig.gnm_model import GNMModel, rotation_matrices
    candidate, out = Path(candidate), Path(out); exterior = GNMModel().group('skin_exterior')
    with np.load(candidate/'geometry.npz', allow_pickle=False) as data:
        z = {k: data[k] for k in ('full_neutral', 'full_captured', 'full_triangles', 'full_triangle_uvs', 'full_component_ids', 'component_names', 'rotation')}
    neutral, full, triangles = z['full_neutral'].astype(float), z['full_captured'][0].astype(float), z['full_triangles']
    skin = triangles[exterior[triangles].all(1)]; head = full
    if motion:
        with np.load(Path(motion)/'motion.npz', allow_pickle=False) as m:
            turns, joints, moved = m['rotations'], m['joints'], m['vertices']
        with np.load(out/'scene_assets.npz', allow_pickle=False) as scene:
            rest = scene['rest_joints'][1].astype(float)

        def posed_head(index):
            local = rotation_matrices(turns[index].astype(float))
            R = z['rotation']@(local[0]@local[1])@z['rotation'].T
            return (moved[index]-(joints[index, 1]-R@rest))@R

        head = posed_head(frame-1)

    arrays, grown = {}, {}
    config = candidate/'eye_region.json'
    evidence = json.loads(config.read_text()).get('lashes') if config.is_file() else None
    made, report = _brows(candidate, z, full, skin, exterior, local_density=evidence is not None)
    for label, s in made.items():
        grown[label] = (strands.pose(s, head), s)
    s = lash.lashes(neutral, skin, evidence=evidence, eyes=_balls(z, neutral, triangles))
    # lash.pose wants both heads in one head pose: take the pose out, judged by the skin above the brows
    top = np.flatnonzero(exterior & (neutral[:, 1] > neutral[lash.openings(neutral, skin)[1, 'upper'], 1].max()+.025))
    reference = None
    if motion:
        metadata = Path(motion)/'motion.json'
        if metadata.exists() and json.loads(metadata.read_text()).get('gaze_skin'):
            rotation, translation = rigid(neutral[top], full[top])
            reference = (full-translation)@rotation

    def posed_lashes(vertices):
        R, t = rigid(neutral[top], vertices[top])
        return lash.pose(s, (vertices-t)@R, neutral, skin, reference=reference)@R.T+t

    q = posed_lashes(head)
    if reference is not None and animate_lashes:
        arrays['lash_animation'] = np.stack([
            (q if i == frame-1 else posed_lashes(posed_head(i))).astype(np.float32)
            for i in range(len(turns))])
    for label, (points, item) in list(grown.items())+[('lash', (q, s))]:
        name = label if label == 'lash' else 'brow_'+label
        arrays.update(_arrays(name, points, item))
        if evidence is not None and label != 'lash':
            arrays[name+'_colours'] = item.colour.astype(np.float32)
    lashes = len(s)
    bristles, replaced, chin = (None, None, None) if eyes_only else _beard(candidate, z, full, skin, exterior)
    for k, part in enumerate(beard.tones(bristles) if bristles is not None else ()):
        arrays.update(_arrays(f'beard_{k}', strands.pose(part, head), part))
    on_scalp = 0
    if scalp:
        s = strands.load(scalp)
        if s.kind != 'scalp':
            raise ValueError(f'{scalp} holds {s.kind} strands, not scalp strands')
        gain = scalp_gain(); colours = _scalp_colours(candidate, s, full, gain); counts = cover(s, full); s = thicken(s, counts); arrays['scalp_colours'] = np.repeat(colours, counts, 0).astype(np.float32)
        arrays.update(_arrays('scalp', strands.pose(s, head), s)); arrays['scalp_colour'] = np.float32(_scalp_colour(candidate))
        on_scalp = len(s)
        with np.load(out/'scene_assets.npz', allow_pickle=False) as scene:
            arrays['scalp_under'] = undercoat(scene['skin_positions'].reshape(-1, 3), arrays['scalp_points'][:, 0]).astype(np.float32)
    np.savez_compressed(out/NAME, **arrays)
    if (made or bristles is not None or (candidate/'lash_replacement.png').exists()) and (candidate/'skin_facial_hair.png').exists():
        _fade(candidate, out, z, exterior, made, replaced)
    measured = sum(bool(v) for side in (evidence or {}).values() for row in side.values() for v in row)
    return dict(beard=chin, brows=report, brow_strands={k: len(v) for k, v in made.items()}, lash_strands=lashes, scalp_strands=on_scalp, scalp_colour_gain=gain if on_scalp else None, lash_shape=f'{measured} photo-conditioned segments over anatomical prior' if measured else 'guessed from anatomy, not observed')
