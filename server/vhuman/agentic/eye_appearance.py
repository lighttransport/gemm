"""Bounded portrait eye estimates for the refractive Cycles path."""
import copy
import json

import numpy as np
from PIL import Image

from ..eye import iris, optics, params
from . import iris_colour, iris_plate, white_colour
from .eye_observation import LUMA


def physical_ratio(apparent, settings):
    """Trace a frontal ray at the measured apparent pupil edge into the iris plane."""
    profile = optics.profile_from_params(settings)
    radius = optics.iris_radius(settings, profile)
    x = apparent*radius
    if x >= profile.cornea_radius:
        return None
    z = np.sqrt(profile.cornea_radius**2-x*x)
    normal = np.array([x, 0., z])/profile.cornea_radius
    direction = optics.refract(np.array([0., 0., -1.]), normal, 1/settings['optics'].get('ior_cornea', 1.376))
    depth = settings['optics']['chamber_depth']+z-profile.cornea_radius
    return float((x-depth*direction[0]/direction[2])/radius)


def profile_gain(radial):
    """Low-frequency annular contrast only. Never transfer angular shadows or glints."""
    if not radial or None in radial[1:5] or min(radial[1:5]) < .075:
        return None
    levels = np.square(radial[1:5])
    return np.clip((levels/np.median(levels))**.45, .8, 1.22).tolist()


def apply(root, optical, head, observations, *, illumination=None, layered=False, light=None):
    path = optical/'eyes.json'
    doc = json.loads(path.read_text())
    settings = copy.deepcopy(head['eye_params'])
    overrides = doc['eye_param_overrides']
    for group, values in overrides.items():
        settings.setdefault(group, {}).update(values)
    colour = doc.get('iris_colour') or {}
    facing = colour.get('light')
    sides, ratios, whites = {}, [], []
    macro = (doc.get('optical_source') or '').startswith('closeup_')
    if doc.get('plate_replaced', 0.) > .5 and not macro and colour:
        # Most of the shared plate had to be synthesized. Use the measured hue on a procedural iris.
        doc.pop('plate', None)
        doc.update(status='procedural iris after plate contamination gate')
        group = overrides.setdefault('iris', {})
        group.update(photo_mix=0.)
        group.update(iris_colour.controls(colour['linear'], settings))

    for side, obs in observations.items():
        row = sides[side] = dict(observation=obs, source='shared', confidence=obs.get('support', 0.))
        measured = colour.get('eyes', {}).get(side)
        if not measured or not obs.get('circle'):
            row['reason'] = obs.get('reason', 'insufficient iris or sclera colour')
            continue
        if obs.get('pupil_ratio') and .19 < obs['pupil_ratio'] < .58:
            ratios.append(obs['pupil_ratio'])
        gain = profile_gain(obs.get('radial'))
        if gain:
            row['profile'] = gain
        target = np.array(measured['linear'])
        shared = np.maximum(colour['linear'], .001)
        # Shrink uncertain inter-eye differences. Bound shade compensation independently.
        target = shared*np.clip(target/shared, .72, 1.38)**min(.8, obs['support'])
        if facing and 'bright_white' in obs:
            level = np.dot(obs['bright_white']/np.maximum(facing, .001), LUMA)
            if .1 < level < .85:
                whites.append(level)
                target *= np.clip((iris_colour.WHITE/level)**.18, .93, 1.22)
        row.update(target=target.tolist(), source='personal colour')
        plate = root/'eyes'/f'iris_{side}.npz'
        if plate.exists() and not macro:
            with np.load(plate, allow_pickle=False) as z:
                photo, masks, share = iris_plate.clean(z['photo'], z['masks'], pupil=params.P_REF)
            if share <= .5:
                name = f'iris_{side}.npz'
                np.savez_compressed(optical/name, photo=photo, masks=masks)
                row.update(plate=name, replaced=share, source='cleaned individual plate')
            else:
                row['reason'] = 'too much contaminated texture'
        elif doc.get('plate'):
            row['source'] = 'personal colour over shared plate'
    result = dict(sides=sides)
    if (illumination is not None or layered) and light:
        from ..reconstruction.observations import sha256
        result['light_sha256'] = sha256(light)
    if ratios and np.ptp(ratios) < .09:
        apparent = float(np.median(ratios))
        ratio = physical_ratio(apparent, settings)
        if ratio is not None:
            group = overrides.setdefault('pupil', {})
            group['dilation'] = float(np.clip(ratio/params.P_REF/settings['pupil']['scale'], .25, 2.))
            result.update(apparent_pupil=apparent, physical_pupil=ratio)
    if layered:
        result['layered'] = True
    if illumination is not None:
        from .eye_illumination import gain as white_gain
        white = np.array(doc['white_colour']['linear'])
        gain = white_gain(illumination.values(), white)
        result.update(illumination=illumination, white_gain=gain)
        if gain != 1.:
            white_colour.set_colour(doc, head['eye_params'], white*gain)
    elif whites and np.ptp(whites) < .15:
        # Treat low irradiance as occlusion, not pigmentation. Limit albedo changes to 10%.
        gain = float(np.clip((np.median(whites)/iris_colour.WHITE)**.22, .95, 1.1))
        white = np.array(doc['white_colour']['linear'])*gain
        white_colour.set_colour(doc, head['eye_params'], white)
        result['white_gain'] = gain
    doc['appearance_v2'] = result
    path.write_text(json.dumps(doc, indent=2))
    return result


def bake(optical, out, report, settings, shared, sclera_fn):
    from ..eye import assets
    for side, row in report['sides'].items():
        if side not in ('left', 'right'):
            raise ValueError('unknown eye side')
        if 'target' not in row:
            continue
        p = copy.deepcopy(settings)
        tex = shared
        if 'plate' in row:
            if row['plate'] != f'iris_{side}.npz':
                raise ValueError('unexpected individual iris plate')
            with np.load(optical/row['plate'], allow_pickle=False) as z:
                masks = np.float32(z['masks'])
                normal = iris.noise.normal_map(masks[..., 0]*.6, strength=len(masks)/64.)
                tex = iris.IrisTextures(len(masks), masks, normal, None, 0., np.float32(z['photo']))
            p['iris']['photo_mix'] = 1.
        if row.get('profile'):
            # Outer annulus contrast controls the transition, independently of mean colour.
            edge = row['profile'][-1]
            p['iris']['limbal_ring_size'] = float(np.clip(.85+.16*(edge-1), .81, .89))
        p['iris'].update(iris_colour.controls(row['target'], p, tex if tex.photo is not None else None))
        rgb = iris.bake_color(tex, p, tex.res, sclera_fn)
        if 'profile' in row:
            t = (np.arange(tex.res)+.5)*2/tex.res-1
            radius = np.hypot(t[:, None], t)
            gain = np.interp(radius, [.4, .55, .65, .75, .85, .98], [1., *row['profile'], 1.])
            rgb *= gain[..., None]
        Image.fromarray(assets.srgb_u8(rgb)).save(out/f'{side}_iris.png')
        Image.fromarray(assets.normal_u8(iris.bake_normal(tex, p, tex.res))).save(out/f'{side}_iris_normal.png')
