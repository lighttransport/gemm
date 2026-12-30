"""Refit two lid shade strengths from a completed source-view render. No changes to the reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..metahuman.images import display_srgb, read_exr, write_exr
from ..metahuman.peri_scatter import load_passes
from ..reconstruction import eye_contact, skin_profile
from . import eye_bench
from .lid_shade_fit import LUMA, linear


def strength(photo, beauty, shade, white, iris, prior, minimum):
    """Match the shared visible sclera, preserving iris brightness and ignoring specular outliers."""
    valid = (photo > .008) & (photo < .92) & (beauty > .008) & (beauty < .92)
    usable = white & valid & (shade > .12)
    count = int(usable.sum())
    result = dict(prior=prior, strength=prior, pixels=count)
    if count < max(minimum, .5*white.sum()):
        return dict(result, reason='insufficient shared sclera')
    # Approximate the relative change in scene-linear light before contact blur.
    # The final candidate is checked again in colour after recomposition.
    def loss(mask, candidates):
        residual = np.log(beauty[mask]/photo[mask])
        amount = shade[mask]
        delta = np.log((1-candidates[:, None]*amount)/(1-prior*amount))
        return np.median(np.abs(residual+delta), axis=1)

    candidates = np.unique(np.clip(prior+np.arange(-10, 11)*.02, .2, .7))
    candidates = np.union1d(candidates, [prior])
    current = np.searchsorted(candidates, prior)
    error = loss(usable, candidates)
    allowed = np.abs(candidates-prior) <= .200001
    inner = iris & valid
    if inner.sum() < minimum:
        return dict(result, reason='insufficient iris support')
    iris_error = loss(inner, candidates)
    allowed &= iris_error <= iris_error[current]+.02
    best = np.argmin(np.where(allowed, error+.08*np.abs(candidates-prior), np.inf))
    if error[current]-error[best] < .015:
        return dict(result, reason='no reliable improvement')
    return dict(result, strength=float(candidates[best]), log_error=[float(error[current]), float(error[best])])


def source_camera(request, scene):
    optical = scene.get('optical_eyes') or {}
    personal = optical.get('personalization') or {}
    expected = (personal.get('appearance_v2') or {}).get('light_sha256')
    hdr = request.get('hdri') or {}
    cam = request.get('explicit_camera')
    if (not expected or request.get('lighting') != 'hdri' or expected != hdr.get('sha256')
            or hdr.get('rotation_deg') != 0 or hdr.get('strength') != 1 or hdr.get('up') != 'y'
            or request.get('motion') or request.get('exposure') != 0):
        raise ValueError('requires a static render in the unmodified fitted HDR light')
    if (not cam or cam['size'][0] != cam['size'][1]
            or not np.allclose(cam['origin'], scene['camera']['origin'], atol=1e-6, rtol=0)):
        raise ValueError('requires a square view from the source camera position')
    size = cam['size'][0]
    return dict(cam, size=size, focal=cam['focal_px'], cx=size/2, cy=size/2)


def colour_check(target, before, after):
    """Protect iris colour and reject a worse sclera after the contact blur."""
    errors = {}
    for name in ('iris', 'white'):
        if any(row[name] is None for row in (target, before, after)):
            return False, errors
        reference = eye_bench.lab(target[name])
        errors[name] = [float(np.linalg.norm(eye_bench.lab(row[name])-reference)) for row in (before, after)]
    return (errors['iris'][1] <= errors['iris'][0]+.2 and errors['white'][1] < errors['white'][0]-.1), errors


def fit(scene, camera, source, photo, beauty, passes, metadata, controls, compose):
    masks = passes['eye_mask'][..., 0]
    depth = (passes['Position'][..., :3]-metadata['camera_origin'])@np.asarray(metadata['camera_forward'])
    sides = eye_contact.eye_side_masks(masks, depth)
    if not sides:
        return dict(reason='unseparated eye masks'), {}, beauty
    rings = eye_bench.rings_of(source)
    original = scene['camera']
    scale = camera['focal']/original['focal']
    focal = len(depth)*metadata['lens_mm']/metadata['sensor_height_mm']
    y, x = np.indices(depth.shape)+.5
    report, changes, regions = {}, {}, {}
    light, rendered = photo@LUMA, beauty[..., :3]@LUMA
    for side, row in scene['optical_eyes']['fitting'].items():
        if not row['accepted'] or row['target_radius_px'] < 7:
            report[side] = dict(reason='unsupported iris fit')
            continue
        ring = eye_bench.move(rings[side]*(2*original['cx']/source.shape[1]), original, camera)
        opening = eye_bench.fill(ring, len(depth))
        shared = sides[side] & (masks > .95) & opening
        def radius(key, size):
            cx, cy = eye_bench.move(row[key], original, camera)
            return np.hypot(x-cx, y-cy)/(scale*row[size])
        want = radius('target_px', 'target_radius_px')
        got = radius('center_after_px', 'radius_after_px')
        white = shared & (want > 1.2) & (got > 1.2) & (want < 2.1) & (got < 2.1)
        iris = shared & (want > .55) & (got > .55) & (want < .85) & (got < .85)
        eye = masks*sides[side]
        layered = controls.get('eye_model_layered2', 0.) >= .5
        lined = eye_contact.upper_lining_enabled(controls)
        shade = eye*(1-eye_contact.lid_falloff(eye, depth, focal, layered=layered, lined=lined))
        key = 'eye_lid_shade_'+side
        prior = controls.get(key, controls.get('eye_lid_shade', 0.))
        minimum = max(24, .12*(scale*row['target_radius_px'])**2)
        result = strength(light, rendered, shade, white, iris, prior, minimum)
        report[side] = result
        if result['strength'] != prior:
            changes[key] = result['strength']
            regions[side] = (opening, eye_bench.move(row['target_px'], original, camera),
                             scale*row['target_radius_px'], eye_bench.move(row['center_after_px'], original, camera),
                             scale*row['radius_after_px'])
    candidate = compose(changes) if changes else beauty
    for side, (opening, target, radius, center, fitted_radius) in regions.items():
        observed = eye_bench.colours(photo, opening, target, radius)
        args = sides[side], center, fitted_radius
        accept, errors = colour_check(observed, eye_bench.colours(beauty[..., :3], *args),
                                      eye_bench.colours(candidate[..., :3], *args))
        report[side]['trial_lab'] = errors
        if not accept:
            report[side].update(strength=report[side]['prior'], reason='colour guard')
            del changes['eye_lid_shade_'+side]
    if len(changes) != len(regions):
        candidate = compose(changes) if changes else beauty
    return report, changes, candidate


def run(render, out):
    def read(name):
        return json.loads((render/(name+'.json')).read_text())
    request, scene = read('request'), read('scene')
    camera = source_camera(request, scene)
    controls = request['material_overrides']
    source = np.asarray(Image.open(render/'accessory_source.png').convert('RGB'))
    photo = eye_bench.view(linear(source), scene['camera'], camera)
    before = read_exr(render/'beauty.exr')
    metadata = read('skin_profile_capture')
    passes = load_passes(render/'skin_profile_capture.exr')
    native = read_exr(render/'beauty_native.exr')

    def compose(changes):
        return skin_profile.compose(native, passes, metadata, dict(controls, **changes))[0]

    report, changes, after = fit(scene, camera, source, photo, before, passes, metadata, controls, compose)
    out.mkdir(parents=True)
    write_exr(out/'beauty.exr', after)
    Image.fromarray(display_srgb(after[..., :3], 0.)).save(out/'beauty.png')
    n = len(before)
    sheet = Image.new('RGB', (n*3, n+25), 'white')
    for i, (label, image) in enumerate([('Photo', photo), ('Original', before), ('Fitted lid shade', after)]):
        ImageDraw.Draw(sheet).text((i*n+4, 5), label, fill='black')
        sheet.paste(Image.fromarray(display_srgb(image[..., :3], 0.)), (i*n, 25))
    sheet.save(out/'comparison.png')
    record = dict(source=str(render.resolve()), hdri=request['hdri'], eyes=report, overrides=changes)
    (out/'shade.json').write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('render', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.render, args.out), indent=2))
