"""CPU detail passes for GNM portraits. Distinguish fitted observations from priors."""
from dataclasses import replace
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from ..eye import extract
from ..reconstruction import eye_personalize as ep, skin_detail, wrinkle_library


def refracted_plate(plate):
    """Orthographic camera rays through a spherical cornea into the iris plane (mm).

    Normalize both radial endpoints because extraction already fixes the pupil
    and limbus. Only correct the nonlinear component of apparent magnification.
    """
    ratio = np.clip(plate.pupil.r / plate.limbus.r, .1, .85)
    r = np.linspace(ratio * 5.8, 5.8, len(plate.strip))
    incidence = np.arcsin(r / 7.8)
    bend = incidence - np.arcsin(np.sin(incidence) / 1.336)
    physical = r - (3.4 - 7.8 * (1 - np.cos(incidence))) * np.tan(bend)
    rows = np.interp(np.linspace(physical[0], physical[-1], len(r)), physical, np.arange(len(r)))
    lo = rows.astype(int)
    hi = np.minimum(lo + 1, len(r) - 1)
    mix = (rows - lo)[:, None, None]
    strip = plate.strip[lo] * (1-mix) + plate.strip[hi] * mix
    return replace(plate, strip=strip.astype(np.float32), valid=plate.valid[lo] & plate.valid[hi])


def lid_curves(mask):
    """Smoothed upper/lower aperture curves in original crop pixels."""
    from scipy.interpolate import UnivariateSpline
    labels, count = nd.label(mask)
    if not count:
        return None
    region = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    x = np.flatnonzero(region.sum(0) >= 2)
    if len(x) < 12:
        return None
    upper = region[:, x].argmax(0)
    lower = len(mask)-1-region[::-1, x].argmax(0)
    samples = np.linspace(x.min(), x.max(), 33)
    top, bottom = [UnivariateSpline(x, y, s=len(x)*.4)(samples) for y in (upper, lower)]
    top = np.clip(top, 0, len(mask)-2)
    bottom = np.clip(bottom, top+1, len(mask)-1)
    return np.column_stack([samples, top, bottom]).round(3).tolist()


def eyes(front, views, closeups, out):
    from .stages.run_eyeball import main
    rows = []
    main(['--front', front, '--out', str(out)] + [s for v in views for s in ('--view', v)], extracted=rows)
    report = {}
    for side in ep.SIDES:
        samples = [r for r in rows if r['side'] == side]
        accepted = [r for r in samples if r['plate'] and not ep.gate(r['quality'])]
        record = report[side] = dict(accepted=len(accepted))
        if samples and samples[0]['source'] == str(front) and samples[0].get('eye_mask') is not None:
            record.update(box=samples[0]['box'], aperture=lid_curves(samples[0]['eye_mask']))
        if accepted:
            plates = [refracted_plate(r['plate']) for r in accepted]
            merged = ep.merge_plates(plates)
            np.savez_compressed(out/f'iris_{side}.npz', masks=merged['masks'], photo=merged['photo'])
            record['sources'] = [r['source'] for r in accepted]
            record['sclera'] = [ep.sclera_measurement(r['crop'], r['plate'], r['eye_mask']) for r in accepted]
    report['closeups'] = []
    for i, path in enumerate(closeups):
        try:
            plate = extract.extract(np.asarray(Image.open(path).convert('RGB')))
            failures = ep.gate(plate.quality)
            if not failures:
                merged = ep.merge_plates([refracted_plate(plate)])
                np.savez_compressed(out/f'closeup_{i}.npz', masks=merged['masks'], photo=merged['photo'])
            report['closeups'].append(dict(source=path, failures=failures))
        except extract.ExtractError as error:
            report['closeups'].append(dict(source=path, failures=[str(error)]))
    return report


def grooves(rgb, confidence):
    """Scale-normalized positive curvature with chromatic and isotropic rejection."""
    lum = rgb @ np.array([.2126, .7152, .0722], np.float32)
    chroma = rgb / np.maximum(rgb.sum(-1, keepdims=True), .05)
    score = np.zeros_like(lum)
    width = np.zeros_like(lum)
    for sigma in (.85, 1.6, 3.2):
        xx, xy, yy = [nd.gaussian_filter(lum, sigma, order=o)*sigma**2
                      for o in ((0, 2), (1, 1), (2, 0))]
        delta = np.hypot(xx-yy, 2*xy)
        major = (xx+yy+delta)*.5
        minor = (xx+yy-delta)*.5
        pigment = np.max(np.abs(chroma-nd.gaussian_filter(chroma, (sigma*2, sigma*2, 0))), -1)
        signal = np.maximum(major-2*np.abs(minor)-.004, 0)
        signal *= np.clip(1-pigment/.035, 0, 1)
        width[signal > score] = sigma
        score = np.maximum(score, signal)
    return np.clip(score/.06, 0, 1)*confidence, width


def skin(candidate, out):
    from ..reconstruction.reference import srgb_to_linear
    manifest = skin_detail.build(candidate, out, preset='source')
    path = out/'skin_detail.npz'
    with np.load(path) as z:
        data = dict(z)
    rgb = srgb_to_linear(np.asarray(Image.open(candidate/'skin_basecolor.png').convert('RGB'), np.float32)/255)
    confidence = np.asarray(Image.open(candidate/'skin_confidence.png').convert('L'), np.float32)/255
    score, width = grooves(rgb, nd.minimum_filter(confidence, 5))
    # The original dynamic fields include a contact mask and UV coverage.
    protected = np.max(np.abs(data['dynamic_height_m']), axis=0) == 0
    protected = nd.binary_dilation(protected, iterations=max(1, len(score)//1024))
    score[protected] = 0
    height = -score * np.minimum(width*5e-5, 1.5e-4)
    fold_path = candidate/'skin_fold_height.npy'
    fold = None
    if os.environ.get('VHUMAN_FOLD_HEIGHT', '0') == '1' and fold_path.is_file():
        fold = np.load(fold_path, allow_pickle=False)
        if fold.shape != height.shape:
            raise ValueError('fold height resolution mismatch')
        height = height + fold
    data['height_m'] = height.astype(np.float32)
    data['dynamic_height_m'] = (-data['region_masks'] * score * 5e-5).astype(np.float32)
    np.savez_compressed(path, **data)
    manifest['provenance']['crease_pattern'] = 'directional Hessian ridges, bounded authored depth'
    if fold is not None:
        manifest['provenance']['fold_height'] = 'photographed tangent slopes integrated over 8-40 mm; mouth corners and neck only, capped at 1.2 mm'
    elif os.environ.get('VHUMAN_FOLD_HEIGHT', '0') == '1':
        manifest['provenance']['fold_height'] = 'not available: no photographed fold height baked for this candidate'
    (out/'skin_detail.json').write_text(json.dumps(manifest, indent=2))
    wrinkle_library.augment(path, protect=~protected)
    Image.fromarray((score*255).astype(np.uint8)).save(out/'ridge_confidence.png')
    dy, dx = np.gradient(height, .24/len(height))
    normal = np.stack([-dx, dy, np.ones_like(dx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    Image.fromarray(np.round(127.5*(normal+1)).astype(np.uint8)).save(out/'detail_normal.png')
    regions = []
    for name, mask in zip(skin_detail.REGIONS, data['region_masks']):
        total = max(1., mask.sum())
        regions.append(dict(region=name, missing=float((mask*(1-confidence)).sum()/total),
                            ridge_fraction=float((mask*(score>.1)).sum()/total)))
    return dict(regions=sorted(regions, key=lambda r: -r['missing']), resolution=len(score),
                max_depth_um=float(-height.min()*1e6), normal_scale='assumed 240 mm atlas span')


def sides(candidate, detail, out):
    """Transfer fine cheek texture across UV islands in physical space.

    Only for bakes without detail of their own on the filled skin: skin_prior.synthesize_detail does this better (turned with the
    surface, no patch edges), and both together drew streaks on the ears. Then only the map of generated texels is written."""
    from ..rig.gnm_model import GNMModel
    from ..reconstruction import ear_texture as et
    from ..reconstruction.reference import srgb_to_linear
    base = np.array(Image.open(candidate/'skin_basecolor.png').convert('RGB'))
    with np.load(candidate/'geometry.npz') as mesh:
        tri = mesh['triangles']
        ids, valid, points, normals, _ = et.atlas_surface(mesh['neutral'], tri, mesh['triangle_uvs'], len(base))
    model = GNMModel()
    ears = model.group('ears')[model.group('skin_exterior')][tri[ids[valid]]].any(1)
    observed = np.asarray(Image.open(candidate/'skin_coverage.png').convert('L')) > 0
    with np.load(detail/'skin_detail.npz') as z:
        masks = z['region_masks']
        cheek = np.maximum(masks[8], masks[9])[valid] > .5
    confidence = np.asarray(Image.open(candidate/'skin_confidence.png').convert('L'))[valid]
    src = np.flatnonzero(cheek & observed[valid] & (confidence > 64))
    dst = np.flatnonzero((ears | cheek) & ~observed[valid])
    synthetic = np.zeros_like(observed)
    material = candidate/'skin_material.json'
    completion = json.loads(material.read_text()).get('completion') if material.is_file() else None
    baked = ((completion or {}).get('fill_detail') or {}).get('status') == 'applied'
    if baked:
        yy, xx = np.nonzero(valid)
        synthetic[yy[dst], xx[dst]] = True
    elif len(src) >= 64 and len(dst):
        rng = np.random.default_rng(19)
        if len(src) > 32768:
            src = rng.choice(src, 32768, replace=False)
        yy, xx = np.nonzero(valid)
        colors = srgb_to_linear(base[valid]/255.)
        residual = et.exemplar_residual(points[dst], normals[dst], points[src],
                                        np.log(np.maximum(colors[src], .01)), seed=19)
        corrected = colors[dst]*np.exp(np.clip(residual, -.08, .08))
        base[yy[dst], xx[dst]] = et.to_srgb8(corrected)
        synthetic[yy[dst], xx[dst]] = True
    Image.fromarray(base).save(out/'skin_basecolor.png')
    Image.fromarray(synthetic.astype(np.uint8)*255).save(out/'synthetic_detail.png')
    return dict(seed=19, method='none: the bake added its own detail' if baked else
                'bounded cheek log residual on unobserved ear and lateral cheek skin',
                source_samples=len(src), synthetic_texels=int(synthetic.sum()),
                ear_texels=int(ears.sum()), observed_ear_texels=int((observed[valid] & ears).sum()))


def assemble(candidate, root, out, *, photo=None, light=None, eye_appearance_v2=False,
             periocular_detail=False, eye_hair_v2=False, portrait_eye2=False, eye_illumination=False):
    """Build a separate, provenance-checked candidate and shared optical plate. photo: the front portrait, for the pupils and the colour of the iris; light: its HDR light map."""
    import shutil
    from ..reconstruction.observations import sha256
    from ..reconstruction.provenance import validate_candidate
    dst = out/'candidate'
    shutil.copytree(candidate, dst)
    manifest = validate_candidate(dst)
    shutil.copyfile(root/'sides/skin_basecolor.png', dst/'skin_basecolor.png')
    shutil.copyfile(root/'sides/synthetic_detail.png', dst/'skin_generated_support.png')
    report = root/'sides/report.json'
    baked = report.is_file() and json.loads(report.read_text()).get('method', '').startswith('none')
    completion = dict(schema='vhuman.synthetic_skin_completion.v1', method='bake_fill_detail' if baked else 'cheek_residual',
                      new_view_evidence=False, source_geometry_sha256=manifest['geometry_sha256'],
                      basecolor_sha256=sha256(dst/'skin_basecolor.png'),
                      generated_support_sha256=sha256(dst/'skin_generated_support.png'))
    manifest['material']['synthetic_completion'] = completion
    (dst/'generated_skin.json').write_text(json.dumps(completion, indent=2))
    (dst/'manifest.json').write_text(json.dumps(manifest, indent=2))
    validate_candidate(dst)
    eye_appearance_v2 = eye_appearance_v2 or portrait_eye2 or eye_illumination
    eyes_dir = out/'optical'
    shutil.copytree(root/'eyes/personalize', eyes_dir)
    params = json.loads((eyes_dir/'eyes.json').read_text())
    fit = json.loads((root/'eyes/eyeball.json').read_text())
    for group, values in fit.get('overrides', {}).items():
        params['eye_param_overrides'].setdefault(group, {}).update(values)
    # Current scene shader has one shared iris. Prefer a gated macro source.
    source = next(iter(sorted((root/'eyes').glob('closeup_*.npz'))), None)
    if source is None:
        plates = list((root/'eyes').glob('iris_*.npz'))
        if len(plates) == 1:
            source = plates[0]
    if source:
        shutil.copyfile(source, eyes_dir/'iris_plate.npz')
        params.update(plate='iris_plate.npz', status='refracted shared iris', optical_source=source.name)
        params['eye_param_overrides'].setdefault('iris', {})['photo_mix'] = 1.
    (eyes_dir/'eyes.json').write_text(json.dumps(params, indent=2))
    if photo is not None:
        import cv2
        from . import iris_colour, iris_plate, lid_shade_fit, pupil, white_colour
        head = json.loads((root/'geometry/fit.json').read_text()); picture = np.asarray(Image.open(photo).convert('RGB')); iris_plate.apply(eyes_dir)
        seen_light = cv2.imread(str(light), -1)[..., ::-1] if light else None; white = white_colour.USUAL
        if light:
            try:
                white = white_colour.estimate(picture, head['eyes'], seen_light)
            except ValueError as error:
                print(f'Hue of the eye white not measured: {error}', flush=True)
        white_colour.apply(eyes_dir, head['eye_params'], white)
        try:
            report = json.loads((root/'eyes/report.json').read_text()) if (root/'eyes/report.json').is_file() else None
            shades = lid_shade_fit.estimate(picture, head['eyes'], report)
            document = json.loads((eyes_dir/'eyes.json').read_text())
            document['lid_shade'] = shades
            (eyes_dir/'eyes.json').write_text(json.dumps(document, indent=2))
        except (ValueError, KeyError, OSError) as error:
            print(f'Lid shade not measured: {error}', flush=True)
        try:
            pupil.apply(eyes_dir, picture, head['eyes'], head['eye_params'])
            iris_colour.apply(eyes_dir, picture, head['eyes'], head['eye_params'], seen_light)
        except ValueError as error:                                    # the eyes keep the first estimate
            print(f'Pupil and iris colour not measured: {error}', flush=True)
        if eye_appearance_v2 or periocular_detail or eye_hair_v2:
            from . import eye_bench, eye_observation, eye_appearance, eye_region
            try:
                rings = eye_bench.rings_of(picture)
            except ValueError as error:
                return dict(completion, eye_region_skipped=str(error))
            from ..face_parsing import FaceParser
            with FaceParser() as parser:
                labels, certainty = parser.predict(picture)
            reject = np.isin(labels, (0, 2, 3, 6, 17, 18)) & (certainty > .6)
            if eye_appearance_v2:
                linear = lid_shade_fit.linear(picture)
                observations = {}
                illumination = {} if eye_illumination else None
                for eye in head['eyes']:
                    side = eye['side']
                    mask = lid_shade_fit.ring_mask(rings[side], picture.shape[:2])
                    if np.count_nonzero(mask & (labels == 6)) > .05*mask.sum():
                        observations[side] = dict(reason='glasses across eye opening')
                    else:
                        observations[side] = eye_observation.observe(linear, mask & ~reject, (*eye['center'], eye['radius']))
                        if illumination is not None:
                            from .eye_illumination import sample
                            optics = head['eye_params']['optics']
                            illumination[side] = sample(linear, mask & ~reject, observations[side].get('circle'),
                                                        seen_light, optics['limbus_radius']/optics['sclera_radius'])
                eye_appearance.apply(root, eyes_dir, head, observations, illumination=illumination, layered=portrait_eye2,
                                     light=light)
            if periocular_detail or eye_hair_v2:
                eye_region.build(dst, picture, rings, relief=periocular_detail, hair=eye_hair_v2, reject=reject)
    return completion


def scene_assets(root, out):
    import shutil
    from ..reconstruction.offline_assets import prepare
    candidate = root/'assets/candidate'
    optical = root/'assets/optical'
    appearance = json.loads((optical/'eyes.json').read_text()).get('appearance_v2')
    scene = prepare(candidate, out, head_fit=root/'geometry/fit.json',
                    eyes=optical, fit_eyes=True, include_hair=False,
                    material_overrides=dict(peri_meniscus=1., peri_margin=1., peri_caruncle=1.) if appearance else None)
    region = candidate/'eye_region.json'
    if region.is_file() and 'lashes' in json.loads(region.read_text()):
        from ..hair.face import build
        scene['face_hair'] = build(candidate, out, eyes_only=True)
    for name in ('skin_detail.npz', 'skin_detail.json', 'wrinkle_library.json'):
        shutil.copyfile(root/'skin'/name, out/name)
    scene['detail'] = json.loads((out/'skin_detail.json').read_text())
    (out/'scene.json').write_text(json.dumps(scene, indent=2))
    return scene['optical_eyes']['fitting']


def fit_depth(*eyes, least=.05, cost=.01):
    """How far the eyeballs move back so that the opening between the lids matches the photo. eyes: (skin_z, shell_z, target) each.

    One depth for both eyes: hair over one eye or a wink would push that eye alone. Each mm costs `cost` of overlap, and below `least` of gain the
    eyes stay where the head model has them: deeper eyes lie in the shadow of the brow, and the lids are fitted to the photo themselves."""
    eyes = [e for e in eyes if e[2].sum() >= 25]
    def score(mm):
        shown = [(np.isfinite(shell) & (shell + mm*.001 < skin), target) for skin, shell, target in eyes]
        return float(np.mean([(v & t).sum()/max(1, (v | t).sum()) for v, t in shown])) if shown else 0.

    baseline = score(0)
    best = max(np.arange(0, 4.01, .25), key=lambda d: score(d)-cost*d) if eyes else 0.
    if score(best) < baseline + least:
        best = 0.
    return dict(before=baseline, after=score(best), recession_mm=float(best))


def eye_depth(root, out):
    from ..reconstruction.reference import Camera, rasterize
    scene = json.loads((root/'scene/scene.json').read_text())
    camera = Camera.from_dict(scene['camera'])
    eyes_report = json.loads((root/'eyes/report.json').read_text())
    results = {}
    overrides = {}
    found = {}
    with np.load(root/'scene/scene_assets.npz') as data:
        for side in ep.SIDES:
            row = eyes_report[side]
            if not row.get('aperture'):
                continue
            x, y, size = row['box']
            local = replace(camera, cx=camera.cx-x, cy=camera.cy-y)
            def depth(name):
                points = data[name+'_positions']
                tri = data[name+'_triangles']
                xy = local.project(points)[0][tri]
                keep = (xy.max(1) >= 0).all(1) & (xy.min(1) <= size).all(1)
                return rasterize(points, tri[keep], local, (size, size))[2]

            skin_z = depth('skin')
            shell_z = np.minimum(depth(side+'_cornea'), depth(side+'_sclera'))
            xs, top, bottom = np.array(row['aperture']).T
            yy, xx = np.indices((size, size))
            target = ((xx >= xs[0]) & (xx <= xs[-1]) &
                      (yy >= np.interp(xx, xs, top)) & (yy <= np.interp(xx, xs, bottom)))
            direction = local.rays(np.array([[xs.mean(), (top+bottom).mean()*.5]]))[0]
            found[side] = skin_z, shell_z, target, direction
    fit = fit_depth(*(v[:3] for v in found.values())); mm = fit['recession_mm']
    for side, (skin_z, shell_z, target, direction) in found.items():
        overrides[f'eye_offset_{side}_m'] = (direction*mm*.001).tolist()
        results[side] = dict(fit)
        mask = np.stack([target, shell_z < skin_z, shell_z+mm*.001 < skin_z], -1)
        Image.fromarray(mask.astype(np.uint8)*255).save(out/f'{side}.png')
    if len(found) == 1:                                                    # the eye whose opening was not measured moves with the other
        overrides = {f'eye_offset_{side}_m': next(iter(overrides.values())) for side in ep.SIDES}
    optical = root/'assets/optical/eyes.json'
    if optical.is_file():
        doc = json.loads(optical.read_text())
        appearance = doc.get('appearance_v2') or {}
        if appearance.get('light_sha256'):
            from .eye_illumination import fitted_directions
            lamps = fitted_directions(root/'scene', scene['camera'], scene['optical_eyes']['fitting'], overrides)
            if lamps:
                overrides['eye_reflections'] = dict(sha256=appearance['light_sha256'], lamps=lamps)
        shades = doc.get('lid_shade') or {}
        for side, strength in shades.items():
            overrides[f'eye_lid_shade_{side}'] = float(strength)
    return dict(eyes=results, material_overrides=overrides, metric='approximate aperture IoU')
