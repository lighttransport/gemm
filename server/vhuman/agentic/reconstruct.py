"""Opt-in CPU portrait reconstruction. Each stage publishes an immutable directory."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np

from .. import face_assets
from ..reconstruction import observations, pipeline, multiview
from ..reconstruction.reference import pixal_camera
from ..rig.face_models import GNM_SHA256, GNM_REVISION
from ..rig.common import load_subject


def geometry(a, out):
    pipeline.direct_seed(Path(a.front), out, 'gnm_v3')
    options = dict(res=256, texture_res=a.res, iterations=a.iterations,
                   threads=4, occlusion_mode=a.mask, protect_front=False, head_init=a.head_init, uika_image=a.front,
                   **({'skin_prior': a.skin_prior} if a.skin_prior else {}),
                   **({'flat_guide': a.flat_guide} if a.flat_guide is not None else {}),
                   **({'full_image': a.front_full} if a.front_full else {}),
                   **({'skin_tone': a.skin_tone} if a.skin_tone != 'auto' else {}),
                   **({'skin_estimator': a.skin_estimator} if a.skin_estimator else {}))
    pipeline.run(out, run_id='front', **options)
    records = []
    if a.view:
        folder = out/'reconstruction/front'
        doc = observations.observe(a.front, pixal_camera(load_subject(out)), dense=True)
        with np.load(folder/'geometry.npz') as z:
            points, triangles = z['captured'][0], z['triangles']
        from ..reconstruction.reference import Camera
        manifest = json.loads((folder/'manifest.json').read_text())
        camera = Camera.from_dict(manifest['geometry']['fitted_cameras'][0])
        doc['views'][0]['camera'] = camera.as_dict()
        for path in a.view:
            try:
                view = observations.observe(path, dense=True)['views'][0]
                fits = []
                for yaw in (-85, -35, 0, 35, 85):
                    candidate = dict(view)
                    try:
                        score = multiview.estimate_camera(points, triangles, candidate, camera, yaw)
                        fits.append((score, candidate))
                    except multiview.MultiviewRejected:
                        continue
                if not fits:
                    raise ValueError('no supported camera')
                score, candidate = min(fits, key=lambda x: x[0]['median_error_1024px'])
                candidate['synthetic'] = False
                doc['views'].append(candidate)
                records.append(dict(path=path, accepted=True, **score))
            except ValueError as error:
                records.append(dict(path=path, accepted=False, reason=str(error)))
        if len(doc['views']) > 1:
            path = out/'registered.json'
            path.write_text(json.dumps(doc))
            pipeline.run(out, run_id='joint', observation_file=path, **options)
    candidate = 'joint' if any(r['accepted'] for r in records) else 'front'
    report = dict(views=records, candidate=candidate)
    try:
        geometry_report = json.loads((out/'reconstruction'/candidate/'manifest.json').read_text())['geometry']
    except (OSError, KeyError, ValueError):
        geometry_report = {}
    refinement = geometry_report.get('gnm_refinement') or {}
    warnings = []
    # Long hair hiding the face outline: the silhouette term was dropped and
    # the fit relied on landmarks + the GMR prior (fitting/gnm_fit record it).
    dropped = (geometry_report.get('silhouette_dropped') or []) + (refinement.get('silhouette_dropped') or [])
    if dropped:
        report['silhouette_dropped'] = dropped
        worst = min(dropped, key=lambda d: min(d['model_outline_px'], d['mask_outline_px']))
        warnings.append('face outline mostly occluded (hair/exclusion mask): silhouette term dropped in '
                        f'{len(dropped)} fit stage(s) (unoccluded outline px: photo mask {worst["mask_outline_px"]}/'
                        f'{worst["mask_outline_total_px"]}, model {worst["model_outline_px"]}/{worst["model_outline_total_px"]}, '
                        f'minimum {worst["minimum"]}); geometry from landmarks + prior only')
        print('WARNING: '+warnings[-1], file=sys.stderr, flush=True)
    if refinement:
        report['gnm_refinement'] = dict(quality_gate=refinement.get('quality_gate'), fallback=refinement.get('fallback'),
                                        before=refinement.get('before'), after=refinement.get('after'),
                                        stages=[dict(s.get('acceptance') or {}, accepted=s.get('accepted')) for s in refinement.get('stages', [])])
        if refinement.get('warning'):
            warnings.append(refinement['warning'])
    if warnings:
        report['warnings'] = warnings
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--front', required=True, help='portrait photo; anything but a square image of at most 1152 px is '
                   'cropped around the face, and the texture is then sampled from the original pixels')
    p.add_argument('--view', action='append', default=[])
    p.add_argument('--portrait-eye2', action='store_true', help='layered portrait eyeballs with displaced irises (includes appearance v2)')
    p.add_argument('--eye-illumination', action='store_true', help='curved sclera light estimation and HDR reflections (includes appearance v2)')
    p.add_argument('--eye-appearance-v2', action='store_true', help='fit individual iris textures and pupil optics')
    p.add_argument('--periocular-detail', action='store_true', help='bake photographed lid and under-eye relief')
    p.add_argument('--eye-hair-v2', action='store_true', help='fit lash and brow strand distributions')
    p.add_argument('--eye-closeup', action='append', default=[])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--profile', choices=['8gb'], default='8gb')
    p.add_argument('--quality', choices=['preview', 'high'], default='high')
    p.add_argument('--mask', choices=['auto', 'strict_skin'], default='auto')
    p.add_argument('--head-init', choices=['auto', 'surface', 'gmr', 'uika', 'uika-flame', 'gmr-uika', 'uika-gnm'], default='auto',
                   help='gmr: start the head fit from Google GMR v4 identity/expression (tmp/gmr-venv); '
                        'uika: Gaussian offset prior, uika-flame: template control, gmr-uika: hybrid, uika-gnm: renderer-free GMR mapper. auto: gmr unless --ear-calibrated, or when GMR is not installed')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stage', choices=["geometry", "eyes", "skin", "sides", "scene"], default="scene")
    from ..reconstruction.render_cameras import CAMERAS
    p.add_argument('--render', choices=list(CAMERAS), action='append', default=[])
    p.add_argument('--photo-light', action='store_true', help='also render the head from the photo\'s camera in the light estimated from the photo (needs the learned skin colour)')
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument('--ear-views', type=Path, help='manifest of real or generated side images')
    inputs.add_argument('--generate-sides', choices=['qwen2511'])
    p.add_argument('--ear-resolution', type=int, choices=[256,512,1024,2048], default=1024)
    p.add_argument('--ear-method', choices=['splat','fixed'], default='splat')
    p.add_argument('--ear-detail', action='store_true', help='build contour-relative ear folds for static Cycles renders')
    p.add_argument('--ear-calibrated', type=Path, help='calibrated view fixture (ear_fixture.py format): fit ear placement '
                   'and shape with the MetaHuman-derived prior through the real cameras')
    p.add_argument('--ear-masks', type=Path, help='SAM 3 ear mask cache from sam3_ears.py (default: face parser)')
    p.add_argument('--white-balance', choices=['none', 'skin-prior'], default='none',
                   help='skin-prior: remove a green/magenta camera cast with one gain on the skin material '
                        '(MetaHuman skin-albedo population; renders only)')
    p.add_argument('--skin-prior', help='PATH or auto: fill unobserved skin texels from the MetaHuman texture PCA '
                   '(auto = $VHUMAN_MH_MODELS/skin_prior_v2.npz); observed texels are unchanged')
    p.add_argument('--skin-tone', default='auto', help="overall skin brightness, which one photo cannot tell: 'auto' keeps the photo's "
                   "tone but limits it to the MetaHuman range, 'none' keeps it as it is, a number sets the linear luminance (.02 very "
                   "dark, .14 medium, .35 very light), '#rrggbb' sets the colour")
    p.add_argument('--skin-estimator', default='auto', help="trained photo-to-skin-colour model: 'auto' uses the installed weights when "
                   "there are any, 'none' keeps the rule-based path, or a path to weights or a training run. Needs --skin-prior")
    p.add_argument('--flat-guide', action=argparse.BooleanOptionalAction, default=None,
                   help='default on with --skin-prior: lift cast shadows in the front bake view with a torch-free '
                        'Qwen-Image-Edit-2511 shadow-free relight (~5 min GPU, ~8 GB VRAM)')
    p.add_argument('--ear-prior', action=argparse.BooleanOptionalAction, default=None, help='default on without side views; ' 'single-portrait: replace the GNM ear by the MetaHuman-prior '
                   'dense ear (no calibrated views; clean anatomy, uncalibrated placement)')
    p.add_argument('--ear-normals', type=Path, help='Sapiens ear normal cache from sapiens_normals.py (adds a normal-map term)')
    p.add_argument('--ear-bake', action='store_true', help='bake ear colour atlases from the calibrated photos')
    p.add_argument('--device', choices=['cpu', 'hip', 'cuda'], default='cpu')
    p.add_argument('--vram-budget-gib', type=float, default=7.2)
    a = p.parse_args(argv)
    side_views = bool(a.ear_calibrated or a.ear_views or a.generate_sides)
    if a.ear_prior is None:
        a.ear_prior = not side_views
    from ..reconstruction.skin_tone import parse as parse_tone
    try:
        parse_tone(a.skin_tone)
    except ValueError as error:
        p.error(f'--skin-tone: {error}')
    if a.skin_prior == 'auto':
        from ..metahuman import MODELS_ROOT
        a.skin_prior = str(MODELS_ROOT/'skin_prior_v2.npz')
    if a.skin_prior and not Path(a.skin_prior).is_file():
        p.error(f'skin prior not found: {a.skin_prior}')
    from ..reconstruction.learned_colour import weights_path
    try:
        a.skin_estimator = weights_path(a.skin_estimator) if a.skin_prior else None
    except ValueError as error:
        p.error(f'--skin-estimator: {error}')
    if a.head_init == 'auto':
        from ..reconstruction.gmr_predict import available
        a.head_init = 'gmr' if not a.ear_calibrated and available() else 'surface'
    a.ear_detail = bool(a.ear_detail or a.generate_sides or a.ear_views or a.ear_calibrated or a.ear_prior)
    if a.ear_prior and (a.ear_calibrated or a.ear_views or a.generate_sides):
        p.error('--ear-prior is the no-side-view path; drop it with --ear-calibrated/--ear-views/--generate-sides')
    if a.ear_calibrated and (a.ear_views or a.generate_sides):
        p.error('--ear-calibrated replaces --ear-views/--generate-sides')
    if (a.ear_bake or a.ear_normals) and not a.ear_calibrated:
        p.error('--ear-normals/--ear-bake require --ear-calibrated')
    if a.ear_masks and not (a.ear_calibrated or a.ear_prior):
        p.error('--ear-masks requires --ear-calibrated or --ear-prior')
    if not 0 < a.vram_budget_gib <= 8 or ((a.render or a.ear_detail or a.photo_light) and a.stage != 'scene'):
        p.error('renders require scene stage and a positive budget of at most 8 GiB')
    a.res, a.iterations = (1024, 20) if a.quality == 'preview' else (2048, 400)
    if len(a.view) > 15:
        p.error('at most 15 additional views')
    config = dict(schema=3, mask=a.mask, quality=a.quality, backend='cpu',
                  **({'head_init': a.head_init} if a.head_init != 'surface' else {}),
                  **({'skin_tone': a.skin_tone} if a.skin_tone != 'auto' else {}),
                  **({'skin_estimator': str(a.skin_estimator)} if a.skin_estimator else {}),
                  **({'skin_prior': [str(Path(a.skin_prior).resolve()), observations.sha256(a.skin_prior)]} if a.skin_prior else {}),
                  **({'lid_fit': True} if os.environ.get('VHUMAN_LID_FIT', '0') == '1' else {}),
                  **({'fold_height': True} if os.environ.get('VHUMAN_FOLD_HEIGHT', '0') == '1' else {}),
                  **{key: True for key in ('eye_appearance_v2', 'periocular_detail', 'eye_hair_v2', 'portrait_eye2', 'eye_illumination') if getattr(a, key)},
                  inputs=[(str(Path(f).resolve()), observations.sha256(f))
                          for f in [a.front, *a.view, *a.eye_closeup]], views=len(a.view),
                  weights=dict(gnm=[GNM_REVISION, GNM_SHA256, 'Apache-2.0'],
                               landmarks=['float16/1', observations.TASK_SHA256, 'Apache-2.0'],
                               parsing=[face_assets.PARSING_REVISION, face_assets.PARSING_SHA256, 'MIT']))
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=a.resume)
    with (root/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('another reconstruction is active in this output directory')
        execute(a, root, config)


def execute(a, root, config):
    config_path = root/'config.json'
    encoded = json.dumps(config, indent=2)
    if config_path.exists():
        if config_path.read_text() != encoded:
            raise ValueError('resume configuration or input mismatch')
    else:
        with config_path.open('x') as f:
            f.write(encoded)
    from ..reconstruction.framing import prepare
    framed = prepare(a.front, root/'input')
    a.front, a.front_full = framed['front'], framed['full']

    def stage(name, fn):
        dest = root/name
        if not dest.exists():
            start = time.monotonic()
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                work = Path(tmp)/'work'
                work.mkdir()
                result = fn(work)
                result.update(seconds=time.monotonic()-start, cpu_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              peak_vram_gb=max((r['peak_vram_gb'] for r in result.get('attempts', [])
                                                if r['peak_vram_gb'] is not None), default=None),
                              backend=result.get('device', 'cpu'))
                (work/'report.json').write_text(json.dumps(result, indent=2, default=float))
                work.rename(dest)
        print(dest, flush=True)
        return json.loads((dest/'report.json').read_text())

    fit = stage('geometry', lambda out: geometry(a, out))
    if a.stage == 'geometry':
        return
    from .portrait_detail import eyes, skin, sides
    views = [v['path'] for v in fit['views'] if v['accepted']]
    stage('eyes', lambda out: eyes(a.front, views, a.eye_closeup, out))
    if a.stage == 'eyes':
        return
    candidate = root/'geometry/reconstruction'/fit['candidate']
    stage('skin', lambda out: skin(candidate, out))
    if a.stage in ("sides", "scene"):
        stage("sides", lambda out: sides(candidate, root/"skin", out))
    if a.stage == "scene":
        from .portrait_detail import assemble, scene_assets
        from . import photo_light
        light = stage('light_v1', lambda out: photo_light.build(candidate, a.front, a.front_full, out))
        if not light['light']:
            print(f"No light from the photo: {light['reason']}", flush=True)
        stage("assets", lambda out: assemble(candidate, root, out, photo=a.front,
              light=root/'light_v1/light.hdr' if light['light'] else None,
              portrait_eye2=a.portrait_eye2, eye_illumination=a.eye_illumination,
              eye_appearance_v2=a.eye_appearance_v2, periocular_detail=a.periocular_detail, eye_hair_v2=a.eye_hair_v2))
        stage('scene', lambda out: scene_assets(root, out))
        from .portrait_detail import eye_depth
        stage('placement', lambda out: eye_depth(root, out))
        stage('review', lambda out: review(root, candidate, out))
        if a.ear_detail:
            from .auricle import build
            stage('auricle', lambda out: build(root, out))
        fusion = None
        if a.ear_views or a.generate_sides:
            from .ear_fusion import generate, fingerprint, fit
            manifest = a.ear_views
            if a.generate_sides:
                job = f'angles_{a.vram_budget_gib:g}'
                generation = stage(job, lambda out: generate(a.front, out, a.vram_budget_gib))
                if generation['count']:
                    manifest = root/job/'views.json'
                else:
                    print('No generated views available. Using anatomical ear fallback.', flush=True)
            if manifest:
                key = f'fusion_v2_{a.ear_method}_{a.ear_resolution}_{fingerprint(manifest)}'
                stage(key, lambda out: fit(root, manifest, out, res=a.ear_resolution, mode=a.ear_method))
                fusion = root/key
        if a.ear_prior:
            from .ear_place import prior_only
            key = 'ear_prior_v4_sam3' if a.ear_masks else 'ear_prior_v1'
            stage(key, lambda out: prior_only(root, out, masks_dir=a.ear_masks))
            fusion = root/key
        if a.ear_calibrated:
            from .ear_fusion import fingerprint
            from .ear_place import calibrated
            key = f'ear_calibrated_v3_{"bake" if a.ear_bake else "geo"}_{fingerprint(a.ear_calibrated)}'
            if a.ear_masks:
                key += '_sam3'
            if a.ear_normals:
                key += '_normals'
            stage(key, lambda out: calibrated(root, a.ear_calibrated, out, masks_dir=a.ear_masks,
                                                normals_dir=a.ear_normals, bake=a.ear_bake))
            fusion = root/key
        gain = None
        if a.white_balance == 'skin-prior':
            from .white_balance import estimate
            wb = stage('white_balance_v1', lambda out: estimate(root/'assets/candidate'))
            gain = wb['gain']
        if a.render:
            from .render_detail import render
            for camera in a.render:
                name = f'render_{camera}_{a.device}_{a.vram_budget_gib:g}'
                if gain is not None:
                    name += '_wb'
                if fusion:
                    name += '_' + fusion.name
                elif a.ear_detail:
                    name += '_auricle'
                stage(name, lambda out: render(root, out, camera, a.device, a.vram_budget_gib,
                                               a.quality == 'preview', ear_detail=a.ear_detail, fusion=fusion,
                                               albedo_gain=gain))
        if a.photo_light and light['light']:
            stage(f'render_photo_light_{a.device}_{a.vram_budget_gib:g}', lambda out: photo_light.render(root, root/'light_v1', a.front, out, device=a.device, preview=a.quality == 'preview', budget_gib=a.vram_budget_gib))
        if a.render or a.photo_light:
            render_gallery(root)


def render_gallery(root):
    from html import escape
    pages = ['<!doctype html><meta charset="utf-8"><title>Cycles inspection</title>',
             '<style>body{background:#20232a;color:white;font:16px sans-serif}'
             'a{color:skyblue}img{max-width:100%}</style>',
             '<h1>Cycles inspection</h1><a href="review/index.html">Maps and coverage</a>']
    for folder in sorted(root.glob('render_*')):
        if not (folder/'report.json').is_file():
            continue
        report = json.loads((folder/'report.json').read_text())
        name = escape(folder.name)
        pages.append(f'<h2>{name}</h2><a href="{name}/report.json">Measurements</a><br>'
                     f'<img src="{name}/beauty.png" alt="{name}">')
        if (folder/'photo_comparison.png').is_file():
            pages.append(f'<p>Photo beside the render in its estimated light</p><img src="{name}/photo_comparison.png">')
        if report.get('eye_crops'):
            pages.append('<p>Source, render and three times absolute difference</p>')
            for side, scores in sorted(report['eye_crops'].items(),
                                       key=lambda item: -item[1]['mae_rgb8']):
                pages.append(f'<p>{escape(side)} eye, RGB8 mean error {scores["mae_rgb8"]:.2f}</p>'
                             f'<img src="{name}/{escape(side)}_comparison.png">')
    with tempfile.NamedTemporaryFile(dir=root, mode='w', delete=False) as f:
        f.write(''.join(pages))
    Path(f.name).replace(root/'renders.html')


def review(root, candidate, out):
    from PIL import Image
    from ..reconstruction.provenance import validate_candidate
    validate_candidate(root/'assets/candidate')
    observed = np.asarray(Image.open(candidate/'skin_coverage.png')) > 0
    before = np.asarray(Image.open(candidate/'skin_basecolor.png'))
    after = np.asarray(Image.open(root/'assets/candidate/skin_basecolor.png'))
    if not np.array_equal(before[observed], after[observed]):
        raise ValueError('photographed skin changed during completion')
    reports = {name: json.loads((root/name/'report.json').read_text())
               for name in ('geometry', 'eyes', 'skin', 'sides', 'assets', 'scene', 'placement')}
    panels = [('Portrait', candidate/'portrait.png'), ('Iris', root/'scene/iris.png'),
              ('Original atlas', candidate/'skin_basecolor.png'),
              ('Completed atlas', root/'sides/skin_basecolor.png'),
              ('Synthetic detail', root/'sides/synthetic_detail.png'),
              ('Estimated creases', root/'skin/ridge_confidence.png'),
              ('Left lid target, original and fitted', root/'placement/left.png'),
              ('Right lid target, original and fitted', root/'placement/right.png'),
              ('Detail normals', root/'skin/detail_normal.png')]
    html = ['<!doctype html><meta charset="utf-8"><title>Portrait review</title>',
            '<style>body{font:16px sans-serif;background:#20232a;color:white}'
            'figure{display:inline-block;margin:12px}img{width:360px}</style>',
            '<h1>Portrait reconstruction</h1><a style="color:skyblue" href="report.json">Stage reports</a><br>']
    for label, path in panels:
        if not path.is_file():
            continue
        html.append(f'<figure><img src="../{path.relative_to(root)}"><figcaption>{label}</figcaption></figure>')
    (out/'index.html').write_text(''.join(html))
    return dict(stages=reports, protected_texels=int(observed.sum()), protected_changed=0)


if __name__ == '__main__':
    main()
