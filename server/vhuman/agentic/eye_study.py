"""Matched eye studies from a reconstruction's immutable geometry, eyes, skin and sides stages."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import eye_bench, photo_light, portrait_detail

VARIANTS = {
    'baseline': {},
    'appearance': dict(eye_appearance_v2=True),
    'relief': dict(periocular_detail=True),
    'hair': dict(eye_hair_v2=True),
    'illumination': dict(eye_illumination=True),
    'layered': dict(portrait_eye2=True),
    'combined_illumination': dict(eye_illumination=True, periocular_detail=True, eye_hair_v2=True),
    'combined_layered': dict(portrait_eye2=True, periocular_detail=True, eye_hair_v2=True),
    'optical': dict(portrait_eye2=True, eye_illumination=True, periocular_detail=True, eye_hair_v2=True),
    'combined': dict(eye_appearance_v2=True, periocular_detail=True, eye_hair_v2=True),
}


def rebuild(source, root, photo, light, variant):
    """Never inherit placement or optical assets from previous runs."""
    candidate = source/'geometry/reconstruction'/json.loads((source/'geometry/report.json').read_text())['candidate']
    with np.load(candidate/'geometry.npz', allow_pickle=False) as data:
        if 'lid_shift' in data and np.any(data['lid_shift']):
            raise ValueError('provide clean geometry without a previously fitted lid_shift')
    root.mkdir(parents=True)
    for name in ('geometry', 'eyes', 'skin', 'sides'):
        (root/name).symlink_to((source/name).resolve(strict=True), target_is_directory=True)
    for name in ('assets', 'scene', 'placement'):
        (root/name).mkdir()
    portrait_detail.assemble(candidate, root, root/'assets', photo=photo, light=light, **VARIANTS[variant])
    portrait_detail.scene_assets(root, root/'scene')
    placement = portrait_detail.eye_depth(root, root/'placement')
    (root/'placement/report.json').write_text(json.dumps(placement, indent=2))


def review(root, *, samples, motion=None, frames=(), device='cpu'):
    """Render corroborating views without fitting to those views or carrying over the source lamps."""
    from ..reconstruction import offline_render
    from PIL import Image, ImageDraw
    views = [('front', 0, 'studio', None), ('front', -30, 'left', None), ('front', 30, 'right', None)]
    views.extend(('front', 0, 'studio', f) for f in frames)
    sheet = Image.new('RGB', (512*len(views), 548), 'white')
    for i, (camera, yaw, light, frame) in enumerate(views):
        out = root/f'view_{i}'
        offline_render.render(root/'assets/candidate', out, device=device, quality='full', camera=camera, yaw=yaw,
                              lighting=light, motion=motion if frame else None, frame=frame or 1,
                              resolution=1024, samples=samples, head_fit=root/'geometry/fit.json',
                              include_hair=False, detail_preset='source', skin_normal_map=True,
                              save_blend=False, **photo_light.eye_options(root))
        sheet.paste(Image.open(out/'beauty.png').resize((512, 512), Image.Resampling.LANCZOS), (512*i, 32))
        label = f'{root.name}  {light}  {yaw:+} degrees' + (f'  frame {frame}' if frame else '')
        ImageDraw.Draw(sheet).text((512*i+4, 8), label, fill='black')
    sheet.save(root/'review.png')


def closeups(root, out, *, side, light, device, samples, resolution=768):
    """Hold one fitted eye fixed while varying view and lighting independently."""
    from PIL import Image, ImageDraw, ImageFont
    from ..reconstruction import offline_render, render_cameras
    scene = json.loads((root/'scene/scene.json').read_text())
    camera = scene['camera']
    with np.load(root/'scene/scene_assets.npz', allow_pickle=False) as arrays:
        targets = render_cameras.targets(arrays['skin_positions'], eyes={s: arrays[s+'_cornea_positions'] for s in ('left', 'right')})
    views = [(-30, 'hdri'), (0, 'hdri'), (30, 'hdri'), (0, 'left')]
    sheet = Image.new('RGB', (1024, 832), 'white')
    for i, (yaw, lighting) in enumerate(views):
        folder = out/f'{side}_{i}'
        # Use an explicit camera so the eye preset's default yaw never replaces zero.
        origin, rotation, _ = render_cameras.place('eye_'+side, camera['origin'], camera['rotation'],
                                                   camera['focal'], targets, yaw=yaw, pitch=0.)
        distance = np.linalg.norm(origin-targets['eye_'+side])
        view = dict(origin=origin.tolist(), rotation=rotation.tolist(), focal_px=resolution*distance/.044,
                    size=[resolution, resolution])
        env = dict(hdri=light, hdri_up='y') if lighting == 'hdri' else {}
        offline_render.render(root/'assets/candidate', folder, device=device, quality='full',
                              explicit_camera=view, lighting=lighting, exposure=0.,
                              resolution=resolution, samples=samples, head_fit=root/'geometry/fit.json',
                              include_hair=False, detail_preset='source', skin_normal_map=True,
                              save_blend=False, **env, **photo_light.eye_options(root))
        x, y = (i % 2)*512, (i // 2)*416
        image = Image.open(folder/'beauty.png').convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
        sheet.paste(image.crop((0, 64, 512, 448)), (x, y+32))
        label = 'Source HDR' if lighting == 'hdri' else 'Studio light from left'
        ImageDraw.Draw(sheet).text((x+6, y+6), f'{side} eye   {yaw:+}°   {label}', fill='black',
                                   font=ImageFont.load_default(16))
    sheet.save(out/f'{side}_closeups.png')


def summarize(pairs):
    """Use exactly the same eyes for before and after. Always expose missing measurements."""
    def observation_gap(row, key):
        visible = row.get('visible', {})
        a, b = [visible.get(kind, {}).get(key) for kind in ('photo', 'render')]
        return abs(a-b) if a is not None and b is not None else None

    metrics = {
        'overlap': lambda r: r['overlap'],
        'iris_lab': lambda r: (r.get('iris') or {}).get('difference'),
        'sclera_lab': lambda r: (r.get('white') or {}).get('difference'),
        'diameter_error': lambda r: abs(r['visible']['diameter_ratio']-1) if 'diameter_ratio' in r.get('visible', {}) else None,
    }
    for name in ('offset_pct', 'pupil_error', 'bright_white_lab', 'crease_error_mm', 'brow_profile_mae', 'lash_contrast_mae'):
        metrics[name] = lambda r, name=name: r.get('visible', {}).get(name)
    for name in ('white_gradient', 'limbal_contrast', 'texture_std'):
        metrics[name+'_error'] = lambda r, name=name: observation_gap(r, name)
    for name in ('missed', 'extra'):
        metrics['reflections_'+name] = lambda r, name=name: r.get('visible', {}).get('reflections', {}).get(name)
    rows = [(before[s], after[s]) for before, after in pairs for s in eye_bench.RING]
    result = {}
    for name, read in metrics.items():
        values = np.array([[read(a), read(b)] for a, b in rows], float).reshape(-1, 2)
        ok = np.isfinite(values)
        common = values[ok.all(1)]
        entry = dict(total=len(rows), coverage=ok.sum(0).tolist(), paired=len(common))
        if len(common):
            entry.update(median=np.median(common, axis=0).tolist(), mean=np.mean(common, axis=0).tolist(),
                         median_change=float(np.median(common[:, 1]-common[:, 0])))
        result[name] = entry
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--photo', type=Path, required=True, help='framed photo used for geometry')
    p.add_argument('--light', type=Path)
    p.add_argument('--truth', type=Path, help='evaluation only')
    p.add_argument('--variant', choices=VARIANTS, action='append')
    p.add_argument('--reference', choices=VARIANTS, default='baseline', help='variant to rebuild as the comparison reference')
    p.add_argument('--confirm', action='store_true', help='128 spp and three studio/side views per variant')
    p.add_argument('--device', choices=('cpu', 'hip', 'cuda', 'optix'), default='cpu')
    p.add_argument('--samples', type=int, help='source-view samples without the additional confirmation views')
    p.add_argument('--closeups', choices=('left', 'right'), help='add three HDR angles and one side-lit view of one eye')
    p.add_argument('--motion', type=Path)
    p.add_argument('--frame', type=int, action='append', default=[])
    a = p.parse_args(argv)
    if bool(a.motion) != bool(a.frame) or (a.frame and not a.confirm) or any(n < 1 for n in a.frame):
        p.error('use --confirm --motion DIR --frame N for one or more positive frame numbers')
    light = a.light or a.root/'light_v1/light.hdr'
    if not light.is_file() or not a.photo.is_file():
        p.error('a photo and corresponding HDR light are required')
    if a.samples is not None and (a.confirm or not 1 <= a.samples <= 8192):
        p.error('use --samples 1..8192 without --confirm')
    samples = 128 if a.confirm else (a.samples or 32)
    variants = dict.fromkeys(a.variant or ('appearance', 'relief', 'hair', 'combined'))
    variants.pop(a.reference, None)
    if not variants:
        p.error('choose at least one variant different from the reference')
    baseline, scores = None, {}
    for variant in [a.reference, *variants]:
        root = a.out/variant
        rebuild(a.root, root, a.photo, light, variant)
        result = eye_bench.run(root, a.photo, root/'bench', light=light, samples=samples, device=a.device, truth=a.truth,
                               baseline=a.out/a.reference/'bench' if baseline else None)
        if baseline is None:
            baseline = result
        else:
            scores[variant] = summarize([(baseline, result)])
            (a.out/'metrics.json').write_text(json.dumps(scores, indent=2))
        if a.closeups:
            closeups(root, root/'closeups', side=a.closeups, light=light, samples=samples, device=a.device)
        if a.confirm:
            review(root, samples=samples, motion=a.motion, frames=a.frame, device=a.device)


if __name__ == '__main__':
    main()
