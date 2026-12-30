"""Build an editable Blender eye rig for a prepared layered portrait."""
import argparse
import json
import subprocess
from pathlib import Path

from .eye_blink_probe import build
from .photo_light import eye_options
from ..reconstruction import offline_render


def stage(root, out, max_blink=.95, *, light=None, default_hdri=False, fit_contact=False):
    from ..reconstruction.eye_controls import samples

    options = eye_options(root)
    if not options['material_overrides'].get('eye_model_layered2'):
        raise ValueError('interactive eyes require a layered portrait')
    if light is None and default_hdri:
        options.update(lighting='hdri', hdri=offline_render.DEFAULT_HDRI)
    if light is not None:
        if not (light/'light.hdr').is_file() or not (light/'light.json').is_file():
            raise ValueError('expected light.hdr and light.json in the fitted light directory')
        options.update(lighting='hdri', hdri=light/'light.hdr', hdri_up='y', exposure=0.)
    poses = samples(max_blink)
    out.mkdir(parents=True, exist_ok=False)
    overrides = options['material_overrides']
    original = overrides.get('peri_eye_back', 0.)
    for mm in ((0., .2, .4, .6) if fit_contact else (0.,)):
        if mm:
            overrides['peri_eye_back'] = original+mm*.001
        try:
            build(root, out/'poses', controls=poses, contact=True, grid_limit=max_blink,
                  overrides=overrides)
        except ValueError as exc:
            if mm == .6 or not fit_contact or not any(s in str(exc) for s in
                    ('unresolved eye contact', 'unsafe eye interpolation', 'lid contact requires')):
                raise
        else:
            (out/'contact_fit.json').write_text(json.dumps(dict(additional_recession_mm=mm)))
            break
    scene = out/'scene'
    result = offline_render.render(
        root/'assets/candidate', scene, device='cpu', quality='full', stage_only=True,
        head_fit=root/'geometry/fit.json', motion=out/'poses', frame=1,
        include_hair=False, face_hair=True, detail_preset='source',
        skin_normal_map=True, save_blend=True, **options)
    request = result['request']
    request.update(scene_only=True, interactive_eyes=max_blink)
    path = scene/'request.json'
    path.write_text(json.dumps(request, indent=2))
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--max-blink', type=float, default=.95)
    parser.add_argument('--light', type=Path, help='portrait light directory with light.hdr and light.json')
    parser.add_argument('--blender', type=Path, default=offline_render.DEFAULT_BLENDER)
    args = parser.parse_args()
    path = stage(args.root.resolve(), args.out.resolve(), args.max_blink, light=args.light)
    worker = Path(offline_render.__file__).with_name('cycles_scene.py')
    subprocess.run([str(args.blender), '-b', '--factory-startup', '-noaudio',
                    '--python-exit-code', '1', '--python', str(worker), '--', str(path)], check=True)
    print(path.parent/'head.blend')
