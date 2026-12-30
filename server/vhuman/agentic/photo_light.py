"""The light of the input photo: saved with every portrait, and a render of the head in it beside the photo."""
import json
from pathlib import Path

import numpy as np


def build(candidate, photo, original, out):
    """light.hdr and light.json in out. Without a learned skin colour, or with too little bare skin, only a report that says why."""
    from ..lighting import envmap, estimate
    candidate = Path(candidate)
    if not (candidate/'learned_colour_0.png').is_file() or not (candidate/'learned_normals_0.npz').is_file():
        return dict(light=None, reason='needs the learned skin colour (--skin-prior with an installed --skin-estimator)')
    try:
        light, _, report = estimate.estimate(candidate, photo, original)
    except ValueError as error:
        return dict(light=None, reason=str(error))
    envmap.save(out, envmap.build(light), light, report=report)
    return dict(light='light.hdr', main=np.asarray(light['main']).tolist(), lamps=[dict(source=v['source'], share=v['share']) for v in light['lamps']], **report)


def compare(photo, beauty, path, *, side=640):
    """Photo beside render, both as they are, with a legend."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(16); sheet = Image.new('RGB', (2*side+8, side+54), 'white'); draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate((('photo', photo), ('render in the light estimated from the photo', beauty))):
        im = Image.open(image).convert('RGBA'); flat = Image.new('RGBA', im.size, 'black'); flat.alpha_composite(im)
        sheet.paste(flat.convert('RGB').resize((side, side), Image.LANCZOS), (i*(side+8), 28)); draw.text((i*(side+8)+4, 5), label, fill='black', font=font)
    draw.text((4, side+32), 'Same camera. Brightness and colour as they come out; no head hair, clothes or background.', fill='black', font=ImageFont.load_default(13)); sheet.save(path)


def eye_options(root):
    """What the other renders of a reconstruction use for its eyes: the photo's iris and eye white, the fitted gaze, and the depth of the eyeballs."""
    root = Path(root); overrides = json.loads((root/'placement/report.json').read_text())['material_overrides']
    optical = root/'assets/optical/eyes.json'
    if optical.is_file():
        doc = json.loads(optical.read_text())
        appearance = doc.get('appearance_v2') or {}
        if 'illumination' in appearance or appearance.get('layered'):
            overrides.setdefault('eye_follow_light', 1.)
        if appearance.get('layered'):
            overrides.setdefault('eye_model_layered2', 1.)
        cornea = doc.get('cornea_shadow')
        if cornea is not None:
            overrides.setdefault('cornea_shadow', float(cornea))   # match the cornea shadow the iris colour was fitted for
    return dict(eyes=root/'assets/optical', fit_eyes=True, material_overrides=overrides)


def render(root, light, photo, out, *, device='cpu', preview=False, budget_gib=7.2):
    """The head from the photo's camera in the light of the folder `light`: a beauty render and photo_comparison.png."""
    from ..reconstruction import offline_render
    from ..reconstruction.reference import photo_camera
    root = Path(root); candidate = root/'assets/candidate'; c = photo_camera(candidate); side = 512 if preview else 1024
    if abs(c['cx']-c['cy']) > 1e-3:
        raise ValueError('the photo camera must look through the middle of a square image')
    camera = dict(origin=c['origin'], rotation=c['rotation'], focal_px=c['focal']*side/(2*c['cx']), size=[side, side])
    result = offline_render.render(candidate, out, device=device, preset='draft', quality='full', detail_preset='source', samples=64 if preview else 128, resolution=side, skin_normal_map=True, include_hair=False,
                                   save_blend=False, head_fit=root/'geometry/fit.json', explicit_camera=camera, lighting='hdri', hdri=Path(light)/'light.hdr', hdri_up='y', exposure=0., hard_limit_mib=int(budget_gib*1024),
                                   **eye_options(root))
    compare(photo, Path(out)/'beauty.png', Path(out)/'photo_comparison.png')
    return dict(device=device, camera='photo', light=str(Path(light)/'light.hdr'), render_seconds=result.get('render_seconds'), hdri_sha256=result.get('hdri_sha256'))
