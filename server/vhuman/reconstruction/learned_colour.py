"""Skin colour, normals and hair masks of the front photo from the trained estimator (server/vhuman/skin_estimator) for the bake.

The estimator needs the GPU environment, so it runs once in a subprocess; the bake stays on the CPU. `learned_views` swaps the
front bake view's photo for the estimated skin colour (bake with materials.bake_portrait(delight='learned')) and hands over the
estimated normals. The estimate is softer than skin, so its fine detail is restored with the photo's help (skin_estimator/detail.py;
VHUMAN_LEARNED_DETAIL=0: off), and lips keep the tint of the photo (VHUMAN_LIP_TINT=0: off). Lids and lips are continued into the
openings of eyes and mouth (openings.py; VHUMAN_COVER_OPENINGS=0: off). Two rules that drop skin beside hair and clothes for its shade
(VHUMAN_MASK_BOUNDARY, VHUMAN_EDGE_GATE) do not apply, unless they are set. Off as long as no trained weights are installed.
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
PYTHON = REPO/'tmp/vhuman-rocm-venv/bin/python'
TASKS = ('albedo', 'normal', 'masks')


def weights_path(choice):
    """'auto': the installed weights, or None when there are none; 'none': None; else a LoRA file or training run folder."""
    from ..skin_estimator import MODELS
    if choice in (None, 'none'):
        return None
    path = MODELS/'current' if choice == 'auto' else Path(choice)
    if path.is_file() or (path/'lora.safetensors').is_file() or any(path.glob('step_*/lora.safetensors')):
        return path.resolve()
    if choice == 'auto':
        return None
    raise ValueError(f'no estimator weights at {path}')


def estimate(image, out, weights, *, tasks=TASKS, timeout=3600):
    """Run the estimator on one image; returns {task: PNG path} with maps of the image's size."""
    env = dict(os.environ, HF_HUB_OFFLINE='1')
    lib = subprocess.run([str(PYTHON), '-m', 'server.vhuman.rocm_runtime'], capture_output=True, text=True, cwd=REPO).stdout.strip()
    if lib:
        env['LD_LIBRARY_PATH'] = ':'.join(p for p in (lib, env.get('LD_LIBRARY_PATH')) if p)
    subprocess.run([str(PYTHON), '-m', 'server.vhuman.skin_estimator.infer', str(image), '--weights', str(weights), '--out', str(out),
                    '--tasks', *tasks], check=True, env=env, cwd=REPO, timeout=timeout)
    return {t: Path(out)/f'{Path(image).stem}_{t}.png' for t in tasks}


def pixel_mm(camera, vertices):
    """Size of a photo pixel on the face in mm, for the fitted head (N, 3) in metres."""
    return 1000*float(np.percentile(camera.project(np.asarray(vertices, float))[1], 20))/camera.focal


def detail_mix(weights):
    """The detail weights fitted for these model weights, or None. VHUMAN_LEARNED_DETAIL: 0 = off, or another folder to take them from."""
    from ..skin_estimator.detail import NAME
    choice = os.environ.get('VHUMAN_LEARNED_DETAIL', '1')
    if choice in ('', '0'):
        return None
    path = Path(weights) if choice == '1' else Path(choice)
    for folder in (path, path.parent, *sorted(path.glob('step_*'), reverse=True)):
        if (folder/NAME).is_file():
            return json.loads((folder/NAME).read_text())
    return None


def restored(colour, photo, masks, px_mm, mix=None, exclusion=None, lips=None):
    """The estimated colour with the photo's lip tint and the fine detail of skin back in it, where the masks say bare skin. All PIL
    images of one size; mix=None: no detail, lips=None: no tint."""
    from ..skin_estimator import detail
    from .reference import linear_to_srgb, srgb_to_linear
    read = lambda im: np.asarray(im.convert('RGB'), np.float32)/255
    m = read(masks); bare = m[..., 2]*np.clip(1-m[..., :2].max(-1)/.15, 0, 1)
    if exclusion is not None:
        bare = bare*(1-np.asarray(exclusion.convert('L'), np.float32)/255)
    rgb, seen = srgb_to_linear(read(colour)), srgb_to_linear(read(photo))
    if lips is not None:
        rgb, _ = detail.lip_tint(rgb, seen, np.asarray(lips.convert('L')), bare, px_mm)
    if mix is not None:
        rgb = detail.restore(rgb, seen, bare, px_mm, mix)
    return Image.fromarray(np.uint8(np.clip(linear_to_srgb(rgb), 0, 1)*255+.5))


HEAD = 200          # of 255. Bare skin and skin under a beard read 240 and more, a black shirt under the neck 138-165 (glover, 2026-12-23)


def no_skin(masks, lips, openings, px_mm, grow_mm=1.5):
    """Pixels where the estimator sees background or cloth, and a rim around them. The face parser can take a smeared border below the
    photo for a neck, which left a grey patch on the chest (lao, 2026-12-23). Eyes and lips are no head skin to it either: not judged here."""
    import cv2
    from .pipeline import EYE_OPENING, MOUTH_OPENING, MOUTH_RIM
    r = max(int(round(grow_mm/px_mm)), 1); disc = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
    face = (np.asarray(lips) > 0) | np.isin(openings, (EYE_OPENING, MOUTH_OPENING, MOUTH_RIM)); near = cv2.dilate(np.uint8(face), disc(3*r)) > 0
    out = (np.asarray(masks.convert('RGB'))[..., 2] < HEAD) & ~near
    out = cv2.morphologyEx(np.uint8(out), cv2.MORPH_OPEN, disc(1))
    return (cv2.dilate(out, disc(r)) > 0) & ~near


def attach(views, out, maps, *, index=0, px_mm=None, mix=None, tone=None, report=None):
    """Views with estimated maps {task: PNG path} on view `index`: the colour as its image, normals and hair masks if there are any.

    The view keeps its size, camera and masks; an alpha channel of the photo is carried over. Keys of the relight guide are
    dropped, because the estimate replaces it. px_mm, mix: size of a pixel on the face and the weights to restore fine detail with.
    tone: brightness correction of these weights (learned_tone.curve); what it did goes into the dict `report`."""
    out = Path(out); view = views[index]; photo = Image.open(view['image_path'])
    colour = Image.open(maps['albedo']).convert('RGB')
    if colour.size != photo.size:
        raise ValueError(f'the estimate is {colour.size}, the photo {photo.size}')

    def mask(key):
        m = Image.open(view[key]).convert('L') if view.get(key) and Path(view[key]).is_file() else None
        return m if m is not None and m.size == photo.size else None
    if tone and 'masks' in maps:
        from . import learned_tone
        from .reference import linear_to_srgb, srgb_to_linear
        lip = mask('lip_mask_path'); read = lambda im: np.asarray(im.convert('RGB'), np.float32)/255
        rgb, done = learned_tone.corrected(srgb_to_linear(read(colour)), read(Image.open(maps['masks'])), tone, None if lip is None else np.asarray(lip) > 0)
        colour = Image.fromarray(np.uint8(np.clip(linear_to_srgb(rgb), 0, 1)*255+.5))
        if report is not None:
            report['tone'] = done
    if px_mm and 'masks' in maps:
        colour = restored(colour, photo, Image.open(maps['masks']), px_mm, mix, mask('exclusion_mask_path'),
                          mask('lip_mask_path') if os.environ.get('VHUMAN_LIP_TINT', '1') != '0' else None)
    new = {k: v for k, v in view.items() if k not in ('flat_gain_path', 'flat_path', 'flat_max_gain', 'relight_path')}
    normals = np.asarray(Image.open(maps['normal']).convert('RGB'), np.float32)/127.5-1 if 'normal' in maps else None
    excluded, lips, openings = (mask(k) for k in ('exclusion_mask_path', 'lip_mask_path', 'openings_mask_path'))
    if px_mm and None not in (excluded, lips, openings):
        from .openings import cover
        from .pipeline import HAIR_BAND
        excluded, openings = np.asarray(excluded) > 0, np.asarray(openings)
        if 'VHUMAN_MASK_BOUNDARY' not in os.environ:                         # skin beside hair is left out of a photo for its shade; here it has none
            excluded = excluded & (openings != HAIR_BAND)
        if os.environ.get('VHUMAN_COVER_OPENINGS', '1') != '0':
            rgb, excluded, lips, covered = cover(np.asarray(colour, np.float32), excluded, lips, openings, px_mm)
            colour = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)+.5))
            if normals is not None:
                normals = np.where(covered[..., None], 0, normals)          # no relief there (detail_normal.sample)
        if 'masks' in maps and os.environ.get('VHUMAN_LEARNED_SKIN', '1') != '0':
            excluded = excluded | no_skin(Image.open(maps['masks']), np.asarray(lips), openings, px_mm)
        for key, value in (('exclusion', excluded.astype(np.uint8)*255), ('lip', np.asarray(lips))):
            p = out/f'learned_{key}_{index}.png'; Image.fromarray(value).save(p); new[f'{key}_mask_path'] = str(p)
    if photo.mode == 'RGBA':
        colour.putalpha(photo.getchannel('A'))
    path = out/f'learned_colour_{index}.png'; colour.save(path)
    new.update(image_path=str(path), photo_path=str(view['image_path']))
    if normals is not None:
        n = normals/np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
        npath = out/f'learned_normals_{index}.npz'; np.savez_compressed(npath, normals=n.astype(np.float16)); new['normals_path'] = str(npath)
    if 'masks' in maps:
        new['hair_masks_path'] = str(maps['masks'])         # R facial hair, G scalp hair, B head skin, also under hair
        if px_mm and openings is not None:                  # no beard on the shirt
            from .facial_hair import off_cloth
            from .pipeline import CLOTH
            keep = off_cloth(np.asarray(openings) == CLOTH, px_mm)
            if lips is not None:                            # nor on the lips: the layer would take their red for the hair colour (lao, 2026-12-23)
                keep = keep*off_cloth(np.asarray(lips) > 0, px_mm, near=.5, far=2.)
            m = np.array(Image.open(maps['masks']).convert('RGB')); m[..., 0] = np.uint8(m[..., 0]*keep+.5)
            p = out/f'learned_hair_{index}.png'; Image.fromarray(m).save(p); new['hair_masks_path'] = str(p)
    views = list(views); views[index] = new
    return views


def learned_views(views, out, weights, *, index=0, px_mm=None):
    """Estimate the maps of view `index` and attach them. px_mm: size of its pixels on the face (pixel_mm). Returns (views, report)."""
    maps = estimate(views[index]['image_path'], Path(out)/'learned', weights); mix = detail_mix(weights) if px_mm else None
    from .learned_tone import curve
    done = {}; views = attach(views, out, maps, index=index, px_mm=px_mm, mix=mix, tone=curve(weights), report=done)
    return views, dict(done, 
        status='applied', engine='FLUX.2-klein-base-4B one-step estimator', weights=str(weights), view=index,
        replaces=['SH light fit', 'relight guide', 'shadow and rim lift', 'shade chroma', 'mirror fix', 'blotch fix', 'tone anchor', 'fine contrast cap'],
        detail='as estimated' if mix is None else dict(restored_mm=mix['bands_mm'], contrast_gain=mix['gain'], px_mm=round(px_mm, 4)), maps={k: str(v) for k, v in maps.items()})
