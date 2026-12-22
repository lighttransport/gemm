"""Skin colour, normals and hair masks of the front photo from the trained estimator (server/vhuman/skin_estimator) for the bake.

The estimator needs the GPU environment, so it runs once in a subprocess; the bake stays on the CPU. `learned_views` swaps the
front bake view's photo for the estimated skin colour (bake with materials.bake_portrait(delight='learned')) and hands over the
estimated normals. Off as long as no trained weights are installed.
"""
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


def attach(views, out, maps, *, index=0):
    """Views with estimated maps {task: PNG path} on view `index`: the colour as its image, normals and hair masks if there are any.

    The view keeps its size, camera and masks; an alpha channel of the photo is carried over. Keys of the relight guide are
    dropped, because the estimate replaces it."""
    out = Path(out); view = views[index]; photo = Image.open(view['image_path'])
    colour = Image.open(maps['albedo']).convert('RGB')
    if colour.size != photo.size:
        raise ValueError(f'the estimate is {colour.size}, the photo {photo.size}')
    if photo.mode == 'RGBA':
        colour.putalpha(photo.getchannel('A'))
    path = out/f'learned_colour_{index}.png'; colour.save(path)
    new = {k: v for k, v in view.items() if k not in ('flat_gain_path', 'flat_path', 'flat_max_gain', 'relight_path')}
    new.update(image_path=str(path), photo_path=str(view['image_path']))
    if 'normal' in maps:
        n = np.asarray(Image.open(maps['normal']).convert('RGB'), np.float32)/127.5-1
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        npath = out/f'learned_normals_{index}.npz'; np.savez_compressed(npath, normals=n.astype(np.float16)); new['normals_path'] = str(npath)
    if 'masks' in maps:
        new['hair_masks_path'] = str(maps['masks'])         # R facial hair, G scalp hair, B bare skin
    views = list(views); views[index] = new
    return views


def learned_views(views, out, weights, *, index=0):
    """Estimate the maps of view `index` and attach them. Returns (views, report)."""
    maps = estimate(views[index]['image_path'], Path(out)/'learned', weights)
    return attach(views, out, maps, index=index), dict(status='applied', engine='FLUX.2-klein-base-4B one-step estimator', weights=str(weights), view=index,
                       replaces=['SH light fit', 'relight guide', 'shadow and rim lift', 'shade chroma', 'mirror fix', 'blotch fix', 'tone anchor',
                                 'fine contrast cap'], maps={k: str(v) for k, v in maps.items()})
