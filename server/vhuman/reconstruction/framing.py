"""Portrait framing: any photo -> the square head crop the pipeline expects, plus the same crop at the photo's own resolution.

Fitting, parsing and relighting work at 1024 px. The texture can use the original pixels: `enlarge_view` swaps a bake view to
the native-resolution crop (same framing, k times the pixels) and enlarges its masks and gains to match.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SIZE = 1024
HEAD_FRACTION = .55       # head height / crop side
KEEP_SIDE = 1152          # a square image up to this size is used as it is
MIN_GAIN = 1.1            # keep a full-resolution copy only when it has at least this many times the pixels per side


def crop_box(landmarks, size):
    """(left, top, side) in photo pixels from MediaPipe face landmarks (N, 2+) in photo pixels."""
    p = np.asarray(landmarks, float)[:, :2]
    top, chin, cheeks = p[10], p[152], (p[234]+p[454])/2
    h = float(np.linalg.norm(top-chin))
    side = max(min(1.3*h/HEAD_FRACTION, 1.27*max(size)), 1.75*h)
    centre = (top+chin)/2-[1.0*(p[1, 0]-cheeks[0]), .2*h]      # the head lies behind the face: away from the nose, and higher
    return int(round(centre[0]-side/2)), int(round(centre[1]-.4*side)), int(round(side))


def cut(image, box):
    """Square crop; parts outside the photo are filled with its blurred edge colours."""
    left, top, side = box; a = np.asarray(image.convert('RGB')); h, w = a.shape[:2]
    before, after = (max(0, -top), max(0, -left)), (max(0, top+side-h), max(0, left+side-w))
    a = a[max(top, 0):top+side, max(left, 0):left+side]
    out = Image.fromarray(np.pad(a, ((before[0], after[0]), (before[1], after[1]), (0, 0)), mode='edge'))
    if not any((*before, *after)):
        return out
    inside = np.zeros((side, side), np.uint8); inside[before[0]:side-after[0], before[1]:side-after[1]] = 255
    outside = Image.fromarray(255-inside).filter(ImageFilter.GaussianBlur(side/40))
    small = out.resize((256, 256), Image.BOX).filter(ImageFilter.GaussianBlur(256/12)).resize((side, side), Image.BICUBIC)
    return Image.composite(small, out, outside)


def prepare(path, out, *, threads=4):
    """Write <out>/portrait_1024.png and, for a larger photo, <out>/portrait_full.png. Returns dict(front, full, box, scale).
    A square photo up to KEEP_SIDE px is returned untouched, so existing 1024 px inputs behave exactly as before."""
    path = Path(path); im = Image.open(path); w, h = im.size
    if w == h and w <= KEEP_SIDE:
        return dict(front=str(path), full=None, box=None, scale=1.)
    from PIL import ImageOps
    from ..face_assets import asset_path
    from ..native_landmarks import FaceLandmarker
    im = ImageOps.exif_transpose(im).convert('RGB'); w, h = im.size
    k = min(1900/max(w, h), 1.); small = np.asarray(im.resize((round(w*k), round(h*k)), Image.LANCZOS) if k < 1 else im)
    with FaceLandmarker(asset_path('mediapipe'), threads=threads) as tracker:
        faces = tracker.detect(small, blendshapes=False)
    if len(faces) != 1:
        raise ValueError(f'expected exactly one face in {path.name}, found {len(faces)}; crop the photo first')
    box = crop_box(faces[0]['landmarks'][:, :2]*[w, h], (w, h)); scale = box[2]/SIZE
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    crop = cut(im, box); crop.resize((SIZE, SIZE), Image.LANCZOS).save(out/'portrait_1024.png')
    if scale >= MIN_GAIN:
        crop.save(out/'portrait_full.png')
    record = dict(front=str(out/'portrait_1024.png'), full=str(out/'portrait_full.png') if scale >= MIN_GAIN else None, box=list(box), scale=scale)
    (out/'framing.json').write_text(json.dumps(dict(record, photo=str(path), photo_size=[w, h]), indent=1))
    return record


def enlarge_view(view, camera, full, reference, out, index, *, max_side=4096):
    """Bake view -> the same view at the resolution of `full`, a square crop with the framing of `reference` (the 1024 px input).

    The view's own image may already carry corrections (relight gain, white balance): their linear ratio to `reference` is
    enlarged and applied to the full-resolution pixels. Returns (view, camera)."""
    out = Path(out); big = Image.open(full).convert('RGB'); w, h = Image.open(view['image_path']).size
    if big.size[0]*h != big.size[1]*w:
        raise ValueError('the full-resolution crop does not have the framing of the bake view')
    if big.size[0] > max_side:
        big = big.resize((max_side, round(max_side*h/w)), Image.LANCZOS)
    k = big.size[0]/w; view = dict(view)
    lin = lambda im: np.where((x := np.asarray(im, np.float32)/255) <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)
    grow = lambda a, mode=Image.BICUBIC: np.asarray(Image.fromarray(a).resize(big.size, mode))
    ref, cur = (lin(Image.open(p).convert('RGB')) for p in (reference, view['image_path']))
    if ref.shape != cur.shape:
        raise ValueError('reference and bake view differ in size')
    if np.abs(ref-cur).max() > 0:
        from scipy.ndimage import gaussian_filter
        ratio = np.log(cur+.004)-np.log(ref+.004)                       # smooth by construction; the blur removes 8-bit steps
        ratio = np.stack([grow(gaussian_filter(ratio[..., c], 1.)) for c in range(3)], -1)
        y = np.clip(lin(big)*np.exp(ratio), 0, 1); y = np.where(y <= .0031308, 12.92*y, 1.055*y**(1/2.4)-.055)
        big = Image.fromarray((y*255+.5).astype(np.uint8))
    path = out/f'bake_full_{index}.png'; big.save(path); view['image_path'] = str(path)
    if view.get('lip_mask_path'):                                       # keeps its values: upper and lower lip
        p = out/f'full_lip_mask_{index}.png'; Image.fromarray(grow(np.asarray(Image.open(view['lip_mask_path']).convert('L')), Image.NEAREST)).save(p); view['lip_mask_path'] = str(p)
    if view.get('openings_mask_path'):
        p = out/f'full_openings_{index}.png'; Image.fromarray(grow(np.asarray(Image.open(view['openings_mask_path']).convert('L')), Image.NEAREST)).save(p); view['openings_mask_path'] = str(p)
    for key in ('exclusion_mask_path', 'foreign_mask_path', 'silhouette_mask_path'):
        if view.get(key):
            m = np.asarray(Image.open(view[key]).convert('L')); p = out/f'full_{key[:-10]}_{index}.png'
            Image.fromarray(((grow(m) >= 128)*255).astype(np.uint8)).save(p); view[key] = str(p)
    if view.get('flat_gain_path'):
        p = out/f'full_flat_gain_{index}.npy'; np.save(p, grow(np.load(view['flat_gain_path']).astype(np.float32), Image.BILINEAR)); view['flat_gain_path'] = str(p)
    if view.get('normals_path'):
        with np.load(view['normals_path']) as z:
            n = z['normals'].astype(np.float32)
        n = np.stack([grow(n[..., c], Image.BILINEAR) for c in range(3)], -1); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        p = out/f'full_normals_{index}.npz'; np.savez_compressed(p, normals=n.astype(np.float16)); view['normals_path'] = str(p)
    if view.get('relight_path'):
        p = out/f'full_relight_{index}.png'; Image.open(view['relight_path']).convert('RGB').resize(big.size, Image.BICUBIC).save(p); view['relight_path'] = str(p)
    view['full_resolution'] = dict(scale=k, size=list(big.size))
    return view, camera.scaled(k)
