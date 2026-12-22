"""Real portraits for the pasted-shadow batches: find the face, drop unsuitable photos, crop to head and shoulders.

  python -m server.vhuman.skin_estimator.photos SRC_DIR [SRC_DIR ...] --out DIR

Kept: exactly one face, at least MIN_FACE px high, in colour, evenly lit (left and right cheek within MAX_SIDE, no strong
shine), no larger than MAX_SIZE px after cropping. index.json lists every photo with its numbers and, when dropped, why.
Used so far: official portraits of members of the US Congress (github.com/unitedstates/images, public domain / CC0).
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .data import LUM, linear

MIN_FACE, MAX_SIZE = 240, 1024
MAX_SIDE, MAX_SHINE, MIN_CHROMA = .30, .04, .04
CHEEK_L, CHEEK_R, FOREHEAD = (50, 101, 118, 117, 123), (280, 330, 347, 346, 352), (9, 107, 336, 66, 296)      # MediaPipe mesh points
_TRACKER = None


def measure(rgb, p):
    """Lighting statistics of a face from small patches around landmarks. rgb uint8, p (N, 2) pixels."""
    h = float(np.linalg.norm(p[10]-p[152])); r = max(int(.035*h), 2); lin = linear(rgb.astype(np.float32)/255)
    def patch(ids):
        c = [lin[max(int(y)-r, 0):int(y)+r+1, max(int(x)-r, 0):int(x)+r+1].reshape(-1, 3) for x, y in p[list(ids)]]
        return np.concatenate(c)
    parts = [patch(k) for k in (CHEEK_L, CHEEK_R, FOREHEAD)]; med = [np.maximum(np.median(x, 0), 1e-4) for x in parts]
    y = [float(m @ LUM) for m in med]; skin = np.concatenate(parts); tone = np.median(skin, 0)
    return dict(face=h, side=float(abs(np.log(y[0]/y[1]))), forehead=float(np.log(y[2]/np.mean(y[:2]))),
                shine=float((skin.min(1) > .75).mean()), chroma=float(np.log(tone[0]/max(tone[2], 1e-4))), lum=float(tone @ LUM))


def verdict(m):
    return ('small face' if m['face'] < MIN_FACE else 'greyscale' if abs(m['chroma']) < MIN_CHROMA else 'uneven light' if m['side'] > MAX_SIDE else
            'shine' if m['shine'] > MAX_SHINE else 'exposure' if not .02 < m['lum'] < .75 else '')


def one(job):
    global _TRACKER
    path, out = job
    if _TRACKER is None:
        from ..face_assets import asset_path
        from ..native_landmarks import FaceLandmarker
        _TRACKER = FaceLandmarker(asset_path('mediapipe'), threads=1)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return dict(file=path.name, drop='unreadable')
    img = img[..., ::-1]; h, w = img.shape[:2]; k = min(1400/max(h, w), 1.)
    small = np.ascontiguousarray(cv2.resize(img, (round(w*k), round(h*k)), interpolation=cv2.INTER_AREA) if k < 1 else img)
    faces = _TRACKER.detect(small, blendshapes=False)
    if len(faces) != 1:
        return dict(file=path.name, drop=f'{len(faces)} faces')
    p = faces[0]['landmarks'][:, :2]*[w, h]; m = measure(img, p); row = dict(file=path.name, **{a: round(b, 4) for a, b in m.items()}, drop=verdict(m))
    if row['drop']:
        return row
    side = int(min(2.0*m['face'], w, h)); c = (p[10]+p[152])/2-[0, .1*m['face']]
    x, y = (int(np.clip(c[i]-side/2, 0, (w, h)[i]-side)) for i in (0, 1)); crop = img[y:y+side, x:x+side]
    if side > MAX_SIZE:
        crop = cv2.resize(crop, (MAX_SIZE, MAX_SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out/f'{path.stem}.png'), crop[..., ::-1]); row['size'] = crop.shape[0]
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src', nargs='+', type=Path); p.add_argument('--out', type=Path, required=True); p.add_argument('--workers', type=int, default=12)
    a = p.parse_args(argv); a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for d in a.src for f in d.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, [(f, a.out) for f in files], chunksize=8))
    (a.out/'index.json').write_text(json.dumps(rows, indent=0))
    why = {}
    for r in rows:
        why[r['drop'] or 'kept'] = why.get(r['drop'] or 'kept', 0)+1
    print(', '.join(f'{k}: {v}' for k, v in sorted(why.items(), key=lambda x: -x[1])))


if __name__ == '__main__':
    main()
