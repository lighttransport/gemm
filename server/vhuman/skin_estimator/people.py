"""Same person, different light: does the estimated skin colour stay the same? Real photos, no answer needed.

  python -m server.vhuman.skin_estimator.people --photos DIR --out DIR [--weights RUN | --maps NAME=DIR ...]

DIR/people.json lists {person: [cropped photo, ...]}. Skin colour is read at the same ~60 points of the face in every photo
(MediaPipe mesh, bare skin, turned towards the camera) and compared between two photos of one person:
  lum    brightness factor between the photos (geometric mean, 1 = same)
  R/G, B/G   |log| difference of the colour ratios
  soft   how unevenly the brightness changed over the face, x100: shading or shadow that was left in
  between   how different two people are (brightness, log std) - an estimate that answers the same for everybody scores perfectly
            above and fails here
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from .data import LUM, linear
from .photos import CHEEK_L, CHEEK_R, FOREHEAD

POINTS = tuple(dict.fromkeys((*FOREHEAD, *CHEEK_L, *CHEEK_R, 10, 151, 8, 168, 6, 197, 195, 5, 4, 67, 69, 104, 108, 297, 299, 333, 337, 205, 425, 207, 427,
                              187, 411, 147, 376, 192, 416, 36, 266, 142, 371, 199, 200, 175, 201, 421, 32, 262, 171, 396, 116, 345, 111, 340)))


def read(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)/255


def track(paths):
    from ..face_assets import asset_path
    from ..native_landmarks import FaceLandmarker
    out = {}
    with FaceLandmarker(asset_path('mediapipe'), threads=4) as tracker:
        for path in paths:
            img = np.ascontiguousarray((read(path)*255).astype(np.uint8)); h, w = img.shape[:2]
            faces = tracker.detect(img, blendshapes=False)
            if len(faces) == 1:
                out[str(path)] = faces[0]['landmarks'][:, :3]*[w, h, w]
    return out


def colours(img, p):
    """Linear median colour at POINTS, NaN where the skin turns away. p (478, 3): pixels, z towards the back."""
    lin = linear(img); h = float(np.linalg.norm(p[10, :2]-p[152, :2])); r = max(int(.022*h), 2); out = np.full((len(POINTS), 3), np.nan)
    c = p[[10, 152, 234, 454]].mean(0)+[0, 0, .45*h]                             # rough centre of the head
    n = p[list(POINTS)]-c; n /= np.linalg.norm(n, axis=1, keepdims=True)
    for k, i in enumerate(POINTS):
        x, y = p[i, :2].astype(int)
        if n[k, 2] < -.45 and r <= x < lin.shape[1]-r and r <= y < lin.shape[0]-r:
            out[k] = np.median(lin[y-r:y+r+1, x-r:x+r+1].reshape(-1, 3), 0)
    return np.maximum(out, 1e-4)


def compare(a, b):
    ok = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0]); la, lb = (np.log(x[ok] @ LUM) for x in (a, b)); d = la-lb
    ratio = lambda x, c: np.log(x[ok][:, c]/x[ok][:, 1])
    return dict(points=int(ok.sum()), lum=float(abs(np.median(d))), rg=float(abs(np.median(ratio(a, 0)-ratio(b, 0)))),
                bg=float(abs(np.median(ratio(a, 2)-ratio(b, 2)))), soft=float(100*np.std(d-np.median(d))))


def table(people, points, methods):
    lines = ['| method | pairs | lum x | R/G | B/G | soft | between |', '|---|---|---|---|---|---|---|']; rows = {}
    for m in methods:
        got = []; tone = []
        for person, files in people.items():
            have = [points[m, f] for f in files if (m, f) in points]
            got += [dict(person=person, **compare(a, b)) for a, b in itertools.combinations(have, 2)]
            if have:
                tone.append(np.mean([np.log(np.nanmedian(x @ LUM)) for x in have]))
        rows[m] = got
        if got:
            v = {k: float(np.mean([g[k] for g in got])) for k in ('lum', 'rg', 'bg', 'soft')}
            lines.append(f"| {m} | {len(got)} | {np.exp(v['lum']):.2f} | {v['rg']:.3f} | {v['bg']:.3f} | {v['soft']:.1f} | {np.std(tone):.2f} |")
    return '\n'.join(lines), rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--photos', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--weights', default=None, help='run the estimator on every photo (GPU)')
    p.add_argument('--maps', action='append', default=[], metavar='NAME=DIR', help='colour maps named like the photos')
    p.add_argument('--cap-mib', type=int, default=11264)
    a = p.parse_args(argv); a.out.mkdir(parents=True, exist_ok=True)
    people = json.loads((a.photos/'people.json').read_text()); files = [f for v in people.values() for f in v]
    folder = a.photos/'prepared' if (a.photos/'prepared').is_dir() else a.photos; marks = track([folder/f for f in files])
    maps = {'photo': {f: folder/f for f in files}}
    if a.weights:
        from .infer import main as infer
        infer([str(folder/f) for f in files]+['--weights', a.weights, '--out', str(a.out/'model'), '--tasks', 'albedo', '--cap-mib', str(a.cap_mib)])
        maps['model'] = {f: a.out/'model'/f'{Path(f).stem}_albedo.png' for f in files}
    for spec in a.maps:
        name, d = spec.split('=', 1)
        maps[name] = {f: next((x for x in (Path(d)/f, Path(d)/f'{Path(f).stem}_albedo.png') if x.is_file()), None) for f in files}
    images = {(m, f): read(path) for m, fs in maps.items() for f, path in fs.items() if path is not None and str(folder/f) in marks}
    points = {}
    for (m, f), img in images.items():
        q = marks[str(folder/f)]*(img.shape[1]/read(folder/f).shape[1] if m != 'photo' else 1.); points[m, f] = colours(img, q)
    text, rows = table(people, points, list(maps)); (a.out/'people.md').write_text(text+'\n'); (a.out/'people.json').write_text(json.dumps(rows, indent=1)); print(text)
    from ..sheet import sheet
    cell = lambda im: (cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA)*255).astype(np.uint8)
    grid = [(f'{person}, {Path(f).stem.split("__")[-1]}', [cell(images[m, f]) if (m, f) in images else np.zeros((300, 300, 3), np.uint8) for m in maps])
            for person, fs in people.items() for f in fs]
    sheet(a.out/'people.png', grid, list(maps), 'Same person, different light', [text.splitlines()[0].strip('| ')]+[x.strip('| ') for x in text.splitlines()[2:]])


if __name__ == '__main__':
    main()
