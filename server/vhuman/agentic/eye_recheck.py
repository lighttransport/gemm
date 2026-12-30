"""Non-destructive aperture repair and iris confidence report for a staged portrait."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .eye_bench import rings_of
from .eye_observation import boundary
from .portrait_detail import lid_curves
from ..reconstruction import lid_fit, lid_line


def local_mask(mask, mask_box, crop):
    x, y, w = crop
    v, u = np.mgrid[:w, :w].astype(np.float32)
    return cv2.remap(mask.astype(np.float32),
                     (u+x-mask_box[0]+.5)*lid_fit.ZOOM-.5,
                     (v+y-mask_box[1]+.5)*lid_fit.ZOOM-.5, cv2.INTER_LINEAR) > .5


def recover(current, candidate, report, ring):
    """Replace only grossly truncated traces, with corroborated local evidence."""
    old = 0. if current is None else np.ptp(np.asarray(current)[:, 0])
    span = np.ptp(ring[:, 0])
    if span <= 0 or old >= .54*span or report['source'] != 'network':
        return False
    if candidate is None or report.get('agrees_with_tracker', 0.) < .6:
        return False
    x, top, bottom = np.asarray(candidate).T
    width = np.ptp(x)
    return bool(max(.68*span, 1.4*old) <= width <= 1.08*span and
                .035 < np.median(bottom-top)/width < .5)


def inspect(root):
    photo = np.asarray(Image.open(root/'geometry/portrait.png').convert('RGB'))
    rings = rings_of(photo)
    traces = lid_line.openings(photo, rings, lid_line.weights_file())
    fit = json.loads((root/'geometry/fit.json').read_text())
    report = json.loads((root/'eyes/report.json').read_text())
    result = {}
    for item in fit['eyes']:
        side = item['side']
        row = report[side]
        if not row.get('box') or side not in traces:
            continue
        x, y, size = row['box']
        mask, box, status = traces[side]
        seen = local_mask(mask, box, (x, y, size))
        candidate = lid_curves(seen)
        change = recover(row.get('aperture'), candidate, status, rings[side])
        if change:
            row['aperture'] = candidate
        crop = photo[y:y+size, x:x+size]
        if crop.shape[:2] != seen.shape or not seen.any():
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)/255
        seed = [item['center'][0]-x, item['center'][1]-y, item['radius']]
        observation = boundary(gray, seen, seed)
        if observation is None:
            lo, hi = np.percentile(gray[seen], [5, 95])
            if hi-lo > .045:
                observation = boundary(np.clip((gray-lo)/(hi-lo), 0., 1.).astype(np.float32),
                                       seen, seed)
        confidence = 0. if not observation else observation['support']
        result[side] = dict(tracker=status, aperture_recovered=change,
                            iris=observation, supported_arc_fraction=confidence,
                            visible_area_px=int(seen.sum()))
    return report, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('roots', type=Path, nargs='+')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    summary = {}
    for root in args.roots:
        name = root.parent.name if root.name == 'root' else root.name
        report, rows = inspect(root)
        summary[name] = rows
        (args.output/f'{name}.json').write_text(json.dumps(report, indent=2))
        print(name, [(s, row['aperture_recovered'], round(row['supported_arc_fraction'], 2))
                     for s, row in rows.items()], flush=True)
    (args.output/'support.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
