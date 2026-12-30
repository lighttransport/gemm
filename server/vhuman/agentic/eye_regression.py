"""Source-pose errors and paired render convergence on unseen views."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def read(path):
    im = cv2.imread(str(path))
    if im is None or im.std() < 1:
        raise ValueError(path)
    return im.astype(np.float32)


def compare(a, b, mask=None):
    if a.shape != b.shape:
        raise ValueError('Image sizes differ')
    diff = abs(a-b)
    if mask is not None:
        diff = diff[mask]
    if not diff.size:
        raise ValueError('Empty evaluation mask')
    return dict(mae_8bit=float(diff.mean()), p95_8bit=float(np.percentile(diff, 95)),
                pixels=int(diff.size//3))


def source(folder, staged, identity):
    x, y, w, h = json.loads((folder/'crop.json').read_text())
    source = read(staged/'accessory_source.png')[y:y+h, x:x+w]
    fit = read(folder/'source.png')
    stats = dict(crop=compare(fit, source))
    with np.load(identity) as arrays:
        for side, row in json.loads(str(arrays['report'])).items():
            left, top, size = row['box']
            v, u = np.nonzero(arrays[side+'_mask'])
            mask = np.zeros((h, w), bool)
            mask[v+top-y, u+left-x] = True
            stats[side] = compare(fit, source, mask)
    return stats


def report(root, staged):
    paths = [root/f'P{i}'/'reference' for i in (7, 8)]
    result = {f'P{i}': source(folder, staged, root/'P8/identity.npz')
              for i, folder in zip((7, 8), paths)}
    folder = paths[1]
    for label in ('novel_-78', 'novel_80', 'heldout_hdr'):
        result[label] = compare(read(folder/(label+'_6.png')), read(folder/(label+'_32.png')))
    for label, size in [('macro_1080', (1080, 1920)), ('macro_4k', (2160, 3840))]:
        if read(folder/(label+'.png')).shape[:2] != size:
            raise ValueError(label)
    result['opening_regressions'] = [s for s in ('left', 'right')
                                     if result['P8'][s]['mae_8bit'] > result['P7'][s]['mae_8bit']]
    (root/'P9/regression.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    print(report(*map(Path, sys.argv[1:])))
