"""CPU light estimate and content-addressed batch portrait analysis."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np


def direction(normals, luminance):
    design = np.column_stack([np.ones(len(normals)), normals])
    weights = np.ones(len(normals))
    for _ in range(6):
        coeff = np.linalg.lstsq(design*weights[:, None], luminance*weights, rcond=None)[0]
        residual = abs(luminance-design@coeff)
        weights = np.minimum(1., max(.015, np.median(residual)*1.5)/np.maximum(residual, 1e-7))
    return coeff, float(np.median(residual))


def lighting(scene, out):
    cam = json.loads((scene/'scene.json').read_text())['camera']
    with np.load(scene/'scene_assets.npz') as data:
        p = data['skin_positions'].astype(float)
        tri = data['skin_triangles'].reshape(-1, 3)
    img = cv2.imread(str(scene/'accessory_source.png'))
    a, b, c = p[tri].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
    center = (a+b+c)/3
    x, y, z = center.T
    q = (center-cam['origin'])@np.array(cam['rotation']).T
    i = np.rint(cam['cx']-cam['focal']*q[:, 0]/q[:, 2]).astype(int)
    j = np.rint(cam['cy']+cam['focal']*q[:, 1]/q[:, 2]).astype(int)
    use = ((abs(x) < .061) & (z > -.056) & (normal[:, 2] > .24)
           & (((y > .021) & (y < .048)) | ((y < -.012) & (y > -.046) & (abs(x) > .02)))
           & (i >= 0) & (i < img.shape[1]) & (j >= 0) & (j < img.shape[0]))
    if use.sum() < 50:
        raise ValueError('Insufficient cheek and forehead coverage')
    luma = (img[j[use], i[use]]/255.)**2.2@[.0722, .7152, .2126]
    coeff, residual = direction(normal[use], luma)
    key = coeff[1:]/max(1e-8, np.linalg.norm(coeff[1:]))
    row = dict(samples=int(use.sum()), linear_coefficients=coeff.tolist(), key=key.tolist(),
               median_error=residual)
    (out/'light.json').write_text(json.dumps(row, indent=2))
    return row


def analyze(item):
    scene, out = item
    start = time.perf_counter()
    out.mkdir(exist_ok=True, parents=True)
    from ..face_assets import asset_path
    from ..reconstruction import lid_line
    digest = hashlib.sha256()
    for path in [Path(asset_path('mediapipe')), Path(lid_line.weights_file())]+[scene/f for f in ('scene.json', 'scene_assets.npz', 'accessory_source.png')]+[
            Path(__file__).with_name(f+'.py') for f in ('eye_cpu', 'eye_precision', 'eye_observation', 'eye_identity_fit')]:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
    tag = out/'analysis.sha256'
    cached = tag.exists() and tag.read_text() == digest.hexdigest() and all(
        (out/f).is_file() for f in ('light.json', 'identity.json', 'identity.npz'))
    if not cached:
        tag.unlink(missing_ok=True)
        from .eye_precision import fit
        cv2.setNumThreads(1)
        fit(scene, out)
        lighting(scene, out)
        tag.write_text(digest.hexdigest())
    return dict(name=out.name, cached=cached, seconds=time.perf_counter()-start)


def batch(root, out, workers):
    jobs = [(p, out/p.parent.name[:-4]) for p in sorted(root.glob('*_off/render_1024'))]
    if not jobs:
        raise ValueError('No staged portraits')
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    limit = (available//1048576-3)//2
    if limit < 1 or workers < 1:
        raise ValueError('Need one worker and 5 GiB available')
    with ProcessPoolExecutor(max_workers=min(workers, limit, len(jobs))) as pool:
        records = list(pool.map(analyze, jobs))
    (out/'batch.json').write_text(json.dumps(records, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    batch(**vars(parser.parse_args()))
