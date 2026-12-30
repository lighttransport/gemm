"""Evidence recovery on the CPU. Keep the previous fit if new arcs disagree."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

from .eye_identity_fit import observe
from .eye_observation import boundary
from ..face_assets import asset_path
from ..native_landmarks import FaceLandmarker
from ..reconstruction.reference import Camera


def recover(gray, mask, seed):
    if mask.sum() < 80 or seed[2] < 6:
        return None
    lo, hi = np.percentile(gray[mask], [4, 96])
    if hi-lo < .05:
        return None
    image = np.clip((gray-lo)/(hi-lo), 0., 1.).astype(np.float32)
    # Require opposing arcs to survive a change in scale and exposure.
    candidates = []
    for gamma, scale in ((1., 1.), (.7, .94), (1.3, 1.06)):
        fit = boundary(image**gamma, mask, [*seed[:2], scale*seed[2]])
        if fit and fit['support'] >= .35:
            candidates.append(fit)
    if len(candidates) < 2:
        return None
    best = max(candidates, key=lambda a: a['support'])
    if best['support'] < .4:
        return None
    if sum(np.linalg.norm(np.subtract(a['circle'], best['circle'])) < .1*seed[2]
           for a in candidates) >= 2:
        return best


def decompose(gray, mask, circle, height=192, width=512):
    """Remove low-order illumination and gate residuals by valid lid distance."""
    x, y, radius = circle
    u = 2*np.pi*(np.arange(width)+.5)/width
    v = 1.25*(1-(np.arange(height)[:, None]+.5)/height)
    r = (.42+.58*v)*radius
    coords = np.stack((x+r*np.cos(u)-.5, y-r*np.sin(u)-.5), axis=2).astype(np.float32)
    def sample(field):
        return cv2.remap(field.astype(np.float32), coords, None, cv2.INTER_LINEAR)
    values = sample(gray)
    valid = (mask & (gray < .75)).astype(np.uint8)
    distance = sample(cv2.distanceTransform(valid, cv2.DIST_L2, 5))
    confidence = np.clip((distance-1)/2, 0, 1)*np.clip(np.minimum(v-.06, .92-v)*10, 0, 1)
    if confidence.sum() < 50:
        return np.zeros_like(values), np.zeros_like(values)
    design = np.stack(np.broadcast_arrays(np.ones_like(v), v, np.sin(u), np.cos(u),
                                          np.sin(2*u), np.cos(2*u)), axis=2)
    log = np.log(.035+values)
    weights = confidence
    for _ in range(3):
        xw = design*weights[..., None]
        coeff = np.linalg.lstsq(xw.reshape(-1, 6), (weights*log).ravel(), rcond=None)[0]
        residual = log-design@coeff
        weights = confidence*np.minimum(1., .14/np.maximum(abs(residual), 1e-6))
    confidence *= np.clip((.52-residual)*4, 0., 1.)
    return (confidence*residual.clip(-.23, .23)).astype(np.float32), confidence.astype(np.float32)


def joint_fit(scene, side, sphere, circle):
    pars = json.loads((scene/'scene.json').read_text())['camera']
    pars.pop('units', None)
    pars['rotation'] = np.asarray(pars['rotation'])
    cam = Camera(**pars)
    with np.load(scene/'scene_assets.npz') as a:
        p = a[side+'_sclera_positions'][::8].astype(float)
    seed = np.r_[sphere['center_m'], sphere['radius_m'], sphere['axis']]
    def error(z):
        c, r, axis = z[:3], z[3], z[4:]
        xy, depth = cam.project(c+.8*r*axis)
        return np.r_[(np.linalg.norm(p-c, axis=1)-r)/.00015, (xy-circle[:2])/.75,
                     (cam.focal*.39*r/depth-circle[2])/2, (np.linalg.norm(axis)-1)*100,
                     (axis-seed[4:])/.06, (z[:4]-seed[:4])/.00025]
    result = least_squares(error, seed, loss='soft_l1', x_scale='jac')
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Unstable optical fit')
    z = result.x
    return dict(center_m=z[:3].tolist(), radius_m=float(z[3]),
                axis=(z[4:]/np.linalg.norm(z[4:])).tolist(), cost=float(result.cost))


def recover_partial(gray, mask, seed):
    """Search foreshortened apertures while retaining opposing arc requirements."""
    initial = recover(gray, mask, seed)
    if initial is not None or mask.sum() < 80 or seed[2] < 6:
        return initial
    candidates = []
    for scale in (1., 1.6, 2.):
        h, w = gray.shape
        size = (round(w*scale), round(h*scale))
        a = cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC)
        visible = cv2.resize(mask.astype('uint8'), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        for dy in (-.12, 0., .12):
            center = np.array(seed, float)
            center[1] += dy*seed[2]
            for field in (a, a-.58*cv2.GaussianBlur(a, (0,0), .6*seed[2]*scale)):
                result = recover(field, visible, center*scale)
                if result:
                    circle = np.asarray(result['circle'])/scale
                    if np.linalg.norm(circle[:2]-seed[:2]) < .22*seed[2]:
                        candidates.append((circle, result['support'], scale))
    for circle, support, scale in sorted(candidates, key=lambda x: -x[1]):
        if any(s != scale and np.linalg.norm(c-circle) < .09*seed[2] for c, _, s in candidates):
            return dict(circle=circle.tolist(), support=support)


def fit(scene, folder, *, partial=False):
    folder.mkdir(exist_ok=True, parents=True)
    path = scene/'accessory_source.png'
    rows, maps = observe(path, scene)
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    with FaceLandmarker(asset_path('mediapipe'), threads=2) as model:
        pts = model.detect(image, blendshapes=False)[0]['landmarks'][:, :2]*image.shape[1::-1]
    for side, i in [('left', 473), ('right', 468)]:
        row = rows[side]
        x, y, w = row['box']
        gray = cv2.cvtColor(image[y:y+w, x:x+w], cv2.COLOR_RGB2GRAY)/255.
        mask = maps[side+'_mask']
        row['prior_arc'] = row['supported_arc']
        if not row['circle'] and len(pts) >= i+5:
            seed = [*(pts[i]-[x, y]), np.linalg.norm(pts[i+1]-pts[i+3])/2]
            extra = (recover_partial if partial else recover)(gray, mask, seed)
            if extra:
                cx, cy, r = extra['circle']
                row.update(circle=[cx+x, cy+y, r], supported_arc=extra['support'])
        if row['circle']:
            row['joint'] = joint_fit(scene, side, row['sphere'], row['circle'])
            maps[side], maps[side+'_confidence'] = decompose(gray, mask, np.subtract(row['circle'], [x,y,0]))
        else:
            maps[side+'_confidence'] = np.zeros_like(maps[side])
        # Corresponding image-space opening and the width of its dark lid edge.
        cols = np.flatnonzero(mask.any(0))
        if not len(cols):
            row.update(opening_fraction=None, rim_scale=1.)
            continue
        top = mask[:, cols].argmax(0)
        bottom = w-mask[::-1, cols].argmax(0)
        row['opening_fraction'] = float(np.median(bottom-top)/w)
        edge = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1))
        scores = edge[np.maximum(0, top[:,None]-np.arange(1, max(4, w//15))), cols[:,None]]
        row['rim_scale'] = float(np.clip(np.median(scores.argmax(1)+1)/(.023*w), .84, 1.16))
    np.savez_compressed(folder/'identity.npz', report=json.dumps(rows), **maps)
    (folder/'identity.json').write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == '__main__':
    out, staged, cohort = map(Path, sys.argv[1:])
    fit(staged, out)
    results = {}
    for scene in sorted(cohort.glob('*_off/render_1024')):
        name = scene.parent.name[:-4]
        results[name] = fit(scene, out/name)
        print(name, [round(r['supported_arc'], 3) for r in results[name].values()], flush=True)
    (out/'cohort.json').write_text(json.dumps(results, indent=2))
