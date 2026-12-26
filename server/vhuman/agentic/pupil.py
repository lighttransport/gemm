"""Size of the pupils from one photo.

Around the middle of the iris, brightness against radius is a step from the dark pupil to the iris. One eye can be fooled by highlights, lashes or a very dark
iris, but both pupils of a person have the same size: the result is the median of the eyes that show a clear step and of a usual size.
"""
import cv2
import numpy as np

from . import eye_bench

LUMA = np.array([.2126, .7152, .0722], np.float32)
USUAL = .36                                    # pupil radius / iris radius, as seen from outside
MAGNIFIED = 1.13                               # the cornea shows the pupil this much larger than it is (an opening of .50 in our textures is seen as .55 to .6)
STEP = .08                                     # smallest step of the brightness (gamma 2.2, 0..1) that counts as a pupil
RADIUS = 60                                    # of the iris in the resampled picture


def measure(photo, ring, iris):
    """dict(ratio, step) of one eye as seen, or None. photo: uint8 RGB; ring: lid points; iris: (x, y, radius), photo pixels."""
    n = int(RADIUS*2.4); zoom = RADIUS/iris[2]; o = np.asarray(iris[:2], float)-n/2/zoom
    up = cv2.warpAffine(np.float32(photo)/255, np.float32([[zoom, 0, (.5-o[0])*zoom-.5], [0, zoom, (.5-o[1])*zoom-.5]]), (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros((n, n), np.uint8); cv2.fillPoly(mask, [np.round((np.asarray(ring, float)-o)*zoom).astype(np.int32)], 1); mask = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    y, x = np.nonzero(mask); g = (np.clip(up, 0, 1)**2.2 @ LUMA)[y, x]**(1/2.2); edges = np.linspace(0, .85, 35); middle = (edges[1:]+edges[:-1])/2; sizes = np.linspace(.15, .7, 45); best = None
    soft = 1/(1+np.exp(-np.clip((middle-sizes[:, None])/.03, -50, 50)))
    for dx in np.linspace(-.12, .12, 5):
        for dy in np.linspace(-.12, .12, 5):
            k = np.digitize(np.hypot(x+.5-n/2-dx*RADIUS, y+.5-n/2-dy*RADIUS)/RADIUS, edges)-1; order = np.argsort(k, kind='stable'); at = np.searchsorted(k[order], np.arange(len(middle)+1)); size = np.diff(at); ok = size >= 3
            if ok.sum() < 20 or not ok[middle < .15].any():
                continue
            p = np.array([np.quantile(g[order[a:b]], .4) if b-a >= 3 else 0. for a, b in zip(at, at[1:])])[ok]; w = np.sqrt(size[ok]); total = (((p-np.average(p, weights=w*w))*w)**2).sum()
            for s, h in zip(sizes, soft[:, ok]):
                a = np.stack([1-h, h], 1)*w[:, None]; q = np.linalg.lstsq(a, p*w, rcond=None)[0]; e = ((a@q-p*w)**2).sum()/max(total, 1e-9)
                if q[1] > q[0] and (best is None or e < best[0]):
                    best = e, s, q[1]-q[0]
    return None if best is None else dict(ratio=float(best[1]), step=float(best[2]))


def combine(found):
    """Seen ratio from the measurements of the eyes."""
    return float(np.median([v['ratio'] for v in found if v and v['step'] >= STEP]+[USUAL]))


def estimate(photo, eyes):
    """dict(ratio as seen, eyes). eyes: the fit document's list of dict(side, center, radius)."""
    rings = eye_bench.rings_of(photo); found = {e['side']: measure(photo, rings[e['side']], (*e['center'], e['radius'])) for e in eyes}
    return dict(ratio=combine(found.values()), eyes=found)


def apply(optical, photo, eyes, eye_params):
    """Set the pupils of optical/eyes.json to the size in the photo. Returns the estimate, also kept in eyes.json. Run it before iris_colour.apply, which looks at the iris outside the pupil."""
    import json
    from pathlib import Path
    from ..eye import params as schema
    f = Path(optical)/'eyes.json'; document = json.loads(f.read_text()); got = estimate(photo, eyes); group = document.setdefault('eye_param_overrides', {}).setdefault('pupil', {})
    scale = {**eye_params.get('pupil', {}), **group}.get('scale', 1.); group['dilation'] = float(np.clip(got['ratio']/MAGNIFIED/schema.P_REF/scale, .25, 2.)); document['pupil'] = got; f.write_text(json.dumps(document, indent=2)); return got
