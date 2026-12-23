"""Fine skin detail that the estimator leaves soft, taken from the photo.

The estimator answers with the average of what the skin could look like, and that is softer than skin. The photo has the detail, but mixed
with shading. Per scale band the true detail (brightness, red/green, blue/green) is predicted from the estimate's and the photo's with
weights fitted on training looks whose photos got the noise and JPEG traces of real ones, then raised to the contrast that real skin has.

    python -m server.vhuman.skin_estimator.detail EVAL_DIR [EVAL_DIR ...] --out WEIGHTS_FOLDER     # EVAL_DIR: evaluate.py --sets seen
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

LUM = np.array([.2126, .7152, .0722], np.float32)
BANDS = ((.35, 1.5), (1.5, 5.), (5., 14.))          # mm on the skin
NAME = 'detail_mix.json'


def tones(rgb):
    """Linear RGB -> log luminance, log red/green, log blue/green."""
    rgb = np.maximum(np.asarray(rgb, np.float32), 2e-3)
    return np.stack([np.log(rgb @ LUM), np.log(rgb[..., 0]/rgb[..., 1]), np.log(rgb[..., 2]/rgb[..., 1])], -1).astype(np.float32)


def colour(t):
    """Inverse of tones."""
    r, b = np.exp(t[..., 1]), np.exp(t[..., 2]); g = np.exp(t[..., 0])/(LUM[0]*r+LUM[1]+LUM[2]*b)
    return np.stack([g*r, g, g*b], -1)


def _blur(x, sigma):
    """Gaussian blur; a wide one on a reduced copy (within 1 % of the exact result, many times faster)."""
    k = int(sigma//4)
    if k < 2:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    h, w = x.shape[:2]; small = cv2.resize(x, (max(round(w/k), 1), max(round(h/k), 1)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), np.sqrt((sigma/k)**2-.25)), (w, h), interpolation=cv2.INTER_LINEAR)


def _smooth(x, weight, sigma):
    return _blur(x*weight[..., None], sigma).reshape(x.shape)/np.maximum(_blur(weight, sigma), 1e-4)[..., None]


def bands(t, skin, px_mm):
    """Per band of BANDS the detail (H, W, 3) of `t`, averaged over skin only. skin: (H, W) weight 0..1."""
    w = np.asarray(skin, np.float32); level = {mm: _smooth(t, w, max(mm/px_mm/2, .3)) for band in BANDS for mm in band}
    return [level[a]-level[b] for a, b in BANDS]


def contrast(band, skin, px_mm, reach_mm):
    """Local strength (H, W, 1) of the brightness detail in a band."""
    return np.sqrt(np.maximum(_smooth(band[..., :1]**2, np.asarray(skin, np.float32), max(reach_mm/px_mm, .5)), 1e-12))


def features(estimate, photo, skin, px_mm):
    """Per band: detail of the estimate and of the photo (H, W, 6), and the photo's local contrast (H, W, 1)."""
    own, seen = bands(tones(estimate), skin, px_mm), bands(tones(photo), skin, px_mm)
    return [(np.concatenate([a, b], -1), contrast(b, skin, px_mm, max(1.5, hi/5))) for a, b, (_, hi) in zip(own, seen, BANDS)]


def trust(strength, limit):
    """1 on ordinary skin, towards 0 where the photo has edges stronger than skin: shadow borders, hairs, creases, lips, eyes. There its
    detail is not the skin's, and the estimate is best left as it is."""
    return np.minimum(1, limit/strength)**3


def restore(estimate, photo, skin, px_mm, mix, amount=1.):
    """The estimated skin colour (H, W, 3, linear) with its detail replaced by the weighted one of both images.

    skin: weight 0..1 of bare skin, without facial hair; px_mm: size of a pixel on the face; mix: what `fit` returned."""
    skin = np.asarray(skin, np.float32); W, G = np.asarray(mix['weights'], np.float32), np.asarray(mix['gain'], np.float32)
    inside = np.clip(2*cv2.GaussianBlur(skin, (0, 0), max(1./px_mm, .5))-1, 0, 1)*np.clip(2*skin-1, 0, 1)      # nothing next to eyes, hair, outline
    out = tones(estimate)
    for k, (x, strength) in enumerate(features(estimate, photo, skin, px_mm)):
        out = out+amount*inside[..., None]*trust(strength, mix['limits'][k])*((x @ W[k].T)*G[k]-x[..., :3])
    return np.where(inside[..., None] > 0, colour(out), estimate)


def lip_tint(estimate, photo, lips, skin, px_mm, *, ring_mm=(3., 14.), limit=.35):
    """(estimate with the photo's lip tint, the applied shift in log red/green and blue/green, or None when it could not be measured).

    Lips and the skin around them get the same light, so their contrast in red/green and blue/green carries over from the photo. The
    estimate pulls it towards the lips of its training heads, which are pinker than most people's. The lips' brightness stays: in the
    photo it depends on shading and shine. lips: mask (H, W); skin: weight 0..1 of bare skin."""
    lips = np.asarray(lips) > 0; near = lambda mask, mm, f: f(np.uint8(mask), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*max(round(mm/px_mm), 1)+1,)*2)) > 0
    inner = near(lips, 1., cv2.erode); ring = near(lips, ring_mm[1], cv2.dilate) & ~near(lips, ring_mm[0], cv2.dilate) & (np.asarray(skin) > .5)
    if inner.sum() < 100 or ring.sum() < 200:
        return estimate, None
    own, seen = tones(estimate), tones(photo)
    inner = inner & (seen[..., 0] <= np.percentile(seen[..., 0][inner], 70)) & (np.asarray(photo).max(-1) < .95)         # shine is white
    if inner.sum() < 50:
        return estimate, None
    mid = lambda t: np.median(t[inner], 0)-np.median(t[ring], 0)
    shift = mid(seen)-mid(own)
    if shift[0] > .7:                                                            # much darker around the lips than expected: a beard
        return estimate, None
    shift = np.clip(shift, -limit, [limit, .12, limit])*[0, 1, 1]                # stubble around the mouth is grey and makes the lips look redder than they are
    soft = cv2.GaussianBlur(lips.astype(np.float32), (0, 0), max(1./px_mm, .5))[..., None]
    return np.where(soft > .01, colour(own+(soft*shift).astype(np.float32)), estimate), [round(float(v), 3) for v in shift[1:]]


def _load(cache):
    """Photo and true colour (linear), skin and pixel size of one scored image, cut to the face. The photo gets the noise, blur and JPEG
    traces of real ones: weights fitted on clean renders would trust its finest detail too much and bring the noise into the skin."""
    from .data import linear, wear
    cv2.setNumThreads(1); z = np.load(cache); skin = z['skin']
    if skin.sum() < 4000:
        return None
    yy, xx = np.nonzero(skin); box = slice(max(yy.min()-8, 0), yy.max()+9), slice(max(xx.min()-8, 0), xx.max()+9)
    photo = np.asarray(wear(z['photo'].astype(np.float32)/65535, np.random.default_rng(list(Path(cache).stem.encode()))), np.float32)
    return linear(photo[box]), z['truth'][box].astype(np.float32), skin[box], float(z['px_mm']), box


def _sample(job):
    """Detail at random skin pixels of one scored image: (N, bands, 3 true + 3 estimated + 3 photographed + the photo's local contrast)."""
    from .evaluate import read_pred
    from .data import linear
    pred, cache = job; got = _load(cache)
    if got is None:
        return None
    photo, truth, skin, px, box = got
    yy, xx = np.nonzero(cv2.erode(skin.astype(np.uint8), np.ones((5, 5), np.uint8))); at = np.random.default_rng(0).choice(len(yy), min(4000, len(yy)), replace=False); yy, xx = yy[at], xx[at]
    rows = zip(bands(tones(truth), skin, px), features(linear(read_pred(pred)[box]), photo, skin, px))
    return np.stack([np.concatenate([t, *x], -1)[yy, xx] for t, x in rows], 1)


def fit(x):
    """Weights (bands, 3, 6), contrast gains (bands, 3), limits (bands) and the match r with the true detail, from samples (N, bands, 10)."""
    n = len(BANDS); W, G, r, limits = np.zeros((n, 3, 6)), np.ones((n, 3)), np.zeros((n, 3)), np.percentile(x[..., 9], 90, axis=0)
    for k in range(n):
        t = trust(x[:, k, 9], limits[k]); a = x[:, k, 3:9]; ridge = 1e-4*t.sum()*a.var()*np.eye(6)
        for c in range(3):
            y = x[:, k, c]; W[k, c] = np.linalg.solve((a*t[:, None]).T @ a+ridge, (a*t[:, None]).T @ y); p = a @ W[k, c]
            G[k, c] = np.clip(np.sqrt((t*y*y).sum()/(t*p*p).sum()), 1, 1.7)                      # not further: a weak guess (fine blue/green) is mostly noise
            r[k, c] = np.corrcoef(a[:, c]+t*(G[k, c]*p-a[:, c]), y)[0, 1]
    return dict(bands_mm=BANDS, weights=np.round(W, 4).tolist(), gain=np.round(G, 3).tolist(), limits=np.round(limits, 4).tolist(), r=np.round(r, 3).tolist())


def main(argv=None):
    from .evaluate import CACHE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('scored', nargs='+', type=Path, help='output folders of evaluate.py')
    p.add_argument('--sets', nargs='+', default=['seen'], help='which of their images to fit on')
    p.add_argument('--out', type=Path, required=True, help=f'folder for {NAME}')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args(argv)
    jobs = [(str(f), str(CACHE/f'{s}_{f.name[:-11]}.npz')) for d in a.scored for f in sorted((d/'pred').glob('*_albedo.png')) for s in a.sets if (CACHE/f'{s}_{f.name[:-11]}.npz').is_file()]
    if not jobs:
        raise SystemExit(f'no predictions for the sets {a.sets}')
    with ProcessPoolExecutor(a.workers) as pool:
        x = np.concatenate([x for x in pool.map(_sample, jobs) if x is not None])
    mix = dict(fit(x), images=len(jobs), sets=a.sets)
    a.out.mkdir(parents=True, exist_ok=True); (a.out/NAME).write_text(json.dumps(mix, indent=1))
    print(f'{len(jobs)} images -> {a.out/NAME}'); print('limits', mix['limits'])
    for (lo, hi), g, r in zip(BANDS, mix['gain'], mix['r']):
        print(f'{lo:4.2f}-{hi:4.1f} mm  match with the true detail r {r}  contrast gain {g}')


if __name__ == '__main__':
    main()
