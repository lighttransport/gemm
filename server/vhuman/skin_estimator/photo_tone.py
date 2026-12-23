"""How bright the skin in a real portrait really is: a training target, and a test, for the estimator.

A photo does not say how light its skin is, exposure hides it. Trained on renders alone the estimator put real people in the right order, but all of
them about 1.4 times too dark (2026-12-23). White shirts beside the face, taken alone, mended the average and lost the order: a shirt can be
grey, or stand in other light than the face, and a network that learns from such noise plays safe with one average skin for everyone.

So four signs with unrelated errors are read from every portrait and combined:
  shirt     skin against bright white cloth, which reflects about .85, once the camera's contrast curve is undone; LIGHT and SHINE take off that studio light
            favours the face and that part of what skin returns is shine. It sets the scale of all four
  model     the answer of the estimator that was trained on renders alone. It follows the exposure of the photo a little (EXPOSURE), that is taken out
  teeth     skin around the mouth against the teeth
  redness   darker skin is redder
`combine` takes them as readings of one tone with now and then a large error, and learns the scale and the reliability of each from all portraits together.
Portraits whose signs disagree get no tone. Nothing pulls a tone towards the average, so dark and light skin keep their distance.

    python -m server.vhuman.skin_estimator.photo_tone PHOTOS... --answers DIR --out tone.json      (DIR: infer.py's albedo and masks of the same photos,
                                                                                                    by a model that never saw such a label)
    python -m server.vhuman.skin_estimator.photo_tone --check DIR --labels tone.json                (answers of a trained model against the test photos)
"""
import argparse
import json
from math import lgamma
from pathlib import Path

import cv2
import numpy as np

from .data import LUM, linear, srgb, tone_curve

WHITE, LIGHT, SHINE = .85, 1.33, .03          # reflectance of white cloth; light on the face / light on the shirt; reflectance added by shine
BRIGHT = .68                                  # white cloth photographed darker than this is grey or in shade: its reading is worth next to nothing
EXPOSURE = .13                                # a photo twice as bright moves the model's answer by a factor of 2**.13 (measured on 40 portraits)
SLOPE = .26                                   # from dark to light skin R/G ~ luminance^-SLOPE and B/G ~ luminance^SLOPE (MetaHuman skins)
SIGNS = ('shirt', 'model', 'teeth', 'redness')
UNSURE = .16                                  # spread of the log tone above which a portrait gets none
SKIN, NOSE, CLOTH, MOUTH = 1, 10, 16, 11      # face_parsing labels
NU = 4.                                       # degrees of freedom of the errors: rare large ones are expected
_LEVELS = np.linspace(np.log(.03), np.log(.6), 121)
_GRID = np.geomspace(.002, 3., 1500).astype(np.float32); _CURVES = []


def _scene(skin, white):
    """Skin colour as a share of `white` in the scene, from photographed (linear) colours: median over the camera curves the training uses."""
    if not _CURVES:
        _CURVES.extend(np.maximum.accumulate(tone_curve(_GRID.copy(), np.random.default_rng((5, j))))+np.arange(len(_GRID))*1e-7 for j in range(120))
    s, c = srgb(np.asarray(skin)), np.minimum(srgb(np.asarray(white)), .985)
    return [(np.interp(s, y, _GRID), np.interp(c, y, _GRID)) for y in _CURVES if c.max() < y[-1]-.004]


def from_cloth(skin, cloth):
    """Skin luminance (reflectance) from its photographed colour next to white cloth."""
    return max(float(np.median([WHITE*s/c for s, c in _scene(skin, cloth)], 0) @ LUM)/LIGHT-SHINE, .03)


def measure(rgb, labels, confidence):
    """What a portrait shows (linear, as photographed), or None without a face: skin, the median colour of evenly lit skin; teeth, the luminance of skin
    around the mouth against the teeth; and white cloth under the chin: its colour, its area against the face, how much of it is burnt out."""
    h, w = rgb.shape[:2]; y, x = np.mgrid[0:h, 0:w]; pair = None
    for ids in ((4, 5), (2, 3)):                               # eyes, else brows: where the face is and how large
        found = [np.argwhere((labels == k) & (confidence > .4)) for k in ids]
        if min(map(len, found)) >= 20:
            pair = [f.mean(0) for f in found]; break
    if pair is None:
        return None
    size = float(np.hypot(*(pair[0]-pair[1]))); cy, cx = (pair[0]+pair[1])/2
    shown = rgb.astype(np.float32)/255; light = linear(shown); lum = light @ LUM; top = shown.max(-1); grey = 1-shown.min(-1)/np.maximum(top, 1e-3)
    bare = np.isin(labels, (SKIN, NOSE)) & (confidence > .8); face = bare & (abs(x-cx) < size) & (y > cy-size) & (y < cy+.95*size)
    if face.sum() < 400:
        return None
    lo, hi = np.percentile(lum[face], [45, 75]); out = dict(skin=np.median(light[face & (lum >= lo) & (lum <= hi)], 0))
    mouth = (labels == MOUTH) & (confidence > .5)
    if mouth.sum() > .01*size**2:
        v = lum[mouth]; teeth = mouth & (top < .985) & (lum >= np.percentile(v, 60)) & (lum <= np.percentile(v, 95)) & (grey < .35)
        my, mx = np.argwhere(mouth).mean(0); near = bare & (np.hypot(x-mx, y-my) < .8*size)
        if teeth.sum() > 30 and near.sum() > 100:
            got = _scene(np.median(light[near], 0), np.median(light[teeth], 0)); out['teeth'] = float(np.median([(s @ LUM)/(c @ LUM) for s, c in got])) if got else None
    cloth = (labels == CLOTH) & (confidence > .6) & (abs(x-cx) < 1.1*size) & (y > cy+1.2*size) & (y < cy+4*size)
    if cloth.sum() >= 200:
        white = cloth & (lum > .72*np.percentile(lum[cloth], 97)) & (grey < .13)
        count, parts, stats, _ = cv2.connectedComponentsWithStats(np.uint8(white), connectivity=8)
        if count > 1:
            k = 1+int(np.argmax(stats[1:, 4])); piece = parts == k
            out.update(cloth=np.median(light[piece], 0), area=float(stats[k, 4])/size**2, clipped=float((top[piece] > .985).mean()))
    return out


def usable(m):
    """Enough white cloth, not burnt out, bright, and brighter than the skin."""
    return m is not None and 'cloth' in m and m['area'] > .1 and m['clipped'] < .25 and m['cloth'] @ LUM > max(1.2*(m['skin'] @ LUM), BRIGHT)


def signs(m, answer):
    """Logs of the four SIGNS, NaN where one is missing. answer: skin luminance as the model reads it, or None."""
    shown = m['skin'] @ LUM
    return np.array([np.log(from_cloth(m['skin'], m['cloth'])) if usable(m) else np.nan, np.log(answer)-EXPOSURE*np.log(shown/.36) if answer else np.nan,
                     np.log(m['teeth']) if m.get('teeth') else np.nan, np.log(m['skin'][1]/m['skin'][0])])


def _chance(r, s):
    return lgamma((NU+1)/2)-lgamma(NU/2)-.5*np.log(NU*np.pi)-np.log(s)-(NU+1)/2*np.log1p(r*r/(NU*s*s))


def fit(x, rounds=250):
    """x (N, 4) from `signs` -> offset, slope and error of each sign against the log tone, by maximum likelihood; the tones may be spread in any way. The shirt
    has offset 0 and slope 1."""
    n, K = x.shape; ok = np.isfinite(x); v = np.where(ok, x, 0.); b = np.array([1., 1.1, .7, .4]); s = np.array([.2, .2, .3, .12]); mid = np.nanmedian(x, 0)
    a = mid-b*mid[0]; a[0] = 0; G = _LEVELS; share = np.exp(-.5*((G-mid[0])/.35)**2); share /= share.sum(); soft = np.exp(-.5*((G[:, None]-G[None])/.06)**2); soft /= soft.sum(0)
    for _ in range(rounds):
        L = (_chance(v[:, :, None]-a[None, :, None]-b[None, :, None]*G, s[None, :, None])*ok[:, :, None]).sum(1)+np.log(share)
        W = np.exp(L-L.max(1, keepdims=True)); W /= W.sum(1, keepdims=True); share = soft @ W.mean(0); share /= share.sum()
        for j in range(K):
            y = v[:, j][:, None]; u = W*(NU+1)/(NU+((y-a[j]-b[j]*G)/s[j])**2)*ok[:, j][:, None]
            if j:
                sw, g, gg, r, rg = u.sum(), (u*G).sum(), (u*G*G).sum(), (u*y).sum(), (u*y*G).sum(); b[j] = (sw*rg-g*r)/(sw*gg-g*g); a[j] = (r-b[j]*g)/sw
            s[j] = max(np.sqrt((u*(y-a[j]-b[j]*G)**2).sum()/ok[:, j].sum()), .02)
    return a, b, s


def combine(x, q):
    """Log tone and its spread per portrait from the signs alone. No typical skin is assumed: that would pull dark and light skin together."""
    a, b, s = q; ok = np.isfinite(x); L = (_chance(np.where(ok, x, 0.)[:, :, None]-a[None, :, None]-b[None, :, None]*_LEVELS, s[None, :, None])*ok[:, :, None]).sum(1)
    W = np.exp(L-L.max(1, keepdims=True)); W /= W.sum(1, keepdims=True); m = W @ _LEVELS
    return m, np.sqrt(np.maximum(W @ _LEVELS**2-m*m, 0))


def bare(masks):
    """Skin without hair in the estimator's mask image (H, W, 3: facial hair, scalp hair, head)."""
    return (masks[..., 2] > .8) & (masks[..., 1] < .1) & (masks[..., 0] < .1)


def answer_lum(folder, name):
    """Median skin luminance of the estimator's answer to a photo, or None when the head is hardly seen."""
    read = lambda kind: cv2.imread(str(Path(folder)/f'{name}_{kind}.png'), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)/255
    skin = bare(read('masks'))
    return float(np.median(linear(read('albedo'))[skin], 0) @ LUM) if skin.sum() > 800 else None


def build(photos, answers, out, *, every=8, held_out=()):
    """tone.json: {name: {lum: tone or null, answer: the model's own, test: held out}}. Tests are `held_out` (names), else every eighth photo in order of tone."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as pool:
        got = [g for g in pool.map(_one, [(str(p), str(answers)) for p in photos], chunksize=8) if g]
    x = np.array([g[2] for g in got]); q = fit(x); m, sd = combine(x, q); ok = np.isfinite(x); sure = (sd < UNSURE) & ok[:, 1] & (ok[:, :3].sum(1) > 1)
    for name, j in zip(SIGNS, range(4)):
        print(f'{name:8s} in {ok[:, j].sum():4d} portraits, error x{np.exp(q[2][j]/abs(q[1][j])):.2f} in tone')
    order = [got[i][0] for i in np.argsort(m) if sure[i]]; test = set(held_out) or set(order[every//2::every])
    notes = {name: dict(lum=float(np.clip(np.exp(m[i]), .045, .38)) if sure[i] else None, answer=answer, test=name in test) for i, (name, answer, _) in enumerate(got)}
    Path(out).write_text(json.dumps(notes, indent=1))
    return notes


_PARSER = None


def _one(job):
    global _PARSER
    cv2.setNumThreads(1); path, answers = job; name = Path(path).stem
    if _PARSER is None:
        from ..face_parsing import FaceParser
        _PARSER = FaceParser(threads=1)
    rgb = np.ascontiguousarray(cv2.imread(path, cv2.IMREAD_COLOR)[..., ::-1]); m = measure(rgb, *_PARSER.predict(rgb)); answer = answer_lum(answers, name)
    return (name, answer, signs(m, answer)) if m and answer else None


def check(folder, labels):
    """Lines about answers in `folder` against the measured photos it covers."""
    rows = [(v['lum'], answer_lum(folder, k)) for k, v in labels.items() if v['lum'] and (Path(folder)/f'{k}_albedo.png').is_file()]
    rows = np.array([r for r in rows if r[1]], float).reshape(-1, 2); out = []
    for name, lo, hi in (('all', 0, 9), ('dark', 0, .12), ('brown', .12, .2), ('middle', .2, .3), ('light', .3, 9)):
        r = np.log(rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)])
        if len(r):
            q = r[:, 1]-r[:, 0]; line = f'{name:7s}{len(r):4d} photos: measured {np.exp(r[:, 0].mean()):.3f}, answer x{np.exp(q.mean()):.2f} of it, typical error x{np.exp(np.median(abs(q))):.2f}'
            out.append(line+(f', correlation {np.corrcoef(r.T)[0, 1]:.2f}, slope {np.polyfit(r[:, 0], r[:, 1], 1)[0]:.2f} (1: dark and light keep their distance)' if name == 'all' and len(r) > 9 else ''))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('photos', nargs='*'); p.add_argument('--answers'); p.add_argument('--out'); p.add_argument('--check'); p.add_argument('--labels')
    p.add_argument('--held-out', help='an earlier tone.json whose test photos stay the test photos')
    a = p.parse_args(argv)
    if a.check:
        print('\n'.join(check(a.check, json.loads(Path(a.labels).read_text())))); return
    held = [k for k, v in json.loads(Path(a.held_out).read_text()).items() if v['test']] if a.held_out else ()
    got = build(a.photos, a.answers, a.out, held_out=held); have = [v for v in got.values() if v['lum']]
    print(f'{len(got)} photos, {len(have)} with a sure tone, {sum(v["test"] for v in got.values())} for testing'); print('\n'.join(check(a.answers, got)))


if __name__ == '__main__':
    main()
