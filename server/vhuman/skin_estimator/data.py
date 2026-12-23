"""Training pairs: a photo-like input and the wanted map.

LightMix   MetaHuman renders with one light per image (metahuman/estimator_pack.py). Light adds linearly, so each sample
           mixes a few of them with random strength and colour, then goes through a random camera (exposure, white balance,
           tone curve, blur, noise, JPEG) over a random background.
Pasted     a photo with synthetic cast shadows, shading, colour casts and shine on top. The pair is (altered, original);
           the trainer replaces the original by the model's own output on it for real-photo batches.

Item i is a pure function of (seed, i): resuming at step n gives the batches an uninterrupted run would have seen.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from . import TASK_NAMES

LUM = np.array([.2126, .7152, .0722], np.float32)
BACKDROP = .5           # sRGB grey the maps have outside the head
cv2.setNumThreads(1)


def srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= .0031308, 12.92*x, 1.055*np.power(x, 1/2.4)-.055).astype(np.float32)


def linear(x):
    x = np.clip(x, 0, None)
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)


def read_exr(path):
    import OpenEXR
    ch = OpenEXR.File(str(path)).parts[0].channels
    key = next((k for k in ('RGB', 'RGBA') if k in ch), None)
    img = ch[key].pixels[..., :3] if key else np.stack([ch[c].pixels for c in 'RGB'], -1)
    return np.ascontiguousarray(img.astype(np.float32))


# --- random camera -----------------------------------------------------------------------------------------------------

def light_color(rng, spread=1.):
    """Linear RGB of a black-body-like light (about 2300-10000 K) with a little green/magenta, luminance 1."""
    warm = np.clip(rng.normal(0, .5*spread), -1.1, 1.1)
    c = np.exp(np.array([.55*warm, .02*warm, -.75*warm])+np.array([0, rng.normal(0, .04*spread), 0]))
    return (c/(c @ LUM)).astype(np.float32)


def tone_curve(x, rng):
    """Scene-linear -> display sRGB through one of a few camera-like curves."""
    kind = rng.random()
    if kind < .35:
        y = srgb(np.minimum(x, 1))
    elif kind < .6:                                            # filmic shoulder
        g = 1.25
        y = srgb(np.clip(g*x*(2.51*g*x+.03)/(g*x*(2.43*g*x+.59)+.14), 0, 1))
    else:                                                      # soft clip, then an S-curve
        y = srgb(np.where(x < .7, x, .7+.3*(1-np.exp(-(x-.7)/.3))))
        y = y+rng.uniform(-.5, 1.1)*y*(1-y)*(2*y-1)
    return np.clip(y, 0, 1)**rng.uniform(.88, 1.14)


def camera(lin, rng, *, degrade=True):
    """Exposed scene-linear RGB -> what a phone, studio camera or web JPEG would give (float sRGB)."""
    y = tone_curve(lin, rng)
    grey = (y @ LUM)[..., None]
    y = np.clip(grey+(y-grey)*rng.uniform(.82, 1.2), 0, 1).astype(np.float32)
    return wear(y, rng) if degrade else y


def wear(y, rng):
    """What happens to a photo on its way (float sRGB): resizing, blur, sharpening, noise, JPEG; each only sometimes."""
    h, w = y.shape[:2]
    if rng.random() < .35:                                     # upscaled small image
        s = rng.uniform(.4, .95)
        y = cv2.resize(cv2.resize(y, (max(int(w*s), 8), max(int(h*s), 8)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < .4:
        y = cv2.GaussianBlur(y, (0, 0), rng.uniform(.3, 1.3))
    if rng.random() < .25:                                     # sharpening halo
        y = y+rng.uniform(.2, .9)*(y-cv2.GaussianBlur(y, (0, 0), rng.uniform(.8, 2.)))
    y = np.clip(y, 0, 1)
    if rng.random() < .7:
        read, shot = rng.uniform(0, .012), rng.uniform(0, .02)
        n = rng.normal(0, 1, (h, w, 3)).astype(np.float32)
        if rng.random() < .5:
            n = cv2.GaussianBlur(n, (0, 0), .8)*1.8
        y = np.clip(y+n*np.sqrt(read**2+shot**2*y), 0, 1).astype(np.float32)
    if rng.random() < .7:
        ok, buf = cv2.imencode('.jpg', (y[..., ::-1]*255+.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(62, 98))])
        y = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)/255
    return y


def smooth_noise(h, w, rng, scale):
    """Gaussian field, zero mean and unit variance, features of about `scale` x image width."""
    n = max(int(np.ceil(1/scale))+3, 4)
    f = cv2.resize(rng.normal(0, 1, (n, n)).astype(np.float32), (int(w*n*scale)+1, int(w*n*scale)+1), interpolation=cv2.INTER_CUBIC)
    f = cv2.resize(f, (w, h)) if f.shape[0] < h or f.shape[1] < w else f[:h, :w]
    return (f-f.mean())/max(float(f.std()), 1e-6)


def background(h, w, rng, photos=()):
    """Scene-linear backdrop: plain, gradient, out-of-focus clutter, or a blurred photo."""
    k = rng.random(); base = light_color(rng)*rng.uniform(.01, .9)
    if photos and k < .25:
        img = cv2.imread(str(photos[int(rng.integers(len(photos)))]), cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32)/255
            return cv2.GaussianBlur(linear(img), (0, 0), rng.uniform(1, w/40))*rng.uniform(.3, 1.5)
    if k < .55:
        a = rng.uniform(0, 2*np.pi); yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)/w-.5
        g = np.exp((np.cos(a)*xx+np.sin(a)*yy)*rng.uniform(0, 1.6)-(xx**2+yy**2)*rng.uniform(0, 3))[..., None]
        return (base*g).astype(np.float32)
    out = np.stack([np.exp(.6*smooth_noise(h, w, rng, rng.uniform(.05, .4))) for _ in range(3)], -1)
    return (base*(.6*out.mean(-1, keepdims=True)+.4*out)).astype(np.float32)


# --- synthetic shadows on photos (after Zhang et al. 2020, arXiv 2005.08925) ----------------------------------------------

def shadow_mask(h, w, rng):
    """1 = lit, 0 = shadowed. Random shape, softness that varies over the image, and wider red bleeding at the edge."""
    kind = rng.random()
    if kind < .45:
        m = (smooth_noise(h, w, rng, rng.uniform(.15, .7)) > rng.uniform(-.6, .6)).astype(np.float32)
    elif kind < .65:                                           # blinds, branches
        a = rng.uniform(0, np.pi); yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)/w
        t = np.cos(a)*xx+np.sin(a)*yy+.03*smooth_noise(h, w, rng, .3)
        m = (np.sin(2*np.pi*(t*rng.uniform(2, 9)+rng.random())) > rng.uniform(-.7, .5)).astype(np.float32)
    elif kind < .85:                                           # hat brim, hand, object
        m = np.ones((h, w), np.float32); c = rng.uniform(.1, .9, 2)*[w, h]; n = int(rng.integers(3, 9))
        r = rng.uniform(.15, .55, n)*w; th = np.sort(rng.uniform(0, 2*np.pi, n))
        cv2.fillPoly(m, [np.stack([c[0]+r*np.cos(th), c[1]+r*np.sin(th)], -1).astype(np.int32)], 0.)
    else:                                                      # leaves
        m = (smooth_noise(h, w, rng, .06)+.7*smooth_noise(h, w, rng, .02) > rng.uniform(-.4, .4)).astype(np.float32)
    lo = w*rng.uniform(.0008, .006); hi = lo*rng.uniform(1.5, 14)
    mix = np.clip(.5+.7*smooth_noise(h, w, rng, .5), 0, 1)
    m = cv2.GaussianBlur(m, (0, 0), lo)*(1-mix)+cv2.GaussianBlur(m, (0, 0), hi)*mix
    s = w*rng.uniform(.0005, .004)
    return np.stack([cv2.GaussianBlur(m, (0, 0), s*k) for k in (3., 1.4, 1.)], -1)


def alter_light(lin, rng):
    """Cast shadows, smooth shading, a second light colour and shine on a scene-linear photo. The original look is the target."""
    h, w = lin.shape[:2]
    gain = np.ones((h, w, 3), np.float32)
    if rng.random() < .8:
        for _ in range(int(rng.integers(1, 3))):
            depth = rng.uniform(.12, .75)*light_color(rng, .5)
            gain *= depth+(1-depth)*shadow_mask(h, w, rng)
    if rng.random() < .8:
        a = rng.uniform(0, 2*np.pi); yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)/w-.5
        g = rng.uniform(0, 1.6)*(np.cos(a)*xx+np.sin(a)*yy)*2+rng.uniform(0, .35)*smooth_noise(h, w, rng, rng.uniform(.2, .5))
        gain *= np.exp(g)[..., None]
    if rng.random() < .35:
        mix = 1/(1+np.exp(-3*smooth_noise(h, w, rng, .6)))[..., None]
        gain *= light_color(rng, 1.2)*mix+light_color(rng, 1.2)*(1-mix)
    out = lin*gain
    if rng.random() < .6:                                      # shine follows the photo's own brighter, smoother parts
        y = lin @ LUM; hot = np.clip((y-np.percentile(y, 70))/max(float(np.percentile(y, 97)-np.percentile(y, 70)), 1e-4), 0, 1)
        hot = cv2.GaussianBlur(hot, (0, 0), w*.01)*np.exp(.35*smooth_noise(h, w, rng, .015))
        out = out+rng.uniform(0, .45)*(hot*gain.mean(-1))[..., None]*light_color(rng, .6)
    return out.astype(np.float32)


# --- datasets --------------------------------------------------------------------------------------------------------------

def to_tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()*2-1


def cut(images, box, size, flip):
    """Crop (y, x, side) and resize every HxWxC array to size; flip mirrors left-right."""
    y, x, s = box; out = []
    for im in images:
        c = cv2.resize(im[y:y+s, x:x+s], (size, size), interpolation=cv2.INTER_AREA if s >= size else cv2.INTER_CUBIC)
        out.append(c[:, ::-1] if flip else c)
    return out


def crop_box(rng, h, w, zoom, skin=None):
    """Square crop (y, x, side), side between zoom and 1 times the short edge (small crops as likely as large ones), so the model also
    sees skin at the photo's own resolution, as it does in infer.Estimator.large. A crop shows a fifth of skin when it can."""
    for _ in range(8):
        side = int(min(h, w)*np.exp(rng.uniform(np.log(zoom), 0))); box = (int(rng.integers(h-side+1)), int(rng.integers(w-side+1)), side)
        if skin is None or skin[box[0]:box[0]+side, box[1]:box[1]+side].mean() > .2:
            break
    return box


class Pasted(torch.utils.data.Dataset):
    """(altered photo, original photo) pairs from ordinary portraits; the albedo task only.

    tones: tone.json of photo_tone.build, with the estimator's earlier albedo and masks of the same photos in `answers`. Then the photos held out
    for testing are left out, the loss looks at the head, and where the skin's real brightness was measured the item carries it as 'tone' (mean
    luminance the bare skin of this crop should have, else NaN). `measured` is the share of items with such a photo; dark and light skin come equally often."""

    def __init__(self, photos, size, *, seed=0, length=1 << 30, tones=None, answers=None, measured=.7):
        self.size, self.seed, self.length, self.answers, self.measured = size, seed, length, answers, measured
        self.tones = json.loads(Path(tones).read_text()) if tones else {}
        self.photos = [str(p) for p in photos if not tones or (Path(p).stem in self.tones and not self.tones[Path(p).stem]['test'])]
        if not self.photos:
            raise ValueError('no photos')
        lum = np.array([self.tones.get(Path(p).stem, {}).get('lum') or np.nan for p in self.photos], float); known = np.isfinite(lum)
        self.known = np.flatnonzero(known); self.other = np.flatnonzero(~known)
        self.share = balance(np.log(lum[known]), .12) if known.any() else None

    def __len__(self):
        return self.length

    def pick(self, rng):
        if not len(self.known) or (len(self.other) and rng.random() >= self.measured):
            return int(self.other[int(rng.integers(len(self.other)))])
        return int(rng.choice(self.known, p=self.share))

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, 7, i)); path = Path(self.photos[self.pick(rng)]); note = self.tones.get(path.stem)
        read = lambda p: cv2.imread(str(p), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)/255
        img = read(path); h, w = img.shape[:2]; layers = [img]; zoom = float(np.clip(.8*self.size/min(h, w), .25, .8))
        if note:
            masks = read(Path(self.answers)/f'{path.stem}_masks.png'); layers += [masks, (linear(read(Path(self.answers)/f'{path.stem}_albedo.png')) @ LUM)[..., None]]
        box = crop_box(rng, h, w, zoom, masks[..., 2] if note else None)
        clean, *more = cut(layers, box, self.size, rng.random() < .5); clean = np.clip(clean, 0, 1); one = np.ones((self.size, self.size), np.float32)
        head = weight = one; tone = np.nan
        if note:
            _, scalp, head = np.moveaxis(np.clip(more[0], 0, 1), -1, 0); weight = (.05+.95*head)*(1-.85*scalp); bare = (head > .8) & (scalp < .1)
            if note['lum'] and bare.mean() > .02:              # brighter and darker parts of the face keep their place around the measured median
                tone = note['lum']*float(more[1].reshape(self.size, self.size)[bare].mean())/note['answer']
        lin = alter_light(linear(clean), rng)*np.exp(rng.normal(0, .35))*np.exp(rng.normal(0, .06, 3))
        dirty = camera(lin.astype(np.float32), rng); plane = lambda v: torch.from_numpy(np.ascontiguousarray(v, np.float32))[None]
        return dict(photo=to_tensor(dirty), target=to_tensor(clean), weight=plane(weight), task=0, real=True, tone=np.float32(tone), skin=plane(head))


def balance(x, width, target=None):
    """Probability per item so that the values x are drawn evenly over their range (or like target(x)); no item more than 5 x its fair share."""
    density = np.exp(-.5*((x[:, None]-x[None])/width)**2).mean(1); w = (np.ones(len(x)) if target is None else target(x))/density
    w = w/w.mean(); w = np.minimum(w, 5.); return w/w.sum()


class LightMix(torch.utils.data.Dataset):
    """MetaHuman looks rendered one light at a time, under <root>/<split>/<look>/ (layout: metahuman/estimator_pack.py).

    even_tones: draw light and dark skin equally often (usual_tones). As generated, 39 % of the looks are darker than any but the darkest real skin."""

    def __init__(self, root, split, size, *, tasks=(.6, .25, .15), seed=0, length=1 << 30, backgrounds=(), task=None, room_share=.2, even_tones=False):
        self.looks = sorted(p.parent for p in (Path(root)/split).glob('*/look.json'))
        if not self.looks:
            raise ValueError(f'no looks under {root}/{split}')
        self.size, self.tasks, self.seed, self.length, self.task = size, np.cumsum(tasks), seed, length, task
        rooms = [p for p in self.looks if p.name.startswith('room_')]                 # Cycles images: one light setup each, so a fixed share
        self.groups = [(room_share, rooms), (1-room_share, [p for p in self.looks if not p.name.startswith('room_')])]
        self.groups = [(w, g) for w, g in self.groups if g]
        self.backgrounds = [str(p) for p in backgrounds]
        self.meta = {}
        tone = look_tones(Path(root), split, self.looks) if even_tones else None
        self.shares = [balance(np.array([lightness(tone[p.name]) for p in g]), 3., usual_tones) if even_tones and len(g) > 9 else None for _, g in self.groups]

    def __len__(self):
        return self.length

    def lights(self, look):
        if look not in self.meta:
            d = json.loads((look/'lights.json').read_text())
            self.meta[look] = {c: [l['kind'] for l in v] for c, v in d['cameras'].items()}
        return self.meta[look]

    @staticmethod
    def recipe(kinds, rng, mode=None):
        """{light index: (strength, colour)}. mode < .25 soft, < .5 hard key, < .88 key + fill, else two light colours."""
        by = lambda *k: [i for i, v in enumerate(kinds) if v.split('+')[0] in k]
        pick = lambda ids, n: rng.choice(ids, min(n, len(ids)), replace=False).tolist()
        rooms = by('room')                                     # Cycles image of a whole room (metahuman/estimator_cycles.py): used as it is
        if rooms:
            return {pick(rooms, 1)[0]: (1., np.ones(3, np.float32))}
        soft, large, medium, small = by('soft'), by('large'), by('medium'), by('small')
        draw = rng.random(); mode = draw if mode is None else mode; main = light_color(rng); out = {}
        if mode < .25:
            for i in soft:
                out[i] = (rng.uniform(.4, 1.), main)
            for i in pick(large, 1):
                out[i] = (rng.uniform(0, .8), light_color(rng))
        else:
            key = pick(small+medium if mode < .5 else large+medium, 1)[0]
            out[key] = (1., main)
            fill = rng.uniform(0, .12) if mode < .5 else rng.uniform(.03, .6)
            tint = light_color(rng, 1.4 if mode > .88 else .7)
            for i in soft:
                out[i] = (fill*rng.uniform(.3, 1.), tint)
            for i in pick([j for j in range(len(kinds)) if j not in out], int(rng.integers(0, 3))):
                out[i] = (rng.uniform(.05, .9), light_color(rng, 1.6 if mode > .88 else .8))
        return out

    def lit(self, look, cam, rng, skin, mode=None, albedo=None):
        """Mixed scene-linear image whose skin has median luminance 1, and the mean light colour."""
        total, tint = 0., np.zeros(3, np.float32)
        for i, (k, c) in self.recipe(self.lights(look)[cam], rng, mode).items():
            if k <= .01:
                continue
            img = read_exr(look/f'{cam}_L{i:02d}.exr')
            level = float(np.percentile((img @ LUM)[skin], 80))
            if level <= 1e-5:
                continue
            total = total+img*(c*(k/level)); tint += k*c
        if np.isscalar(total):                                 # every chosen light missed the face
            total = read_exr(look/f'{cam}_L00.exr'); tint = np.ones(3, np.float32)
        if albedo is not None and 'room' in self.lights(look)[cam]:                  # its light colour is in the picture: read it off the skin
            tint = np.median(total[skin], 0)/np.maximum(np.median(albedo[skin], 0), 1e-4)
        return total/max(float(np.median((total @ LUM)[skin])), 1e-5), tint/max(float(tint @ LUM), 1e-6)

    def scene(self, look, cam, rng, mode=None):
        """One camera at full size: exposed scene-linear photo, linear base colour, masks {skin, facial, scalp, alpha}."""
        rgba = cv2.imread(str(look/f'{cam}_masks.png'), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0, 3]].astype(np.float32)/255
        masks = {k: rgba[..., i] for i, k in enumerate(('skin', 'facial', 'scalp', 'alpha'))}
        seen = (masks['skin'] > .9) & (masks['facial'] < .1) & (masks['scalp'] < .1)
        if seen.sum() < 500:
            seen = masks['skin'] > .5
        albedo = np.clip(read_exr(look/f'{cam}_albedo.exr'), 0, 1)
        lit, tint = self.lit(look, cam, rng, seen, mode, albedo)
        # automatic exposure follows the skin only partly, so dark skin still photographs darker
        tone = float(np.median((albedo @ LUM)[seen]))
        level = .20*(max(tone, .01)/.15)**.5*2**rng.normal(0, .45)              # 169 official portraits: exponent .54, scatter .3 stops
        h, w = seen.shape
        lit = lit+background(h, w, rng, self.backgrounds)/max(level, .02)*(1-masks['alpha'][..., None])
        balance = np.exp(-np.log(np.maximum(tint, 1e-3))*rng.uniform(.5, 1.05)+rng.normal(0, .045, 3))
        return (lit*level*balance).astype(np.float32), albedo, masks

    def target(self, look, cam, task, albedo, masks):
        """sRGB-like 0..1 image the model must return for a task, and the per-pixel loss weight."""
        skin, facial, scalp, alpha = (masks[k] for k in ('skin', 'facial', 'scalp', 'alpha'))
        if task == 0:
            out = srgb(albedo)*alpha[..., None]+BACKDROP*(1-alpha[..., None])
        elif task == 1:
            n = read_exr(look/f'{cam}_normal.exr'); out = n/np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)*.5+.5
        else:
            # Strands are thinner than a pixel and cannot be placed one by one: the share of hair around a pixel is asked for, as fine as the bake
            # needs it (facial_hair.matte finds the strands in the photo).
            facial, scalp = (cv2.GaussianBlur(np.asarray(m, np.float32), (0, 0), .004*max(m.shape)) for m in (facial, scalp)); out = np.stack([facial, scalp, skin], -1)
        # skin counts fully; under hair the answer is a guess, and outside the head only the backdrop is asked for
        weight = .05+.95*skin
        # facial hair (brows included) covers about 3 % of the skin: in the pilot its mask was still empty when the scalp hair was learned
        weight = weight*(1-.85*scalp)*(1-.4*facial) if task < 2 else np.maximum(weight, .5)*(1+5*facial)
        return out.astype(np.float32), weight.astype(np.float32)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, 3, i))
        which = -1 if len(self.groups) == 1 or rng.random() >= self.groups[0][0] else 0; group, share = self.groups[which][1], self.shares[which]
        look = group[int(rng.integers(len(group)) if share is None else rng.choice(len(group), p=share))]; cams = sorted(self.lights(look)); cam = cams[int(rng.integers(len(cams)))]
        draw = int(np.searchsorted(self.tasks, rng.random()*self.tasks[-1])); task = draw if self.task is None else self.task
        lin, albedo, masks = self.scene(look, cam, rng)
        target, weight = self.target(look, cam, task, albedo, masks)
        h, w = weight.shape; box = crop_box(rng, h, w, float(np.clip(.8*self.size/min(h, w), .25, .8)), masks['skin']); flip = rng.random() < .5
        lin, target, weight = cut([lin, target, weight], box, self.size, flip)
        if task == 1 and flip:                                 # a mirrored face has mirrored normals
            target = target.copy(); target[..., 0] = 1-target[..., 0]
        return dict(photo=to_tensor(camera(np.maximum(lin, 0), rng)), target=to_tensor(np.clip(target, 0, 1)),
                    weight=torch.from_numpy(np.ascontiguousarray(weight))[None], task=task, real=False,
                    tone=np.float32(np.nan), skin=torch.zeros(1, self.size, self.size))


def lightness(y):
    """CIE L* of a luminance."""
    return 116*np.cbrt(np.maximum(y, .009))-16


def usual_tones(l):
    """How often a skin of lightness L* should be seen: evenly from 31 up, nearly as often at 28 (the darkest real skin), rarely the darker ones the generator
    also makes. With 38 in place of 31 dark skin (.04-.06) came out a third too light after 2,500 steps."""
    return np.where(l < 31, np.exp(-.5*((31-l)/8)**2), 1.)


def look_tones(root, split, looks):
    """{look: median luminance of its skin colour}, kept in <root>/_tones_<split>.json so only new looks are read."""
    from concurrent.futures import ThreadPoolExecutor
    keep = root/f'_tones_{split}.json'; got = json.loads(keep.read_text()) if keep.is_file() else {}; new = [p for p in looks if p.name not in got]

    def read(p):
        m = cv2.imread(str(p/'c00_masks.png'), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0]]; s = (m[..., 0] > 230) & (m[..., 1] < 25) & (m[..., 2] < 25)
        return p.name, float(np.median((read_exr(p/'c00_albedo.exr') @ LUM)[s if s.sum() > 500 else m[..., 0] > 128]))
    if new:
        with ThreadPoolExecutor(4) as pool:
            got.update(pool.map(read, new))
        part = keep.with_suffix(f'.{os.getpid()}.part'); part.write_text(json.dumps(got)); part.replace(keep)
    return {p.name: got[p.name] for p in looks}


class Resumed(torch.utils.data.Sampler):
    """0, 1, 2, ... starting at `start`: item i does not depend on how often the run was restarted."""

    def __init__(self, start, stop):
        self.start, self.stop = start, stop

    def __iter__(self):
        return iter(range(self.start, self.stop))

    def __len__(self):
        return max(self.stop-self.start, 0)


assert TASK_NAMES[0] == 'albedo'      # Pasted and the trainer rely on task 0
