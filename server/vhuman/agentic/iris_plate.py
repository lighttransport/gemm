"""Take eyelid skin, lashes and reflections out of an iris picture that was cut from a photo.

An iris looks much the same all the way round. The lower half is rarely covered, so its colour at each distance from the centre says what belongs to the iris. What
differs from it is replaced by the clean part at the mirrored angle, or by the usual colour of that distance where the mirrored part is not clean either.
"""
import cv2
import numpy as np

LUMA = np.array([.2126, .7152, .0722], np.float32)
ANGLES, RINGS = 720, 180
FAR = 1.                                       # colour distance (see `distance`) from which a texel does not belong to the iris
CHROMA, LIGHT = .09, .55                       # one unit of it: difference of the colour shares, and of the logarithm of the brightness


def distance(strip, usual):
    """Colour distance of a (rings, angles, 3) linear strip from the usual colour (rings, 3) of every ring."""
    shares = lambda c: c/np.maximum(c.sum(-1, keepdims=True), 1e-4)
    a, b = strip+.004, usual[:, None]+.004
    return np.hypot(np.linalg.norm(shares(a)-shares(b), axis=-1)/CHROMA, np.log((a@LUMA)/(b@LUMA))/LIGHT)


def usual_colour(strip, below):
    """Median colour of the lower sector per ring, smooth over the rings. Rings of a foreign hue (a reflection that reaches below the pupil) and the outermost
    ones, where the lower lid begins, take the colour of the rings beside them."""
    c = np.median(strip[:, below], 1); shares = c/np.maximum(c.sum(-1, keepdims=True), 1e-4); ring = np.arange(len(c))
    good = (np.linalg.norm(shares-np.median(shares, 0), axis=-1) < CHROMA) & (ring < .88*len(c)); good = np.convolve(~good, np.ones(9), 'same') < .5 if good.mean() > .3 else np.ones(len(c), bool)
    c = np.stack([np.interp(ring, ring[good], c[good, k]) for k in range(3)], -1)
    return np.stack([np.convolve(np.pad(c[:, k], 12, 'edge'), np.full(25, 1/25), 'valid') for k in range(3)], -1)


def clean(photo, masks, *, pupil):
    """photo: sRGB 0..1 [n, n, 3]; masks: [n, n, 4] of the same picture; pupil: radius of its pupil / iris radius. Returns (photo, masks, share of the iris that was replaced)."""
    from ..eye.optics import linear_to_srgb, srgb_to_linear
    n = len(photo); theta = np.arange(ANGLES)*2*np.pi/ANGLES; rho = pupil+(1-pupil)*(np.arange(RINGS)+.5)/RINGS; at = lambda f: np.float32(n/2*(1+rho[:, None]*f)-.5)
    grid = at(np.cos(theta)), at(-np.sin(theta)); strip = cv2.remap(np.float32(srgb_to_linear(np.asarray(photo, float))), *grid, cv2.INTER_LINEAR); layers = cv2.remap(np.float32(masks), *grid, cv2.INTER_LINEAR)
    usual = usual_colour(strip, (theta > np.radians(200)) & (theta < np.radians(340)))
    wrap = lambda x, f, m=60: f(np.concatenate([x[:, -m:], x, x[:, :m]], 1))[:, m:-m]
    # judged on a blurred copy: fibres and crypts stay, wide foreign patches go, with a margin around them
    far = distance(wrap(strip, lambda x: cv2.GaussianBlur(x, (0, 0), 5)), usual) > FAR
    far = wrap(np.uint8(far), lambda x: cv2.dilate(cv2.morphologyEx(x, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))))
    weight = np.clip(wrap(np.float32(far), lambda x: cv2.GaussianBlur(x, (0, 0), 6)), 0, 1)[..., None]
    other = np.roll(np.arange(ANGLES)[::-1], 1); bad = weight[:, other]                                   # the mirrored angle: up and down change places
    plain = np.repeat(usual[:, None], ANGLES, 1); tone = lambda x: wrap(x, lambda y: cv2.GaussianBlur(y, (0, 0), 25)); mirrored = strip[:, other]; mirrored = mirrored*np.clip(plain/np.maximum(tone(mirrored), .002), .3, 3)
    middle = np.repeat(np.median(layers, 1)[:, None], ANGLES, 1); strip = strip*(1-weight)+(mirrored*(1-bad)+plain*bad)*weight; layers = layers*(1-weight)+(layers[:, other]*(1-bad)+middle*bad)*weight
    # back to the picture; the pupil stays as it is
    y, x = np.mgrid[:n, :n]+.5; x, y = x/n*2-1, 1-y/n*2; r = np.hypot(x, y); u, v = np.float32(np.mod(np.arctan2(y, x), 2*np.pi)*ANGLES/2/np.pi+1), np.float32(np.clip((r-pupil)/(1-pupil)*RINGS-.5, 0, RINGS-1)); back = lambda s: cv2.remap(np.concatenate([s[:, -1:], s, s[:, :2]], 1), u, v, cv2.INTER_LINEAR)
    # only what was replaced is written, so the clean part keeps its full resolution
    w = np.where((r > pupil)[..., None], back(weight)[..., None], 0.); new = np.float32(linear_to_srgb(back(strip)))
    return np.float32(photo*(1-w)+new*w), np.float32(masks*(1-w)+back(layers)*w), float(weight.mean())


def apply(optical):
    """Clean the photo iris of optical/eyes.json, if it has one, and keep the first version as iris_plate_raw.npz. Returns the replaced share or None."""
    import json
    from pathlib import Path
    from ..eye.params import P_REF
    optical = Path(optical); f = optical/'eyes.json'; document = json.loads(f.read_text())
    if not document.get('plate'):
        return None
    source = optical/document['plate']
    with np.load(source, allow_pickle=False) as z:
        kept = {k: z[k] for k in z.files}
    np.savez_compressed(optical/'iris_plate_raw.npz', **kept); kept['photo'], kept['masks'], share = clean(kept['photo'], kept['masks'], pupil=P_REF)
    np.savez_compressed(source, **kept); document['plate_replaced'] = share; f.write_text(json.dumps(document, indent=2)); return share
