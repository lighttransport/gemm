"""Base colour of the eye white. Its brightness is the same for everybody: lids and lashes shade the eye white, and a brightness matched to what the photo shows
there paints that shade into the eye, which then looks like skin. Its hue comes from the brightest part of the eye white in the photo, without the colour of the
light: light sent back by lids and lashes reddens the shaded parts, but hardly the bright one."""
import numpy as np

USUAL = np.array([.46, .40, .36])              # linear; checked by eye against photos (.70 glares, .36 .21 .17, the median of what photos show, looks like skin)
REDDEST, BLUEST = 1.6, 1.05                    # limits of red and blue relative to green; the least are 1 and .8
TRUST = .7                                     # how far the hue goes from the usual one to the photo's (in logarithms)
LEAST = .1                                     # a white that sends back less of the light than this lies in deep shade and says nothing
LUMA = np.array([.2126, .7152, .0722])


def visible(params):
    """Median colour of the baked eye white where it shows between the lids."""
    from ..eye import params as schema
    from ..eye import sclera
    p = schema.validate(params); edge = p['cornea']['size']; r, phi = np.meshgrid(np.linspace(edge*1.15, edge*2., 24), np.concatenate([np.linspace(-.5, .5, 60), np.pi+np.linspace(-.5, .5, 60)]))
    return np.median(sclera.sampler(sclera.build(p, 512), p)(r, phi).reshape(-1, 3), 0)


def clean(photo, ring, iris, light, *, zoom=8):
    """Colour (3) the brightest part of one eye white has without the light, or None. photo: uint8 RGB; ring: its lid points; iris: (x, y, radius), photo pixels."""
    import cv2
    from . import eye_bench
    ring, iris = np.asarray(ring, float), np.asarray(iris, float); o = ring.min(0)-8; n = int(np.ptp(ring[:, 0])+16)*zoom; x = np.float32(photo)/255; x = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)
    up = cv2.warpAffine(x, np.float32([[zoom, 0, (.5-o[0])*zoom-.5], [0, zoom, (.5-o[1])*zoom-.5]]), (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.erode(np.uint8(eye_bench.fill((ring-o)*zoom, n)), np.ones((int(.1*iris[2]*zoom) | 1,)*2, np.uint8)) > 0; c = (iris[:2]-o)*zoom; y, x = np.indices((n, n)); r = np.hypot(x-c[0], y-c[1])/(iris[2]*zoom)
    v = up[inside & (r > 1.15) & (r < 2.1)]
    if len(v) < .1*(iris[2]*zoom)**2:
        return None
    level = v@LUMA; low, high = np.quantile(level, [.9, .98]); return np.median(v[(level >= low) & (level <= high)], 0)/np.maximum(light, 1e-4)      # the very brightest are reflections


def personal(found):
    """Base colour of the eye white from what clean() gave for the eyes: brightness of USUAL, hue between the usual one and the photo's."""
    found = [np.asarray(v) for v in found if v is not None and v@LUMA >= LEAST and v.max() < 1.5]
    if not found:
        return USUAL
    w = np.array([v@LUMA for v in found]); hue = lambda v: np.log(np.maximum(v[..., [0, 2]], 1e-5)/np.maximum(v[..., 1:2], 1e-5)); usual = hue(USUAL)
    seen = (hue(np.stack(found))*w[:, None]).sum(0)/w.sum(); red, blue = np.exp(usual+TRUST*(seen-usual)); value = np.array([np.clip(red, 1., REDDEST), 1., np.clip(blue, .8, BLUEST)])
    return value*(USUAL@LUMA)/(value@LUMA)


def estimate(photo, eyes, light):
    """Base colour from a uint8 RGB photo, the fit document's list of dict(side, center, radius) and the HDR light map of lighting.envmap."""
    from . import eye_bench
    from ..lighting import envmap
    rings = eye_bench.rings_of(photo); facing = envmap.irradiance(light, np.array([[0, 0, 1.]]))[0]/np.pi
    return personal([clean(photo, rings[e['side']], (*e['center'], e['radius']), facing) for e in eyes])


def apply(optical, eye_params, colour=USUAL):
    """Set the eye white of optical/eyes.json. Returns dict(linear, tint)."""
    import json
    from pathlib import Path
    path = Path(optical)/'eyes.json'
    document = json.loads(path.read_text())
    got = set_colour(document, eye_params, colour)
    path.write_text(json.dumps(document, indent=2))
    return got


def set_colour(document, eye_params, colour):
    """Update the reported colour and the renderer tint together in a pending fit."""
    import copy
    params = copy.deepcopy(eye_params)
    overrides = document.setdefault('eye_param_overrides', {})
    for group, values in overrides.items():
        params.setdefault(group, {}).update(values)
    params['sclera'].update(use_custom_tint=True, tint=[1., 1., 1.])
    tint = np.clip(np.asarray(colour)/np.maximum(visible(params), 1e-3), .05, 1.).tolist()
    overrides.setdefault('sclera', {}).update(use_custom_tint=True, tint=tint)
    document['white_colour'] = dict(linear=np.asarray(colour).tolist(), tint=tint)
    return document['white_colour']
