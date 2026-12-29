"""Base colour of the iris from one photo. The hue is what the photo shows without the colour of the light. The brightness has two witnesses that err in
opposite ways: the eye white beside the iris stands in the same shade, but veins, lids and lashes darken it, so the iris comes out too bright; the light on the
face says too little about the shade between the lids, so the iris comes out too dark. Their geometric mean is used."""
import cv2
import numpy as np

from . import eye_bench

LUMA = np.array([.2126, .7152, .0722])
WHITE = .28                                    # iris base colour = WHITE * iris / brightness of the eye white. The eye white of a photo is as bright as a surface of this
#                                                base brightness in our renders (median of 12 portraits, .31 on 5 MetaHuman heads; lashes, lids and veins darken it)
DEPTH, VEIL = .67, .010                        # what our rendered eye shows of an iris: DEPTH * base colour (it lies behind the cornea, under the lid) + VEIL (light
#                                                on the cornea); fitted on the well-lit eyes of the portraits with a clear cornea (cornea_shadow=0)
LOWEST, HIGHEST = .003, .3                     # base brightness of irises stays between these


def seen(photo, ring, iris, *, zoom=8):
    """Median linear colours dict(iris, white) of one eye. photo: uint8 RGB; ring: its lid points; iris: (x, y, radius), photo pixels."""
    ring = np.asarray(ring, float); o = ring.min(0)-8; n = int(np.ptp(ring[:, 0])+16)*zoom; x = np.float32(photo)/255; x = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)
    up = cv2.warpAffine(x, np.float32([[zoom, 0, (.5-o[0])*zoom-.5], [0, zoom, (.5-o[1])*zoom-.5]]), (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return eye_bench.colours(up, eye_bench.fill((ring-o)*zoom, n), (np.asarray(iris[:2], float)-o)*zoom, iris[2]*zoom)


def base_colour(iris, white, light=None):
    """light: what a white surface that faces the camera would send back (3), or None if the light is unknown (then only the eye white counts)."""
    iris, white = np.asarray(iris, float), np.asarray(white, float)
    if light is None:
        value = WHITE*iris/max(white@LUMA, 1e-4)
    else:
        light = np.maximum(light, 1e-4); own = iris/light; value = own*np.sqrt(WHITE/max((white/light)@LUMA, 1e-4))
    level = value@LUMA; value = value*max(level-VEIL, .3*level)/(DEPTH*max(level, 1e-9))            # brightness only: taken off each channel, it turns brown red
    return value*np.clip(value@LUMA, LOWEST, HIGHEST)/max(value@LUMA, 1e-9)


def estimate(photo, eyes, light=None):
    """dict(linear, eyes) or None. eyes: the fit document's list of dict(side, center, radius); light: HDR light map of lighting.envmap."""
    rings = eye_bench.rings_of(photo); colour = None
    if light is not None:
        from ..lighting import envmap
        colour = envmap.irradiance(light, np.array([[0, 0, 1.]]))[0]/np.pi
    found = {}
    for eye in eyes:
        got = seen(photo, rings[eye['side']], (*eye['center'], eye['radius']))
        if got['iris'] is not None and got['white'] is not None and np.dot(got['white'], LUMA) > .01:
            found[eye['side']] = dict(got, linear=base_colour(got['iris'], got['white'], colour).tolist())
    if not found:
        return None
    # both irises share one texture; the eye that stands in more light says more
    w = np.array([np.dot(v['white'], LUMA) for v in found.values()])
    rgb = np.asarray([v['linear'] for v in found.values()])
    # A clipped channel contributes zero to the geometric mean, without taking log(0).
    logs = np.log(rgb, out=np.full_like(rgb, -np.inf), where=rgb > 0)
    value = np.exp((logs*w[:, None]).sum(0)/w.sum())
    return dict(linear=value.tolist(), light=None if colour is None else colour.tolist(), eyes=found)


def controls(target, params, textures=None):
    """Iris settings (chart colours, saturation, tint) with which the baked texture has the wanted median colour. textures: a photo iris to tint instead."""
    import copy
    from ..eye import chart
    from ..eye import iris as iris_module
    from ..eye import params as schema
    from ..head.iris_match import color_controls
    target = np.asarray(target, float); p = copy.deepcopy(params); i = p['iris']; tex = textures or iris_module.build(schema.validate(p), 256); aim = np.clip(target*2, .004, .8)          # the tint can only darken
    if textures is None:
        u = np.linspace(0, 1, 101); uu, vv = np.meshgrid(u, u); j, k = np.unravel_index(((np.log(chart.chart_color(uu, vv)+.01)-np.log(aim+.01))**2).sum(-1).argmin(), uu.shape)
        for name, dv in (('primary', .06), ('secondary', -.06)):
            i[f'{name}_color_u'], i[f'{name}_color_v'] = float(u[k]), float(np.clip(u[j]+dv, 0, 1))
    i['global_saturation'], i['global_tint'] = 1., [1., 1., 1.]; i.update(color_controls(target, median(tex, p)))
    return {k: i[k] for k in ('primary_color_u', 'primary_color_v', 'secondary_color_u', 'secondary_color_v', 'global_saturation', 'global_tint')}


def median(textures, params):
    """Median base colour of the ring that seen() looks at."""
    from ..eye import iris as iris_module
    from ..eye import params as schema
    t, phi = np.meshgrid(np.linspace(.55, .85, 24), np.linspace(-.35, np.pi+.35, 180)); return np.median(iris_module.iris_base(textures, t, -phi, schema.validate(params)).reshape(-1, 3), 0)


def apply(optical, photo, eyes, eye_params, light=None):
    """Set the iris of optical/eyes.json (eye_personalize) to the colour in the photo. eyes, eye_params: of the fit document. Returns the estimate, also kept in eyes.json, or None."""
    import json
    from pathlib import Path
    from ..eye import iris as iris_module
    optical = Path(optical); document = json.loads((optical/'eyes.json').read_text()); got = estimate(photo, eyes, light)
    if got is None:
        return None
    params = json.loads(json.dumps(eye_params)); overrides = document.setdefault('eye_param_overrides', {})
    for group, values in overrides.items():
        params.setdefault(group, {}).update(values)
    plate = None
    if document.get('plate'):
        with np.load(optical/document['plate'], allow_pickle=False) as z:
            masks = z['masks'].astype(np.float32); plate = iris_module.IrisTextures(len(masks), masks, iris_module.noise.normal_map(masks[..., 0]*.6, strength=len(masks)/64.), None, 0., z['photo'].astype(np.float32))
    overrides.setdefault('iris', {}).update(controls(got['linear'], params, plate)); document['iris_colour'] = got
    document['cornea_shadow'] = 0.             # DEPTH/VEIL are fitted for a clear cornea: renders of this head must use the same model
    (optical/'eyes.json').write_text(json.dumps(document, indent=2)); return got
