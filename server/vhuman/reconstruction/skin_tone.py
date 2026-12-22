"""Overall brightness of the finished skin atlas.

A single photo does not say how bright skin is: twice the light looks like twice the reflectance. The bake inherits the photo's
exposure, which put light-skinned portraits at .47-.50 linear luminance, above every one of 167 MetaHuman base colours (99th
percentile .39). 'auto' leaves everything up to KNEE alone and bends brighter skin softly towards CEILING; a number or a colour
sets the tone by hand. It is one gain for the whole atlas, so moles, freckles and regional colour keep their ratios.
"""
import numpy as np

LUM = np.array([.2126, .7152, .0722])
KNEE, CEILING = .30, .40


def limit(y):
    """Soft upper limit: identity up to KNEE with slope 1 there, approaching CEILING."""
    y = np.asarray(y, float); r = CEILING-KNEE
    return np.where(y <= KNEE, y, KNEE+r*(1-np.exp(-(np.maximum(y, KNEE)-KNEE)/r)))


def parse(text):
    """'auto', 'none', a linear luminance such as .25, or an sRGB colour '#c58c6a' -> 'auto' | None | float | linear RGB array."""
    if text is None or text in ('none', ''):
        return None
    if text == 'auto':
        return 'auto'
    if isinstance(text, str) and text.startswith('#'):
        if len(text) != 7:
            raise ValueError('skin tone colour must look like #c58c6a')
        c = np.array([int(text[i:i+2], 16) for i in (1, 3, 5)])/255
        return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
    y = float(text)
    if not .01 <= y <= .6:
        raise ValueError('skin tone must be a linear luminance between .01 and .6')
    return y


def apply(colors, face, tone):
    """colors (N, 3) linear; face: bool mask of the photographed texels that define the tone. Returns (colors, report)."""
    target = parse(tone) if isinstance(tone, str) or tone is None else tone
    if target is None or not np.any(face):
        return colors, None
    now = np.maximum(np.median(colors[face], 0), 1e-4); y = float(np.median(colors[face] @ LUM))
    if isinstance(target, np.ndarray):
        gain = np.maximum(target, 1e-4)/now; mode = 'colour set by hand'
    elif isinstance(target, str):
        gain = np.full(3, float(limit(y))/max(y, 1e-4)); mode = f'soft limit (knee {KNEE}, ceiling {CEILING})'
    else:
        gain = np.full(3, target/max(y, 1e-4)); mode = 'luminance set by hand'
    out = colors if np.allclose(gain, 1, atol=1e-9) else np.clip(colors*gain, 0, 1)
    return out, dict(mode=mode, luminance_before=y, luminance_after=float(np.median(out[face] @ LUM)), gain=gain.tolist())
