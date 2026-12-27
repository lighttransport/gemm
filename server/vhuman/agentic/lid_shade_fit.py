"""Strength of the lid shade on the eye white, from how much the photo darkens towards the lids.

The white's base colour stays the same for everybody. Only the falloff near the
lids is allowed to vary, and only when the photo clearly shows more of it than
the usual .4; a weak, occluded or narrow opening keeps the usual value.
"""
import cv2
import numpy as np

from ..reconstruction.eye_contact import lid_falloff

DEFAULT = .4                                     # usual strength of skin_profile.default_overrides
LEAST = .58                                      # photo falloff must exceed this before we strengthen
GAIN = .8
HIGH = .7                                        # above this the eye white starts to look like skin
CONTRAST = 10.                                   # bright tenth / median white; above this a highlight and deep shadow rule out a fit
IRIS_R_M = .006                                  # anatomical limbus radius (eye/params optics.limbus_radius)
UPPER_M, AROUND_M = .005, .002
LUMA = np.array([.2126, .7152, .0722], np.float32)


def linear(photo):
    """uint8 sRGB photo to scene-linear float32 RGB."""
    x = np.asarray(photo, np.float32)/255
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)


def opening_mask(aperture, box, shape):
    """Filled lid opening from the fitted upper/lower curves (crop pixels), in full-photo pixels."""
    pts = np.asarray(aperture, float)
    x = pts[:, 0]+box[0]; top = pts[:, 1]+box[1]; bottom = pts[:, 2]+box[1]
    poly = np.round(np.concatenate([np.stack([x, top], -1), np.stack([x[::-1], bottom[::-1]], -1)])).astype(np.int32)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    return mask > 0


def ring_mask(ring, shape):
    """Filled opening from a tracker lid ring in photo pixels."""
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.asarray(ring, float)).astype(np.int32)], 1)
    return mask > 0


def fit_strength(luma, free, inside, cx, cy, radius, *, low=.03, high=.98, ceiling=.9, contrast=CONTRAST):
    """Fit the shade strength (s, pixels, spread) that explains luma inside the eye white.

    luma: linear luminance image; free: lid_falloff() of the opening; inside: opening
    mask. A smooth polynomial across the eye absorbs horizontal lighting drift, so
    only the vertical falloff towards the lids sets s. Reflections and lash shadows
    are trimmed away. Returns (None, n, spread) when too little white shows.
    """
    yy, xx = np.indices(luma.shape)
    r = np.hypot(xx-cx, yy-cy)/max(float(radius), 1e-3)
    cand = (np.asarray(inside, bool) & (r > .98) & (r < 3.)
            & (np.abs(xx-cx) < 3.4*radius) & (np.abs(yy-cy) < 2.6*radius))
    if cand.sum() < 80:
        return None, int(cand.sum()), 0.
    levels = luma[cand]
    if np.quantile(levels, .9) > contrast*max(float(np.median(levels)), 1e-4):
        return None, int(cand.sum()), 0.                               # a bright reflection over a shadowed white
    lo, hi = np.quantile(levels, [low, high])
    ok = cand & (luma >= lo) & (luma <= hi)
    vals = luma[ok]; f = free[ok]
    spread = float(np.std(f))
    if len(vals) < 80 or spread < .03:
        return None, len(vals), spread
    log_y = np.log(np.maximum(vals, 1e-4))
    xn = ((xx[ok]-cx)/(2*radius)).astype(float)
    base = np.stack([np.ones_like(xn), xn, xn*xn], -1)                   # no y: that is the lid's falloff
    best = None
    for s in np.linspace(0, ceiling, 91):
        target = log_y - np.log(np.maximum(1-s*(1-f), 1e-4))
        coef, *_ = np.linalg.lstsq(base, target, rcond=None)
        err = np.quantile(np.abs(target - base@coef), .85)               # trimmed absolute residual
        if best is None or err < best[0]:
            best = (err, float(s))
    return best[1], len(vals), spread


def strength_from(s, *, default=DEFAULT, least=LEAST, gain=GAIN, high=HIGH):
    """Map a fitted falloff to a strength: only a clear excess over the usual shade raises it."""
    if s is None or not np.isfinite(s) or s <= least:
        return default
    return float(min(max(default + gain*(s-least), default), high))


def measure(photo, eyes, report=None, *, rings=None):
    """Per-side (s, pixels, spread) of the eye white's darkening towards the lids in the photo.

    eyes: list of dict(side, center, radius) from geometry/fit.json, in photo pixels;
    report: eyes/report.json with fitted aperture curves; rings: optional fallback
    {side: photo-pixel lid ring} as used by eye_bench.
    """
    luma = linear(photo) @ LUMA
    def fitted(e):
        aperture = ((report or {}).get(e['side']) or {}).get('aperture')
        return aperture is not None and len(aperture) > 0
    if rings is None and any(not fitted(e) or 'box' not in ((report or {}).get(e['side']) or {}) for e in eyes):
        from . import eye_bench
        rings = eye_bench.rings_of(photo)
    out = {}
    for e in eyes:
        side, (cx, cy), radius = e['side'], e['center'], float(e['radius'])
        row = (report or {}).get(side) or {}
        if fitted(e):
            mask = opening_mask(row['aperture'], row['box'], luma.shape)
        else:
            mask = ring_mask(rings[side], luma.shape)
        free = lid_falloff(mask, np.ones_like(mask), radius/IRIS_R_M, upper_m=UPPER_M, around_m=AROUND_M)
        out[side] = fit_strength(luma, free, mask, cx, cy, radius)
    return out


def estimate(photo, eyes, report=None, *, rings=None, **kwargs):
    """Per-side lid shade strength from the photo, or the usual .4 where it cannot be measured."""
    return {side: strength_from(s, **kwargs) for side, (s, _, _) in measure(photo, eyes, report, rings=rings).items()}
