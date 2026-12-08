"""Stage 4a: eyeball appearance, gradient-free.

Iris: eye_personalize (Daugman limbus/pupil, polar unwrap, least-occlusion merge across views, infill) is reused
as is; this stage adds the metrics. Sclera: instead of the hand-written chroma/redness mapping
(eye_personalize.sclera_params, kept as baseline A), CMA-ES searches the procedural sclera parameters (tint a*/b*,
vascularity intensity and coverage) so that a forward render of the procedural sclera, exposure-matched and
downsampled to the photo's scale, reproduces the photo's sclera statistics: median a*, median b* and the
a* spread (p90 - median, the vessel redness cue). Lighting is not albedo, so L* is matched by an exposure gain
and only chroma and spread are scored.

Metrics (eye_metrics): iris polar-strip luma correlation between the merged plate and each source plate on
mutually valid samples, and sclera chroma dE / a* spread error of render vs photo. Limbus/gaze fitting stays in
offline_assets (ocular_fit.fit_eye, bounded least squares on the limbus reprojection) and is not repeated here.
"""
import numpy as np

from ...reconstruction.view_acceptance import srgb_to_lab

MIN_PIXELS = 300   # below this the a* spread is noise (portrait-scale irises give ~30-100 px)

PARAMS = (  # name, lo, hi, default
    ('tint_a', -4., 10., 0.),
    ('tint_b', -4., 16., 0.),
    ('vascularity_intensity', .05, 1.2, .3),
    ('vascularity_coverage', .1, .6, .3),
)


def spec_json():
    return {'stage': 'eyeball_sclera', 'params': [
        {'name': n, 'lo': lo, 'hi': hi, 'default': d, 'region': 'sclera'} for n, lo, hi, d in PARAMS]}


def photo_stats(lab_pixels):
    """Lab pixels (N,3) of exposed sclera -> (median L, median a, median b, a spread)."""
    lab = np.asarray(lab_pixels, float)
    med = np.median(lab, 0)
    return np.array([med[0], med[1], med[2], np.percentile(lab[:, 1], 90) - med[1]])


def sclera_pixels(crop, plate, eye_mask=None):
    """Exposed-sclera Lab pixels of a crop (ring outside the limbus, bright, low chroma, inside the eye label)."""
    h, w = crop.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    s = w / 1024.
    d = np.hypot(xx - plate.limbus.cx * s, yy - plate.limbus.cy * s)
    ring = (d > plate.limbus.r * s * 1.15) & (d < plate.limbus.r * s * 2.4)
    lab = srgb_to_lab(crop)
    m = ring & (lab[..., 0] > 40) & (np.hypot(lab[..., 1], lab[..., 2]) < 30)
    if eye_mask is not None:
        m &= eye_mask
    return lab[m], float(plate.limbus.r * s)


def params_for(v, base=None):
    from ...eye import params as P
    from ...reconstruction.vita_shades import lab_to_linear_rgb
    p = P.defaults() if base is None else {k: dict(x) if isinstance(x, dict) else x for k, x in base.items()}
    tint = np.clip(lab_to_linear_rgb([92., v['tint_a'], v['tint_b']]), 0, 1.2)
    p['sclera'].update(use_custom_tint=True, tint=[float(c) for c in tint],
                       vascularity_intensity=float(v['vascularity_intensity']),
                       vascularity_coverage=float(v['vascularity_coverage']))
    return P.validate(p)


class ScleraObjective:
    """render(values) -> Lab pixels of the procedural sclera at photo scale; metric -> chroma/spread error."""

    def __init__(self, target, limbus_px, *, res=512, seed=0):
        from ...eye import params as P, sclera
        self.target = np.asarray(target, float)
        self.p0 = P.defaults()
        self.tex = sclera.build(self.p0, res)        # structure is independent of the searched colour params
        self.res = res
        c = (np.arange(res) + .5) / res - .5
        self.r_uv = np.hypot(c[None, :], c[:, None])
        # visible sclera band: just outside the cornea to ~2.4 limbus radii (as in the photo ring)
        rc = float(self.p0['cornea']['size'])
        self.band = (self.r_uv > rc * 1.15) & (self.r_uv < min(rc * 2.4, .49))
        # downsample factor so the limbus radius in texture px matches the photo's limbus radius
        self.factor = max(1, int(round(rc * res / max(limbus_px, 1.))))

    def render(self, v):
        from ...eye import optics, sclera
        p = params_for(v, self.p0)
        lin = sclera.colorize(self.tex.masks, self.r_uv, p)
        f = self.factor
        n = self.res // f * f
        small = lin[:n, :n].reshape(n // f, f, n // f, f, 3).mean((1, 3))
        band = self.band[:n, :n].reshape(n // f, f, n // f, f).all((1, 3))
        px = small[band]
        lum = np.median(px @ optics.LUMA)
        # exposure: match the photo's L* (lighting, not albedo)
        from ...reconstruction.vita_shades import lab_to_linear_rgb
        tgt_lum = float(np.asarray(lab_to_linear_rgb([self.target[0], 0, 0])) @ optics.LUMA)
        px = px * (tgt_lum / max(lum, 1e-6))
        srgb = optics.linear_to_srgb(np.clip(px, 0, 1)) * 255
        return srgb_to_lab(srgb)

    def metric(self, lab):
        s = photo_stats(lab)
        return float(np.hypot(s[1] - self.target[1], s[2] - self.target[2]) + abs(s[3] - self.target[3]))


def iris_correlations(plates, merged_strip_valid=None):
    """Mean strip-luma correlation between the least-occluded plate and every other accepted plate."""
    from ...eye import optics
    plates = sorted(plates, key=lambda p: p.quality['occluded'])
    out = []
    for o in plates[1:]:
        both = plates[0].valid & o.valid
        if both.sum() > 200:
            out.append(float(np.corrcoef(plates[0].strip[both] @ optics.LUMA, o.strip[both] @ optics.LUMA)[0, 1]))
    return out

