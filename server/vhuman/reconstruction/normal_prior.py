"""GNM-UV skin normal prior (metahuman/normal_prior_fit.py output, normal_prior_v1.npz) for the skin bake.

Stored on tangent xy (Blender convention, green = +V up; z = sqrt(1 - x^2 - y^2)):
  mean_xy = lf_xy + detail_xy. lf_xy is mostly the MetaHuman-vs-GNM mesh shading difference, so only detail_xy (pores,
  wrinkles, creases) transfers to a reconstructed GNM head; basis/sigma are the PCA of the full xy maps.
"""
from pathlib import Path

import numpy as np

# Prior detail gain for the bake (2026-12-20, mh-texsource.md "Pore-level normal detail"): the PCA mean detail is an
# average over ~450 MetaHumans and so is shrunk; x1.1 lowers the angular error to MH GT on 23/24 held-out non-bench
# MetaHumans (2.969 -> 2.940 deg) and on the bench (observed 3.467 -> 3.433, filled 2.425 -> 2.390). x1.5 is worse.
DETAIL_GAIN = 1.1


def enlarge(x, k):
    """Bilinear enlargement of (H, W[, C]) by the integer k, texel centres aligned."""
    from scipy.ndimage import map_coordinates
    h, w = x.shape[:2]; yy, xx = np.mgrid[:h*k, :w*k].astype(np.float32); at = [(yy+.5)/k-.5, (xx+.5)/k-.5]
    f = lambda a: map_coordinates(a.astype(np.float32), at, order=1, mode='nearest')
    return f(x) if x.ndim == 2 else np.stack([f(x[..., c]) for c in range(x.shape[-1])], -1)


class NormalPrior:
    def __init__(self, path):
        self.path = Path(path)
        z = np.load(self.path)
        self.res = int(z['res'])
        self.mask = z['mask'].astype(bool)
        self.maps = {k: z[k].astype(np.float32) for k in ('mean_xy', 'detail_xy', 'lf_xy')}
        self.convention = str(z['convention'])

    def xy(self, res, which='detail_xy', gain=1.):
        """(res,res,2) tangent xy at a power-of-two divisor or an integer multiple of the prior res; zero (flat) outside the
        prior mask. Slopes do not change with the texture size; a larger map is smoother than its texels, not sharper."""
        x = self.maps[which]*gain
        m = self.mask.astype(np.float32)
        f = self.res//res
        if res > self.res and res % self.res == 0:
            k = res//self.res; den = enlarge(m, k)
            x = enlarge(x*m[..., None], k)/np.maximum(den, 1e-6)[..., None]; x[den < .5] = 0
        elif f*res != self.res:
            raise ValueError(f'bake res {res} must divide the normal prior res {self.res} or be a multiple of it')
        elif f > 1:
            num = (x*m[..., None]).reshape(res, f, res, f, 2).sum((1, 3))
            den = m.reshape(res, f, res, f).sum((1, 3))
            x = num/np.maximum(den, 1e-6)[..., None]
            x[den < .5*f*f] = 0
        else:
            x = np.where(self.mask[..., None], x, 0)
        r = np.linalg.norm(x, axis=-1, keepdims=True)
        return x*np.minimum(1, .95/np.maximum(r, 1e-9))          # keep z > .3

    def normal(self, res, which='detail_xy', gain=1.):
        return to_normal(self.xy(res, which, gain))


def to_normal(xy):
    """Tangent xy (...,2) -> unit normal (...,3), |xy| capped at .95 (z > .3)."""
    r = np.linalg.norm(xy, axis=-1, keepdims=True)
    xy = xy*np.minimum(1, .95/np.maximum(r, 1e-9))
    return np.concatenate([xy, np.sqrt(np.clip(1-(xy**2).sum(-1, keepdims=True), 0, 1))], -1)


class PoreLayer:
    """Synthetic pore-scale tangent xy at 1024 (normal_pores_v1.npz, fit_pores): the band-0..1-texel residual of real
    MetaHuman normal maps over the prior, summed over N exemplars / sqrt(N) (spectrum and per-region amplitude of MH
    pores, no single identity's moles or scars). Not subject-specific: it raises the angular error to GT (pores are
    uncorrelated with the subject's), so the bake keeps it opt-in for rendering (highlight break-up)."""
    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path) as z:
            self.res = int(z['res'])
            self.xy_ = z['pores_xy'].astype(np.float32)
            self.band = float(z['band_texels'])
            self.n = int(z['n_exemplars'])

    def xy(self, res, gain=1.):
        f = self.res//res
        if res > self.res and res % self.res == 0:
            return enlarge(self.xy_, res//self.res)*gain
        if f*res != self.res:
            raise ValueError(f'bake res {res} must divide the pore layer res {self.res} or be a multiple of it')
        x = self.xy_ if f == 1 else self.xy_.reshape(res, f, res, f, 2).mean((1, 3))
        return x*gain


def fit_pores(maps, prior_xy, band=1., clip=.25):
    """maps: iterable of (gt tangent normal (H,W,3), valid (H,W)) of training MetaHumans in GNM UV (texture presets
    disjoint from any evaluation subject). Returns the pore layer (H,W,2): masked band-pass 0..band texels of each
    map's xy minus the prior detail, summed over exemplars and divided by sqrt(count) per texel."""
    from scipy.ndimage import gaussian_filter
    acc = np.zeros(prior_xy.shape, np.float64); cnt = np.zeros(prior_xy.shape[:2])
    for n, m in maps:
        r = (np.asarray(n, np.float32)[..., :2]-prior_xy)*m[..., None]
        mf = m.astype(np.float32); den = np.maximum(gaussian_filter(mf, band), 1e-6)
        low = np.stack([gaussian_filter(r[..., c], band)/den for c in range(2)], -1)
        acc += np.where(m[..., None], r-low, 0); cnt += m
    out = acc/np.sqrt(np.maximum(cnt, 1))[..., None]
    out[cnt < 1] = 0
    return np.clip(out, -clip, clip).astype(np.float32)


def encode(n):
    return np.uint8(np.clip(np.rint((np.asarray(n)*.5+.5)*255), 0, 255))
