"""Natural mottling (about 1 to 18 mm: blotches, veins, uneven tan) for filled skin.

The skin prior predicts the most likely skin. That is always smoother than anybody's real skin: at these scales the filled areas
varied half as much as the true ones, and looked waxy beside the photograph. ``add`` brings the missing part from the real
(MetaHuman) skin whose mottling is most like the photographed face: over 98 skins the strength on the rest of the head follows
that of the face (correlation .87 light, .91 red/green). The bank is built by metahuman.skin_mottle_fit; without it nothing happens.
"""
from pathlib import Path

import numpy as np

FINE, WIDE, STEP = .0005, .009, .004                                                     # metres, metres, log units per stored step
LIGHT = np.array([.2126, .7152, .0722], np.float32)


class SurfaceBand:
    """Values minus their surface average over ``WIDE``, with everything below ``FINE`` smoothed away. (N,3) points in metres."""
    def __init__(self, points, seed=0):
        from scipy.sparse import csr_matrix
        from scipy.spatial import cKDTree
        points = np.asarray(points, float); n = len(points)

        def smoother(sigma, pool, k):
            d, j = cKDTree(points[pool]).query(points, k=min(k, len(pool)), distance_upper_bound=2.5*sigma)
            ok = np.isfinite(d); w = np.where(ok, np.exp(-.5*(np.where(ok, d, 0)/sigma)**2), 0).astype(np.float32)
            w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
            rows = np.repeat(np.arange(n), ok.sum(1))
            return csr_matrix((w[ok], (rows, pool[j[ok]])), (n, n))
        pool = np.flatnonzero(np.random.default_rng(seed).random(n) < min(1., 14000/n))          # about 3 mm apart on a head
        self.fine, self.wide = smoother(FINE, np.arange(n), 24), smoother(WIDE, pool, 130)

    def __call__(self, values):
        values = np.asarray(values, np.float32)
        return self.fine @ values - self.wide @ values

    def rms(self, band):
        """(N,) local strength over the channels."""
        return np.sqrt(np.maximum(self.wide @ (band**2).mean(-1), 1e-12))


def strength(band):
    """Robust spread of a (..., N, 3) band: brightness and red/green."""
    x = np.stack([band @ LIGHT, band[..., 0] - band[..., 1]], -1)
    return 1.4826*np.median(np.abs(x - np.median(x, -2, keepdims=True)), -2)


def box(values, yy, xx, res, size):
    """Mean of the texels (yy, xx) in every cell of a size x size atlas, and their number."""
    cell = (yy//(res//size))*size + xx//(res//size); n = np.bincount(cell, minlength=size*size)
    v = np.asarray(values, float).reshape(len(yy), -1)
    return np.stack([np.bincount(cell, v[:, c], size*size) for c in range(v.shape[1])], 1)/np.maximum(n, 1)[:, None], n


class SkinMottle:
    def __init__(self, path):
        z = np.load(path); self.path = Path(path); self.res = int(z['res']); self.mask = z['mask']; self.own = z['own']; self.mean = z['mean']; self.tone = z['tone']

    @classmethod
    def beside(cls, prior_path):
        """The bank that belongs to a skin prior file, or None."""
        path = Path(prior_path).with_name('skin_mottle_v1.npz')
        return cls(path) if path.is_file() else None

    def add(self, points, colors, measured, weight, yy, xx, res, *, target=None, gain=1., fade=.008, limit=1.6):
        """colors (N,3 linear) with mottling on the filled texels (``target``); the photographed ones stay untouched.

        The bank's skin is chosen by brightness and red/green strength on the photographed skin, then scaled to it (at most by
        ``limit``). Only what the fill lacks is added: where the prior already varies as much as skin does, nothing changes."""
        colors = np.asarray(colors, float); measured = np.asarray(measured, bool)
        target = ~measured if target is None else np.asarray(target, bool) & ~measured; s = self.res
        if res % s or measured.sum() < 2000 or not target.any():
            return colors, dict(status='skipped', reason='atlas size' if res % s else 'too little photographed or filled skin')
        log = np.log(np.maximum(colors, 1e-3)); mean, n = box(np.c_[log, points, measured & (np.asarray(weight) > .5)], yy, xx, res, s)
        on = (n >= (res//s)**2/2) & self.mask.ravel(); keep = on[np.flatnonzero(self.mask)]                 # bank texels this head has
        band = SurfaceBand(mean[on, 3:6]); have = band(mean[on, :3]); seen = mean[on, 6] > .95
        if seen.sum() < 500:
            return colors, dict(status='skipped', reason='too little photographed skin')
        some = np.flatnonzero(seen)[::max(1, int(seen.sum()//8000))]; avg = self.mean[keep].astype(np.float32)*STEP
        bank = strength((self.own[:, np.flatnonzero(keep)[some]].astype(np.float32)*STEP + avg[some]))              # (skins, 2)
        mine = strength(have[some]); tone = np.log(np.maximum(np.median(np.exp(mean[on][seen, :3]), 0) @ LIGHT, 1e-3))
        gap = np.log(np.maximum(mine, 1e-4)) - np.log(np.maximum(bank, 1e-4)); dark = np.log(np.maximum(np.exp(self.tone) @ LIGHT, 1e-3)) - tone
        best = int(np.argmin((gap**2).sum(1) + .1*dark**2)); k = float(np.clip(np.exp(gap[best].mean()), 1/limit, limit))
        own = self.own[best][keep].astype(np.float32)*STEP; whole = k*band.rms(own + avg); there = band.rms(have); mine_rms = band.rms(own)
        lack = np.sqrt(np.maximum(whole**2 - there**2, 0))/np.maximum(mine_rms, 1e-6)
        extra = gain*own*np.minimum(lack, 1.5*k)[:, None]
        grid = np.zeros((s*s, 3), np.float32); grid[on] = extra; field = upsampled(grid.reshape(s, s, 3), on.reshape(s, s), res)[yy, xx]
        from scipy.spatial import cKDTree
        t = np.flatnonzero(target); d = cKDTree(points[measured]).query(points[t], distance_upper_bound=fade)[0]
        out = colors.copy(); out[t] = np.clip(np.exp(log[t] + field[t]*np.clip(d/fade, 0, 1)[:, None]), 0, 1)
        return out, dict(status='applied', skin=best, scale=round(k, 3), photographed=[round(float(1000*v), 1) for v in mine], chosen=[round(float(1000*v), 1) for v in bank[best]],
                         fill_rms_before=round(float(1000*np.median(there[~seen])), 1), wanted_rms=round(float(1000*np.median(whole[~seen])), 1),
                         evidence='natural variation of another skin, not observed at these texels')


def upsampled(img, valid, res):
    """Smooth enlargement that ignores invalid cells."""
    import cv2
    w = valid.astype(np.float32); size = (res, res)
    up = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_LINEAR)
    return up(img*w[..., None])/np.maximum(up(w), 1e-3)[..., None]
