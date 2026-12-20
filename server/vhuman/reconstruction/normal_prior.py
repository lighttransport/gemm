"""GNM-UV skin normal prior (metahuman/normal_prior_fit.py output, normal_prior_v1.npz) for the skin bake.

Stored on tangent xy (Blender convention, green = +V up; z = sqrt(1 - x^2 - y^2)):
  mean_xy = lf_xy + detail_xy. lf_xy is mostly the MetaHuman-vs-GNM mesh shading difference, so only detail_xy (pores,
  wrinkles, creases) transfers to a reconstructed GNM head; basis/sigma are the PCA of the full xy maps.
"""
from pathlib import Path

import numpy as np


class NormalPrior:
    def __init__(self, path):
        self.path = Path(path)
        z = np.load(self.path)
        self.res = int(z['res'])
        self.mask = z['mask'].astype(bool)
        self.maps = {k: z[k].astype(np.float32) for k in ('mean_xy', 'detail_xy', 'lf_xy')}
        self.convention = str(z['convention'])

    def xy(self, res, which='detail_xy', gain=1.):
        """(res,res,2) tangent xy at a power-of-two divisor of the prior res; zero (flat) outside the prior mask."""
        x = self.maps[which]*gain
        m = self.mask.astype(np.float32)
        f = self.res//res
        if f*res != self.res:
            raise ValueError(f'bake res {res} must divide the normal prior res {self.res}')
        if f > 1:
            num = (x*m[..., None]).reshape(res, f, res, f, 2).sum((1, 3))
            den = m.reshape(res, f, res, f).sum((1, 3))
            x = num/np.maximum(den, 1e-6)[..., None]
            x[den < .5*f*f] = 0
        else:
            x = np.where(self.mask[..., None], x, 0)
        r = np.linalg.norm(x, axis=-1, keepdims=True)
        return x*np.minimum(1, .95/np.maximum(r, 1e-9))          # keep z > .3

    def normal(self, res, which='detail_xy', gain=1.):
        xy = self.xy(res, which, gain)
        return np.concatenate([xy, np.sqrt(np.clip(1-(xy**2).sum(-1, keepdims=True), 0, 1))], -1)


def encode(n):
    return np.uint8(np.clip(np.rint((np.asarray(n)*.5+.5)*255), 0, 255))
