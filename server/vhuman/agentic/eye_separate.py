"""Fit local blink corrections with fixed roots against cached opposing shafts."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .eye_lash_audit import sample


def solve(paths, radius, upper):
    a, b = (sample(radius[m]).ravel() for m in (upper,~upper))
    weights = np.clip((np.arange(10)-1)/3., 0., 1.)
    w = np.interp(np.arange(8,37)/4,np.arange(10),weights)
    delta = np.zeros_like(paths)
    for _ in range(32):
        hi,lo = [sample((paths+delta)[m]) for m in (upper,~upper)]
        near = cKDTree(hi).sparse_distance_matrix(cKDTree(lo),float(a.max()+b.max()+.000008),
                                                  output_type='coo_matrix')
        i,j = near.row, near.col
        overlap = a[i]+b[j]+.000006-near.data
        hit = overlap>0
        if not hit.any():
            return delta
        i,j = i[hit],j[hit]
        shift = np.zeros(len(paths))
        for mask, ids in [(upper,i),(~upper,j)]:
            np.maximum.at(shift,np.flatnonzero(mask)[ids//29],(.000009+.55*overlap[hit])/w[ids%29])
        delta[:,:,1] += (np.where(upper,shift,-shift))[:,None]*weights
    raise ValueError('Opposing shafts remain')


def fit(cache, dest):
    out = {}
    for layer in ('lash','Fine lashes'):
        with np.load(cache/'0001.npz') as data:
            p = data[layer].reshape(-1,10,3)
            upper = p[:,-1,1]>p[:,0,1]
        with np.load(cache/(layer+'.npz')) as spec:
            radius = spec['widths'].reshape(-1,10,1)/2
        for file in sorted(cache.glob('[0-9][0-9][0-9][0-9].npz')):
            with np.load(file) as data:
                rot = data['joints'][0,:3,:3]
                p = data[layer].reshape(-1,10,3)@rot
            delta = solve(p,radius,upper)
            if delta.any():
                out[layer+'_'+file.stem] = delta
    print(len(out),max([abs(x).max() for x in out.values()]+[0.]))
    np.savez_compressed(dest, **out)


if __name__ == '__main__':
    fit(*map(Path,sys.argv[1:]))
