"""Measure residual opposing lash overlap in a topology-stable eye cache."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.spatial import cKDTree


def sample(paths):
    t = np.arange(8, 37)/4
    k = np.minimum(t.astype(int), 8)
    return (paths[:, k]+(t-k)[None, :, None]*(paths[:, k+1]-paths[:, k])).reshape(-1, paths.shape[-1])


def audit(cache):
    count = json.loads((cache/'index.json').read_text())['frames']
    result = {}
    for layer in ('lash', 'Fine lashes'):
        with np.load(cache/'0001.npz') as data:
            paths = data[layer].reshape(-1,10,3)
            top = paths[:,-1,1] > paths[:,0,1]
        with np.load(cache/(layer+'.npz')) as spec:
            radius = spec['widths'].reshape(-1,10,1)/2
        a,b = [sample(radius[mask]).ravel() for mask in (top,~top)]
        overlaps = []
        for frame in range(1,count+1):
            with np.load(cache/f'{frame:04d}.npz') as data:
                paths = data[layer].reshape(-1,10,3)
            upper,lower = [sample(paths[mask]) for mask in (top,~top)]
            tree = cKDTree(lower)
            d,i = tree.query(upper, distance_upper_bound=float(a.max()+b.max()))
            valid = np.isfinite(d)
            depth = float(np.max(a[valid]+b[i[valid]]-d[valid], initial=0))
            if depth > 0:
                overlaps.append([frame,depth*1000])
        result[layer] = overlaps
    (cache.parent/'lash_overlap.json').write_text(json.dumps(result))
    return {name:(len(rows),max((d for f,d in rows),default=0)) for name,rows in result.items()}


if __name__ == '__main__':
    print(audit(Path(sys.argv[1])))
