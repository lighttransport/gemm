"""Bank of natural skin mottling (about 1 to 18 mm: blotches, veins, uneven tan) from the MetaHuman training skins, in GNM UV.

usage: python -m server.vhuman.metahuman.skin_mottle_fit [--res 512] [--out PATH]
The skin prior predicts the most likely skin, which varies only half as much at these scales as any real one, so filled areas look
waxy beside the photograph. reconstruction.skin_mottle adds the missing part from one of these skins. One head per MetaHuman face
texture; held-out heads, and heads that share a texture with one, are never used (skin_prior_fit.split).
The file holds filtered detail of real MetaHuman textures, not only statistics: it stays in the private model folder like the skin prior.
Stored per skin: log albedo minus its surface low-pass, minus the average of that over all skins (the prior has the average already).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import MODELS_ROOT
from .manifest import LICENCE, prior_report, write_json
from .register import OUT_DIR as BINDING_DIR
from .samples import sample_dirs
from .skin_prior_fit import V1, load_maps, split, texture_index
from ..reconstruction.skin_mottle import FINE, STEP, WIDE, SurfaceBand


def one_per_texture(dirs):
    seen = {}
    for d in dirs:
        seen.setdefault(texture_index(d), d)
    return [seen[k] for k in sorted(seen)]


def half(a, ok, f):
    """Box average of the valid texels."""
    n = len(a)//f; w = ok.reshape(n, f, n, f).astype(np.float32).sum((1, 3))
    return (a*ok[..., None]).reshape(n, f, n, f, -1).sum((1, 3))/np.maximum(w, 1)[..., None], w > f*f/2


def _load(job):
    d, res = job
    tmap = dict(np.load(BINDING_DIR/'texel_map_1024.npz')); la, _, ok = load_maps(d, tmap, 1024)
    return half(la, ok, 1024//res)


def neutral_atlas(res):
    """(res,res,3) metres on the neutral GNM head, and the texels that lie on it."""
    from ..rig.bake import rasterize_uv
    from .register import load_gnm
    g = load_gnm(); tri = g['skin_tris']; uv = g['triangle_uvs'][g['skin_tri_mask']].reshape(-1, 2); vertices = g['template'][g['skin_ids']]
    ids, b = rasterize_uv(uv, np.arange(len(uv)).reshape(-1, 3), res); on = ids >= 0; p = np.zeros((res, res, 3))
    p[on] = (vertices[tri[ids[on]]]*b[on][..., None]).sum(1)
    return p, on


def fit(res=512, out=None, workers=8):
    t0 = time.time(); held = set(json.loads((V1/'sampling.json').read_text())['held_out_ids'])
    train, test = split(sample_dirs(), held); dirs = one_per_texture(train)
    with ProcessPoolExecutor(workers) as ex:
        maps = list(ex.map(_load, [(d, res) for d in dirs]))
    points, on = neutral_atlas(res); mask = on & np.all([m for _, m in maps], 0)
    band = SurfaceBand(points[mask]); x = np.stack([band(m[mask]) for m, _ in maps]).astype(np.float32)         # (skins, texels, 3)
    mean = x.mean(0); own = x - mean; own = np.clip(own, -3*1.4826*np.median(np.abs(own), 1, keepdims=True), 3*1.4826*np.median(np.abs(own), 1, keepdims=True))   # no moles
    out = Path(out or MODELS_ROOT/'skin_mottle_v1.npz')
    np.savez(out, res=res, mask=mask, own=np.clip(np.round(own/STEP), -127, 127).astype(np.int8), mean=np.clip(np.round(mean/STEP), -127, 127).astype(np.int8),
             tone=np.stack([np.median(m[mask], 0) for m, _ in maps]).astype(np.float32), step=STEP, fine=FINE, wide=WIDE)
    write_json(out.with_name(out.stem + '.report.json'), prior_report('skin_mottle_v1', dataset_manifest_sha256=None, sample_ids_used=[d.name for d in dirs], held_out_ids=[d.name for d in test], weights_path=out,
               derived_from='MetaHuman Creator local skin synthesis (TS-1.3-F, 1024) resampled to GNM UV via binding_v1 texel map', limitations=['holds filtered detail of 98 individual MetaHuman skins (log albedo, about 1 to 18 mm, average removed), not only statistics: keep it private, never in the repository, until Epic confirms the licence question in writing'],
               extra=dict(licence=dict(LICENCE, note='Holds filtered texture detail of individual skins, not only statistics. Local use only.'), skins=len(dirs), res=res, texels=int(mask.sum()), seconds=round(time.time()-t0, 1))))
    print(f'{len(dirs)} skins, {int(mask.sum())} texels, {out.stat().st_size/1e6:.0f} MB, {time.time()-t0:.0f} s'); return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--res', type=int, default=512); p.add_argument('--out'); p.add_argument('--workers', type=int, default=8); a = p.parse_args(); fit(a.res, a.out, a.workers)
