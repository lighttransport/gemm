"""MetaHuman grooms on the GNM head.

Every groom is made on one of three head meshes. Their first 24,049 vertices are the MetaHuman face in its usual order, so the one
registration of GNM onto that face (metahuman/register.py) carries over by vertex number: no fit per head or per style.
"""
from functools import lru_cache

import numpy as np

from ..metahuman import template
from ..metahuman.register import OUT_DIR, load_gnm
from . import groom_asset, strands


@lru_cache(maxsize=3)
def gnm_on(head):
    """(GNM vertices (N, 3) in the shape of this groom head, skin triangles by GNM vertex number). Vertices that are not skin are NaN."""
    points, _ = groom_asset.head_mesh(head); z = np.load(OUT_DIR/'gnm_on_mh.npz'); faces = template.load(OUT_DIR/'mh_head_template.npz')['triangles']; gnm = load_gnm()
    if len(points) < faces.max()+1:
        raise ValueError(f'{head} does not start with the MetaHuman face')
    out = np.full(gnm['template'].shape, np.nan); out[z['skin_ids']] = (points[faces[z['mh_tri']]]*z['mh_bary'][..., None]).sum(1)
    return out, gnm['triangles'][gnm['skin_tri_mask']]


def groom(style, *, points=12, most=None, seed=0):
    """(strands of a MetaHuman style bound to GNM, the GNM vertices they were made on, skin triangles). Guide curves are left out."""
    g = groom_asset.load(style); rows = np.flatnonzero(~g.guide & (g.count > 1))
    if most and len(rows) > most:
        rows = np.sort(np.random.default_rng(seed).choice(rows, most, replace=False))
    g = g.subset(rows); vertices, triangles = gnm_on(g.head)
    p = strands.resample(g.points, g.start, g.count, points)
    return strands.bind(p, vertices, triangles, kind=style, source=strands.EPIC), vertices, triangles
