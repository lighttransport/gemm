"""Visible-surface UIKA residuals in the native GMR identity basis."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


def observations(data, fields):
    import cv2
    xy, depth = fields['xy'], fields['depth']
    uv, field = fields['uv'], fields['field']
    groups = dict(zip(data['vertex_group_names'], data['vertex_groups']))
    skin = groups['skin_exterior'] > .5
    if (xy.shape != (len(skin), 2) or depth.shape != (len(skin),) or
            uv.shape != (512, 512, 2) or field.shape != (512, 512, 4)):
        raise ValueError('Mismatched GNM projection or UIKA field')
    if not all(np.isfinite(x).all() for x in (xy, depth, uv, field)):
        raise ValueError('Nonfinite UIKA/GMR observations')
    # Resolve visibility in the GMR camera. Never construct UV template positions.
    f = data['triangles']
    f = f[skin[f].all(axis=1)]
    surface = np.full((512, 512), np.inf, np.float32)
    pixels = np.rint(xy).astype(np.int32)
    z = depth[f].mean(axis=1)
    for i in np.argsort(-z):
        cv2.fillConvexPoly(surface, pixels[f[i]], float(z[i]))
    x, y = pixels.clip(1, 510).T
    good = skin & (pixels == pixels.clip(1, 510)).all(1) & (depth > 0)
    good &= np.abs(depth-surface[y, x]) < .003
    # Exclude UV discontinuities, low-opacity samples and large hair offsets.
    target = field[y, x, :3]
    confidence = field[y, x, 3]
    good &= (confidence > .3) & (np.linalg.norm(target, axis=1) < .015)
    good &= ((uv[y, x] > 0) & (uv[y, x] < 1)).all(1)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        good &= np.linalg.norm(uv[y+dy, x+dx]-uv[y, x], axis=1) < .03
    if good.sum() < 100:
        raise ValueError(f'Insufficient visible UIKA correspondences ({good.sum()})')
    return good, target[good], confidence[good]


def edge_rows(data, keep, target, confidence):
    """Differences along mesh edges between accepted vertices. A constant or
    slowly varying bias in UIKA's offset origin cancels; local shape remains."""
    index = -np.ones(len(keep), int)
    index[np.flatnonzero(keep)] = np.arange(keep.sum())
    f = data['triangles']
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[keep[edges].all(1)]
    a, b = index[edges].T
    return edges, target[a]-target[b], np.sqrt(confidence[a]*confidence[b])


def map_identity(data, fields, seed, mode=None):
    keep, target, confidence = observations(data, fields)
    mode = mode or os.getenv('VHUMAN_UIKA_MAP', 'absolute')
    if mode != 'absolute':
        return map_differential(data, keep, target, confidence, seed, mode)
    # UIKA offsets are local displacements, not absolute GNM coordinates.
    # Drop global bias. Penalize changes across the entire head, including
    # unseen vertices, and constrain the update to the portrait fit's 64 modes.
    target = target.astype(float)-np.median(target, axis=0)
    basis = data['vertex_identity_basis'][:64].astype(float)
    a = basis[:, keep].reshape(len(basis), -1)
    full = basis.reshape(len(basis), -1)
    penalty = (full@full.T)*(keep.mean()*2) + .0001*np.eye(len(basis))
    step = np.zeros(len(basis))
    for _ in range(3):
        residual = np.linalg.norm((step@a).reshape(-1, 3)-target, axis=1)
        weights = confidence*np.minimum(1., .003/np.maximum(residual, 1e-9))
        weighted = a*np.repeat(weights, 3)
        step = np.linalg.solve(weighted@a.T+penalty, weighted@target.ravel())
    identity = np.array(seed, dtype=np.float32, copy=True)
    identity[:len(step)] = np.clip(identity[:len(step)]+step, -3, 3)
    displacement = ((identity[:len(step)]-seed[:len(step)])@full).reshape(-1, 3)
    report = dict(vertices=int(keep.sum()), modes=len(step),
                  rms_update_mm=float(1000*np.sqrt(np.mean(np.sum(displacement**2, axis=1)))))
    return identity, report


def map_differential(data, keep, target, confidence, seed, mode):
    """``diff`` fits edge differences; ``diff-side`` also down-weights the
    hockey mask, where GMR already fits the front view well."""
    target = target.astype(float)
    basis = data['vertex_identity_basis'][:64].astype(float)
    full = basis.reshape(len(basis), -1)
    edges, delta, weight = edge_rows(data, keep, target, confidence)
    if mode == 'diff-side':
        groups = dict(zip(data['vertex_group_names'], data['vertex_groups']))
        front = (groups['hockey_mask'] > .5)[edges].all(1)
        weight = np.where(front, .2*weight, weight)
    a = (basis[:, edges[:, 0]]-basis[:, edges[:, 1]]).reshape(len(basis), -1)
    # Edges are ~1/3 the length of the vertex offsets; scale so the data term is
    # comparable to the absolute mapper before the same whole-head penalty.
    gain = float(os.getenv('VHUMAN_UIKA_MAP_GAIN', '1'))
    penalty = (full@full.T)*(keep.mean()*2)/gain + .001*np.eye(len(basis))
    step = np.zeros(len(basis))
    for _ in range(3):
        residual = np.linalg.norm((step@a).reshape(-1, 3)-delta, axis=1)
        w = weight*np.minimum(1., .001/np.maximum(residual, 1e-9))
        weighted = a*np.repeat(w, 3)
        step = np.linalg.solve(weighted@a.T+penalty*len(edges)/max(keep.sum(), 1), weighted@delta.ravel())
    identity = np.array(seed, dtype=np.float32, copy=True)
    identity[:len(step)] = np.clip(identity[:len(step)]+step, -3, 3)
    displacement = ((identity[:len(step)]-seed[:len(step)])@full).reshape(-1, 3)
    report = dict(mode=mode, vertices=int(keep.sum()), edges=len(edges), modes=len(step),
                  rms_update_mm=float(1000*np.sqrt(np.mean(np.sum(displacement**2, axis=1)))))
    return identity, report


def head_prior(image, gmr, out, seed):
    from ..rig.gnm_model import GNMModel
    from ..agentic.uika_geometry import crop, input_digest
    patch, mask, xy, depth = crop(image, gmr)
    device = os.getenv('VHUMAN_UIKA_DEVICE', 'cpu')
    cache = os.getenv('VHUMAN_UIKA_CACHE')
    target = out
    if cache:
        target = Path(cache)/'geometry'/device/input_digest(patch, mask)
    subprocess.run([sys.executable, '-m', 'server.vhuman.agentic.uika_geometry',
                    '--image', str(image), '--gmr', str(gmr), '--out', str(target),
                    '--device', device], check=True)
    if out != target:
        out.mkdir(parents=True, exist_ok=True)
        for name in ('metadata.json', 'offsets.npz'):
            shutil.copy2(target/name, out/name)
    with np.load(out/'offsets.npz') as fields:
        samples = dict(field=fields['field'], uv=fields['uv'], xy=xy, depth=depth)
        identity, report = map_identity(GNMModel().data, samples, seed['identity'])
    (out/'mapping.json').write_text(json.dumps(report, indent=2))
    np.savez(out/'prior.npz', identity=identity, expression=seed['expression'])
    return dict(identity=identity, expression=seed['expression'], source=str(out/'prior.npz'))
