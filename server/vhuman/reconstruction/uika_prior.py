"""Transfer canonical UIKA offsets through eye-aligned FLAME to GNM."""
import hashlib
import shutil
from pathlib import Path
import os
import pickle
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree


def fit_identity(data, avatar, masks, control=False, seed=None):
    positions = data['template_vertex_positions']
    basis = data['vertex_identity_basis']
    eyes = data['template_joint_positions'][2:4]
    template = avatar['template']
    src = np.stack([template[masks[name]].mean(0) for name in ('left_eyeball', 'right_eyeball')])
    scale = np.linalg.norm(eyes[0]-eyes[1])/np.linalg.norm(src[0]-src[1])
    if not 0.5 < scale < 2:
        raise ValueError('Unexpected FLAME eye separation')
    ids = avatar['vertex_ids']
    regions = ['left_ear', 'right_ear', 'forehead', 'face', 'nose']
    skin = np.isin(ids, np.concatenate([masks[k] for k in regions])).all(1)
    base = (avatar['xyz']-avatar['offset']-src.mean(0))*scale+eyes.mean(0)
    delta = avatar['offset']*scale
    valid = skin & (avatar['opacity'].ravel() > .3) & (np.linalg.norm(delta, axis=1) < .015)
    if control:
        valid = skin
        delta = np.zeros_like(delta)
    if valid.sum() < 200:
        raise ValueError('Insufficient UIKA skin coverage')
    dist, index = cKDTree(base[valid]).query(positions, k=8)
    keep = dist[:, -1] < .004
    if keep.sum() < 100:
        raise ValueError('FLAME/GNM template registration failed')
    # Transfer local displacement without imprinting FLAME template differences.
    target = np.median(delta[valid][index[keep]], axis=1)
    if control:
        target = base[valid][index[keep, 0]]-positions[keep]
    prior = np.zeros(len(basis)) if seed is None else seed['identity']
    matrix = basis[:, keep].reshape(len(basis), -1).astype(float)
    coeff = prior.copy()
    for _ in range(3):
        residual = (coeff @ matrix).reshape(-1, 3)-target
        weights = np.minimum(1., .003/np.maximum(np.linalg.norm(residual, axis=1), 1e-9))
        weighted = matrix*np.repeat(weights, 3)
        ridge = .0001 if seed is None else .001
        coeff = np.linalg.solve(weighted@matrix.T+ridge*np.eye(len(basis)),
                                weighted@target.ravel()+ridge*prior)
    return np.clip(coeff, -3, 3).astype(np.float32)


def head_prior(image, out, mode, seed):
    from ..agentic.uika_predict import ROOT
    from ..rig.gnm_model import GNMModel
    device = os.environ.get("VHUMAN_UIKA_DEVICE", "cpu")
    cache = os.environ.get("VHUMAN_UIKA_CACHE")
    target = out if not cache else Path(cache)/device/hashlib.sha256(image.read_bytes()).hexdigest()
    subprocess.run([sys.executable, '-m', 'server.vhuman.agentic.uika_predict',
                    '--image', str(image), '--out', str(target), '--device',
                    device], check=True)
    if target != out:
        out.mkdir(parents=True, exist_ok=True)
        for name in ('avatar.npz', 'avatar.ply', 'metadata.json'):
            shutil.copy2(target/name, out/name)
    with (ROOT/'source/model_zoo/human_parametric_models/FLAME_masks.pkl').open('rb') as f:
        masks = pickle.load(f, encoding='latin1')
    model = GNMModel(device='cpu')
    with np.load(out/'avatar.npz') as avatar:
        identity = fit_identity(model.data, avatar, masks, mode == 'uika-flame', seed)
    expression = seed['expression'] if seed else np.zeros(model.expression_dim, np.float32)
    np.savez(out/'prior.npz', identity=identity, expression=expression)
    return dict(identity=identity, expression=expression, source=str(out/'prior.npz'))
