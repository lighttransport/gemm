"""GNM Body v4 (preview) evaluation with NumPy or differentiable PyTorch.

Linear identity and expression bases, hierarchical FK over 64 control joints and
linear blend skinning over 88 deformation joints. The 24 helper joints sit on
their control joint and carry a fraction of a limb's twist. Google's release has no
pose correctives; ``gnm_correctives.npz`` adds linear ones learned from MHR (see
gnm_correctives.py), used unless ``correctives=False``. Metres, +Y up, face +Z. Rotations are bone-aligned
local axis-angle. Reference: https://github.com/google/GNM (Apache-2.0),
gnm/shape/README_BODY.md and gnm_deformation_rig.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..face_assets import GNM_BODY_SHA256, asset_path, sha256
from ..rig.gnm_model import rotation_matrices

VERTICES, JOINTS, CONTROL = 37105, 88, 64
RIG = "deformation_rig/"
CORRECTIVES = Path(__file__).with_name("gnm_correctives.npz")


def _twist_angles(rotations, axes, xp):
    """Swing-twist angle of axis-angle rotations about unit axes, finite at zero."""
    sq = .25 * (rotations * rotations).sum(-1)
    small = sq <= 1e-5
    half = xp.sqrt(xp.where(small, xp.ones_like(sq), sq))
    real = xp.where(small, 1 - sq * (.5 - sq / 24), xp.cos(half))
    scale = xp.where(small, .5 * (1 - sq * (1 / 6 - sq / 120)), .5 * xp.sin(half) / half)
    return 2 * xp.arctan2(scale * (rotations * axes).sum(-1), real)


class GNMBody:
    """Parameters are always batched: identity [352] or [B,352], rotations [B,64,3], translation [B,3]."""

    def __init__(self, path=None, *, device=None, dtype=None, correctives=True):
        path = path or asset_path("gnm_body")
        if sha256(path) != GNM_BODY_SHA256:
            raise ValueError("GNM Body model hash mismatch")
        with np.load(path, allow_pickle=False) as z:
            self.data = {k: z[k] for k in z.files}
        d = self.data
        self.parents = d["joint_parent_indices"].tolist()
        self.joint_names = d["joint_names"].tolist()
        self.identity_names = d["identity_names"].tolist()
        self.rig_names = d[RIG + "joint_names"].tolist()
        self.control = d[RIG + "control_joint_indices"].astype(np.int64)
        self.driver = d[RIG + "twist_driver_indices"].astype(np.int64)
        self.fraction = d[RIG + "twist_fractions"].astype(np.float64)
        self.identity_dim, self.expression_dim = len(self.identity_names), len(d["expression_names"])
        self.groups = {k: np.array([i for i, n in enumerate(self.identity_names) if n.startswith(k + "_")])
                       for k in ("skel", "body", "face", "teeth", "hand", "eyes")}
        self.correctives = None
        if correctives and CORRECTIVES.is_file():
            with np.load(CORRECTIVES, allow_pickle=False) as z:
                self.set_correctives(z["joints"].tolist(), z["encode"], z["basis"].astype(np.float32) * z["scale"])
        self.device = device
        if device is not None:
            import torch
            self.dtype = dtype or torch.float32
            self._t = {}

    def rig_parents(self):
        """Parents of the 88 deformation joints; a helper hangs off its control joint."""
        return np.asarray(self.parents + self.control[CONTROL:].tolist(), np.int32)

    def set_correctives(self, joints, encode, basis):
        """Bind-space offset = (R_local[joints] - I) @ encode [9n,K] @ basis [K,V,3]; None clears."""
        if joints is None:
            self.correctives = None
            return
        if encode.shape != (9 * len(joints), len(basis)) or basis.shape[1:] != (VERTICES, 3):
            raise ValueError("invalid GNM Body correctives")
        self.correctives = (np.array([self.joint_names.index(n) for n in joints]), encode, basis)

    def group(self, name):
        names = self.data["vertex_group_names"].tolist()
        return self.data["vertex_groups"][names.index(name)] > .5

    def array(self, value):
        if self.device is None:
            return np.asarray(value, np.float64)
        import torch
        return torch.as_tensor(value, dtype=self.dtype, device=self.device)

    def _data(self, key):
        if self.device is None:
            return self.data[key]
        if key not in self._t:
            self._t[key] = self.array(self.data[key])
        return self._t[key]

    def evaluator(self, vertex_ids=None, *, identity_ids=None, expression=False):
        """Bind sampled vertices and identity components; returns fn(identity, rotations, translation, ...).

        ``identity`` then holds only ``identity_ids`` components. The function returns
        (vertices[B,v,3], transforms (R[B,88,3,3], position[B,88,3])).
        """
        if self.device is None:
            xp, einsum, stack = np, np.einsum, np.stack
        else:
            import torch
            xp, einsum, stack = torch, torch.einsum, torch.stack
        ids = np.arange(VERTICES) if vertex_ids is None else np.asarray(vertex_ids)
        comp = np.arange(self.identity_dim) if identity_ids is None else np.asarray(identity_ids)
        d = self.data
        template, basis = self.array(d["template_vertex_positions"][ids]), self.array(d["vertex_identity_basis"][comp][:, ids])
        joints0, jbasis = self.array(d["template_joint_positions"]), self.array(d["joint_identity_basis"][comp])
        weights = self.array(d[RIG + "skinning_weights"][:, ids])
        ebasis = self.array(d["expression_basis"][:, ids]) if expression else None
        B = self.array(d["bone_aligned_template_joint_orientations"])
        parents, control = self.parents, self.control
        if self.correctives is not None:
            cj, encode = self.correctives[0].tolist(), self.array(self.correctives[1])
            cbasis = self.array(self.correctives[2][:, ids])
            eye = self.array(np.eye(3))
        rows = np.flatnonzero(self.driver >= 0)
        axes = B[control[rows]][..., 2]
        # A joint's own row keeps `fraction` of its twist; a row driven by its child adds it.
        gain = self.array(self.fraction[rows] - (self.driver[rows] == control[rows]))
        slot = {int(r): i for i, r in enumerate(rows)}

        def evaluate(identity, rotations, translation, expression=None, offset=None):
            one = identity.ndim == 1
            e = "k,kvc->vc" if one else "bk,kvc->bvc"
            bind, joints = template + einsum(e, identity, basis), joints0 + einsum(e, identity, jbasis)
            if one:
                bind, joints = bind[None], joints[None]
            if expression is not None:
                bind = bind + einsum("be,evc->bvc", expression, ebasis)
            if offset is not None:
                bind = bind + offset
            world_local = einsum("jmn,bjn->bjm", B, rotations)
            local = rotation_matrices(world_local)
            if self.correctives is not None:
                code = (local[:, cj] - eye).reshape(len(local), -1) @ encode
                bind = bind + einsum("bk,kvc->bvc", code, cbasis)
            r, p = [local[:, 0]], [joints[:, 0] + translation]
            for j in range(1, CONTROL):
                k = parents[j]
                r.append(r[k] @ local[:, j])
                p.append((r[k] @ (joints[:, j] - joints[:, k])[..., None])[..., 0] + p[k])
            angle = _twist_angles(world_local[:, self.driver[rows]], axes[None], xp) * gain
            twist = rotation_matrices(angle[..., None] * axes[None])
            R = stack([r[control[i]] @ twist[:, slot[i]] if i in slot else r[control[i]] for i in range(JOINTS)], 1)
            P = stack([p[control[i]] for i in range(JOINTS)], 1)
            rest = P - (R @ joints[:, control][..., None])[..., 0]
            wr, wt = einsum("jv,bjmn->bvmn", weights, R), einsum("jv,bjm->bvm", weights, rest)
            if len(bind) != len(wr):
                bind = xp.broadcast_to(bind, (len(wr),) + tuple(bind.shape[1:]))
            return (wr @ bind[..., None])[..., 0] + wt, (R, P)
        return evaluate
