"""Fit GNM Body to decoded MHR meshes. Needs PyTorch, so run it with VHUMAN_GNM_PYTHON.

  decode:    --vertices V[B,18439,3].npy --state S[B,127,8].npy --output-dir D   (MHR native cm)
  build-map: same inputs holding the neutral body, plus --mhr-faces F.npy --map OUT.npz

MHR and GNM share no topology. ``build-map`` registers the two neutral bodies once
and stores, for each GNM skin vertex, a point on the MHR surface. ``decode`` then
solves a Gauss-Newton problem against those points: bone lengths, body, hand and
face shape on the first frame, and pose for every frame.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .gnm_body import CONTROL, GNMBody

MAP = Path(__file__).with_name("gnm_mhr_map.npz")
CM = .01
_FINGERS = {"thumb": ("thumb0", "thumb2", "thumb3", "thumb_null"),  # MHR has one more thumb joint
            **{f: (f + "1", f + "2", f + "3", f + "_null") for f in ("index", "middle", "ring", "pinky")}}


def joint_map() -> dict[str, str]:
    """GNM control joint -> MHR joint whose world rotation it follows."""
    out = {"hips": "c_spine0", "spine_1": "c_spine1", "spine_2": "c_spine2", "spine_3": "c_spine3",
           "neck": "c_neck", "head": "c_head", "left_eye": "l_eye", "right_eye": "r_eye"}
    for side, s in (("left", "l_"), ("right", "r_")):
        out |= {f"{side}_shoulder": s + "clavicle", f"{side}_arm": s + "uparm", f"{side}_elbow": s + "lowarm",
                f"{side}_hand": s + "wrist", f"{side}_leg": s + "upleg", f"{side}_knee": s + "lowleg",
                f"{side}_foot": s + "foot", f"{side}_toe_base": s + "ball"}
        for finger, joints in _FINGERS.items():
            out |= {f"{side}_hand_{finger}_{i + 1}": s + j for i, j in enumerate(joints)}
    return out


def _quat_matrix(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(q, np.float64).reshape(-1, 4)).as_matrix().reshape(q.shape[:-1] + (3, 3))


def _quats(m):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(m.shape[:-2] + (4,))


def _canonical(rotations):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(rotations.reshape(-1, 3)).as_rotvec().reshape(rotations.shape)


class Fitter:
    def __init__(self, device="cpu", correctives=True):
        self.g = GNMBody(device=device, dtype=torch.float32, correctives=correctives)
        g = self.g
        self.ids = np.concatenate([g.groups[k] for k in ("skel", "body", "hand", "face")])
        self.skel = len(g.groups["skel"])
        self.M = g.array(g.data["skeletal_pca_mapping"])
        self.B = g.data["bone_aligned_template_joint_orientations"].astype(np.float64)
        fingers = np.array([("_hand_" in n) for n in g.joint_names])
        tips = np.array([n.endswith("_4") and "_hand_" in n for n in g.joint_names])
        fixed = tips | np.array([n.endswith("_eye") for n in g.joint_names])
        limb = np.array([n.split("_")[-1] in ("elbow", "knee") for n in g.joint_names])
        self.free = np.flatnonzero(~fixed)
        # Weak pull to the initial rotation; fingers and hinge twist are less visible.
        w = np.full((CONTROL, 3), .004)
        w[fingers] = .012
        w[limb] = (.004, .004, .03)
        self.rot_prior = g.array(w[self.free])

    def shape(self, z):
        """Latent [269] -> identity components [269] (bone lengths go through their PCA)."""
        return torch.cat([z[:self.skel] @ self.M, z[self.skel:]])

    def identity(self, z):
        out = np.zeros(self.g.identity_dim)
        out[self.ids] = self.shape(self.g.array(z)).cpu().numpy()
        return out

    def solve(self, evaluate, target, weight, z, rot, trans, *, fit_shape, steps, joints=None, shape_prior=.0015,
              rot_prior=1., init=None, normals=None, tangent=.2):
        """Damped Gauss-Newton. target [v,3], weight [v] (sqrt), joints=(ids, positions, weight)."""
        g, n = self.g, len(self.free)
        z0, rot0 = g.array(z), g.array(rot)
        init = g.array(rot if init is None else init)
        nz = len(z0) if fit_shape else 0
        target, weight = g.array(target), g.array(weight)[:, None]
        free = torch.as_tensor(self.free, device=z0.device)
        zero = g.array(np.zeros(3 + 3 * n + nz))
        x = zero.clone()
        x[:3] = g.array(trans)
        if joints is not None:
            jids, jpos, jw = torch.as_tensor(joints[0], device=z0.device), g.array(joints[1]), g.array(joints[2])[:, None]
        nrm = None if normals is None else g.array(normals)

        def unpack(x):
            r = rot0.index_add(0, free, x[3:3 + 3 * n].reshape(n, 3))
            return x[:3], r, (z0 + x[3 + 3 * n:] if fit_shape else z0)

        def residual(x):
            t, r, latent = unpack(x)
            v, (_, p) = evaluate(self.shape(latent), r[None], t[None])
            d = v[0] - target
            if nrm is not None:
                along = (d * nrm).sum(-1, keepdim=True) * nrm
                d = along + tangent * (d - along)
            parts = [(d * weight).reshape(-1) / len(target) ** .5,
                     (rot_prior * self.rot_prior * (r - init)[free]).reshape(-1) / n ** .5]
            if joints is not None:
                parts.append(((p[0, jids] - jpos) * jw).reshape(-1) / len(jpos) ** .5)
            if fit_shape:
                parts.append(shape_prior * latent / len(latent) ** .5)
            return torch.cat(parts)

        damp, r = 1e-3, residual(x)
        cost, history = float(r @ r), []
        eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
        for _ in range(steps):
            J = torch.func.vmap(lambda e: torch.func.jvp(residual, (x,), (e,))[1], chunk_size=128)(eye).T.double()
            A, b = J.T @ J, J.T @ r.double()
            diag = torch.diag(torch.diagonal(A) + 1e-9)
            for _ in range(5):
                dx = torch.linalg.solve(A + damp * diag, -b).to(x.dtype)
                r2 = residual(x + dx)
                c2 = float(r2 @ r2)
                if c2 < cost:
                    break
                damp *= 8
            else:
                break
            gain = (cost - c2) / cost
            x, r, cost, damp = x + dx, r2, c2, max(damp / 5, 1e-7)
            history.append(cost)
            if gain < 1e-3:
                break
        t, r, latent = unpack(x)
        return latent.cpu().numpy(), _canonical(r.cpu().numpy().astype(np.float64)), t.cpu().numpy(), history

    def place(self, evaluate, z, rots, targets, weight):
        """Translations that centre each posed frame on its target."""
        g = self.g
        with torch.no_grad():
            v = np.concatenate([evaluate(self.shape(g.array(z)), g.array(r)[None], g.array(np.zeros((1, 3))))[0].cpu().numpy() for r in rots])
        return np.average(targets - v, axis=1, weights=weight ** 2)

    def solve_poses(self, evaluate, targets, weight, z, rots, trans, *, inits=None, steps=8, batch=16):
        """Pose-only Gauss-Newton over many frames of one shape; frames are independent but solved together."""
        g, n = self.g, len(self.free)
        free = torch.as_tensor(self.free, device=g.device)
        shape, w = self.shape(g.array(z)), g.array(weight)[:, None] / len(weight) ** .5
        out_r, out_t = [], []
        for lo in range(0, len(targets), batch):
            goal, rot0 = g.array(targets[lo:lo + batch]), g.array(rots[lo:lo + batch])
            init = rot0 if inits is None else g.array(inits[lo:lo + batch])
            b = len(goal)

            def unpack(x):
                return rot0.index_add(1, free, x[:, 3:].reshape(b, n, 3)), x[:, :3]

            def residual(x):
                r, t = unpack(x)
                v, _ = evaluate(shape, r, t)
                return torch.cat([((v - goal) * w).reshape(b, -1),
                                  (self.rot_prior * (r - init)[:, free]).reshape(b, -1) / n ** .5], 1)

            x = torch.cat([g.array(trans[lo:lo + batch]), torch.zeros(b, 3 * n, dtype=g.dtype, device=g.device)], 1)
            eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
            r = residual(x)
            cost, damp = (r * r).sum(1), torch.full((b,), 1e-3, dtype=torch.float64, device=x.device)
            active = torch.ones(b, dtype=torch.bool, device=x.device)
            for _ in range(steps):
                # One tangent moves the same parameter of every frame, so B Jacobians cost one sweep.
                J = torch.func.vmap(lambda e: torch.func.jvp(residual, (x,), (e.expand(b, -1),))[1], chunk_size=64)(eye)
                J = J.permute(1, 2, 0)
                A, rhs = (J.transpose(1, 2) @ J).double(), (J.transpose(1, 2) @ r[..., None]).double()
                diag = torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2) + 1e-9)
                pending, gain = active.clone(), torch.zeros_like(cost)
                for _ in range(5):
                    L, info = torch.linalg.cholesky_ex(A + damp[:, None, None] * diag)
                    if not torch.isfinite(A).all():
                        raise ValueError("GNM pose fit produced a non-finite Jacobian")
                    dx = -torch.cholesky_solve(rhs, L)[..., 0].to(x.dtype)
                    dx = torch.where((info == 0)[:, None], dx, torch.zeros_like(dx))
                    x2 = torch.where(pending[:, None], x + dx, x)
                    r2 = residual(x2)
                    c2 = (r2 * r2).sum(1)
                    good = pending & (c2 < cost)
                    gain = torch.where(good, (cost - c2) / cost, gain)
                    x, r = torch.where(good[:, None], x2, x), torch.where(good[:, None], r2, r)
                    cost = torch.where(good, c2, cost)
                    damp = torch.where(good, (damp / 5).clamp(min=1e-7), torch.where(pending, damp * 8, damp))
                    pending = pending & ~good
                    if not pending.any():
                        break
                active = active & (gain > 1e-3)
                if not active.any():
                    break
            rot, t = unpack(x)
            out_r.append(_canonical(rot.cpu().numpy().astype(np.float64)))
            out_t.append(t.cpu().numpy())
        return np.concatenate(out_r), np.concatenate(out_t)

    def world(self, rot):
        """Bone-aligned local axis-angle [64,3] -> world rotations [64,3,3]."""
        from scipy.spatial.transform import Rotation
        local = Rotation.from_rotvec(np.einsum("jmn,jn->jm", self.B, rot)).as_matrix()
        out = local.copy()
        for j in range(1, CONTROL):
            out[j] = out[self.g.parents[j]] @ local[j]
        return out

    def local(self, world):
        from scipy.spatial.transform import Rotation
        rel = world.copy()
        for j in range(1, CONTROL):
            rel[j] = world[self.g.parents[j]].T @ world[j]
        return np.einsum("jnm,jn->jm", self.B, Rotation.from_matrix(rel).as_rotvec())


def _mhr_joint_ids(names):
    ids = {n: i for i, n in enumerate(names)}
    table = joint_map()
    return lambda gnm_names: np.array([ids[table[n]] for n in gnm_names])


def closest(points, normals, surface, tris, tri_normals, max_dist, k=24, cos=.5, tree=None):
    """Closest compatible surface point: (triangle, barycentric, distance); distance is inf if none."""
    from scipy.spatial import cKDTree
    from ..rig.bake import _closest_on_triangles
    pos = surface[tris]
    tree = tree or cKDTree(pos.mean(1))
    _, cand = tree.query(points, k=k, workers=8)
    best_t, best_b, best_d = np.zeros(len(points), np.int32), np.zeros((len(points), 3)), np.full(len(points), np.inf)
    for c in range(k):
        t = cand[:, c]
        q, bary = _closest_on_triangles(points, pos[t, 0], pos[t, 1], pos[t, 2])
        d = np.linalg.norm(points - q, axis=1)
        d[(tri_normals[t] * normals).sum(1) < cos] = np.inf
        take = d < best_d
        best_t[take], best_b[take], best_d[take] = t[take], bary[take], d[take]
    best_d[best_d > max_dist] = np.inf
    return best_t, best_b, best_d


def _normals(v, tris):
    n = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    out = np.zeros_like(v)
    for c in range(3):
        np.add.at(out, tris[:, c], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20), n


def _part_ids(g):
    """Coarse body part per vertex, from the dominant control joint."""
    own = g.control[g.data["deformation_rig/skinning_weights"].argmax(0)]
    part = []
    for n in g.joint_names:
        part.append("hands" if "hand" in n else "arms" if n.split("_")[-1] in ("arm", "elbow") else
                    "feet" if "foot" in n or "toe" in n else "legs" if n.split("_")[-1] in ("leg", "knee") else
                    "head" if n in ("neck", "head", "left_eye", "right_eye") else "torso")
    return np.array(part)[own]


def sample_ids(g, valid, count, seed=0):
    """Area-weighted sample; hands, feet and head get extra density."""
    v, tris = g.data["template_vertex_positions"], g.data["triangles"]
    area = np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1)
    w = np.zeros(len(v))
    np.add.at(w, tris, area[:, None])
    part = _part_ids(g)
    w *= np.select([part == "hands", part == "feet", part == "head"], [6., 2., 1.5], 1.) * valid
    return np.sort(np.random.default_rng(seed).choice(len(v), count, replace=False, p=w / w.sum()))


def build_map(fit: Fitter, vertices, state, faces, names, out: Path, log=print):
    from scipy.spatial import cKDTree
    g = fit.g
    J = state[:, :3] * CM
    jid = _mhr_joint_ids(names)
    use = [i for i, n in enumerate(g.joint_names)
           if not n.startswith("spine") and n not in ("hips", "neck", "head") and "shoulder" not in n]
    jw = np.array([.3 if "leg" in g.joint_names[i] or "arm" in g.joint_names[i] else 1. for i in use])
    target_j = J[jid([g.joint_names[i] for i in use])]
    exterior = g.group("skin_exterior")
    ids = sample_ids(g, exterior, 3000)
    ev = g.evaluator(ids, identity_ids=fit.ids)
    z, rot, t = np.zeros(len(fit.ids)), np.zeros((CONTROL, 3)), np.zeros(3)
    template = g.data["template_vertex_positions"][ids]
    joints = (use, target_j, jw)
    z, rot, t, h = fit.solve(ev, template, np.zeros(len(ids)), z, rot, t, fit_shape=True, steps=12, joints=joints, shape_prior=.01)
    log("joints", h[-1] ** .5)
    _, fn = _normals(vertices, faces)
    tree = cKDTree(vertices[faces].mean(1))
    full = g.evaluator(identity_ids=fit.ids)
    tris = g.data["triangles"]
    rounds = 14
    for i in range(rounds):
        with torch.no_grad():
            v = full(fit.shape(g.array(z)), g.array(rot)[None], g.array(t)[None])[0][0].cpu().numpy().astype(np.float64)
        vn, _ = _normals(v, tris)
        a = i / (rounds - 1)
        tri, bary, d = closest(v[ids], vn[ids], vertices, faces, fn, .06 * (1 - a) + .02 * a, tree=tree)
        ok = np.isfinite(d)
        goal = np.where(ok[:, None], (vertices[faces[tri]] * bary[..., None]).sum(1), v[ids])
        joints = (use, target_j, jw * (.6 * (1 - a) + .15 * a))
        z, rot, t, h = fit.solve(ev, goal, ok * 1., z, rot, t, fit_shape=True, steps=2, joints=joints,
                                 shape_prior=.004 * (1 - a) + .0008 * a, init=np.zeros((CONTROL, 3)), rot_prior=.5,
                                 normals=fn[tri], tangent=.3)
        log("icp", i, "matched", round(float(ok.mean()), 3), "mean mm", round(float(d[ok].mean() * 1e3), 2))
    with torch.no_grad():
        v = full(fit.shape(g.array(z)), g.array(rot)[None], g.array(t)[None])[0][0].cpu().numpy().astype(np.float64)
    vn, _ = _normals(v, tris)
    tri, bary, d = closest(v, vn, vertices, faces, fn, .02, tree=tree)
    ok = np.isfinite(d) & exterior
    weight = np.where(ok, 1 / (1 + (np.where(ok, d, 0) / .008) ** 2), 0)
    # World rotation offset between each GNM joint and the MHR joint it follows.
    offset = np.einsum("jba,jbc->jac", _quat_matrix(state[jid(g.joint_names), 3:7]), fit.world(rot))
    np.savez_compressed(out, ids=faces[tri].astype(np.uint16), bary=bary.astype(np.float32), weight=weight.astype(np.float32),
                        latent=z.astype(np.float32), rotation_offset=offset.astype(np.float32))
    part = _part_ids(g)
    return {"matched": float(ok[exterior].mean()), "mean_mm": float(d[ok].mean() * 1e3), "p99_mm": float(np.quantile(d[ok], .99) * 1e3),
            "matched_by_part": {p: round(float(ok[exterior & (part == p)].mean()), 3) for p in np.unique(part)}}


def fit_bodies(fit: Fitter, vertices, state, names, *, samples=2500, same_shape=True, steps=14, map_path=MAP,
               outline=None):
    """MHR vertices [B,V,3] metres and native joint state -> GNM parameters, vertices and residuals.

    ``outline`` is (alpha, camera) of the picture that the first frame was estimated from; see gnm_outline.py.
    The residuals stay those of the fit to the MHR mesh.
    """
    g = fit.g
    with np.load(map_path, allow_pickle=False) as z:
        corr = {k: z[k] for k in z.files}
    points = np.einsum("vk,bvkc->bvc", corr["bary"], vertices[:, corr["ids"].astype(np.int64)])
    valid = corr["weight"] > 0
    ids = sample_ids(g, valid, samples)
    ev = g.evaluator(ids, identity_ids=fit.ids)
    w = np.sqrt(corr["weight"][ids])
    jid = _mhr_joint_ids(names)(g.joint_names)
    world = _quat_matrix(state[:, jid, 3:7]) @ corr["rotation_offset"]
    zeros = np.zeros((CONTROL, 3))
    latents, rots, trans = [], [], []
    for b in range(1 if same_shape else len(points)):
        z, rot = corr["latent"].astype(np.float64), fit.local(world[b])
        t = fit.place(ev, z, rot[None], points[b:b + 1, ids], w)[0]
        z, rot, t, _ = fit.solve(ev, points[b, ids], w, z, rot, t, fit_shape=True, steps=steps)
        latents.append(z), rots.append(rot), trans.append(t)
    if same_shape and len(points) > 1:
        start = np.stack([fit.local(m) for m in world[1:]])
        more_r, more_t = fit.solve_poses(ev, points[1:, ids], w, latents[0], start,
                                         fit.place(ev, latents[0], start, points[1:, ids], w))
        latents += [latents[0]] * len(more_r)
        rots += list(more_r)
        trans += list(more_t)
    full = g.evaluator(identity_ids=fit.ids)

    def evaluate():
        out_v, R, P = [], [], []
        with torch.no_grad():
            for z, r, t in zip(latents, rots, trans):
                v, (rr, pp) = full(fit.shape(g.array(z)), g.array(r)[None], g.array(t)[None])
                out_v.append(v[0].cpu().numpy()), R.append(rr[0].cpu().numpy()), P.append(pp[0].cpu().numpy())
        return np.stack(out_v), np.stack(R), np.stack(P)
    out_v, R, P = evaluate()
    err = np.linalg.norm(out_v - points, axis=-1)[:, valid]
    part = _part_ids(g)[valid]
    report = {"mean": float(err.mean()), "p99": float(np.quantile(err, .99)), "max": float(err.max()),
              "mean_by_part": {p: float(err[:, part == p].mean()) for p in np.unique(part)},
              "vertices_compared": int(valid.sum())}
    if outline is not None:
        from .gnm_outline import fit_outline, latent
        identity, rot, t, report["outline"] = fit_outline(fit, fit.identity(latents[0]), rots[0], trans[0], *outline)
        turned, moved = rot - rots[0], t - trans[0]
        latents = [latent(fit, identity)] * len(latents)
        rots = [r + turned for r in rots]          # the same correction in every posture
        trans = [x + moved for x in trans]
        out_v, R, P = evaluate()
    return {"vertices": out_v, "R": R, "P": P, "identity": np.stack([fit.identity(z) for z in latents]),
            "rotations": np.stack(rots), "translation": np.stack(trans)}, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vertices", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--joint-names", required=True, help="JSON list of MHR joint names")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--mhr-faces")
    ap.add_argument("--map", type=Path, help="build the correspondence instead of decoding")
    ap.add_argument("--per-frame-shape", action="store_true")
    ap.add_argument("--outline", type=Path, help="npz with alpha, focal_px and cam_t of the first frame's picture")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    start = time.perf_counter()
    vertices = np.load(args.vertices, allow_pickle=False).astype(np.float64) * CM
    state = np.load(args.state, allow_pickle=False).astype(np.float64)
    names = [n.removeprefix("mhr_") for n in json.loads(args.joint_names)]
    if vertices.ndim != 3 or vertices.shape[1:] != (18439, 3) or state.shape != (len(vertices), 127, 8):
        raise ValueError("expected MHR vertices [B,18439,3] and joint state [B,127,8]")
    fit = Fitter(args.device, correctives=not args.map)
    if args.map:
        report = build_map(fit, vertices[0], state[0], np.load(args.mhr_faces, allow_pickle=False).astype(np.int64), names, args.map)
    else:
        outline = None
        if args.outline:
            with np.load(args.outline, allow_pickle=False) as z:
                alpha = z["alpha"]
                outline = alpha, {"focal_px": float(z["focal_px"]), "cam_t": z["cam_t"].astype(np.float64),
                                  "size": (alpha.shape[1], alpha.shape[0])}
        out, error = fit_bodies(fit, vertices, state, names, same_shape=not args.per_frame_shape, outline=outline)
        g = fit.g
        q = _quats(out.pop("R").astype(np.float64))
        q[q[..., 3] < 0] *= -1
        P = out.pop("P")
        np.save(args.output_dir / "skeleton.npy", np.concatenate([P, q, np.ones(P.shape[:2] + (1,))], -1))
        np.save(args.output_dir / "vertices.npy", out.pop("vertices").astype(np.float32))
        weights = g.data["deformation_rig/skinning_weights"].T
        top = np.argsort(-weights, axis=1)[:, :4].astype(np.int32)
        w4 = np.take_along_axis(weights, top, 1)
        np.savez(args.output_dir / "rig.npz", parents=g.rig_parents(), joint_indices=top, skin_weights=w4.astype(np.float32),
                 faces=g.data["triangles"].astype(np.int32), **out)
        report = {"names": g.rig_names, "unit": "m", "conversion_error_m": error, "shared_identity": not args.per_frame_shape,
                  "dropped_skin_weight_max": float(1 - w4.sum(1).min())}
    report["seconds"] = round(time.perf_counter() - start, 2)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
