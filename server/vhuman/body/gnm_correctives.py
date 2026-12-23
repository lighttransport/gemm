"""Learn linear pose correctives for GNM Body from posed MHR meshes. Needs PyTorch.

  python -m server.vhuman.body.gnm_correctives --data PREFIX... --joint-names JSON --out FILE.npz

Each PREFIX has PREFIX_v.npy / PREFIX_s.npy: MHR vertices (cm) and joint states of the
neutral identity in varied poses. Rounds alternate between fitting GNM poses with the
current correctives and ridge regression of the remaining bind-space error on joint
rotations. A vertex only listens to joints whose (smoothed) skin weights reach it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .gnm_body import RIG, VERTICES
from .gnm_runner import CM, MAP, Fitter, _mhr_joint_ids, _quat_matrix, sample_ids

JOINTS = ["spine_1", "spine_2", "spine_3", "neck", "head"] + [
    f"{s}_{j}" for s in ("left", "right") for j in ("shoulder", "arm", "elbow", "hand", "leg", "knee", "foot", "toe_base")]


def influence(g):
    """[joints, V] in 0..1: how strongly each corrective joint may move each vertex."""
    from scipy.sparse import coo_matrix, diags
    w = np.zeros((len(g.joint_names), VERTICES))
    np.add.at(w, g.control, g.data[RIG + "skinning_weights"])
    q = g.data["quads"]
    a, b = q.reshape(-1), np.roll(q, -1, 1).reshape(-1)
    m = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(VERTICES,) * 2).tocsr()
    m.data[:] = 1
    m = diags(1 / np.maximum(np.asarray(m.sum(1)).ravel(), 1)) @ m
    smooth = w.T
    for _ in range(12):
        smooth = .5 * smooth + .5 * (m @ smooth)
    out = []
    for name in JOINTS:
        j = g.joint_names.index(name)
        use = {j, g.parents[j]}
        if name.endswith("_arm"):
            use.add(g.parents[g.parents[j]])          # chest and back move with the shoulder
        if name.endswith("_leg"):
            use.add(g.joint_names.index("spine_1"))
        out.append(np.clip(smooth[:, sorted(use)].sum(1) / .3, 0, 1))
    rigid = w[[g.joint_names.index(n) for n in ("head", "left_eye", "right_eye")]].sum(0)
    return np.stack(out) * np.clip(1 - rigid, 0, 1)   # the head itself stays exactly the fitted face


def load(prefixes, names, corr):
    v = np.concatenate([np.load(p + "_v.npy", allow_pickle=False) for p in prefixes]).astype(np.float64) * CM
    s = np.concatenate([np.load(p + "_s.npy", allow_pickle=False) for p in prefixes]).astype(np.float64)
    points = np.stack([np.einsum("vk,vkc->vc", corr["bary"], f[corr["ids"].astype(np.int64)]) for f in v])
    return points.astype(np.float32), s


def fit_poses(fit, points, state, names, corr, start=None, steps=8, samples=2500):
    """Pose-only fit of the neutral identity; returns rotations, translations."""
    g = fit.g
    ids = sample_ids(g, corr["weight"] > 0, samples)
    ev, w, z = g.evaluator(ids, identity_ids=fit.ids), np.sqrt(corr["weight"][ids]), corr["latent"].astype(np.float64)
    world = _quat_matrix(state[:, _mhr_joint_ids(names)(g.joint_names), 3:7]) @ corr["rotation_offset"]
    init = np.stack([fit.local(m) for m in world])
    rot = init if start is None else start[0]
    targets = points[:, ids]
    return fit.solve_poses(ev, targets, w, z, rot, fit.place(ev, z, rot, targets, w), inits=init, steps=steps)


@torch.no_grad()
def residuals(fit, points, rots, trans, corr, *, bind=True):
    """Joint features [N,F], posed error [N,V] and the bind-space offsets that would remove it."""
    g = fit.g
    ev, shape = g.evaluator(identity_ids=fit.ids), fit.shape(g.array(corr["latent"]))
    B = g.array(g.data["bone_aligned_template_joint_orientations"])
    from ..rig.gnm_model import rotation_matrices
    ids = [g.joint_names.index(n) for n in JOINTS]
    F, E, D = [], [], []
    W = g.array(g.data[RIG + "skinning_weights"])
    for p, r, t in zip(points, rots, trans):
        r, target = g.array(r)[None], g.array(p)
        v, (R, _) = ev(shape, r, g.array(t)[None])
        F.append((rotation_matrices(torch.einsum("jmn,bjn->bjm", B, r))[0, ids] - g.array(np.eye(3))).reshape(-1))
        gap = target - v[0]
        E.append(gap.norm(dim=-1))
        if bind:
            M = torch.einsum("jv,jmn->vmn", W, R[0])
            # Damped inverse: strongly folded skin has a nearly singular blend.
            MtM = M.transpose(1, 2) @ M + .02 * g.array(np.eye(3))
            d = torch.linalg.solve(MtM, (M.transpose(1, 2) @ gap[..., None]))[..., 0]
            D.append(d * (.06 / d.norm(dim=-1, keepdim=True).clamp(min=.06)))
    return torch.stack(F), torch.stack(E), torch.stack(D) if bind else None


@torch.no_grad()
def regress(F, D, reach, weight, lam, batch=1024):
    """Per-vertex ridge with intercept; returns coefficients [F,V,3] (intercept dropped)."""
    n, f = F.shape
    Fc, Dc = F - F.mean(0), D - D.mean(0)
    G, H = (Fc.T @ Fc / n).double(), torch.einsum("nf,nvc->vfc", Fc, Dc).double() / n
    s = reach.repeat_interleave(9, 0).T.double()      # [V,F]
    out = torch.zeros(f, D.shape[1], 3, device=F.device)
    eye = torch.eye(f, device=F.device, dtype=torch.float64)
    todo = torch.nonzero((weight > 0) & (s.sum(1) > 0))[:, 0]
    for ids in todo.split(batch):
        k = s[ids]
        x = torch.linalg.solve(G[None] * k[:, :, None] * k[:, None] + lam * eye, k[..., None] * H[ids])
        out[:, ids] = (k[..., None] * x).permute(1, 0, 2).float()
    return out


def compress(coef, rank):
    f = coef.shape[0]
    u, s, vt = torch.linalg.svd(coef.reshape(f, -1), full_matrices=False)
    return (u[:, :rank] * s[:rank]).cpu().numpy(), vt[:rank].reshape(rank, -1, 3).cpu().numpy()


def smooth_basis(g, basis, weight, strength):
    """Screened bi-Laplacian smoothing: fills unmatched vertices and removes per-vertex noise.

    Vertices that carried no corrective because no joint reaches them (the head) stay at zero.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    q = g.data["quads"]
    a, b = q.reshape(-1), np.roll(q, -1, 1).reshape(-1)
    m = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(VERTICES,) * 2).tocsr()
    m.data[:] = 1
    lap = diags(np.ones(VERTICES)) - diags(1 / np.maximum(np.asarray(m.sum(1)).ravel(), 1)) @ m
    reach = influence(g).max(0)
    free = np.flatnonzero(reach > 0)
    lap = lap.tocsc()[:, free]                        # fixed vertices are zero, so their columns drop out
    conf = diags(np.asarray(weight, np.float64)[free] + 1e-6)
    solve = splu((conf + strength * lap.T @ lap).tocsc()).solve
    out = np.zeros(basis.shape, np.float32)
    rhs = conf @ basis[:, free].transpose(1, 0, 2).reshape(len(free), -1)
    out[:, free] = solve(rhs).reshape(len(free), len(basis), 3).transpose(1, 0, 2)
    return out * np.clip(reach / .05, 0, 1)[None, :, None].astype(np.float32)   # no leak into the rigid head


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--joint-names", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--smooth", type=float, default=100., help="mesh smoothing of the learned offsets; 0 disables")
    args = ap.parse_args(argv)
    names = [n.removeprefix("mhr_") for n in json.loads(Path(args.joint_names).read_text())]
    with np.load(MAP, allow_pickle=False) as z:
        corr = {k: z[k] for k in z.files}
    points, state = load(args.data, names, corr)
    points, state = points[:args.limit], state[:args.limit]
    fit = Fitter(args.device, correctives=False)
    g, valid = fit.g, corr["weight"] > 0
    reach, weight = g.array(influence(g)), g.array(corr["weight"])
    check = np.arange(len(points)) % 6 == 0           # validation poses choose the ridge
    lam, start, clock = None, None, time.perf_counter()
    for i in range(args.rounds):
        start = fit_poses(fit, points, state, names, corr, start, steps=8 if i == 0 else 4)
        F, E, _ = residuals(fit, points, *start, corr, bind=False)
        print(f"round {i}: train mean {E[:, valid][~check].mean() * 1e3:.2f} mm, validation poses "
              f"{E[:, valid][check].mean() * 1e3:.2f} mm, {time.perf_counter() - clock:.0f} s", flush=True)
        # Targets are measured against the uncorrected mesh, so each round refits the whole corrective.
        current = g.correctives
        g.set_correctives(None, None, None)
        F, _, D = residuals(fit, points, *start, corr)
        g.correctives = current
        a, b = torch.as_tensor(~check, device=F.device), torch.as_tensor(check, device=F.device)
        if lam is None:
            best = np.inf
            for trial in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2):
                c = regress(F[a], D[a], reach, weight, trial)
                guess = torch.einsum("nf,fvc->nvc", F[b] - F[a].mean(0), c) + D[a].mean(0)
                e = float((guess - D[b])[:, torch.as_tensor(valid, device=F.device)].norm(dim=-1).mean()) * 1e3
                print(f"  ridge {trial:g}: validation bind error {e:.2f} mm", flush=True)
                if e < best:
                    best, lam = e, trial
        coef = regress(F[a], D[a], reach, weight, lam)
        g.set_correctives(JOINTS, *compress(coef, args.rank))
    encode, basis = compress(coef, args.rank)
    if args.smooth:
        basis = smooth_basis(g, basis, corr["weight"], args.smooth)
    scale = float(np.abs(basis).max() / 32767)
    np.savez_compressed(args.out, joints=np.array(JOINTS), encode=encode.astype(np.float32),
                        basis=np.round(basis / scale).astype(np.int16), scale=scale, ridge=lam)
    print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size, "poses": len(points), "ridge": lam}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
