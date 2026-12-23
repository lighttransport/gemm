"""Join a GNM Head topology face rig to the GNM Body mesh at their shared neck ring.

The body's ``head`` vertex group has GNM Head's quads in a different vertex order.
``build`` recovers the vertex map: shared expression vectors identify most
vertices, a similarity-aligned template seeds the rigid parts, and walking quad
edges fixes the rest. ``gnm_head_body_map.npz`` holds the result.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

MAP = Path(__file__).with_name("gnm_head_body_map.npz")
HEAD_VERTICES = 17821


def _edges(quads):
    return {(q[c], q[(c + 1) % 4]): (i, c) for i, q in enumerate(quads) for c in range(4)}


def _walk(mapping, head_quads, head_edges, body_quads, body_edges, start):
    """Extend mapping over the quad component of ``start``; False on any contradiction."""
    seen, todo = {start}, deque([start])
    while todo:
        q = head_quads[todo.popleft()]
        hit = next(((c, body_edges.get((mapping[q[c]], mapping[q[(c + 1) % 4]]))) for c in range(4)
                    if mapping[q[c]] >= 0 and mapping[q[(c + 1) % 4]] >= 0), None)
        if hit is None or hit[1] is None:
            return False
        c, (bq, bc) = hit
        for k in range(4):
            v, w = q[(c + k) % 4], body_quads[bq][(bc + k) % 4]
            if mapping[v] >= 0 and mapping[v] != w:
                return False
            mapping[v] = w
        for k in range(4):
            other = head_edges.get((q[(k + 1) % 4], q[k]))
            if other is not None and other[0] not in seen:
                seen.add(other[0])
                todo.append(other[0])
    return True


def build(head: dict, body: dict) -> np.ndarray:
    """GNM Head vertex -> GNM Body vertex. Raises unless one-to-one with every quad matching."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from ..rig.face_models import _similarity
    group = np.flatnonzero(body["vertex_groups"][body["vertex_group_names"].tolist().index("head")] > .5)
    n = len(head["template_vertex_positions"])
    if len(group) != n:
        raise ValueError("GNM Body head group does not match the GNM Head vertex count")
    sketch = np.random.default_rng(0).standard_normal((head["expression_basis"].shape[0] * 3, 24)).astype(np.float32)
    code = lambda e: e.transpose(1, 0, 2).reshape(e.shape[1], -1) @ sketch
    a, b = code(head["expression_basis"]), code(body["expression_basis"][:, group])
    d, near = cKDTree(b).query(a, k=2, workers=4)
    sure = (np.linalg.norm(a, axis=1) > 1e-3) & (d[:, 0] < 1e-6) & (d[:, 1] > 1e-5)
    seed = np.full(n, -1, np.int64)
    seed[sure] = group[near[sure, 0]]
    inside = np.zeros(len(body["template_vertex_positions"]), bool)
    inside[group] = True
    hq, bq = head["quads"].tolist(), body["quads"][inside[body["quads"]].all(1)].tolist()
    he, be = _edges(hq), _edges(bq)
    hv, bv = head["template_vertex_positions"].astype(np.float64), body["template_vertex_positions"].astype(np.float64)
    s, r, t = _similarity(hv[sure], bv[seed[sure]])
    placed = hv @ (s * r).T + t
    bq_array = np.asarray(bq)
    centre = cKDTree(bv[bq_array].mean(1))
    q = head["quads"]
    _, label = connected_components(coo_matrix((np.ones(q.size), (np.repeat(q[:, 0], 4), q.reshape(-1))), shape=(n, n)), directed=False)
    out = np.full(n, -1, np.int64)
    quad_label = label[q[:, 0]]
    for part in np.unique(quad_label):
        quads = np.flatnonzero(quad_label == part)
        members = label == part
        known = quads[(seed[q[quads]] >= 0).all(1)]
        best = None
        if len(known):
            trial = np.where(members, seed, -1)
            if _walk(trial, hq, he, bq, be, int(known[0])):
                best = trial
        else:  # rigid part: try nearby body quads in every rotation and keep the closest consistent walk
            best_error = np.inf
            for start in quads[np.linspace(0, len(quads) - 1, min(4, len(quads))).astype(int)]:
                for cand in centre.query(placed[q[start]].mean(0), k=12)[1]:
                    for turn in range(4):
                        trial = np.full(n, -1, np.int64)
                        trial[q[start]] = np.roll(bq_array[cand], turn)
                        if _walk(trial, hq, he, bq, be, int(start)) and (trial[members] >= 0).all():
                            error = np.linalg.norm(bv[trial[members]] - placed[members], axis=1).mean()
                            if error < best_error:
                                best, best_error = trial, error
        if best is None:
            raise ValueError("GNM Head component has no consistent match on GNM Body")
        out[members] = best[members]
    if (out < 0).any() or len(np.unique(out)) != n:
        raise ValueError("GNM Head to Body map is not one-to-one")
    body_set = {tuple(sorted(x)) for x in bq}
    if len(hq) != len(bq) or any(tuple(sorted(x)) not in body_set for x in out[q].tolist()):
        raise ValueError("GNM Head quads do not all exist on GNM Body")
    return out.astype(np.int32)


def load() -> np.ndarray:
    with np.load(MAP, allow_pickle=False) as z:
        m = z["body_vertex"]
    if m.shape != (HEAD_VERTICES,) or len(np.unique(m)) != HEAD_VERTICES:
        raise ValueError("invalid GNM Head to Body map")
    return m


BAND = .06  # metres above the seam over which the body neck turns into the fitted face


class HeadLink:
    """Geometry shared by the body mesh and an exported ``gnm_v3`` face rig."""

    def __init__(self, face_dir: Path, gnm):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        from ..face_assets import asset_path
        self.gnm = gnm
        with np.load(asset_path("gnm"), allow_pickle=False) as h:
            exterior = np.flatnonzero(h["vertex_groups"][h["vertex_group_names"].tolist().index("skin_exterior")] > .5)
        vmap = np.asarray(json.loads((face_dir / "viz.json").read_text())["parts"]["head_skin"]["vmap"], np.int64)
        if vmap.max() >= len(exterior):
            raise ValueError("face rig skin does not have GNM Head topology")
        head_to_body = load()
        self.body_ids = head_to_body[exterior[vmap]]           # body vertex per exported head_skin vertex
        self.head = gnm.group("head")
        self.removed = self.head[gnm.data["triangles"]].all(1)  # body faces the face rig replaces
        quads, template = gnm.data["quads"], gnm.data["template_vertex_positions"].astype(np.float64)
        inside = self.head[quads].all(1)
        self.ring = np.intersect1d(quads[inside], quads[~inside])
        if not np.isin(self.ring, self.body_ids).all():
            raise ValueError("face rig skin is missing part of the neck ring")
        a, b = quads[inside].reshape(-1), np.roll(quads[inside], -1, 1).reshape(-1)
        graph = coo_matrix((np.linalg.norm(template[a] - template[b], axis=1), (a, b)), shape=(len(template),) * 2)
        d = dijkstra(graph.tocsr(), directed=False, indices=self.ring, min_only=True)
        x = np.clip(np.where(np.isfinite(d), d, BAND) / BAND, 0, 1)
        self.blend = x * x * (3 - 2 * x)                        # 0 on the ring, 1 where the fitted face takes over

    def align(self, positions: np.ndarray, body_vertices: np.ndarray):
        """Similarity from rig space to the posed body using every face vertex above the blend band."""
        from ..rig.face_models import _similarity
        use = self.blend[self.body_ids] >= 1
        source, target = positions[use], body_vertices[self.body_ids[use]]
        s, r, t = _similarity(source, target)
        if not .6 <= s <= 1.6:
            raise ValueError(f"face/body scale {s:.3f} is implausible")
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = r * s, t
        return out, float(np.linalg.norm(source @ (s * r).T + t - target, axis=1).mean())

    def merge(self, placed: np.ndarray, body_vertices: np.ndarray) -> np.ndarray:
        """Body vertices with the head skin replaced by the placed face, blended to the body at the ring."""
        out, w = body_vertices.copy(), self.blend[self.body_ids][:, None]
        out[self.body_ids] = placed * w + body_vertices[self.body_ids] * (1 - w)
        return out

    def skin(self, joints, weights, body_joints, body_weights, *, static, body_head: int, face_head: int):
        """Move the face rig's rigid neck/head weight onto body joints.

        ``static`` are the face joints that only carry the head as a whole. Away from the
        ring the body-head share follows the face rig's own head joint, so speech head
        motion still works; on the ring weights equal the body's exactly.
        """
        n, size = len(joints), int(max(joints.max(), body_joints.max(), face_head)) + 1
        dense, own = np.zeros((n, size)), np.zeros((n, size))
        rows = np.arange(n)[:, None]
        np.add.at(dense, (rows, joints.astype(np.int64)), weights)
        np.add.at(own, (rows, body_joints[self.body_ids].astype(np.int64)), body_weights[self.body_ids])
        w = self.blend[self.body_ids]
        own[:, face_head] += own[:, body_head] * w
        own[:, body_head] *= 1 - w
        share = dense[:, static].sum(1)
        dense[:, static] = 0
        moving = dense * w[:, None]
        dense = moving + own * (1 - moving.sum(1, keepdims=True))
        top = np.argsort(-dense, axis=1, kind="stable")[:, :4]
        value = np.take_along_axis(dense, top, 1)
        on_ring = w == 0
        top[on_ring], value[on_ring] = body_joints[self.body_ids[on_ring]], body_weights[self.body_ids[on_ring]]
        return top.astype(np.uint16), (value / value.sum(1, keepdims=True)).astype(np.float32), float(share.mean())

    def parameters(self, merged: np.ndarray, fit: dict, ridge: float = 1e-6) -> dict:
        """GNM Body parameters of the joined body: solved face_* modes plus a bind-space remainder."""
        g = self.gnm
        ids = np.unique(self.body_ids)
        rot, trans = fit["rotations"][None].astype(np.float64), fit["translation"][None].astype(np.float64)
        identity = fit["identity"].astype(np.float64).copy()
        ev = g.evaluator(ids)
        zero, _ = ev(identity, rot, trans)
        # Skinning is affine in the bind offset, so three unit offsets give each vertex's matrix.
        A = np.stack([(ev(identity, rot, trans, offset=np.eye(3)[c][None, None])[0] - zero)[0] for c in range(3)], -1)
        wanted = np.linalg.solve(A, (merged[ids] - zero[0])[..., None])[..., 0]
        comp = g.groups["face"]
        basis = g.data["vertex_identity_basis"][comp][:, ids].astype(np.float64).reshape(len(comp), -1).T
        w = np.repeat(self.blend[ids], 3)[:, None]
        delta = np.linalg.solve(basis.T @ (basis * w) + ridge * np.eye(len(comp)) * len(ids), basis.T @ (wanted.reshape(-1) * w[:, 0]))
        identity[comp] += delta
        offset = np.zeros((len(merged), 3), np.float32)
        offset[ids] = wanted - (basis @ delta).reshape(-1, 3)
        # face_* modes also move the eyeballs; the vertices themselves are what the export uses.
        back, _ = ev(identity, rot, trans, offset=offset[ids][None].astype(np.float64))
        return {"identity": identity.astype(np.float32), "rotations": fit["rotations"], "translation": fit["translation"],
                "head_offset": offset, "error": float(np.linalg.norm(back[0] - merged[ids], axis=1).max())}


def uses_gnm_head(face_dir: Path) -> bool:
    return json.loads((face_dir / "rig.json").read_text()).get("face_model") == "gnm_v3" and (face_dir / "viz.json").is_file()


def main(argv=None) -> int:
    from ..face_assets import asset_path
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=MAP)
    args = ap.parse_args(argv)
    with np.load(asset_path("gnm"), allow_pickle=False) as h, np.load(asset_path("gnm_body"), allow_pickle=False) as b:
        keys = ("template_vertex_positions", "expression_basis", "quads", "vertex_groups", "vertex_group_names")
        head, body = {k: h[k] for k in keys}, {k: b[k] for k in keys}
    m = build(head, body)
    np.savez_compressed(args.out, body_vertex=m)
    from ..rig.face_models import _similarity
    a, b = head["template_vertex_positions"].astype(float), body["template_vertex_positions"][m].astype(float)
    s, r, t = _similarity(a, b)
    e = np.linalg.norm(a @ (s * r).T + t - b, axis=1) * 1e3
    print(json.dumps({"vertices": len(m), "scale": s, "mean_mm": e.mean(), "max_mm": e.max()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
