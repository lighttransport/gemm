"""Permissively licensed face topologies fitted onto a vhuman subject.

The procedural rig remains the animation correspondence scaffold. Its fitted
surface, controls and skinning are transferred onto the selected source's own
vertices/UVs; GNM PCA or ICT authored shapes inform the exported controls.
Weights live outside tracked source, under models/vhuman-rig-models.
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import bake, template
from .common import edges

ROOT = Path(__file__).resolve().parents[3]
GNM_SHA256 = "61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb"
GNM_REVISION = "c01e90d298d82301f9fd18f54806be751775cb7c"
ICT_REVISION = "da5f95a607f5e6b37755b38d3385d7f2853732e5"
SOURCES = ("gnm_v3", "ict_facekit_light", "procedural")


@dataclass
class Source:
    name: str
    vertices: np.ndarray
    triangles: np.ndarray
    triangle_uvs: np.ndarray
    identity_basis: np.ndarray | None
    expression_basis: np.ndarray | None
    authored_shapes: dict[str, np.ndarray]
    fit_mask: np.ndarray
    provenance: dict
    eye_centers: np.ndarray | None = None
    expression_names: list[str] | None = None
    lip_sides: np.ndarray | None = None  # +1 upper, -1 lower, 0 outside lip anatomy


def fingerprint(source: Source) -> str:
    """Fingerprint loaded topology/bases, including mutable local ICT files."""
    h = hashlib.sha256(source.name.encode())
    def array(label, values):
        if values is None:
            return
        a = np.ascontiguousarray(values)
        h.update(label.encode()+b'\0'+str(a.shape).encode()+a.dtype.str.encode())
        h.update(a.view(np.uint8))
    for label in ('vertices','triangles','triangle_uvs','identity_basis','expression_basis','eye_centers'):
        array(label,getattr(source,label))
    for name,shape in sorted(source.authored_shapes.items()):
        array(name,shape)
    h.update(str(source.expression_names).encode())
    return h.hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _gnm_path(cache: Path) -> Path:
    from ..face_assets import data_root
    if Path(cache) == data_root():
        from ..face_assets import asset_path
        installed = asset_path("gnm")
        if installed.is_file():
            if _sha256(installed) != GNM_SHA256:
                raise ValueError(f"GNM v3 weight hash mismatch: {installed}")
            return installed
    path = cache / "gnm-v3/gnm_head.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/google/gnm-v3/resolve/{GNM_REVISION}/v3_0/gnm_head.npz"
        partial = path.with_suffix(".partial")
        try:
            urllib.request.urlretrieve(url, partial)
            if _sha256(partial) != GNM_SHA256:
                raise ValueError("GNM v3 weight hash mismatch")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    if _sha256(path) != GNM_SHA256:
        raise ValueError(f"GNM v3 weight hash mismatch: {path}")
    return path


def _ict_path(cache: Path) -> Path:
    source = cache / "ict-facekit/source"
    path = source / "FaceXModel/generic_neutral_mesh.obj"
    if path.exists():
        return path.parent
    source.parent.mkdir(parents=True, exist_ok=True)
    # An immutable revision keeps the morph vertex order and topology stable.
    url = f"https://github.com/USC-ICT/ICT-FaceKit/archive/{ICT_REVISION}.zip"
    archive = source.parent / "ict-facekit.zip"
    try:
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            prefix = f"ICT-FaceKit-{ICT_REVISION}/"
            for member in z.infolist():
                if not member.filename.startswith(prefix) or member.is_dir():
                    continue
                rel = Path(member.filename[len(prefix):])
                if not rel.parts or rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("unsafe ICT-FaceKit archive member")
                dst = source / rel
                if not dst.resolve().is_relative_to(source.resolve()):
                    raise ValueError("unsafe ICT-FaceKit archive member")
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, dst.open("wb") as out:
                    import shutil
                    shutil.copyfileobj(src, out)
    finally:
        archive.unlink(missing_ok=True)
    if not path.exists():
        raise FileNotFoundError(f"ICT-FaceKit Light neutral mesh missing: {path}")
    return path.parent


def _obj(path: Path, *, faces: bool = True):
    pos, uv, tri, tri_uv = [], [], [], []
    with path.open() as fh:
        for line in fh:
            if line.startswith("v "):
                pos.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt ") and faces:
                uv.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f ") and faces:
                corners = [x.split("/") for x in line.split()[1:]]
                for i in range(1, len(corners) - 1):
                    part = [corners[j] for j in (0, i, i + 1)]
                    vi=[int(x[0])-1 if int(x[0])>0 else len(pos)+int(x[0]) for x in part]
                    ui=[int(x[1])-1 if int(x[1])>0 else len(uv)+int(x[1]) for x in part]
                    if any(not 0<=j<len(pos) for j in vi) or any(not 0<=j<len(uv) for j in ui):
                        raise ValueError('OBJ index outside defined vertices/UVs')
                    tri.append(vi)
                    tri_uv.append(ui)
    p = np.asarray(pos, np.float32)
    if not faces:
        return p
    t = np.asarray(tri, np.int32)
    u = np.asarray(uv, np.float32)[np.asarray(tri_uv, np.int32)]
    return p, t, u


def load(name: str, cache: Path | None = None) -> Source:
    if name not in SOURCES[:2]:
        raise ValueError(f"unknown external face model: {name}")
    from ..face_assets import data_root
    cache = Path(cache) if cache is not None else data_root()
    if name == "gnm_v3":
        path = _gnm_path(cache)
        with np.load(path, allow_pickle=False) as z:
            names = z["vertex_group_names"].tolist()
            exterior = z["vertex_groups"][names.index("skin_exterior")] > .5
            skin = exterior
            ids = np.flatnonzero(skin)
            remap = np.full(len(skin), -1, np.int32)
            remap[ids] = np.arange(len(ids))
            all_tris = z["triangles"]
            valid = skin[all_tris].all(1)
            tris = remap[all_tris[valid]]
            uv = z["triangle_uvs"][valid].astype(np.float32)
            vertices = z["template_vertex_positions"][ids].astype(np.float32)
            ib = z["vertex_identity_basis"][:170, ids].astype(np.float32)
            eb = z["expression_basis"][:, ids].astype(np.float32)
            lip_sides = ((z['vertex_groups'][names.index('upper_lip'), ids] > .5).astype(np.int8)
                         - (z['vertex_groups'][names.index('lower_lip'), ids] > .5).astype(np.int8))
            if len(eb) != len(z["expression_names"]):
                raise ValueError("GNM expression basis/name dimension mismatch")
            return Source(name, vertices, tris, uv, ib, eb, {}, exterior[ids],
                          {"model": name, "version": str(z["version"]), "sha256": GNM_SHA256,
                           "license": "Apache-2.0", "expression_dim": len(eb),
                           "identity_dim": len(z["vertex_identity_basis"]),
                           "source": "https://huggingface.co/google/gnm-v3"},
                          eye_centers=z["template_joint_positions"][[3, 2]].astype(np.float32),
                          expression_names=z["expression_names"].tolist(), lip_sides=lip_sides)
    folder = _ict_path(cache)
    vertices, tris, uv = _obj(folder / "generic_neutral_mesh.obj")
    if len(vertices) != 26719:
        raise ValueError("ICT-FaceKit Light vertex count mismatch")
    # Face and head/neck are the exterior. Socket/mouth components need their
    # own interior material and cannot be baked from the subject's skin photo.
    # M_Face and M_BackHead share the first 14,062 vertices; later vertices
    # are gums, teeth, eyes and tear/occlusion components.
    skin = np.arange(len(vertices)) < 14062
    exterior = skin.copy()
    ids = np.flatnonzero(skin)
    valid = skin[tris].all(1)
    tris, uv = tris[valid], uv[valid]
    # Light uses two horizontal UDIM tiles. Pack both into one atlas so the
    # existing glTF/USD single-texture material and baker retain every island.
    uv = uv.copy()
    uv[..., 0] *= .5
    neutral = vertices[ids] * .01  # ICT OBJ coordinates are centimetres.
    identity = np.stack([(_obj(folder / f"identity{i:03}.obj", faces=False)[ids] - vertices[ids]) * .01
                         for i in range(100)]).astype(np.float32)
    shapes = {}
    for path in sorted(folder.glob("*.obj")):
        if path.stem.startswith("identity") or path.stem == "generic_neutral_mesh":
            continue
        v = _obj(path, faces=False)
        if len(v) == len(vertices):
            shapes[path.stem] = ((v[ids] - vertices[ids]) * .01).astype(np.float32)
    sclera_ids = {"M_ScleraRight": set(), "M_ScleraLeft": set()}
    active = None
    for line in (folder / "generic_neutral_mesh.obj").read_text().splitlines():
        if line.startswith("usemtl "):
            active = line.split()[1]
        elif line.startswith("f ") and active in sclera_ids:
            sclera_ids[active].update(int(c.split("/")[0])-1 for c in line.split()[1:])
    eye_centers = []
    for material_name in ("M_ScleraRight", "M_ScleraLeft"):
        eye = vertices[sorted(sclera_ids[material_name])] * .01
        eye_centers.append((eye.min(0)+eye.max(0))*.5)
    return Source(name, neutral, tris, uv, identity, None, shapes, exterior[ids],
                  {"model": name, "revision": ICT_REVISION, "license": "MIT",
                   "identity_dim": len(identity), "authored_shapes": len(shapes),
                   "source": "https://github.com/USC-ICT/ICT-FaceKit"}, eye_centers=np.array(eye_centers))


def _similarity(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    ac, bc = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ac).T @ (b - bc))
    fix = np.diag([1., 1., np.linalg.det(u @ vt)])
    R = (u @ fix @ vt).T
    s = float(np.sum((a - ac) @ R.T * (b - bc)) / np.maximum(np.sum((a - ac) ** 2), 1e-12))
    return s, R, bc - s * R @ ac


def _closest_map(points: np.ndarray, surface: np.ndarray, tris: np.ndarray, k: int = 12):
    from scipy.spatial import cKDTree
    tri_pos = surface[tris]
    tree = cKDTree(tri_pos.mean(1))
    _, cand = tree.query(points, k=min(k, len(tris)))
    if cand.ndim == 1:
        cand = cand[:, None]
    best_t = np.zeros(len(points), np.int32)
    best_b = np.zeros((len(points), 3), np.float32)
    best_d = np.full(len(points), np.inf)
    for col in range(cand.shape[1]):
        tri_id = cand[:, col]
        corners = tri_pos[tri_id]
        q, bary = bake._closest_on_triangles(points, corners[:, 0], corners[:, 1], corners[:, 2])
        dist = np.linalg.norm(points - q, axis=1)
        take = dist < best_d
        best_d[take], best_t[take], best_b[take] = dist[take], tri_id[take], bary[take]
    return tris[best_t], best_b, best_d


def _map_values(values: np.ndarray, ids: np.ndarray, bary: np.ndarray) -> np.ndarray:
    return np.einsum("vj,vjc->vc", bary, values[ids])


def native_mouth_curves(src: Source, pos: np.ndarray, samples=33):
    """Use native lip boundaries, rather than a photographed expression's seam."""
    from .common import resample_polyline
    def boundary(triangles):
        edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                        triangles[:, [2, 0]]]), axis=1)
        edges, count = np.unique(edges, axis=0, return_counts=True)
        return edges[count == 1]
    def chain(edges):
        neighbors = {}
        for a, b in edges:
            neighbors.setdefault(int(a), []).append(int(b))
            neighbors.setdefault(int(b), []).append(int(a))
        ends = [j for j, links in neighbors.items() if len(links) == 1]
        if len(ends) != 2 or any(len(links) > 2 for links in neighbors.values()):
            raise ValueError('native lip boundary must be one open chain')
        current = min(ends, key=lambda j: pos[j, 0]); order = [current]
        previous = None
        while True:
            following = [j for j in neighbors[current] if j != previous]
            if not following:
                break
            previous, current = current, following[0]
            order.append(current)
            if len(order) > len(neighbors):
                raise ValueError('native lip boundary contains a cycle')
        if len(order) != len(neighbors):
            raise ValueError('disconnected native lip boundary')
        return resample_polyline(pos[order], samples)
    if src.lip_sides is None:
        raise ValueError('native lip anatomy is unavailable')
    exterior = boundary(src.triangles)
    inner, outer = [], []
    for side in (1, -1):
        mask = src.lip_sides == side
        opening = exterior[mask[exterior].all(1)]
        lip_edges = boundary(src.triangles[mask[src.triangles].all(1)])
        opening_set = set(map(tuple, opening))
        outside = np.array([e for e in lip_edges if tuple(e) not in opening_set], dtype=np.int32)
        inner.append(chain(opening)); outer.append(chain(outside))
    return .5 * (inner[0] + inner[1]), outer[0], outer[1]


def _surface_map(points, surface, triangles, source_sides=None, surface_sides=None):
    ids, bary, distance = _closest_map(points, surface, triangles)
    if source_sides is not None and surface_sides is not None:
        for side in (1, -1):
            selected = source_sides == side
            labels = surface_sides[triangles] * side
            allowed = (labels >= 0).all(1) & (labels > 0).any(1)
            if selected.any():
                if not allowed.any():
                    raise ValueError('procedural surface lacks the matching lip anatomy')
                ids[selected], bary[selected], distance[selected] = _closest_map(
                    points[selected], surface, triangles[allowed])
    return ids, bary, distance


def _fit_identity(src: Source, target: np.ndarray, *, iterations: int = 3):
    from scipy.spatial import cKDTree
    fit_ids = np.flatnonzero(src.fit_mask)
    fit_ids = fit_ids[::max(1, len(fit_ids) // 1800)]
    base = src.vertices.astype(np.float64)
    tgt = target.astype(np.float64)
    # Both source models and the vhuman head use +Y up, face +Z.
    sy = np.quantile(base[fit_ids, 1], [.05, .95])
    ty = np.quantile(tgt[:, 1], [.05, .95])
    scale = float(np.clip((ty[1] - ty[0]) / max(sy[1] - sy[0], 1e-6), .6, 1.6))
    R = np.eye(3)
    t = tgt.mean(0) - scale * base[fit_ids].mean(0)
    tree = cKDTree(tgt)
    coeff = np.zeros(0 if src.identity_basis is None else len(src.identity_basis))
    for _ in range(iterations):
        posed = base + (np.einsum("i,ivc->vc", coeff, src.identity_basis) if len(coeff) else 0)
        moving = scale * posed[fit_ids] @ R.T + t
        dist, nearest = tree.query(moving)
        keep = dist <= np.quantile(dist, .8)
        ds, dR, dt = _similarity(moving[keep], tgt[nearest[keep]])
        ds = float(np.clip(ds, .9, 1.1))
        t = ds * dR @ t + dt
        R = dR @ R
        scale *= ds
        if len(coeff):
            moving = scale * base[fit_ids] @ R.T + t
            _, nearest = tree.query(moving)
            B = np.einsum("ivc,dc->ivd", src.identity_basis[:, fit_ids], R) * scale
            A = B.transpose(1, 2, 0).reshape(-1, len(coeff))
            y = (tgt[nearest] - moving).reshape(-1)
            lam = max(float(np.median(np.sum(A * A, axis=0))) * .04, 1e-10)
            coeff = np.linalg.solve(A.T @ A + lam * np.eye(len(coeff)), A.T @ y)
            coeff = np.clip(coeff, -3., 3.)
    positioned = base + (np.einsum("i,ivc->vc", coeff, src.identity_basis) if len(coeff) else 0)
    positioned = scale * positioned @ R.T + t
    return positioned, scale, R, coeff


def _ict_name(name: str) -> list[str]:
    if name == "browInnerUp":
        return ["browInnerUp_L", "browInnerUp_R"]
    if name == "cheekPuff":
        return ["cheekPuff_L", "cheekPuff_R"]
    if name.endswith("Left"):
        return [name[:-4] + "_L"]
    if name.endswith("Right"):
        return [name[:-5] + "_R"]
    return [name]


def merged_influences(joints, weights, limit=4):
    """Merge repeated triangle-corner joint slots before retaining influences."""
    joints = np.asarray(joints, np.int32)
    weights = np.asarray(weights, np.float64)
    n = len(joints)
    combined = np.zeros((n, int(joints.max())+1), np.float64)
    np.add.at(combined, (np.repeat(np.arange(n), joints.shape[1]), joints.reshape(-1)), weights.reshape(-1))
    k = min(limit, combined.shape[1])
    selected = np.argsort(-combined, axis=1)[:, :k]
    values = np.take_along_axis(combined, selected, axis=1)
    out_j, out_w = np.zeros((n,limit),np.int32), np.zeros((n,limit),np.float32)
    out_j[:,:k],out_w[:,:k] = selected,values
    out_w /= np.maximum(out_w.sum(1,keepdims=True),1e-12)
    return out_j,out_w


def _smooth_mouth_corners(src: Source, pos: np.ndarray, shapes: dict, scale: float, steps: int = 12) -> dict:
    """Even out the motion around the mouth corners. The nearest template point there can lie on the skin, on either lip
    or on the way into the mouth, so neighbouring vertices would otherwise be pulled apart."""
    from scipy.sparse import coo_matrix
    seam = native_mouth_curves(src, pos)[0]
    mm = .001 * scale
    distance = np.minimum(*(np.linalg.norm(pos - corner, axis=1) for corner in (seam[0], seam[-1])))
    strength = np.clip((14 * mm - distance) / (8 * mm), 0, 1)[:, None]
    e = edges(src.triangles)
    i, j = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    average = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(pos),) * 2).tocsr()
    count = np.maximum(np.bincount(i, minlength=len(pos)), 1)[:, None]
    out = {}
    for name, d in shapes.items():
        d = np.asarray(d, np.float64)
        for _ in range(steps):
            d = d + .7 * strength * (average @ d / count - d)
        out[name] = d.astype(np.float32)
    return out


def fit_and_transfer(src: Source, proc_pos: np.ndarray, proc_tris: np.ndarray,
                     proc_shapes: dict, proc_joints: np.ndarray, proc_weights: np.ndarray, *, fitted=None,
                     proc_lip_sides=None, lids=None):
    """``lids``: (lid part of the shapes, fitted eyes, expressions.lid_profile). With it, GNM's lids are moved on their
    own margins instead of copying the lid part from the procedural head."""
    from scipy.spatial import cKDTree
    if fitted is not None:
        pos, scale, R = fitted
        pos = np.asarray(pos, np.float64).copy()
        if pos.shape != src.vertices.shape or not np.isfinite(pos).all():
            raise ValueError('fitted source geometry mismatch')
        identity = np.zeros(0)
    else:
        pos, scale, R, identity = _fit_identity(src, proc_pos)
        # The statistical identity gives a plausible starting shape. Project the
        # visible skin onto the already fitted subject surface so the imported UV
        # atlas is baked from nearby source texels, then propagate that residual
        # gently into the socket/mouth interior.
        fit = np.flatnonzero(src.fit_mask)
        fit_tri, fit_bary, _ = _closest_map(pos[fit], proc_pos, proc_tris)
        disp = _map_values(proc_pos, fit_tri, fit_bary) - pos[fit]
        length = np.linalg.norm(disp, axis=1, keepdims=True)
        disp *= np.minimum(1., .025 / np.maximum(length, 1e-12))
        from scipy.spatial import cKDTree as Tree
        tree_fit = Tree(pos[fit])
        _, nearest_fit = tree_fit.query(pos, k=min(6, len(fit)))
        if nearest_fit.ndim == 1:
            nearest_fit = nearest_fit[:, None]
        correction = .75 * disp + .25 * disp[nearest_fit[fit]].mean(1)
        pos[fit] += correction
        interior = np.flatnonzero(~src.fit_mask)
        pos[interior] += .35 * disp[nearest_fit[interior]].mean(1)
    ids, bary, error = _surface_map(pos, proc_pos, proc_tris, src.lip_sides, proc_lip_sides)
    shapes = {name: _map_values(delta, ids, bary).astype(np.float32)
              for name, delta in proc_shapes.items()}
    own_lids = {}
    if lids is not None and src.name == "gnm_v3":
        from . import native_lids
        part, eyes, profile = lids
        own_lids = native_lids.build(pos, src.triangles, eyes, profile)
        for name in own_lids.keys() & shapes.keys():
            shapes[name] = _map_values(proc_shapes[name] - part[name], ids, bary).astype(np.float32)
    if src.name == "ict_facekit_light":
        for name, target in list(shapes.items()):
            native = [_name for _name in _ict_name(name) if _name in src.authored_shapes]
            if native and not name.startswith("ml_") and not name.startswith("corr_"):
                d = sum((src.authored_shapes[n] for n in native), np.zeros_like(pos))
                d = (scale * d @ R.T).astype(np.float32)
                size = np.sqrt(np.mean(d * d))
                target_size = np.sqrt(np.mean(target * target))
                if .2 * target_size < size < 4 * target_size:
                    shapes[name] = .5 * d + .5 * target
    else:
        basis = (scale * np.einsum("evc,dc->evd", src.expression_basis, R)).astype(np.float32)
        fit = np.flatnonzero(src.fit_mask)
        sample = fit[::max(1, len(fit) // 850)]
        A = basis[:, sample].reshape(len(basis), -1).T.astype(np.float64)
        names = [k for k in shapes if not k.startswith("ml_") and not k.startswith("corr_")]
        Y = np.stack([shapes[k][sample].reshape(-1) for k in names], 1).astype(np.float64)
        lam = max(float(np.median(np.sum(A * A, axis=0))) * .05, 1e-10)
        coeff = np.linalg.solve(A.T @ A + lam * np.eye(len(basis)), A.T @ Y)
        coeff = np.clip(coeff, -3., 3.)
        projected = np.einsum("ei,evc->ivc", coeff, basis)
        for i, name in enumerate(names):
            target = shapes[name]
            pred = projected[i]
            rms = np.sqrt(np.mean(target[sample] ** 2))
            mismatch = np.sqrt(np.mean((pred[sample] - target[sample]) ** 2))
            if rms > 1e-8 and mismatch < 1.5 * rms:
                shapes[name] = (.5 * pred + .5 * target).astype(np.float32)
    for name in own_lids.keys() & shapes.keys():
        shapes[name] = (shapes[name] + own_lids[name]).astype(np.float32)
    if src.name == "gnm_v3" and src.lip_sides is not None:
        shapes = _smooth_mouth_corners(src, pos, shapes, scale)
    # Interpolate all influences, then keep the four largest per source vertex.
    jcat = proc_joints[ids].reshape(len(pos), -1)
    wcat = (proc_weights[ids] * bary[:, :, None]).reshape(len(pos), -1)
    J, W = merged_influences(jcat, wcat)
    stats = dict(src.provenance, identity_coefficients=identity.tolist(),
                 median_surface_distance_mm=round(float(np.median(error)) * 1000, 3),
                 p95_surface_distance_mm=round(float(np.quantile(error, .95)) * 1000, 3),
                 vertices=int(len(pos)), triangles=int(len(src.triangles)))
    if src.name == "gnm_v3":
        from .gnm_expression import project
        stats['expression_mapping'] = project(basis, np.stack([shapes[k] for k in names]),
                                              names, src.expression_names)
        stats['expression_basis_alignment'] = {'scale': float(scale), 'rotation': R.tolist()}
    return pos.astype(np.float32), shapes, J, W, stats


def remap_contacts(viz: dict | None, proc_pos: np.ndarray, model_pos: np.ndarray,
                   model_tris: np.ndarray, *, proc_lip_sides=None, model_lip_sides=None) -> dict | None:
    if not viz:
        return None
    from scipy.spatial import cKDTree
    from . import contacts
    _, near_proc = cKDTree(proc_pos).query(model_pos)
    _, near_model = cKDTree(model_pos).query(proc_pos)
    if proc_lip_sides is not None and model_lip_sides is not None:
        # The two neutral lips can touch or cross slightly. A geometric nearest
        # neighbor can reverse a contact pair even after semantic skin transfer.
        for side in (1, -1):
            procedural = np.flatnonzero(proc_lip_sides == side)
            imported = np.flatnonzero(model_lip_sides == side)
            if not len(procedural) or not len(imported):
                raise ValueError('contact transfer lacks matching lip anatomy')
            near_proc[imported] = procedural[cKDTree(proc_pos[procedural]).query(model_pos[imported])[1]]
            near_model[procedural] = imported[cKDTree(model_pos[imported]).query(proc_pos[procedural])[1]]
    def region(old):
        return np.flatnonzero(np.isin(near_proc, np.asarray(old, np.int32))).tolist()
    out = {k: v for k, v in viz.items() if k not in
           ("eye", "lip_ids", "pairs_upper", "pairs_lower", "verts", "nbr_ptr", "nbr_idx")}
    out["eye"] = [dict(e, ids=region(e["ids"])) for e in viz["eye"]]
    out["lip_ids"] = region(viz["lip_ids"])
    pairs = [(int(near_model[u]), int(near_model[l]))
             for u, l in zip(viz["pairs_upper"], viz["pairs_lower"])]
    pairs = sorted({(u, l) for u, l in pairs if u != l})
    out["pairs_upper"] = [u for u, _ in pairs]
    out["pairs_lower"] = [l for _, l in pairs]
    out.update(contacts.graph(out, model_tris))
    return out


def as_template(src: Source) -> template.Template:
    n = len(src.vertices)
    uv = src.triangle_uvs.reshape(-1, 2).copy()
    return template.Template(np.zeros((n, 2), np.float32), np.zeros(n, np.int8),
                             np.full(n, -1, np.int8), np.zeros(n, np.int8),
                             np.zeros(n, np.int16), src.triangles.astype(np.int32),
                             np.zeros(len(src.triangles), np.int8), uv,
                             np.arange(len(uv), dtype=np.int32).reshape(-1, 3),
                             info=src.provenance.copy())
