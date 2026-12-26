"""Build one skinned avatar from SAM 3D Body, Pixal3D and an existing face rig.

The SAM result is an MHR *posed* mesh. Its decoded model parameters let the
official local MHR model reproduce that pose and the 127 bind transforms;
using a zero-pose bind would detach the generated clothing and photograph.
All exported geometry is metres, +Y up, face +Z. Pose correctives are baked
at the bind pose; interchangeable GLB/USD skins use linear blend skinning.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import shutil
import struct
import time
from pathlib import Path
from server.model_paths import MODELS_ROOT

import numpy as np
from PIL import Image

from ..eye.glb import GLB, GLBBuilder, png_bytes
from ..rig import gltf, usd
from ..rig.build import ExportPart, RigAsset
from ..rig.common import normalize, quat_from_matrix, vertex_normals
from . import shape_pool

DEFAULT_HEAD = MODELS_ROOT / "sam3d-body/safetensors/sam3d_body_mhr_head.safetensors"
FLIP_CAMERA = np.array([1.0, -1.0, -1.0])
FLIP_PIXAL = np.array([-1.0, 1.0, -1.0])


def _safetensor(path: Path, name: str) -> np.ndarray:
    """Read one tensor without importing safetensors into the rig interpreter."""
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    spec = header[name]
    dtype = {"F32": "<f4", "I64": "<i8", "I32": "<i4"}[spec["dtype"]]
    start, stop = spec["data_offsets"]
    return np.memmap(path, dtype=dtype, mode="r", offset=8 + size + start,
                     shape=tuple(spec["shape"]))


def _state_matrix(state: np.ndarray, unit_to_m: float = .01) -> np.ndarray:
    """Global joint state: translation in native units, xyzw quaternion, uniform scale."""
    x, y, z, w = state[3:7]
    r = np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                  [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                  [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]])
    out = np.eye(4)
    out[:3, :3] = r * float(state[7])
    out[:3, 3] = state[:3] * unit_to_m
    return out


def _joint_entry(name, parent, bind, parent_bind=None):
    local = bind if parent_bind is None else np.linalg.inv(parent_bind) @ bind
    scale = float(np.cbrt(np.linalg.det(local[:3, :3])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid MHR joint scale at {name}")
    rot = local[:3, :3] / scale
    return {"name": name, "parent": parent, "bind": bind.tolist(),
            "rest_translation": local[:3, 3].tolist(), "rest_rotation": rot.tolist(),
            "rest_scale": scale}


def _similarity(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Upright similarity fit, excluding reflections and large image-pose errors."""
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    fix = np.diag([1, 1, np.linalg.det(u @ vt)])
    rot = (u @ fix @ vt).T
    scale = float(np.sum((target - b) * ((source - a) @ rot.T)) /
                  np.maximum(np.sum((source - a) ** 2), 1e-12))
    if not .6 <= scale <= 1.6:
        raise ValueError(f"face/body landmark scale {scale:.3f} is implausible")
    out = np.eye(4)
    out[:3, :3] = rot * scale
    out[:3, 3] = b - rot @ a * scale
    return out, float(np.mean(np.linalg.norm(source @ out[:3, :3].T + out[:3, 3] - target, axis=1)))


def _face_alignment(face_dir: Path, vertices: np.ndarray, state: np.ndarray,
                    mapping: np.ndarray, unit_to_m: float = .01) -> tuple[np.ndarray, float]:
    feat = json.loads((face_dir / "features.json").read_text())
    eyes = {e["side"]: e["center"] for e in feat["eyes"]}
    pts = feat["points"]
    src = np.asarray([pts["nose_tip"], eyes["left"], eyes["right"],
                      pts["ear_left"], pts["ear_right"]], np.float64)
    combined = np.vstack([vertices, state[:, :3] * unit_to_m])
    dst = np.asarray(mapping[:5], np.float64) @ combined
    # MHR70 is nose, left eye, right eye, left ear, right ear. In MHR's
    # +Y-up frame the face points toward +Z, like vhuman's head frame.
    return _similarity(src, dst)


def _head_skin(face_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(positions, triangles) of the face rig's skin, in the face rig's own space."""
    g = GLB.load(face_dir / "rig.glb")
    prims = [p for m in g.doc["meshes"] if m["name"] == "head_skin" for p in m["primitives"]]
    if not prims:
        raise ValueError("face rig has no head_skin mesh")
    positions, triangles, count = [], [], 0
    for p in prims:
        positions.append(g.accessor(p["attributes"]["POSITION"]).astype(np.float64))
        triangles.append(g.accessor(p["indices"]).reshape(-1, 3).astype(np.int64) + count)
        count += len(positions[-1])
    return np.concatenate(positions), np.concatenate(triangles)


def _fit_head(positions: np.ndarray, alignment: np.ndarray, target: np.ndarray, rounds: int = 60) -> np.ndarray:
    """Similarity that lays a face template onto the body's own head, starting from the landmark ``alignment``.

    The five landmarks mean different points on a GNM body and on a face template, which makes the
    head about a tenth too small, so the two surfaces are matched instead.
    """
    from scipy.spatial import cKDTree
    eyes_up = positions[:, 1] > -.09          # face and cranium; templates differ most in the neck
    use = positions[eyes_up][::max(1, int(eyes_up.sum()) // 5000)]
    tree = cKDTree(target)
    out = alignment
    for _ in range(rounds):
        distance, near = tree.query(use @ out[:3, :3].T + out[:3, 3], workers=-1)
        keep = distance <= max(np.quantile(distance, .8), .002)     # ears, lips and hairline differ
        out, _error = _similarity(use[keep], target[near[keep]])
    return out


def _over_the_neck(positions: np.ndarray, body: np.ndarray, neck_y: float, loop: np.ndarray,
                   normals: np.ndarray) -> np.ndarray:
    """Lay the rim of the neck opening ``loop`` on the body below the cut, and keep the head outside it there.

    ``normals`` are the body's vertex normals.
    """
    from scipy.spatial import cKDTree
    cut = neck_y + .025
    shown = (body[:, 1] <= cut) & (body[:, 1] > neck_y - .06)       # the body that remains
    target, outward = body[shown], normals[shown]
    out = positions.copy()
    near_cut = out[:, 1] < cut + .015
    if not len(target) or not near_cut.any():
        return out
    tree = cKDTree(target)
    rim = cKDTree(loop).query(out, workers=-1)[0]
    pulled = rim < .02
    if pulled.any():
        _, near = tree.query(out[pulled], workers=-1)
        weight = (1 - rim[pulled] / .02)[:, None]
        out[pulled] = (target[near] + .0015 * outward[near]) * weight + out[pulled] * (1 - weight)
    _, near = tree.query(out[near_cut], workers=-1)
    height = ((out[near_cut] - target[near]) * outward[near]).sum(1)
    fade = np.clip((cut + .015 - out[near_cut, 1]) / .015, 0, 1)
    out[near_cut] += (np.maximum(.0015 - height, 0) * fade)[:, None] * outward[near]
    return out


def _follow_the_neck(positions: np.ndarray, joints: np.ndarray, weights: np.ndarray, body: np.ndarray,
                     loop: np.ndarray, body_joints: np.ndarray, body_weights: np.ndarray):
    """Skin weights [V,4] that move the rim of the neck opening with the body under it.

    The head's own weights take over within 3 cm, so that turning or nodding does not open the join.
    """
    from scipy.spatial import cKDTree
    share = np.clip(1 - cKDTree(loop).query(positions, workers=-1)[0] / .03, 0, 1)
    ids = np.flatnonzero(share > 0)
    joints, weights = joints.copy(), weights.copy()
    if not len(ids):
        return joints, weights
    near = cKDTree(body).query(positions[ids], workers=-1)[1]
    mixed = np.zeros((len(ids), max(4, int(max(joints.max(), body_joints.max())) + 1)))
    rows = np.arange(len(ids))[:, None]
    np.add.at(mixed, (rows, joints[ids]), weights[ids] * (1 - share[ids, None]))
    np.add.at(mixed, (rows, body_joints[near]), body_weights[near] * share[ids, None])
    top = np.argsort(-mixed, axis=1)[:, :4]
    value = np.take_along_axis(mixed, top, 1)
    joints[ids] = top
    weights[ids] = value / value.sum(1, keepdims=True)
    return joints, weights


def _neck_opening(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Vertex positions [N,3] of the lowest open edge of a mesh: the face template's neck opening."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, weld = np.unique(np.round(positions, 5), axis=0, return_inverse=True)
    weld = weld.ravel()
    edges, uses = np.unique(np.sort(weld[triangles][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0,
                            return_counts=True)
    edges = edges[uses == 1]
    if not len(edges):
        raise ValueError("face rig skin has no neck opening")
    count = int(weld.max()) + 1
    _, label = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (count, count)),
                                    directed=False)
    welded = np.zeros((count, 3))
    welded[weld] = positions
    loops = [welded[np.unique(edges[label[edges[:, 0]] == c])] for c in np.unique(label[edges[:, 0]])]
    loops = [p for p in loops if len(p) > 8] or loops
    return min(loops, key=lambda p: p[:, 1].mean())


def _png_material(image: np.ndarray, name: str) -> dict:
    return {"gltf": {"name": name, "pbrMetallicRoughness":
                     {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                      "roughnessFactor": .85}, "doubleSided": True},
            "images": {0: png_bytes(image)}}


def _surface_points(vertices: np.ndarray, faces: np.ndarray, count: int = 40_000) -> np.ndarray:
    """Points spread evenly over the surface, whatever the mesh density."""
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(0)
    tri = rng.choice(len(faces), count, p=area / area.sum())
    u, v = rng.random((2, count, 1))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    return a[tri] + u * (b - a)[tri] + v * (c - a)[tri]


def is_greyscale(image: np.ndarray) -> bool:
    """True when the person in an RGBA image has no colour, as in a black-and-white photo."""
    rgb = image[image[..., 3] > 127][:, :3].astype(np.int16)
    return len(rgb) > 0 and float(np.percentile(np.ptp(rgb, axis=1), 99)) <= 3


def without_colour(rgb: np.ndarray) -> np.ndarray:
    """Replace invented hues by their brightness; a further alpha channel is kept."""
    out = rgb.copy()
    out[..., :3] = np.rint(rgb[..., :3] @ np.array([.2126, .7152, .0722]))[..., None].astype(rgb.dtype)
    return out


def _mesh_texture(glb_path: Path | None, target: np.ndarray,
                  extent: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Nearest textured Pixal3D surface sample after silhouette-scale alignment.

    The generated front photograph is the visible-area anchor; these colours
    fill side and rear texels. A poor Pixal3D geometry fit is reported rather
    than being treated as body shape or a second rig. ``extent`` replaces the target
    vertices for centring and scale, for bodies with very uneven vertex density.
    """
    fallback = np.tile(np.array([125, 119, 111], np.uint8), (len(target), 1))
    if glb_path is None or not glb_path.is_file():
        return fallback, {"source": "neutral_fallback"}
    from scipy.spatial import cKDTree
    g = GLB.load(glb_path)
    pos, uv, rgb = [], [], []
    for mesh in g.doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "TEXCOORD_0" not in attrs:
                continue
            p = g.accessor(attrs["POSITION"]).astype(np.float32)
            t = g.accessor(attrs["TEXCOORD_0"]).astype(np.float32)
            mat = g.doc["materials"][prim.get("material", 0)]
            info = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if info is None:
                continue
            im = g.image(g.doc["textures"][info["index"]]["source"])
            if im.ndim == 2:
                im = np.repeat(im[..., None], 3, axis=2)
            im = im[..., :3]
            xy = np.clip(t * [im.shape[1] - 1, im.shape[0] - 1], 0, [im.shape[1] - 1, im.shape[0] - 1]).astype(int)
            pos.append(p * FLIP_PIXAL)
            rgb.append(im[xy[:, 1], xy[:, 0]])
    if not pos:
        return fallback, {"source": "neutral_fallback", "reason": "Pixal3D has no UV base colour"}
    p = np.concatenate(pos)
    c = np.concatenate(rgb)
    if len(p) > 250_000:
        ids = np.linspace(0, len(p) - 1, 250_000).astype(np.int64)
        p, c = p[ids], c[ids]
    # Pixal3D textures have stray black texels at chart edges; the median of nearby samples drops them.
    near = 1 if extent is None else 9
    extent = target if extent is None else extent
    p_center, t_center = np.median(p, axis=0), np.median(extent, axis=0)
    p_size = np.percentile(p, 97, axis=0) - np.percentile(p, 3, axis=0)
    t_size = np.percentile(extent, 97, axis=0) - np.percentile(extent, 3, axis=0)
    scale = float(np.median(t_size[:2] / np.maximum(p_size[:2], 1e-6)))
    aligned = (p - p_center) * scale + t_center
    distance, ids = cKDTree(aligned).query(target, k=near, workers=-1)
    if near > 1:
        distance, colors = distance[:, 0], np.median(c[ids], axis=1).astype(np.uint8)
    else:
        colors = c[ids]
    return colors, {"source": "pixal3d", "median_distance_m": round(float(np.median(distance)), 4),
                    "scale": round(scale, 4)}


def _project(vertices: np.ndarray, meta: dict) -> np.ndarray:
    v = vertices * FLIP_CAMERA
    camera = np.asarray(meta["cam_t"], np.float64)
    z = v[:, 2] + camera[2]
    if np.median(z) <= 0:
        raise ValueError("SAM 3D Body camera has invalid depth")
    f = float(meta["focal_px"])
    w, h = meta["image"]["width"], meta["image"]["height"]
    return np.column_stack([f * (v[:, 0] + camera[0]) / z + w * .5,
                            f * (v[:, 1] + camera[1]) / z + h * .5,
                            z])


def _clothed_colours(colors, under, vertices, faces, joints, weights, names, image, meta, greyscale):
    """Vertex colours for a dressed body, what `_atlas_body` needs to keep other things' pixels off it, and a report.

    Slits in the cloth show the cloth's colour, and hands that the photo hides get the colour of the visible skin."""
    from scipy.ndimage import binary_dilation
    from .garment_fit import depth_layers
    from .garment_shell import Limbs
    under, cloth_colour, cloth_pixels = under
    limbs = Limbs.from_names(names, joints, weights)
    hands = [limbs.left_hand > .5, limbs.right_hand > .5]
    under = under & ~hands[0] & ~hands[1]
    colors = np.where(under[:, None], cloth_colour, colors).astype(np.float32)
    points = _project(vertices, meta)
    front, _ = depth_layers(points, faces, image.shape[:2])
    centre = points[faces].mean(1)
    x, y = (np.clip(np.rint(centre[:, i]).astype(int), 0, image.shape[1 - i] - 1) for i in (0, 1))
    visible = centre[:, 2] < np.nan_to_num(front[y, x], nan=np.inf) + .025
    a, b, c = (vertices[faces] * FLIP_CAMERA).transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    facing = normal[:, 2] < -.5 * np.linalg.norm(normal, axis=1)
    bare = visible & facing & (image[y, x, 3] > 127) & ~binary_dilation(cloth_pixels, iterations=3)[y, x]

    def sample(part):
        rgb = image[y, x, :3][bare & part[faces].all(1)].astype(np.float64)
        if len(rgb) < 40:
            return None
        light = rgb.mean(1)
        return np.median(rgb[light >= np.median(light)], axis=0)  # hair, beard and shadow are darker than skin
    face = sample(limbs.head > .5)
    seen = [sample(h) for h in hands]
    seen = [s if s is not None and (face is None or s.mean() > .4 * face.mean()) else None for s in seen]
    report, darkest = {}, np.zeros(len(vertices))
    for i, side in enumerate(("left", "right")):
        colour, source = next(((s, n) for s, n in ((seen[i], "same hand"), (seen[1 - i], "other hand"), (face, "face"))
                               if s is not None), (None, "pixal3d"))
        report[side] = source
        if colour is not None:
            colors[hands[i]] = colour
            darkest[hands[i]] = .45 * colour.mean()  # anything darker belongs to what the hand touches
    if greyscale:
        colors = without_colour(np.clip(colors, 0, 255).astype(np.uint8)[None])[0]
    covered = under[faces].all(1)
    return colors, (visible, covered & ~_rim_faces(faces, covered), darkest[faces].min(1)), report


def _rim_faces(faces, covered, rings=2):
    """Covered faces within ``rings`` of an uncovered one."""
    near = np.zeros(faces.max() + 1, bool)
    near[faces[~covered]] = True
    for _ in range(rings - 1):
        near[faces[near[faces].any(1)]] = True
    return covered & near[faces].any(1)


def _atlas_body(vertices: np.ndarray, faces: np.ndarray, joints: np.ndarray, weights: np.ndarray,
                image: np.ndarray, meta: dict, pixal_colors: np.ndarray, res: int, neck_y: float,
                keep: np.ndarray | None = None, photo_vertices: np.ndarray | None = None, clothed=None):
    """Stable per-triangle atlas; duplicate seam vertices and bake photo/Pixal colour."""
    # Keep the neck below the attached facial head. Its lower skin is moved
    # toward the MHR surface before export, so this hidden overlap avoids a gap.
    # A mesh seam (keep: face mask) replaces the height cut; normals still use every face.
    # photo_vertices: the same body in the photographed pose, when `vertices` were straightened.
    # clothed: (faces the camera sees, faces well under cloth, darkest photo value per face); the photo is
    # not used where something else is in front. Faces under the edge of the cloth keep the photo, so that
    # the cloth ends where the picture shows it ending.
    photo_vertices = vertices if photo_vertices is None else photo_vertices
    all_faces = faces
    faces = faces[vertices[faces].mean(axis=1)[:, 1] <= neck_y + .025] if keep is None else faces[keep]
    if not len(faces):
        raise ValueError("body vanished at neck trim")
    grid = math.ceil(math.sqrt(len(faces)))
    idx = np.arange(len(faces))
    col, row = idx % grid, idx // grid
    tile = 1.0 / grid
    uv = np.stack([np.stack([col + .09, row + .09], -1),
                   np.stack([col + .87, row + .09], -1),
                   np.stack([col + .09, row + .87], -1)], 1).reshape(-1, 2) * tile
    positions = vertices[faces].reshape(-1, 3).astype(np.float32)
    normal = vertex_normals(vertices, all_faces if keep is not None else faces)[faces].reshape(-1, 3).astype(np.float32)
    part = ExportPart("body_skin", "body", positions, normal, uv.astype(np.float32), None,
                      np.arange(len(positions), dtype=np.int32).reshape(-1, 3),
                      joints[faces].reshape(-1, 4).astype(np.uint16),
                      weights[faces].reshape(-1, 4).astype(np.float32))
    tex = np.zeros((res, res, 3), np.uint8)
    tex[:] = [125, 119, 111]
    photo = np.asarray(image, np.uint8)
    proj = _project(photo_vertices, meta)
    front_count = 0
    if clothed is not None:
        chosen = vertices[all_faces].mean(axis=1)[:, 1] <= neck_y + .025 if keep is None else keep
        visible, covered, darkest = (x[chosen] for x in clothed)
    # At 2048 this visits about one million texels. Interpolating projected
    # pixels retains detail that vertex-colour transfer would discard.
    for i, tri in enumerate(faces):
        cell_x, cell_y = int(col[i] * res / grid), int(row[i] * res / grid)
        next_x, next_y = int((col[i] + 1) * res / grid), int((row[i] + 1) * res / grid)
        xs = np.arange(cell_x, next_x)
        ys = np.arange(cell_y, next_y)
        if not len(xs) or not len(ys):
            continue
        xx, yy = np.meshgrid(xs, ys)
        u = (xx + .5) / res * grid - col[i]
        v = (yy + .5) / res * grid - row[i]
        b1, b2 = (u - .09) / .78, (v - .09) / .78
        b0 = 1 - b1 - b2
        inside = (b0 >= 0) & (b1 >= 0) & (b2 >= 0)
        if not inside.any():
            continue
        # Fill the entire cell with clamped edge colours, including a small
        # gutter. Mip filtering then cannot bleed the neutral atlas background
        # into every triangle edge.
        bc = np.maximum(np.stack([b0, b1, b2], -1).reshape(-1, 3), 0)
        bc /= np.maximum(bc.sum(1, keepdims=True), 1e-8)
        fill = bc @ pixal_colors[tri].astype(np.float32)
        cam_tri = photo_vertices[tri] * FLIP_CAMERA
        nz = np.cross(cam_tri[1] - cam_tri[0], cam_tri[2] - cam_tri[0])[2]
        if nz < 0 and (clothed is None or visible[i]):
            q = bc @ proj[tri]
            ix = np.rint(q[:, 0]).astype(int)
            iy = np.rint(q[:, 1]).astype(int)
            ok = (ix >= 0) & (iy >= 0) & (ix < photo.shape[1]) & (iy < photo.shape[0])
            ix = np.clip(ix, 0, photo.shape[1] - 1)
            iy = np.clip(iy, 0, photo.shape[0] - 1)
            ok &= photo[iy, ix, 3] > 127
            if clothed is not None and covered[i]:
                ok[:] = False  # whatever the photo shows there lies on the cloth
            weight = np.ones(len(ix))
            if clothed is not None and darkest[i] > 0:
                # Fade out what is too dark to be this hand; a hard switch leaves patches.
                weight = np.clip((photo[iy, ix, :3].mean(1) - darkest[i]) / (.6 * darkest[i]), 0, 1)
                ok &= weight > 0
            fill[ok] += weight[ok, None] * (photo[iy[ok], ix[ok], :3] - fill[ok])
            front_count += int((ok & inside.reshape(-1)).sum())
        tex[yy, xx] = np.clip(fill, 0, 255).astype(np.uint8).reshape(len(ys), len(xs), 3)
    return part, tex, {"triangles": int(len(faces)), "atlas": res, "photo_texels": front_count}


def _face_parts(face_dir: Path, alignment: np.ndarray, joints_offset: int,
                body_vertices: np.ndarray, neck_y: float, link=None, opening: tuple | None = None):
    """``link``: (HeadLink, merged body vertices, body faces, joints4, weights4, face joints) for a real mesh seam.

    ``opening``: (neck opening, body vertex normals, body joints [V,4], body weights [V,4]) for a head that
    ends above ``neck_y + .02``; see _over_the_neck and _follow_the_neck. No triangles are dropped then. Otherwise the face template's wide lower collar is
    pulled onto the body by height and trimmed at the cut."""
    from scipy.spatial import cKDTree
    g = GLB.load(face_dir / "rig.glb")
    rot = alignment[:3, :3]
    scale = float(np.cbrt(np.linalg.det(rot)))
    rotation = rot / scale
    neck = body_vertices[(body_vertices[:, 1] > neck_y - .06) &
                         (body_vertices[:, 1] < neck_y + .06)]
    tree = cKDTree(neck) if len(neck) else None
    mats, parts = {}, []
    for mi, mat in enumerate(g.doc["materials"]):
        images = {}
        def collect(obj):
            if isinstance(obj, dict):
                for k, value in obj.items():
                    if k.endswith("Texture") and isinstance(value, dict) and "index" in value:
                        ti = int(value["index"])
                        src = g.doc["textures"][ti]["source"]
                        bv = g.doc["bufferViews"][g.doc["images"][src]["bufferView"]]
                        start = bv.get("byteOffset", 0)
                        images[ti] = bytes(g.bin[start:start + bv["byteLength"]])
                    else:
                        collect(value)
            elif isinstance(obj, list):
                for value in obj:
                    collect(value)
        collect(mat)
        mats[f"face_{mi}"] = {"gltf": copy.deepcopy(mat), "images": images}
    for mesh in g.doc["meshes"]:
        for prim in mesh["primitives"]:
            a = prim["attributes"]
            pos = g.accessor(a["POSITION"]).astype(np.float64) @ rot.T + alignment[:3, 3]
            normal = normalize(g.accessor(a["NORMAL"]).astype(np.float64) @ rotation.T)
            uv = g.accessor(a["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in a else None
            tangents = g.accessor(a["TANGENT"]).astype(np.float32) if "TANGENT" in a else None
            if tangents is not None:
                tangents[:, :3] = tangents[:, :3] @ rotation.T
            triangles = g.accessor(prim["indices"]).reshape(-1, 3).astype(np.int32)
            joints = g.accessor(a["JOINTS_0"]).astype(np.uint16) + joints_offset
            weights = g.accessor(a["WEIGHTS_0"]).astype(np.float32)
            fade = None
            if mesh["name"] == "head_skin" and link is not None:
                seam, merged, body_faces, body_j, body_w, face_names, head_index = link
                fade = seam.blend[seam.body_ids][:, None]
                pos = merged[seam.body_ids]
                surface = vertex_normals(merged, body_faces)[seam.body_ids]
                normal = normalize(normal * fade + surface * (1 - fade))
                static = [joints_offset + face_names.index(n) for n in ("root", "neck", "head")]
                joints, weights, _ = seam.skin(joints, weights, body_j, body_w, static=static,
                                               body_head=head_index, face_head=static[2])
            elif mesh["name"] == "head_skin" and opening is not None:
                loop, body_normals, body_j, body_w = opening
                pos = _over_the_neck(pos, body_vertices, neck_y, loop, body_normals)
                joints, weights = _follow_the_neck(pos, joints, weights, body_vertices, loop, body_j, body_w)
            elif mesh["name"] == "head_skin" and tree is not None:
                # Morphs at this band are effectively zero. Make its lower
                # neck coincide with MHR before the body-head cut.
                band = pos[:, 1] < neck_y + .045
                if band.any():
                    _, near = tree.query(pos[band], workers=-1)
                    blend = np.clip((pos[band, 1] - (neck_y + .01)) / .035, 0, 1)[:, None]
                    pos[band] = neck[near] * (1 - blend) + pos[band] * blend
                # The face template has a wide lower collar. Faces touching
                # that collar stretch into visible shoulder spikes after the
                # head is registered to a different body. Keep the narrow
                # neck section, which still overlaps MHR at the cut.
                triangles = triangles[np.min(pos[triangles, 1], axis=1) >= neck_y + .02]
            shapes = {}
            for name, target in zip(mesh.get("extras", {}).get("targetNames", []), prim.get("targets", [])):
                ids, delta = g.sparse_accessor(target["POSITION"])
                ni = g.sparse_accessor(target["NORMAL"])[1] if "NORMAL" in target else None
                keep = 1. if fade is None else fade[ids]  # expressions vanish at the seam
                shapes[name] = (ids.astype(np.int64), (delta @ rot.T * keep).astype(np.float32),
                                (ni @ rotation.T * keep).astype(np.float32) if ni is not None and len(ni) == len(ids) else None)
            parts.append(ExportPart(mesh["name"], f"face_{prim['material']}", pos.astype(np.float32),
                                    normal.astype(np.float32), uv, tangents, triangles,
                                    joints, weights, shapes))
    return parts, mats


def _clean_face(face_dir: Path, materials: dict) -> dict:
    """Take the dark patches out of the face skin's base colour in ``materials``; see face_tone.py."""
    from .face_tone import clean
    confidence = face_dir / "rig_confidence.png"
    if not confidence.is_file():
        return {"status": "none", "reason": "the face rig has no confidence map"}
    g = GLB.load(face_dir / "rig.glb")
    prim = next((p for m in g.doc["meshes"] if m["name"] == "head_skin" for p in m["primitives"]), None)
    if prim is None:
        return {"status": "none", "reason": "the face rig has no head_skin mesh"}
    material = materials[f"face_{prim['material']}"]
    index = material["gltf"]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    image = np.asarray(Image.open(io.BytesIO(material["images"][index])).convert("RGB"))
    teeth = [p for m in g.doc["meshes"] if m["name"] == "teeth_upper" for p in m["primitives"]]
    mouth = float(g.accessor(teeth[0]["attributes"]["POSITION"])[:, 1].mean()) if teeth else None
    cleaned, report = clean(image, np.asarray(Image.open(confidence).convert("L")),
                            g.accessor(prim["attributes"]["POSITION"]).astype(np.float64),
                            g.accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float64),
                            g.accessor(prim["indices"]).reshape(-1, 3).astype(np.int64), mouth=mouth)
    material["images"][index] = png_bytes(cleaned)
    return report


def _mhr_rig(rig, state: np.ndarray, unit_to_m: float = .01):
    names = rig["names"]
    parents = rig["parents"]
    bind = np.stack([_state_matrix(s, unit_to_m) for s in state])
    joints = [_joint_entry(n, names[parents[i]] if parents[i] >= 0 else None,
                           bind[i], bind[parents[i]] if parents[i] >= 0 else None)
              for i, n in enumerate(names)]
    return joints, names, bind


def _face_rig(face_dir: Path, alignment: np.ndarray, body_head_bind: np.ndarray,
              body_head_name: str):
    definition = json.loads((face_dir / "rig.json").read_text())
    source = definition["joints"]
    joint_by_name = {j["name"]: j for j in source}
    joints = []
    for j in source:
        bind = alignment @ np.asarray(j["bind"], np.float64)
        parent = j["parent"] if j["parent"] is not None else body_head_name
        parent_bind = (alignment @ np.asarray(joint_by_name[parent]["bind"], np.float64)
                       if parent in joint_by_name else body_head_bind)
        joints.append(_joint_entry(j["name"], parent, bind, parent_bind))
    return definition, joints


def _hair(out: Path, link, vertices, faces, face_parts, image, meta, to_photo, rigid, strands: bool = True):
    """(parts, materials, report) of the scalp hair; see hair_shell.py and hair_strands.py. ``to_photo`` takes the head to the photographed pose.

    ``rigid`` marks the joints that hair may follow; the jaw and the lids are not among them."""
    from . import hair_shell as hs
    from .garments import _Unproject, _source_parts
    entry = out / "hair.json"
    if not entry.is_file():
        return [], {}, {"status": "none", "reason": "not requested"}
    record = json.loads(entry.read_text())
    if record["status"] != "segmented":
        return [], {}, record
    try:
        if link is None:
            raise ValueError("hair needs a face rig with the GNM Head topology")
        if not (out / "pixal3d_full.glb").is_file():
            raise ValueError("hair needs the Pixal3D body mesh")
        from scipy.ndimage import binary_dilation
        from scipy.spatial import cKDTree
        seam = link[0]
        picture = np.asarray(Image.open(out / record["image"]).convert("RGBA")).copy()
        crop = hs.Crop(record["box"], len(picture), lambda p: _project(p, meta), _Unproject(meta))
        person = hs.tidy(picture[..., 3] > 127, len(picture) / 100)
        picture[..., 3] = person * 255
        hair = hs.tidy(np.asarray(Image.open(out / record["mask"]).convert("L")) > 127, len(picture) / 100) & person
        turn, shift = to_photo[:3, :3], to_photo[:3, 3]
        head = vertices @ turn.T + shift
        skin = np.zeros(len(vertices), bool)
        skin[seam.body_ids] = True
        head_faces = faces[seam.removed & skin[faces].all(1)]
        ear = seam.gnm.group("ears") & skin
        middle = np.median(head[ear, 0])
        eyes = np.stack([p.positions.mean(0) for p in face_parts if p.name.endswith("_iris")]).mean(0) @ turn.T + shift
        frame = hs.Frame.from_landmarks(head[ear & (head[:, 0] > middle)].mean(0),
                                        head[ear & (head[:, 0] <= middle)].mean(0), eyes)
        project = crop.project
        if hs.too_long(hair, project, frame):
            raise ValueError("long hair is not supported yet")
        pixels = project(head)
        # Bare skin from the hairline to just below the eyes; beards would mislead the depth.
        low = project((eyes - frame.level[1] * .035)[None])[0, 1]
        face = np.isfinite(hs.depth_layers(pixels, head_faces, person.shape)[0]) & person
        face &= ~binary_dilation(hair, iterations=max(int(2 * crop.scale), 1))
        face[int(low):] = False
        source = list(_source_parts(out / "pixal3d_full.glb"))
        starts = np.cumsum([0] + [len(p[0]) for p in source])
        mesh = np.concatenate([p[3] + o for p, o in zip(source, starts)])
        placed, report = hs.place(crop.shift(hs.in_picture(np.concatenate([p[0] for p in source]), image)), mesh, pixels,
                                  head_faces, face, crop)
        mesh = mesh[(np.linalg.norm(placed - frame.centre, axis=1) < .24)[mesh].all(1)]
        towards = -np.asarray(meta["cam_t"], np.float64) * FLIP_CAMERA - frame.centre
        positions, tris, uv, texture, more, maps = hs.build(frame, head, head_faces, ear[head_faces].any(1), placed, mesh,
                                                            picture, hair, project, crop.focal, towards / np.linalg.norm(towards))
        report.update(more)
        locks = None
        if strands:
            from . import hair_strands as ht
            step, flow_report = ht.directions(maps, picture, hair, project)
            curves, map_xy = ht.grow(maps, step)
            locks = ht.ribbons(curves, map_xy, maps.centre)
            report.update(flow_report, strands=len(curves))
            # The shell stays as the dense layer below them and leaves the edge to them.
            positions = maps.sink(positions, uv, ht.UNDER)
            texture = ht.under_texture(texture)
        report["outline_iou"] = round(hs.outline_iou(positions, tris, uv, texture, head, head_faces, hair, project,
                                                     strands=None if locks is None else (locks[0], locks[2])), 3)
        if report["outline_iou"] < hs.MIN_OUTLINE_IOU:
            raise ValueError(f"hair does not match its outline (overlap {report['outline_iou']:.2f})")
    except (OSError, ValueError, IndexError, KeyError) as exc:
        return [], {}, record | {"status": "none", "reason": str(exc)}
    back = np.linalg.inv(turn).T
    scalp = next(p for p in face_parts if p.name == "head_skin")
    tree = cKDTree(scalp.positions)

    def follow(at):
        """Skin weights of the scalp nearest to the points ``at``."""
        near = tree.query(at, workers=-1)[1]
        joints, weights = scalp.joints[near].copy(), scalp.weights[near] * rigid[scalp.joints[near]]
        total = weights.sum(1, keepdims=True)
        joints[weights == 0] = 0
        weights = weights / np.maximum(total, 1e-6)
        if (total < .2).any():
            lost = total[:, 0] < .2
            joints[lost], weights[lost] = [np.flatnonzero(rigid)[-1], 0, 0, 0], [1, 0, 0, 0]
        return joints, weights.astype(np.float32)

    def material(name, image, **more):
        return {"gltf": {"name": name, "doubleSided": True, **more,
                         "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.,
                                                  "roughnessFactor": .6}}, "images": {0: png_bytes(image)}}
    positions = (positions - shift) @ back
    parts = [ExportPart("hair", "hair", positions.astype(np.float32), vertex_normals(positions, tris).astype(np.float32),
                        uv.astype(np.float32), None, tris.astype(np.int32), *follow(positions))]
    materials = {"hair": material("hair", texture, alphaMode="MASK", alphaCutoff=.5)}
    if locks is not None:
        at, normals, lock_tris, flat = locks
        at, curves = (at - shift) @ back, (curves - shift) @ back
        # A strand moves as one piece, with the scalp at its root.
        joints, weights = (np.repeat(x, 2 * ht.POINTS, axis=0) for x in follow(curves[:, 0]))
        lock_uv = np.clip((flat + .5) / hs.SIZE, 0, 1)
        parts.append(ExportPart("hair_strands", "hair_strands", at.astype(np.float32),
                                (normals @ back).astype(np.float32), lock_uv.astype(np.float32), None,
                                lock_tris.astype(np.int32), joints, weights))
        opaque = Image.fromarray(texture[..., :3]).resize((512, 512), Image.Resampling.LANCZOS)
        materials["hair_strands"] = material("hair_strands", np.asarray(opaque))
        middle = np.clip((lock_uv.reshape(len(curves), -1, 2)[:, ht.POINTS] * 512).astype(int), 0, 511)
        (out / "hair_strands.usda").write_text(ht.usda(curves, (np.asarray(opaque)[middle[:, 1], middle[:, 0]] / 255.) ** 2.2))
    return parts, materials, record | report | {"status": "accepted", "vertices": sum(len(p.positions) for p in parts)}


def _gnm_link(face_dir: Path, vertices: np.ndarray):
    """(HeadLink, alignment, mean error, placed head_skin positions) for a GNM Head topology face rig."""
    from .gnm_body import GNMBody
    from .gnm_head_link import HeadLink
    seam = HeadLink(face_dir, GNMBody())
    g = GLB.load(face_dir / "rig.glb")
    skin = next(m for m in g.doc["meshes"] if m["name"] == "head_skin")["primitives"]
    positions = np.concatenate([g.accessor(p["attributes"]["POSITION"]) for p in skin]).astype(np.float64)
    if len(skin) != 1 or len(positions) != len(seam.body_ids):
        raise ValueError("face rig skin does not match its vertex map")
    alignment, error = seam.align(positions, vertices)
    return seam, alignment, error, positions @ alignment[:3, :3].T + alignment[:3, 3]


def _posture(assets, params, shape, mode: str, meta: dict):
    """Straightened MHR parameters and a report; see posture.py."""
    from . import mhr
    from .posture import straighten

    def decode(batch):
        _, states, rig, _ = mhr.decode(assets, batch, shape, backend="cpu", threads=8, skeleton_only=True)
        return states, list(rig["names"])
    diagonal = float(np.hypot(meta["image"]["width"], meta["image"]["height"]))
    return straighten(params, decode, mode, float(meta["focal_px"]) / diagonal)


HEIGHT_RANGE = (1.2, 2.3)   # metres


def _mhr_body(mhr_assets, model_path, params, shape) -> np.ndarray:
    """MHR vertices in metres. They stand for the body when the camera is placed, whichever model is fitted to them."""
    from . import mhr
    assets = mhr.resolve_assets(mhr_assets, model_path)
    return np.asarray(mhr.decode(assets, params[None], shape, backend="cpu", threads=8)[0][0], np.float64) * .01


def _standing_height(bm, assets, params, shape, rig) -> float:
    """Height of the estimated body in its neutral pose, in metres."""
    if bm.name == "gnm":
        from .gnm_body import CONTROL, GNMBody
        v, _ = GNMBody().evaluator()(rig["gnm"]["identity"][-1].astype(np.float64),
                                     np.zeros((1, CONTROL, 3)), np.zeros((1, 3)))
        return float(np.ptp(v[0, :, 1]))
    neutral = params.copy()
    neutral[:136] = 0   # the rest of model_params are bone scales
    vertices = bm.decode(assets, neutral[None], shape)[0]
    return float(np.ptp(vertices[0][:, 1])) * bm.unit_to_m


def assemble(head_dir: Path, out: Path, model_path: Path | None = None,
             head_assets: Path = DEFAULT_HEAD, res: int = 2048, *, mhr_assets: Path | None = None,
             body_model: str = "mhr", posture: str | None = None, coat_back: str = "plain",
             hair: str = "strands", clothes_sheet: bool = False,
             collar_band: bool = False, body_height: float | None = None, fit_outline: bool = False) -> dict:
    """``body_height`` is the person's standing height in metres; one picture does not show it."""
    if body_height is not None and not HEIGHT_RANGE[0] <= body_height <= HEIGHT_RANGE[1]:
        raise ValueError("body height must be %.1f to %.1f metres" % HEIGHT_RANGE)
    if fit_outline and body_model != "gnm":
        raise ValueError("fitting to the outline needs --body-model gnm")
    from . import model as body_models
    bm = body_models.get(body_model)
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    face_dir = head_dir / "rig"
    meta = json.loads((out / "body_mhr.glb.json").read_text())
    model_params = np.asarray(meta["model_params"], np.float32)
    shape = np.asarray(meta["shape"], np.float32)
    bm.check_params(model_params, shape)
    assets = bm.resolve_assets(mhr_assets, model_path)
    others_path = out / "shape_photos.json"
    others = json.loads(others_path.read_text()) if others_path.is_file() else []
    own_params, own_shape = model_params, shape        # what body_mhr.glb was made from
    model_params, shape = shape_pool.pool(model_params, shape, others)
    upright_params, posture_report = _posture(assets, model_params, shape, posture or bm.posture, meta)
    # Frame 0 is the photographed pose, which textures and garments are matched in; the last frame is the bind pose.
    poses = np.stack([model_params, upright_params]) if posture_report["applied"] else model_params[None]
    extra = {}
    if fit_outline:
        alpha = np.asarray(Image.open(out / "body_image.png").convert("RGBA"))[..., 3] > 127
        extra["outline"] = alpha, {"focal_px": float(meta["focal_px"]), "cam_t": meta["cam_t"]}
    vertices_batch, state_batch, rig, decode_report = bm.decode(assets, poses, shape, **extra)
    photo_vertices = vertices_batch[0].astype(np.float64) * bm.unit_to_m
    vertices = vertices_batch[-1].astype(np.float64) * bm.unit_to_m
    state = state_batch[-1].astype(np.float64)
    faces = np.asarray(rig["faces"], np.int32) if "faces" in rig else bm.faces(head_assets)
    parity_max = parity_mean = None
    if bm.name == "mhr":
        if (out / "body_mhr.glb").is_file():
            source = GLB.load(out / "body_mhr.glb")
            prim = source.doc["meshes"][0]["primitives"][0]
            predicted = source.accessor(prim["attributes"]["POSITION"])
            # The file shows the main photo's own shape.
            photo_shape = _mhr_body(mhr_assets, model_path, own_params, own_shape) if others else photo_vertices
            if predicted.shape != vertices.shape:
                raise ValueError("SAM 3D Body and MHR vertex counts differ")
            parity_max = float(np.max(np.abs(predicted * FLIP_CAMERA - photo_shape)))
            if parity_max > .02:
                raise ValueError(f"decoded MHR mesh differs from SAM 3D Body by {parity_max:.4f} m")
    else:
        # The SAM GLB is on MHR topology; the backend measured the MHR -> body-model
        # conversion residual instead. Mean error gates; the maximum is reported.
        residual = decode_report.get("conversion_error_m") or decode_report.get("mhr_to_soma_error_m")
        if residual is None:
            raise ValueError(f"{bm.label} decoder did not report its MHR conversion residual")
        parity_max, parity_mean = float(residual["max"]), float(residual["mean"])
        if parity_mean > .01:
            raise ValueError(f"{bm.label} fit differs from the SAM 3D Body pose by {parity_mean:.4f} m on average")
    if not (out / "body_mhr.glb").is_file():
        raw = GLBBuilder(f"{bm.label} body mock geometry")
        prim = {"attributes": {"POSITION": raw.accessor(vertices.astype(np.float32))},
                "indices": raw.accessor(faces, indices=True), "mode": 4}
        raw.doc["meshes"].append({"name": "body", "primitives": [prim]})
        raw.node("body", mesh=0)
        raw.write(out / "body_mhr.glb")
    pool_report = None
    if others:
        # The new shape changes the body's size, so the camera of the main photo moves with it.
        moved = shape_pool.camera(_mhr_body(mhr_assets, model_path, own_params, own_shape), meta["cam_t"],
                                  _mhr_body(mhr_assets, model_path, model_params, shape))
        meta = dict(meta, cam_t=moved.tolist())
        pool_report = {"photos": 1 + len(others), "cam_t": meta["cam_t"]}
    scale, height_report = 1.0, None
    if body_height is not None:
        estimated = _standing_height(bm, assets, model_params, shape, rig)
        scale = body_height / estimated
        height_report = {"given_m": body_height, "estimated_m": round(estimated, 4), "scale": round(scale, 5)}
        # Body and camera distance grow together, so the body still covers the same pixels.
        vertices, photo_vertices = vertices * scale, photo_vertices * scale
        state, state_batch = state.copy(), state_batch.astype(np.float64)
        state[:, :3] *= scale
        state_batch[..., :3] *= scale
        meta = dict(meta, cam_t=[float(c) * scale for c in meta["cam_t"]])
        height_report["cam_t"] = meta["cam_t"]   # the camera that shows this avatar; body_mhr.glb.json keeps SAM's
    joint_ids, skin_weights = rig["joint_indices"], rig["skin_weights"]
    order = np.argsort(-skin_weights, axis=1)[:, :4]
    joints4 = np.take_along_axis(joint_ids, order, 1).astype(np.uint16)
    weights4 = np.take_along_axis(skin_weights, order, 1).astype(np.float64)
    weights4 /= np.maximum(weights4.sum(1, keepdims=True), 1e-9)
    body_joints, names, bind = _mhr_rig(rig, state, bm.unit_to_m)
    head_index = names.index(bm.head_joint)
    neck_index = names.index(bm.neck_joint)
    neck_y = float(bind[neck_index, 1, 3])
    mapping = bm.landmark_mapping(head_assets)
    alignment, landmark_error = _face_alignment(face_dir, vertices, state, mapping, bm.unit_to_m)
    link, head_connection = None, {"mode": "neck_cut"}
    opening = None
    if bm.name == "gnm":
        from . import gnm_head_link
        if gnm_head_link.uses_gnm_head(face_dir):
            try:
                link = _gnm_link(face_dir, vertices)
            except ValueError as exc:
                head_connection["reason"] = str(exc)
        else:
            head_connection["reason"] = "the face rig does not use the GNM Head topology"
    if link is not None:
        seam, alignment, landmark_error, placed = link
        merged = seam.merge(placed, vertices)
        # GNM parameters describe the unscaled body; "scale" takes it to the avatar.
        parameters = seam.parameters(merged / scale, {k: v[-1] for k, v in rig["gnm"].items()})
        np.savez_compressed(out / "gnm_body.npz", scale=np.float32(scale),
                            **{k: v for k, v in parameters.items() if k != "error"})
        head_connection = {"mode": "gnm_seam", "ring_vertices": len(seam.ring), "face_fit_error_m": round(landmark_error, 5),
                           "reconstruction_error_m": parameters["error"]}
        vertices = merged
    elif bm.name == "gnm":
        skin, skin_triangles = _head_skin(face_dir)
        from .gnm_body import GNMBody
        body = GNMBody()
        head = body.group("skin_exterior") & (vertices[:, 1] > neck_y + .04)
        alignment = _fit_head(skin, alignment, vertices[head])
        # GNM's neck joint is low and a face template's neck is short: cut the body where the head
        # ends, not at a fixed height above the joint.
        # The chin can be as low as that, so the body ends just above the neck opening.
        loop = _neck_opening(skin @ alignment[:3, :3].T + alignment[:3, 3], skin_triangles)
        edge = float(loop[:, 1].max())
        if edge - .02 > neck_y:
            neck_y, opening = edge - .02, (loop, vertex_normals(vertices, faces), joints4, weights4)
        head_connection.update(head_edge_y=round(edge, 4), body_cut_y=round(neck_y + .025, 4),
                               head_scale=round(float(np.cbrt(np.linalg.det(alignment[:3, :3]))), 4))
    if landmark_error > .035:
        raise ValueError(f"face/body landmark registration error {landmark_error:.3f} m")
    definition, face_joints = _face_rig(face_dir, alignment, bind[head_index], names[head_index])
    # Keep the original facial control namespace; body joints have distinct
    # names so speech tracks and 52 expression morphs remain addressable.
    definition["joints"] = body_joints + face_joints
    definition["body"] = {"model": bm.label, "joints": len(body_joints),
                          "bind_pose": bm.bind_note, "pose_correctives": "baked at bind pose"}
    if height_report:
        definition["body"]["height_scale"] = scale
    for item in ([definition["ml_deformer"]["model"]] if definition.get("ml_deformer") else []):
        shutil.copyfile(face_dir / item, out / item)
    for item in (entry["file"] for entry in definition.get("wrinkles", {}).get("maps", [])):
        shutil.copyfile(face_dir / item, out / item)
    rgba = np.asarray(Image.open(out / "body_image.png").convert("RGBA"))
    pixal_glb = out / "pixal3d_full.glb"
    # Half of GNM's vertices are in the head, so its vertex medians sit far above the body's middle.
    extent = _surface_points(photo_vertices, faces) if bm.name == "gnm" else None
    colors, pixal_report = _mesh_texture(pixal_glb if pixal_glb.is_file() else None, photo_vertices, extent)
    greyscale = is_greyscale(rgba)
    if greyscale:  # Pixal3D invents hues for a black-and-white photo
        colors = without_colour(colors)
        pixal_report["greyscale_photo"] = True
    # Optional garments are registered in the photographed pose, then follow the body into the bind pose.
    from .garments import import_garments
    garment_parts, garment_mats, garment_report, under = import_garments(out, photo_vertices, faces, joints4, weights4,
                                                                         rgba, meta, list(rig["names"]), coat_back=coat_back,
                                                                         clothes_sheet=clothes_sheet, collar_band=collar_band)
    clothed = None
    if under is not None:
        colors, clothed, skin_report = _clothed_colours(colors, under, photo_vertices, faces, joints4, weights4,
                                                        list(rig["names"]), rgba, meta, greyscale)
        pixal_report["hidden_hands"] = skin_report
    body_part, tex, bake_report = _atlas_body(vertices, faces, joints4, weights4, rgba, meta, colors, res, neck_y,
                                             None if link is None else ~link[0].removed, photo_vertices, clothed)
    Image.fromarray(tex).save(out / "body_basecolor.png")
    face_parts, face_mats = _face_parts(
        face_dir, alignment, len(body_joints), vertices, neck_y,
        None if link is None else (link[0], vertices, faces, joints4, weights4,
                                   [j["name"] for j in face_joints], head_index), opening=opening)
    face_report = _clean_face(face_dir, face_mats)
    materials = {"body": _png_material(tex, "body")} | face_mats
    parts = [body_part] + face_parts
    (out / "hair_strands.usda").unlink(missing_ok=True)
    hair_parts, hair_mats, hair_report = _hair(out, link, vertices, faces, face_parts, rgba, meta,
                                             _state_matrix(state_batch[0, head_index].astype(np.float64), bm.unit_to_m)
                                             @ np.linalg.inv(bind[head_index]),
                                             np.array([True] * len(body_joints)
                                                      + [j["name"] in ("root", "neck", "head") for j in face_joints]),
                                             strands=hair != "shell")
    parts.extend(hair_parts)
    materials.update(hair_mats)
    if posture_report["applied"]:
        from .posture import repose
        before = np.stack([_state_matrix(s, bm.unit_to_m) for s in state_batch[0].astype(np.float64)])
        for part in garment_parts:
            moved = repose(part.positions, part.normals, part.joints, part.weights, before, bind)
            part.positions, part.normals = (x.astype(np.float32) for x in moved)
    parts.extend(garment_parts)
    materials.update(garment_mats)
    info = {"rig_name": "avatar.json"}
    if definition.get("ml_deformer"):
        from ..rig.mlruntime import MLDeformer
        info["ml"] = MLDeformer(face_dir)
    asset = RigAsset({"joints": definition["joints"], "scale": 1.0}, parts, materials, definition, info)
    (out / "avatar.json").write_text(json.dumps(definition, indent=1))
    gltf_stats = gltf.write(asset, out / "avatar.glb")
    usd_stats = usd.write(asset, out, name="avatar.usda")
    # UsdSkel package includes its source texture paths and rig definition.
    import zipfile
    with zipfile.ZipFile(out / "avatar_usd.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "avatar.usda", "avatar.usda")
        z.write(out / "avatar.json", "avatar.json")
        for extra in ("deformer.lrm", "wm_smile.png", "wm_brow_up.png", "wm_brow_down.png", "wm_mouth.png"):
            if (out / extra).is_file():
                z.write(out / extra, extra)
        for tex_path in sorted((out / "textures").glob("*.png")):
            z.write(tex_path, "textures/" + tex_path.name)
    report = {"version": 1, "body_vertices": len(vertices), "body_triangles": len(body_part.tris),
              "body_joints": len(body_joints), "face_joints": len(face_joints),
              "landmark_error_m": round(landmark_error, 5),
              "body_model": bm.name, "head_connection": head_connection,
              "mhr_parity_max_m": round(parity_max, 6) if parity_max is not None else None,
              "mhr_parity_mean_m": round(parity_mean, 6) if parity_mean is not None else None,
              "posture": posture_report,
              "height": height_report, "shape_photos": pool_report,
              "outline": (decode_report.get("conversion_error_m") or {}).get("outline") if fit_outline else None,
              "pixal3d": pixal_report,
              "texture": bake_report, "face_texture": face_report, "garments": garment_report, "hair": hair_report, "glb": gltf_stats, "usd": usd_stats,
              "seconds": round(time.perf_counter() - start, 2),
              "limitations": [f"{bm.label} pose correctives are baked at the generated bind pose",
                              "A single source view does not determine unseen garment geometry"]
              + ([] if bm.name == "mhr" else ["garment fitting on this body model has been checked on a single subject only"])}
    report["mhr_decoder"] = decode_report
    (out / "body_report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("head_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, help="legacy locator; use --mhr-assets")
    ap.add_argument("--mhr-assets", type=Path)
    ap.add_argument("--head-assets", type=Path, default=DEFAULT_HEAD)
    ap.add_argument("--res", type=int, choices=(1024, 2048, 4096), default=2048)
    ap.add_argument("--body-height", type=float, help="standing height in metres")
    ap.add_argument("--fit-outline", action="store_true")
    ap.add_argument("--body-model", default="mhr", help="body model backend (default mhr)")
    ap.add_argument("--coat-back", choices=("plain", "auto"), default="plain")
    ap.add_argument("--hair", choices=("strands", "shell"), default="strands")
    ap.add_argument("--clothes-sheet", action="store_true")
    ap.add_argument("--collar-band", action="store_true")
    ap.add_argument("--posture", choices=("auto", "upright", "estimated"),
                    help="auto removes SAM 3D Body's stoop from standing people (default for gnm)")
    args = ap.parse_args(argv)
    print(json.dumps(assemble(args.head_dir, args.out, args.model, args.head_assets, args.res,
                              mhr_assets=args.mhr_assets, body_model=args.body_model, posture=args.posture,
                              coat_back=args.coat_back, hair=args.hair,
                              clothes_sheet=args.clothes_sheet, collar_band=args.collar_band,
                              body_height=args.body_height, fit_outline=args.fit_outline),
                     default=float),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
