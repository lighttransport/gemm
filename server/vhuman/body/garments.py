"""Register isolated Pixal3D clothing meshes to an MHR bind pose."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..eye.glb import GLB
from ..rig.build import ExportPart
from ..rig.common import vertex_normals
from .assemble import FLIP_CAMERA, FLIP_PIXAL, _project, is_greyscale, without_colour
from .garment_fit import clear_body, clearance, fit, weld, welded_normals


class _Unproject:
    """Pixel position and camera depth in metres -> body space; the inverse of ``_project``."""

    def __init__(self, meta: dict):
        self.focal = float(meta["focal_px"])
        self.camera = np.asarray(meta["cam_t"], np.float64)
        self.centre = np.array([meta["image"]["width"], meta["image"]["height"]]) * .5

    def __call__(self, xy, depth):
        lateral = (xy - self.centre) * depth[:, None] / self.focal
        return (np.column_stack([lateral, depth]) - self.camera) * FLIP_CAMERA


def _source_parts(glb_path: Path):
    glb = GLB.load(glb_path)
    for mesh in glb.doc["meshes"]:
        for prim in mesh["primitives"]:
            a = prim["attributes"]
            if "TEXCOORD_0" not in a or "POSITION" not in a:
                continue
            mat = glb.doc["materials"][prim.get("material", 0)]
            images = {}
            def collect(obj):
                if isinstance(obj, dict):
                    for key, value in obj.items():
                        if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                            ti = int(value["index"])
                            src = glb.doc["textures"][ti]["source"]
                            bv = glb.doc["bufferViews"][glb.doc["images"][src]["bufferView"]]
                            start = bv.get("byteOffset", 0)
                            images[ti] = bytes(glb.bin[start:start + bv["byteLength"]])
                        else:
                            collect(value)
                elif isinstance(obj, list):
                    for value in obj:
                        collect(value)
            collect(mat)
            yield (glb.accessor(a["POSITION"]).astype(np.float64) * FLIP_PIXAL,
                   glb.accessor(a["NORMAL"]).astype(np.float64) * FLIP_PIXAL
                   if "NORMAL" in a else None,
                   glb.accessor(a["TEXCOORD_0"]).astype(np.float32),
                   glb.accessor(prim["indices"]).reshape(-1, 3).astype(np.int32),
                   copy.deepcopy(mat), images)


def _drop_colour(mat: dict, images: dict) -> dict:
    """Images with the base colour texture made neutral; normal and roughness maps are untouched."""
    pbr = mat.get("pbrMetallicRoughness", {})
    images = dict(images)
    ti = pbr.get("baseColorTexture", {}).get("index")
    if ti in images:
        im = Image.open(io.BytesIO(images[ti]))
        pixels = np.asarray(im.convert("RGBA" if "A" in im.getbands() else "RGB"))
        buffer = io.BytesIO()
        Image.fromarray(without_colour(pixels)).save(buffer, "PNG")
        images[ti] = buffer.getvalue()
    return images


def import_garments(out: Path, vertices: np.ndarray, faces: np.ndarray,
                    joints: np.ndarray, weights: np.ndarray,
                    image: np.ndarray, meta: dict):
    """Garment parts shaped to the body; see garment_fit.py. ``image`` is the picture ``meta`` describes."""
    from scipy.spatial import cKDTree
    manifest = out / "garments.json"
    if not manifest.is_file():
        return [], {}, []
    entries = json.loads(manifest.read_text())
    body = _project(vertices, meta)
    unproject = _Unproject(meta)
    body_normals = vertex_normals(vertices, faces)
    tree = cKDTree(vertices)
    parts, materials, report = [], {}, []
    greyscale = is_greyscale(image)
    for item in entries:
        rec = dict(item)
        name = rec["name"]
        try:
            if rec.get("status") != "reconstructed":
                raise ValueError(rec.get("reason", "no garment reconstruction"))
            mask = np.asarray(Image.open(out / rec["mask"]).convert("L")) > 127
            source = list(_source_parts(out / rec["glb"]))
            if not source:
                raise ValueError("Pixal3D garment has no textured mesh")
            points = np.concatenate([p[0] for p in source])
            starts = np.cumsum([0] + [len(p[0]) for p in source])
            tris = np.concatenate([p[3] + o for p, o in zip(source, starts)])
            gap = clearance(rec.get("prompt", name))
            placed, keep, fit_report = fit(points, tris, mask, body, faces, gap, unproject)
            group = weld(points)
            placed, near = clear_body(placed, tris, group, vertices, body_normals, tree, gap)
            normals = welded_normals(placed, tris, group)
            candidates = []
            owner = np.searchsorted(starts, tris[:, 0], side="right") - 1
            for si, (p, _, uv, tri, mat, images) in enumerate(source):
                part = slice(starts[si], starts[si + 1])
                name_i = mat_i = f"garment_{name}_{si}"
                mat["doubleSided"] = True  # open edges show the lining
                materials[mat_i] = {"gltf": mat, "images": _drop_colour(mat, images) if greyscale else images}
                candidates.append(ExportPart(name_i, mat_i, placed[part].astype(np.float32),
                                              normals[part].astype(np.float32), uv, None, tri[keep[owner == si]],
                                              joints[near[part]].astype(np.uint16),
                                              weights[near[part]].astype(np.float32)))
            parts.extend(candidates)
            rec.update(status="accepted", vertices=sum(len(p.positions) for p in candidates),
                       **fit_report)
        except (OSError, KeyError, ValueError, IndexError) as exc:
            rec.update(status="fallback_body", reason=str(exc))
        report.append(rec)
    return parts, materials, report
