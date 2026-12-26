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
from . import garment_back as gb
from . import garment_collar, garment_extra, garment_lining
from . import garment_shell as gs
from .garment_fit import (FOOTWEAR, OUTER, bridges, clear_body, clearance, closed_patch, depth_layers, exposed, fit,
                          in_picture, share_legs, weld, welded_normals)
from .garment_lining import SOFT, Hem, ruled_out, shade, tones

MAX_EXPOSED = .25
CLOTH_ROUGHNESS = .65     # Pixal3D can make cloth as smooth as patent leather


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


def _matte(mat: dict, images: dict) -> dict:
    """Images with the roughness of a cloth raised to at least CLOTH_ROUGHNESS; ``mat`` is adjusted to match."""
    pbr = mat.setdefault("pbrMetallicRoughness", {})
    ti = pbr.get("metallicRoughnessTexture", {}).get("index")
    if ti not in images:
        pbr["roughnessFactor"] = max(pbr.get("roughnessFactor", 1.), CLOTH_ROUGHNESS)
        return images
    pixels = np.array(Image.open(io.BytesIO(images[ti])).convert("RGB"))
    pixels[..., 1] = np.maximum(pixels[..., 1], round(CLOTH_ROUGHNESS * 255))   # glTF keeps roughness in green
    pbr["roughnessFactor"] = 1.
    return images | {ti: gb.png(pixels)}


def _face_colours(part, material):
    """Base colour [F,3] at each triangle's centre, or None for a part without a texture."""
    index = material["gltf"].get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index")
    if index not in material["images"]:
        return None
    texture = np.asarray(Image.open(io.BytesIO(material["images"][index])).convert("RGB"), np.float64)
    at = part.uv[part.tris].mean(1) % 1
    return texture[np.minimum((at[:, 1] * texture.shape[0]).astype(int), texture.shape[0] - 1),
                   np.minimum((at[:, 0] * texture.shape[1]).astype(int), texture.shape[1] - 1)]


def _face_luminance(source, owner, tris_count):
    """Base-colour brightness at each triangle's centre."""
    out = np.zeros(tris_count)
    for si, (_, _, uv, tri, mat, images) in enumerate(source):
        index = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index")
        if index in images:
            texture = np.asarray(Image.open(io.BytesIO(images[index])).convert("L"), np.float64)
            at = uv[tri].mean(1) % 1
            out[owner == si] = texture[np.minimum((at[:, 1] * texture.shape[0]).astype(int), texture.shape[0] - 1),
                                       np.minimum((at[:, 0] * texture.shape[1]).astype(int), texture.shape[1] - 1)]
    return out


def _cloth_material(name, texture):
    cut = {"alphaMode": "MASK", "alphaCutoff": .5} if texture.shape[2] == 4 else {}
    return {"gltf": {"name": name, "doubleSided": True, "pbrMetallicRoughness": {
        "baseColorTexture": {"index": 0}, "metallicFactor": 0., "roughnessFactor": .9}} | cut, "images": {0: gb.png(texture)}}


def _new_back(source, tris, owner, keep, layout, mask, image, unproject, top: bool, shoulders=None,
              plain: bool = False, hang=None):
    """((positions, faces, uv, texture) or None, kept faces, report); see garment_back.py.

    ``plain`` replaces the back whatever it looks like; ``hang``: outlines of the body's trunk and arms, for coats."""
    side = layout["side"][tris].mean(1)
    copied, uneven = gb.judge(layout["own"], tris, _face_luminance(source, owner, len(tris)), mask.shape)
    flat = np.column_stack([layout["xy"], np.zeros(len(layout["xy"]))])

    def covered(faces):
        return np.isfinite(depth_layers(flat, faces, mask.shape)[0]) if len(faces) else np.zeros_like(mask)
    cover = gb.region(covered(tris[keep]), layout["on_body"], top)
    if top and shoulders is not None:
        cover = gb.raise_collar(cover, shoulders, layout["metres"])
    if hang is not None:
        cover = gb.level_hem(cover, *hang, layout["metres"])
    hole = 1 - (cover & covered(tris[keep & (side > .5)])).sum() / max(cover.sum(), 1)
    report = {"back_copied": round(copied, 2), "back_uneven": round(uneven, 2), "back_hole": round(float(hole), 2)}
    if not plain and gb.acceptable(copied, uneven, hole):
        return None, keep, report | {"back": "pixal3d"}
    positions, faces, xy = gb.panel(cover, layout["on_body"] | cover, layout["middle"], layout["reach"], unproject,
                                    layout["metres"])
    low, high = np.floor(xy.min(0)).astype(int), np.ceil(xy.max(0)).astype(int) + 1
    texture = gb.cloth_texture(image, mask, (*low, *high), 1 / layout["metres"])
    return ((positions, faces, (xy - low) / (high - low), texture), keep & (layout["side"][tris].min(1) <= .6),
            report | {"back": "plain cloth"})


def import_garments(out: Path, vertices: np.ndarray, faces: np.ndarray,
                    joints: np.ndarray, weights: np.ndarray,
                    image: np.ndarray, meta: dict, names=None, coat_back: str = "plain",
                    clothes_sheet: bool = False, collar_band: bool = False):
    """Garment parts shaped to the body; see garment_fit.py. ``image`` is the picture ``meta`` describes.

    ``names`` are the joint names, which tell arms from legs. ``coat_back`` "auto" keeps Pixal3D's back of a
    coat when it passes the checks of garment_back.py. ``clothes_sheet`` adds the sheet of garment_extra.py,
    ``collar_band`` replaces modelled collars by garment_collar.py's band.
    Returns parts, materials, the report and
    (body vertices under cloth, their cloth colours, pixels of cloth in the picture)."""
    from scipy.spatial import cKDTree
    manifest = out / "garments.json"
    if not manifest.is_file():
        return [], {}, [], None
    entries = json.loads(manifest.read_text())
    body = _project(vertices, meta)
    unproject = _Unproject(meta)
    body_normals = vertex_normals(vertices, faces)
    tree = cKDTree(vertices)
    parts, materials, report = [], {}, []
    limbs = gs.Limbs.from_names(names, joints, weights) if names is not None else None
    under, under_colour = np.zeros(len(vertices), bool), np.zeros((len(vertices), 3))
    cloth_pixels = np.zeros(image.shape[:2], bool)

    # Body vertices well inside a lined garment: trousers would poke through there.
    lined = np.zeros(len(vertices), bool)
    trousers, tops = [], []
    coats = np.zeros(image.shape[:2], bool)
    for item in entries:
        words = item.get("prompt", item["name"]).casefold().split()
        if words and words[-1] in OUTER and item.get("status") == "reconstructed":
            coats |= np.asarray(Image.open(out / item["mask"]).convert("L")) > 127

    def lining(claimed, cloth):
        """``claimed`` plus the body inside a top that no cloth lies directly on, such as the inner thighs."""
        low, high = np.quantile(cloth[:, 1], [.01, 1])
        level = (vertices[:, 1] > low) & (vertices[:, 1] < high)
        hand = limbs.left_hand + limbs.right_hand > .5
        trunk = (limbs.arm < .5) & (limbs.head < .5) & (limbs.foot < .5)
        out = claimed | (level & trunk)
        for side in (vertices[:, 0] > np.median(vertices[:, 0]), vertices[:, 0] <= np.median(vertices[:, 0])):
            sleeve = (limbs.arm > .5) & ~hand & side
            if claimed[sleeve].mean() > .5:  # a long sleeve
                out |= sleeve
        return out & ~hand

    def finish(rec, candidates, mask, gap, follow, footwear):
        """Check the garment from all sides and note the cloth colour of the body below it."""
        used = [np.unique(p.tris) for p in candidates]
        cloth = np.concatenate([p.positions for p in candidates]).astype(np.float64)
        offsets = np.cumsum([0] + [len(p.positions) for p in candidates])
        cloth_faces = np.concatenate([p.tris + o for p, o in zip(candidates, offsets)])
        covered = np.zeros(len(vertices), bool)
        covered[np.concatenate([n[u] for n, u in zip(follow, used)])] = True
        claimed = closed_patch(vertices, faces, covered)
        rec["exposed"] = round(exposed(vertices, faces, claimed, cloth, cloth_faces), 3)
        if rec["exposed"] > MAX_EXPOSED:
            raise ValueError(f"garment leaves {rec['exposed']:.0%} of the body below it bare")
        if footwear:
            return
        word = rec.get("prompt", rec["name"]).casefold().split()[-1]
        metres = float(np.median(body[claimed, 2])) / unproject.focal
        top = limbs is not None and word in gb.TOPS
        if top:
            worn = np.unique(cloth_faces)
            facing = -(body_normals * FLIP_CAMERA)[:, 2]
            shown, beside = ruled_out(body, faces, facing, limbs.arm, mask, image[..., 3] > 127, metres)
            claimed = lining(claimed, cloth[worn]) & ~(shown & ~covered)
            # Next to a hand, small gaps come from the estimated pose and not from the clothes.
            claimed |= closed_patch(vertices, faces, claimed, .025) & beside
        rows = np.clip(np.rint(body[:, 1]).astype(int), 0, mask.shape[0] - 1)
        base = gb.cloth_texture(image, mask, (0, 0, 1, mask.shape[0]), 1 / metres)[:, 0][rows].astype(np.float64)
        # Unseen cloth continues the brightness of the photographed cloth beside it.
        seen = [(p, n, _face_colours(p, materials[p.material])) for p, n in zip(candidates, follow)
                if not p.name.endswith("_back")]
        seen = [(n, p.tris, c) for p, n, c in seen if c is not None and len(p.tris)]
        tint = np.zeros((len(vertices), 3))
        if seen:
            starts = np.cumsum([0] + [len(n) for n, _, _ in seen])
            tint, _ = tones(vertices, faces, np.concatenate([n for n, _, _ in seen]),
                            np.concatenate([t + s for (_, t, _), s in zip(seen, starts)]),
                            np.concatenate([c for _, _, c in seen]), base)
            for p, n in zip(candidates, follow):
                if p.name.endswith("_back"):
                    images = materials[p.material]["images"]
                    used = np.unique(p.tris)
                    images[0] = gb.png(shade(np.asarray(Image.open(io.BytesIO(images[0])).convert("RGB")), p.uv[used],
                                             tint[n[used]], .012 / metres))
        if top:
            sleeve = limbs.arm > .5
            near = np.concatenate(follow)
            above = np.where(sleeve, np.inf, vertices[:, 1] - Hem(cloth[worn][~sleeve[near[worn]]])(vertices))
            lined[claimed & (above > .03) & ~sleeve] = True
            tops.append((rec, claimed, above > .01, covered, .8 * gap, tint, base, word in OUTER))
        colour = np.clip((base + SOFT) * np.exp(tint) - SOFT, 0, 255)
        fresh = claimed & ~under
        under_colour[fresh] = colour[fresh]
        under[claimed] = True
        cloth_pixels[mask] = True
    def add_lining(rec, claimed, inside, covered, offset, tint, base, hangs):
        """Cloth where a top has holes that the picture does not show, down to its hem or to the trousers."""
        dressed = covered.copy()
        for part, near in trousers:
            dressed[near[np.unique(part.tris)]] = True
        bare = claimed & ~inside & ~dressed
        made = garment_lining.build(vertices, faces, claimed & (inside | bare), covered, offset, tint, base)
        if made is None:
            return
        positions, normals, uv, tris, ids, texture = made
        every = np.arange(len(ids))
        tris = tris[gb.ears(tris, every)]
        positions = gb.even_rim(positions, tris, every)
        j4, w4 = joints[ids], weights[ids]
        if hangs:
            j4, w4 = share_legs(positions, vertices, ids, limbs.left_leg, limbs.right_leg, joints, weights)
        name = f"garment_{rec['name']}_lining"
        materials[name] = _cloth_material(name, without_colour(texture) if greyscale else texture)
        parts.append(ExportPart(name, name, positions.astype(np.float32), normals.astype(np.float32),
                                uv.astype(np.float32), None, tris.astype(np.int32),
                                j4.astype(np.uint16), w4.astype(np.float32)))
        rec["lining_vertices"] = len(ids)
        rec["vertices"] += len(ids)

    def add_collar(rec, gap):
        """A plain band instead of the top's modelled collar."""
        line = None if limbs is None else garment_collar.neckline(vertices, limbs.head)
        if line is None:
            return
        own = [p for p in parts if p.name.startswith(f"garment_{rec['name']}_")]
        cloth = np.concatenate([p.positions[np.unique(p.tris)] for p in own if len(p.tris)]).astype(np.float64)
        made = garment_collar.band(vertices, line, cloth, gap)
        if made is None:
            return
        colours = []
        for p in own:
            colour = None if p.name.endswith(("_back", "_lining")) else _face_colours(p, materials[p.material])
            if colour is not None and len(p.tris):
                hit = garment_collar.replaced(p.positions[p.tris].mean(1), line)
                colours.append(colour[hit])
        colours = np.concatenate(colours) if colours else np.zeros((0, 3))
        if len(colours) < 20:
            return
        positions, tris = made
        near = tree.query(positions)[1]
        for p in own:
            p.tris = p.tris[~garment_collar.replaced(p.positions[p.tris].mean(1), line)]
        name = f"garment_{rec['name']}_collar"
        texture = np.full((8, 8, 3), np.median(colours, axis=0), np.uint8)
        materials[name] = _cloth_material(name, without_colour(texture) if greyscale else texture)
        parts.append(ExportPart(name, name, positions.astype(np.float32),
                                welded_normals(positions, tris, np.arange(len(positions))).astype(np.float32),
                                np.full((len(positions), 2), .5, np.float32), None, tris.astype(np.int32),
                                joints[near].astype(np.uint16), weights[near].astype(np.float32)))
        rec["collar_vertices"] = len(positions)
        rec["vertices"] += len(positions)

    def add_extra(offset):
        """Photographed clothes that are no garment of their own, just below the tops."""
        accepted = {True: np.zeros_like(coats), False: np.zeros_like(coats)}
        for rec in report:
            if rec["status"] == "accepted":
                word = rec.get("prompt", rec["name"]).casefold().split()[-1]
                accepted[word in gb.TOPS] |= np.asarray(Image.open(out / rec["mask"]).convert("L")) > 127
        trunk = (limbs.arm < .3) & (limbs.head < .5)
        made = garment_extra.build(vertices, faces, body, limbs, image, accepted[True], accepted[False],
                                   float(np.median(body[trunk, 2])) / unproject.focal, offset)
        if made is None:
            return
        positions, normals, uv, tris, ids, texture = made
        j4, w4 = share_legs(positions, vertices, ids, limbs.left_leg, limbs.right_leg, joints, weights)
        name = "garment_extra"
        materials[name] = _cloth_material(name, without_colour(texture) if greyscale else texture)
        parts.append(ExportPart(name, name, positions.astype(np.float32), normals.astype(np.float32),
                                uv.astype(np.float32), None, tris.astype(np.int32),
                                j4.astype(np.uint16), w4.astype(np.float32)))
        report.append({"name": "extra", "status": "accepted", "shape": "photographed clothes on the body",
                       "area_m2": round(float((texture[..., 3] > 0).sum()) * (float(np.median(body[trunk, 2])) / unproject.focal) ** 2, 3),
                       "vertices": len(ids)})

    greyscale = is_greyscale(image)
    for item in entries:
        rec = dict(item)
        name = rec["name"]
        try:
            if rec.get("status") != "reconstructed":
                raise ValueError(rec.get("reason", "no garment reconstruction"))
            mask = np.asarray(Image.open(out / rec["mask"]).convert("L")) > 127
            words = rec.get("prompt", name).casefold().split()
            if limbs is not None and gs.is_legged(rec.get("prompt", name)):
                gap = clearance(rec.get("prompt", name))
                metres = float(np.median(body[limbs.leg > .5, 2])) / unproject.focal
                shell, shell_report = gs.build(vertices, faces, joints, weights, limbs, mask, image,
                                               lambda p: _project(p, meta), metres, gap, coats)
                candidates = []
                for side, p, nrm, uv, tri, j4, w4, texture in shell:
                    name_i = f"garment_{name}_{side}"
                    materials[name_i] = _cloth_material(name_i, without_colour(texture) if greyscale else texture)
                    candidates.append(ExportPart(name_i, name_i, p.astype(np.float32), nrm.astype(np.float32),
                                                 uv.astype(np.float32), None, tri.astype(np.int32),
                                                 j4.astype(np.uint16), w4.astype(np.float32)))
                follow = [tree.query(p.positions)[1] for p in candidates]
                finish(rec, candidates, mask, gap, follow, False)
                trousers.extend(zip(candidates, follow))
                parts.extend(candidates)
                rec.update(status="accepted", vertices=sum(len(p.positions) for p in candidates), **shell_report)
                report.append(rec)
                continue
            source = list(_source_parts(out / rec["glb"]))
            if not source:
                raise ValueError("Pixal3D garment has no textured mesh")
            points = np.concatenate([p[0] for p in source])
            garment = image.copy()  # what Pixal3D was given, see job.py
            garment[~mask, 3] = 0
            starts = np.cumsum([0] + [len(p[0]) for p in source])
            tris = np.concatenate([p[3] + o for p, o in zip(source, starts)])
            gap = clearance(rec.get("prompt", name))
            word = words[-1]
            hangs = limbs is not None and word in OUTER
            trunk = (limbs.arm[faces] + limbs.head[faces] < .3).all(1) if hangs else None
            placed, keep, layout, fit_report = fit(points, in_picture(points, garment), tris, mask, body,
                                                 faces, gap, unproject, trunk)
            group = weld(points)
            owner = np.searchsorted(starts, tris[:, 0], side="right") - 1
            back = None
            if word not in FOOTWEAR:
                shoulders = None if limbs is None else np.isfinite(
                    depth_layers(body, faces[(limbs.head[faces] < .5).all(1)], mask.shape)[0])
                hang = None
                if hangs:
                    trunk_only = (limbs.arm[faces] < .3).all(1) & (limbs.head[faces] < .5).all(1)
                    hang = [np.isfinite(depth_layers(body, faces[f], mask.shape)[0])
                            for f in (trunk_only, (limbs.arm[faces] > .5).all(1))]
                back, keep, back_report = _new_back(source, tris, owner, keep, layout, mask, image, unproject,
                                                    word in gb.TOPS, shoulders,
                                                    coat_back == "plain" and word in OUTER, hang)
                fit_report.update(back_report)
            kept = np.flatnonzero(keep)
            keep[kept[~gb.main_pieces(tris[kept], group)]] = False
            if not keep.any():
                raise ValueError("no garment surface is left inside its outline")
            placed = gb.smooth_rim(placed, tris[keep], group, 12)
            placed, near = clear_body(placed, tris, group, vertices, body_normals, tree, gap)
            kept = np.flatnonzero(keep)

            def torn(follow, corners, positions):
                """Cloth between limbs; a hanging coat may span the legs."""
                cut = bridges(follow, corners, positions, vertices, faces)
                return cut & ~(limbs.leg[follow][corners] > .5).all(1) if hangs else cut

            def follow_body(follow, positions):
                if hangs:
                    return share_legs(positions, vertices, follow, limbs.left_leg, limbs.right_leg, joints, weights)
                return joints[follow], weights[follow]
            keep[kept[torn(near, tris[kept], placed)]] = False
            fit_report["faces_cut_between_limbs"] = int(len(kept) - keep.sum())
            kept = np.flatnonzero(keep)
            kept = np.flatnonzero(keep)
            keep[kept[~gb.ears(tris[kept], group)]] = False
            kept = np.flatnonzero(keep)
            keep[kept[~gb.main_pieces(tris[kept], group, .002)]] = False
            placed = gb.even_rim(placed, tris[keep], group)
            if word not in FOOTWEAR:  # shoes do not fold, and smoothing them bares the feet
                placed = gb.unfold(placed, tris[keep], group)
            normals = welded_normals(placed, tris, group)
            candidates, follow = [], []
            j4, w4 = follow_body(near, placed)
            for si, (p, _, uv, tri, mat, images) in enumerate(source):
                part = slice(starts[si], starts[si + 1])
                name_i = mat_i = f"garment_{name}_{si}"
                mat["doubleSided"] = True  # open edges show the lining
                images = _drop_colour(mat, images) if greyscale else images
                if word not in FOOTWEAR:
                    images = _matte(mat, images)
                materials[mat_i] = {"gltf": mat, "images": images}
                candidates.append(ExportPart(name_i, mat_i, placed[part].astype(np.float32),
                                              normals[part].astype(np.float32), uv, None, tri[keep[owner == si]],
                                              j4[part].astype(np.uint16), w4[part].astype(np.float32)))
                follow.append(near[part])
            if back is not None:
                panel, panel_tris, uv, texture = back
                panel, near = clear_body(panel, panel_tris, np.arange(len(panel)), vertices, body_normals, tree, gap)
                panel_tris = panel_tris[~torn(near, panel_tris, panel)]
                every = np.arange(len(panel))
                panel_tris = panel_tris[gb.ears(panel_tris, every)]
                panel = gb.even_rim(panel, panel_tris, every)
                j4, w4 = follow_body(near, panel)
                name_i = f"garment_{name}_back"
                materials[name_i] = _cloth_material(name_i, without_colour(texture) if greyscale else texture)
                candidates.append(ExportPart(
                    name_i, name_i, panel.astype(np.float32),
                    welded_normals(panel, panel_tris, np.arange(len(panel))).astype(np.float32),
                    uv.astype(np.float32), None, panel_tris.astype(np.int32),
                    j4.astype(np.uint16), w4.astype(np.float32)))
                follow.append(near)
            finish(rec, candidates, mask, gap, follow, word in FOOTWEAR)
            parts.extend(candidates)
            rec.update(status="accepted", vertices=sum(len(p.positions) for p in candidates),
                       **fit_report)
        except (OSError, KeyError, ValueError, IndexError) as exc:
            rec.update(status="fallback_body", reason=str(exc))
        report.append(rec)
    for part, near in trousers:
        part.tris = part.tris[~lined[near[part.tris]].all(1)]
    for top in tops:
        add_lining(*top)
        if collar_band:
            add_collar(top[0], top[4])
    if tops and clothes_sheet:
        add_extra(min(top[4] for top in tops) * .75)
    parts = [p for p in parts if len(p.tris)]
    return parts, materials, report, (under, under_colour, cloth_pixels)
