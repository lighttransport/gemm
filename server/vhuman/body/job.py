"""Qwen full-body image or a photo -> SAM 3D Body -> Pixal3D -> combined avatar job."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from server.model_paths import MODELS_ROOT
from server.python_env import environment_path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .. import baseline, gpu, native_models, qwen
from ..service import ROOT

MODEL_DIR = MODELS_ROOT / "sam3d-body"
SAM3_MODEL = MODELS_ROOT / "sam3/sam3.model.safetensors"
CLIP_BPE = MODELS_ROOT / "clip-bpe"
DEFAULT_RIG_PYTHON = environment_path(ROOT / "tmp/vhuman-rig-venv") / "bin/python"
MAX_SHAPE_IMAGES = 8
FILES = ("body_image.png", "body_image_raw.png", "body_mhr.glb", "body_mhr.glb.json",
         "pixal3d_full.glb", "body_basecolor.png", "avatar.glb", "avatar.usda", "avatar_usd.zip",
         "avatar.json", "body_report.json", "garments.json", "hair.json", "hair_mask.png", "hair_head.png",
         "hair_strands.usda", "deformer.lrm",
         "avatar_metahuman.glb", "metahuman_map.json",
         "wm_smile.png", "wm_brow_up.png", "wm_brow_down.png", "wm_mouth.png")
PROMPT = ("Full-length photorealistic studio photograph of the same person's facial identity as the reference "
          "portrait. Use the portrait for face identity only, not for its crop or clothing. Dress the person in "
          "{outfit}; every named garment is worn and clearly visible. Head to toe in frame, standing upright "
          "in a relaxed symmetrical A-pose, arms angled outward and "
          "separated from the torso, straight legs slightly apart, both hands and shoes fully visible. "
          "Front view, level camera, plain transparent background, even diffuse lighting, sharp details. "
          "One person only, no props, no crop, no text.")
BODY_FAST12_MIN_FREE_MIB = 15000
HEAD_SIZE = 1024
PAIRED = {"shoes", "boots", "sneakers", "sandals", "heels", "loafers", "slippers", "socks", "gloves"}


def _qwen_preset(requested: str, status: dict | None) -> str:
    if requested not in ("auto", "fast12", "low8"):
        raise ValueError("qwen_preset must be auto, fast12 or low8")
    if requested != "auto":
        return requested
    return "fast12" if status and status["free_mib"] >= BODY_FAST12_MIN_FREE_MIB else "low8"


def availability(model_dir=MODEL_DIR, rig_python=None, mock=False) -> dict:
    model_dir = Path(model_dir)
    required = [model_dir / "safetensors/sam3d_body_mhr_jit.safetensors",
                model_dir / "safetensors/sam3d_body_dinov3.safetensors",
                model_dir / "safetensors/sam3d_body_mhr_jit.json",
                model_dir / "safetensors/sam3d_body_mhr_jit_rig.json",
                model_dir / "safetensors/sam3d_body_mhr_jit_rig.safetensors",
                model_dir / "safetensors/sam3d_body_mhr_head.safetensors",
                Path(rig_python) if rig_python else DEFAULT_RIG_PYTHON]
    missing = [str(p) for p in required if not p.is_file()]
    has_gpu = gpu.gpu_status() is not None
    return {"available": not missing and (mock or has_gpu), "model_dir": str(model_dir),
            "missing": missing, "gpu": has_gpu, "mock": mock,
            "reason": "Qwen-Image 2.1 and Pixal3D require a CUDA or ROCm GPU" if not mock and not has_gpu else None}


def _run(cmd: list[str], cancel, *, cwd=ROOT, timeout=2400) -> str:
    from ..runtime import python_command
    from ..process import run
    lines = []
    def on_line(line):
        lines.append(line)
        del lines[:-40]
    try:
        code = run(python_command(cmd), cancel, on_line, cwd=cwd,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'{Path(cmd[0]).name} timed out after {timeout:g}s') from exc
    if cancel.is_set():
        raise gpu.Cancelled("cancelled")
    if code:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({code}): " + " | ".join(lines[-8:]))
    return "\n".join(lines)


def _binary(kind: str, use_cuda: bool, cancel) -> Path:
    selected = gpu.backend() if use_cuda else "cpu"
    directory = ROOT / {"cuda": "cuda", "rocm": "rdna4", "cpu": "cpu"}[selected] / kind
    name = {"cuda": "test_cuda_", "rocm": "test_hip_", "cpu": "test_"}[selected] + kind
    path = directory / name
    if not path.is_file():
        cmd = ["make", "-C", str(directory), name]
        if selected == "cpu":
            cmd.append("ARCH=native")
        _run(cmd, cancel, timeout=600)
    return path


def _mock_image(out: Path, seed: int):
    """Body silhouette for the GPU-free end-to-end export check."""
    im = Image.new("RGBA", (768, 1280), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    skin = (185 + seed % 15, 143, 119, 255)
    cloth = (60, 104, 144, 255)
    d.ellipse((330, 75, 438, 205), fill=skin)
    d.polygon([(351, 193), (417, 193), (447, 465), (321, 465)], fill=cloth)
    d.polygon([(333, 216), (288, 249), (150, 409), (170, 431), (342, 323)], fill=cloth)
    d.polygon([(435, 216), (480, 249), (618, 409), (598, 431), (426, 323)], fill=cloth)
    d.ellipse((140, 401, 176, 450), fill=skin)
    d.ellipse((592, 401, 628, 450), fill=skin)
    d.polygon([(329, 463), (380, 463), (368, 979), (324, 979)], fill=(50, 60, 70, 255))
    d.polygon([(388, 463), (439, 463), (444, 979), (400, 979)], fill=(50, 60, 70, 255))
    d.rectangle((306, 970, 368, 1022), fill=(35, 35, 38, 255))
    d.rectangle((400, 970, 462, 1022), fill=(35, 35, 38, 255))
    im.save(out)


def _image_gate(path: Path) -> tuple[int, int, int, int]:
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    alpha = rgba[..., 3] > 127
    ys, xs = np.nonzero(alpha)
    if len(xs) < rgba.shape[0] * rgba.shape[1] * .025:
        raise ValueError("body foreground is too small")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
    h, w = rgba.shape[:2]
    if x1 - x0 < .48 * w or y1 - y0 < .67 * h:
        raise ValueError("full body, separated arms or feet are not visible")
    if min(x0, y0, w - x1, h - y1) < 5:
        raise ValueError("the generated body is cropped by the image edge")
    return x0, y0, x1, y1


def _generate_image(head: Path, out: Path, outfit: str, seed: int, attempts: int,
                    steps: int, python, preset: str, mock: bool, progress, cancel) -> dict:
    image = out / "body_image.png"
    if mock:
        _mock_image(image, seed)
        return {"prompt": PROMPT.format(outfit=outfit), "seed": seed, "bbox": _image_gate(image),
                "backend": "mock", "preset": preset}
    qwen._import_qimg21()
    from qimg21_i23d import backends, ops, imageops
    prompt = PROMPT.format(outfit=outfit)
    errors = []
    with gpu.device_session(8192 if preset == "low8" else BODY_FAST12_MIN_FREE_MIB, cancel):
        backend = qwen.make_backend(python, False, preset=preset)
        try:
            for attempt in range(attempts):
                s = seed + attempt
                raw = out / "body_image_raw.png"
                progress(.025 + .025 * attempt, f"Qwen full-body image (seed {s})")
                try:
                    backend.generate(backends.GenRequest(prompt=prompt, out=raw,
                        width=768, height=1280, steps=steps, seed=s,
                        references=(head / "portrait.png",)))
                    rgba = imageops.load_rgba(raw)
                    method = "alpha" if (rgba[..., 3] < 250).any() else "rmbg"
                    # Preserve the tall canvas. normalize_object(size=...) uses
                    # its shorter dimension as a square-object target and
                    # would shrink a full-length person to about 60% height.
                    ops.preprocess_object(raw, image, backend, method=method,
                                          size=None, fill=None, center=False)
                    bbox = _image_gate(image)
                    return {"prompt": prompt, "seed": s, "bbox": bbox,
                            "backend": backend.name, "preset": preset,
                            "extraction": method, "attempts": errors}
                except (ValueError, RuntimeError) as exc:
                    errors.append({"seed": s, "error": str(exc)})
        finally:
            backend.close()
    raise ValueError("no usable full-body image: " + str(errors[-1]))


def _sam3_masks(image: Path, phrase: str, target: Path, cancel, sam3_model, clip_bpe, use_cuda: bool):
    """Instance masks (N, H, W) of ``phrase`` in ``image``."""
    sam3_model, clip_bpe = Path(sam3_model), Path(clip_bpe)
    cmd = [str(_binary("sam3", use_cuda, cancel)), str(sam3_model), str(image),
           "--device", str(gpu.device_index()), "--phrase", phrase, "-o", str(target),
           "--vocab", str(clip_bpe / "vocab.json"), "--merges", str(clip_bpe / "merges.txt")]
    with gpu.device_session(2048, cancel) if use_cuda else nullcontext():
        _run(cmd, cancel)
    if not target.is_file():
        raise ValueError(f"SAM 3 found no {phrase} instance")
    masks = np.load(target)
    with Image.open(image) as opened:
        size = opened.size[::-1]
    if masks.ndim != 3 or masks.shape[1:] != size:
        raise ValueError("SAM 3 mask dimensions differ from body image")
    return masks.astype(bool)


def _sam3_missing(sam3_model, clip_bpe) -> list[str]:
    required = (Path(sam3_model), Path(clip_bpe) / "vocab.json", Path(clip_bpe) / "merges.txt")
    return [str(path) for path in required if not path.is_file()]


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("no person found in the body image")
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def _photo_alpha(rgb: Image.Image, out: Path, cancel, sam3_model, clip_bpe) -> tuple[np.ndarray, dict]:
    """Cut the largest person out of an opaque photo: SAM 3, or RMBG when SAM 3 is not installed."""
    use_gpu = gpu.gpu_status() is not None
    if _sam3_missing(sam3_model, clip_bpe):
        with gpu.device_session(2048, cancel) if use_gpu else nullcontext():
            alpha = native_models.rmbg_alpha(rgb, gpu.model_path("RMBG-2.0"),
                                             backend=gpu.backend() if use_gpu else "cpu", device=gpu.device_index())
        return np.asarray(alpha), {"extraction": "rmbg"}
    image, npy = out / "body_photo.png", out / "body_photo_masks.npy"
    try:
        rgb.save(image)
        masks = _sam3_masks(image, "person", npy, cancel, sam3_model, clip_bpe, use_gpu)
        if not len(masks):
            raise ValueError("no person found in the body image")
        coarse = masks[int(masks.sum((1, 2)).argmax())]
        # SAM 3 works on a fixed grid, so a second pass on the crop gives a sharper outline.
        x0, y0, x1, y1 = _bounds(coarse)
        pad = max(8, round(.06 * (y1 - y0)))
        box = (max(0, x0 - pad), max(0, y0 - pad), min(rgb.width, x1 + pad), min(rgb.height, y1 + pad))
        rgb.crop(box).save(image)
        npy.unlink()
        fine = _sam3_masks(image, "person", npy, cancel, sam3_model, clip_bpe, use_gpu)
        inside = coarse[box[1]:box[3], box[0]:box[2]]
        overlap = [(m & inside).sum() / max(1, (m | inside).sum()) for m in fine]
        best = coarse.copy()
        refined = bool(overlap) and bool(max(overlap) > .7)
        if refined:
            best[:] = False
            best[box[1]:box[3], box[0]:box[2]] = fine[int(np.argmax(overlap))]
        return (best * 255).astype(np.uint8), {"extraction": "sam3", "people": len(masks), "refined": refined}
    finally:
        image.unlink(missing_ok=True)
        npy.unlink(missing_ok=True)


def _fill_slits(alpha: np.ndarray) -> np.ndarray:
    """Give straps and belts that the cut-out dropped back to the person: enclosed holes at most 2% of the height wide.

    Wider holes, such as the one between an arm and the body, show the background."""
    from scipy import ndimage
    solid = alpha > 127
    rows = np.flatnonzero(solid.any(1))
    if not len(rows):
        return alpha
    holes, count = ndimage.label(ndimage.binary_fill_holes(solid) & ~solid)
    if not count:
        return alpha
    radius = ndimage.maximum(ndimage.distance_transform_edt(~solid), holes, np.arange(count + 1))
    thin = radius <= .01 * (rows[-1] - rows[0] + 1)
    thin[0] = False
    return np.where(thin[holes], 255, alpha).astype(np.uint8)


def _photo_image(photo: Path, out: Path, mock: bool, cancel, sam3_model, clip_bpe) -> dict:
    """Place the person from an existing photo on the canvas that Qwen would have filled."""
    with Image.open(photo) as opened:
        source = ImageOps.exif_transpose(opened)
        transparent = "A" in source.getbands() or "transparency" in source.info
        rgba = source.convert("RGBA")
    rgba.thumbnail((4096, 4096), Image.LANCZOS)
    alpha = np.asarray(rgba)[..., 3]
    if transparent and (alpha < 250).any():
        info = {"extraction": "alpha"}
    elif mock:
        raise ValueError("mock mode needs a body image with a transparent background")
    else:
        alpha, info = _photo_alpha(rgba.convert("RGB"), out, cancel, sam3_model, clip_bpe)
        alpha = _fill_slits(alpha)
    x0, y0, x1, y1 = _bounds(alpha > 127)
    if min(x0, y0, rgba.width - x1, rgba.height - y1) < 1:
        raise ValueError("the person is cut off by the edge of the body image; use a head-to-toe photo")
    if y1 - y0 < 256:
        raise ValueError(f"the person is only {y1 - y0} pixels tall in the body image; at least 256 are needed")
    rgba.putalpha(Image.fromarray(alpha))
    person = rgba.crop((x0, y0, x1, y1))
    scale = min(704 / person.width, 1176 / person.height)
    size = (max(1, round(person.width * scale)), max(1, round(person.height * scale)))
    # Resize with premultiplied alpha so that the old background does not bleed into the outline.
    person = person.convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
    canvas = Image.new("RGBA", (768, 1280), (0, 0, 0, 0))
    canvas.paste(person, ((768 - size[0]) // 2, (1280 - size[1]) // 2))
    canvas.save(out / "body_image.png")
    if info["extraction"] != "alpha":
        # The photo often shows the head larger than the canvas does; _hair uses that.
        left, top, side = _head_box(np.asarray(canvas)[..., 3] > 127)
        _enlarge(rgba, (left - (768 - size[0]) // 2) / scale + x0, (top - (1280 - size[1]) // 2) / scale + y0,
                 side / scale).save(out / "head_photo.png")
    return {"source": "photo", "file": Path(photo).name, "sha256": hashlib.sha256(Path(photo).read_bytes()).hexdigest(),
            "person_pixels": [x1 - x0, y1 - y0], "scale": round(scale, 4),
            "bbox": _bounds(np.asarray(canvas)[..., 3] > 127), **info}


def _sam_body(out: Path, bbox, model_dir: Path, mock: bool, cancel, focal: float | None = None) -> dict:
    if mock:
        meta = {"bbox": list(bbox), "image": {"width": 768, "height": 1280},
                "focal_px": 1000.0, "cam_t": [0.0, 0.0, 3.0],
                "model_params": [0.0] * 204, "shape": [0.0] * 45,
                "mhr_params": [0.0] * 519, "keypoints_3d": [], "keypoints_2d": []}
        (out / "body_mhr.glb.json").write_text(json.dumps(meta))
        return {"backend": "mock", "bbox": bbox}
    use_cuda = gpu.gpu_status() is not None
    binary = _binary("sam3d_body", use_cuda, cancel)
    cmd = [str(binary), "--safetensors-dir", str(model_dir / "safetensors"),
           "--mhr-assets", str(model_dir / "safetensors"), "--image", str(out / "body_image.png"),
           "--bbox", *[str(n) for n in bbox], "--device", str(gpu.device_index()), "--backbone", "dinov3", "-o", str(out / "body_mhr.glb")]
    if focal:
        cmd += ["--focal", f"{focal:.1f}"]
    lock = gpu.LOCK_PATH if use_cuda else None
    if lock:
        with gpu.device_session(2048, cancel):
            _run(cmd, cancel)
    else:
        _run(cmd, cancel)
    meta = json.loads((out / "body_mhr.glb.json").read_text())
    if len(meta.get("model_params", [])) != 204:
        raise ValueError("SAM 3D Body runner lacks decoded MHR parameters; rebuild it")
    return {"backend": gpu.backend() if use_cuda else "cpu", "bbox": bbox}


def _shape_photos(photos, out: Path, model_dir: Path, mock: bool, progress, cancel, sam3_model, clip_bpe,
                  focal: float | None) -> list[dict]:
    """SAM 3D Body on the other photos of the person. assemble.py reads out/shape_photos.json."""
    found, report = [], []
    for n, photo in enumerate(photos):
        progress(.13 + .2 * n / len(photos), f"shape photo {n + 1} of {len(photos)}")
        folder = out / f"shape_{n}"
        folder.mkdir()
        cut = _photo_image(photo, folder, mock, cancel, sam3_model, clip_bpe)
        _sam_body(folder, cut["bbox"], model_dir, mock, cancel, focal)
        meta = json.loads((folder / "body_mhr.glb.json").read_text())
        found.append({k: meta[k] for k in ("model_params", "shape")})
        report.append({k: cut[k] for k in ("file", "sha256", "person_pixels")})
        shutil.rmtree(folder)
    (out / "shape_photos.json").write_text(json.dumps(found))
    return report


def _pixal(out: Path, image: Path, name: str, quality: str, mock: bool, cancel) -> dict:
    if mock:
        return {"runner": "mock", "status": "skipped"}
    target = out / name
    with gpu.device_session(gpu.PIXAL3D_MIN_FREE_MIB, cancel):
        if name.startswith("garment_"):
            qwen._import_qimg21()
            from qimg21_i23d import reconstruct
            settings = reconstruct.ReconSettings.preset("preview", triangle_target=80_000)
            settings.cancel = cancel
            runner = baseline.pixal_runner(settings)
            return runner.single(image, target, out / (name + ".work"), fov_rad=math.radians(20))
        return baseline.run_pixal3d(image, target, out / (name + ".work"), quality, cancel)


def _hand_polygons(out: Path) -> list:
    """Outlines of both hands in the picture, from SAM 3D Body's 70 keypoints (21-41 right, 42-62 left)."""
    path = out / "body_mhr.glb.json"
    points = np.asarray(json.loads(path.read_text()).get("keypoints_2d", []) if path.is_file() else [], np.float64)
    if points.ndim != 2 or len(points) != 70:
        return []
    hands = []
    for hand in (points[21:42, :2], points[42:63, :2]):
        centre = hand.mean(0)
        angle = np.arange(0, 2 * np.pi, np.pi / 8)
        # Extreme points in 16 directions, moved out a little for the flesh around the joints.
        rays = np.stack([np.cos(angle), np.sin(angle)], 1)
        hull = hand[np.argmax((hand - centre) @ rays.T, axis=0)]
        hands.append([tuple(p) for p in hull + rays * .006 * np.ptp(points[:, 1])])
    return hands


def _close_gaps(mask: np.ndarray, alpha: np.ndarray, hands=()) -> np.ndarray:
    """Close strips that belts, straps and folds leave in a garment mask; Pixal3D would turn them black.

    Background and hands are never added."""
    radius = max(int(.03 * mask.shape[0]), 1)

    def grow(m):  # vertically: a strap has cloth above and below, an open collar does not
        total = np.cumsum(np.insert(m, 0, 0, axis=0), axis=0, dtype=np.int32)
        index = np.arange(len(m))
        return total[np.minimum(index + radius + 1, len(m))] > total[np.maximum(index - radius, 0)]
    # Pad so that the picture's border does not count as cloth.
    padded = np.pad(mask, ((2 * radius, 2 * radius), (0, 0)))
    closed = ~grow(~grow(padded))[2 * radius:-2 * radius]
    blocked = Image.new("L", mask.shape[::-1])
    for hand in hands:
        ImageDraw.Draw(blocked).polygon(hand, fill=255)
    return mask | (closed & alpha & (np.asarray(blocked) == 0))


def _garments(out: Path, names: list[str], mock: bool, cancel, progress,
              sam3_model: Path = SAM3_MODEL, clip_bpe: Path = CLIP_BPE) -> list[dict]:
    if not names:
        (out / "garments.json").write_text("[]")
        return []
    from .garment_shell import is_legged
    source = np.asarray(Image.open(out / "body_image.png").convert("RGBA"))
    use_cuda = gpu.gpu_status() is not None and not mock
    sam3_model = Path(sam3_model)
    clip_bpe = Path(clip_bpe)
    entries = []
    for i, name in enumerate(names):
        stem = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")[:32] or "item"
        slug = f"{i + 1:02d}_{stem}"
        record = {"name": slug, "prompt": name}
        try:
            if mock:
                raise ValueError("segmentation skipped in mock mode")
            missing = _sam3_missing(sam3_model, clip_bpe)
            if missing:
                raise ValueError("optional SAM 3 garment assets missing: " + ", ".join(missing))
            slot_start = .51 + .24 * i / len(names)
            progress(slot_start, f"segmenting {name}")
            mask_npy = out / f"garment_{slug}_masks.npy"
            masks = _sam3_masks(out / "body_image.png", name, mask_npy, cancel, sam3_model, clip_bpe, use_cuda)
            alpha = source[..., 3] > 127
            score = np.asarray([(m & alpha).sum() for m in masks])
            # SAM 3 may return the left and right shoe as separate instances.
            paired = name.casefold().split()[-1] in PAIRED
            mask = (masks.any(0) if paired else masks[int(score.argmax())]) & alpha
            if not paired:
                mask = _close_gaps(mask, alpha, _hand_polygons(out))
            if int(mask.sum()) < source.shape[0] * source.shape[1] * .004:
                raise ValueError("garment mask is too small")
            png = f"garment_{slug}_mask.png"
            Image.fromarray((mask * 255).astype(np.uint8)).save(out / png)
            crop = source.copy()
            crop[..., 3] = np.where(mask, source[..., 3], 0)
            crop_path = out / f"garment_{slug}_input.png"
            Image.fromarray(crop).save(crop_path)
            record.update(status="reconstructed", mask=png, pixels=int(mask.sum()))
            if is_legged(name):  # shaped from the body's legs, see garment_shell.py
                entries.append(record)
                continue
            glb = f"garment_{slug}.glb"
            progress(slot_start + .08 / len(names), f"Pixal3D {name}")
            _pixal(out, crop_path, glb, "preview", False, cancel)
            record["glb"] = glb
        except gpu.Cancelled:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            record.update(status="fallback_body", reason=str(exc))
        entries.append(record)
    (out / "garments.json").write_text(json.dumps(entries, indent=1))
    return entries


def _head_box(alpha: np.ndarray) -> tuple[float, float, float]:
    """(left, top, side) of a square around head and shoulders in the body image."""
    rows = np.flatnonzero(alpha.any(1))
    height = rows[-1] - rows[0]
    middle = float(np.flatnonzero(alpha[rows[0]:rows[0] + int(.095 * height)].any(0)).mean())
    side = .28 * height
    return middle - side / 2, rows[0] - .05 * side, side


def _enlarge(picture: Image.Image, left: float, top: float, side: float) -> Image.Image:
    """Square part of a picture, given in its pixels, as HEAD_SIZE pixels; it may reach over the edge."""
    x, y, n = math.floor(left) - 2, math.floor(top) - 2, math.ceil(side) + 5
    part = picture.crop((x, y, x + n, y + n))
    box = (left - x, top - y, left - x + side, top - y + side)
    size = (HEAD_SIZE, HEAD_SIZE)
    colour, alpha = part.convert("RGB"), part.getchannel("A")
    colour = colour.resize(size, Image.LANCZOS, box=box)
    colour.putalpha(alpha.resize(size, Image.LANCZOS, box=box))
    return colour


def _hair(out: Path, cancel, sam3_model: Path, clip_bpe: Path) -> dict:
    """Mask of the scalp hair in an enlarged picture of the head, hair_head.png; hair_shell.py does the rest."""
    record = {"status": "none"}
    head, photo, sheet, npy = (out / n for n in ("hair_head.png", "head_photo.png", "hair_sheet.png", "hair_masks.npy"))
    use_gpu = gpu.gpu_status() is not None
    try:
        missing = _sam3_missing(sam3_model, clip_bpe)
        if missing:
            raise ValueError("optional SAM 3 assets missing: " + ", ".join(missing))
        with Image.open(out / "body_image.png") as opened:
            body = opened.convert("RGBA")
        box = _head_box(np.asarray(body)[..., 3] > 127)
        if photo.is_file():
            # The cut-out of the whole person is coarse at this size, so the head is cut out again.
            picture = Image.open(photo).convert("RGBA")
            rough = np.asarray(picture)[..., 3] > 127
            picture.convert("RGB").save(sheet)
            try:
                people = _sam3_masks(sheet, "person", npy, cancel, sam3_model, clip_bpe, use_gpu)
            except ValueError:
                people = []
            overlap = [(m & rough).sum() / max((m | rough).sum(), 1) for m in people]
            alpha = people[int(np.argmax(overlap))] if overlap and max(overlap) > .7 else rough
            npy.unlink(missing_ok=True)
            picture.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
        else:
            picture = _enlarge(body, *box)
            alpha = np.asarray(picture)[..., 3] > 127
        # On plain grey, light hair is not lost in front of a dark background.
        plain = Image.new("RGBA", picture.size, (128, 128, 128, 255))
        plain.alpha_composite(picture)
        plain.convert("RGB").save(sheet)
        masks = _sam3_masks(sheet, "hair", npy, cancel, sam3_model, clip_bpe, use_gpu)
        if not len(masks):
            raise ValueError("no hair found in the body image")
        mask = masks.any(0) & alpha
        if mask.sum() < .002 * mask.size:
            raise ValueError("hair mask is too small")
        picture.save(head)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "hair_mask.png")
        record = {"status": "segmented", "image": head.name, "mask": "hair_mask.png", "box": [round(v, 3) for v in box],
                  "pixels": int(mask.sum())}
    except gpu.Cancelled:
        raise
    except (OSError, RuntimeError, ValueError, IndexError) as exc:
        record["reason"] = str(exc)
    finally:
        for path in (photo, sheet, npy):
            path.unlink(missing_ok=True)
    (out / "hair.json").write_text(json.dumps(record, indent=1))
    return record


def body_job(service, request: dict, progress, cancel, *, python=None, rig_python=None,
             model_dir=MODEL_DIR, sam3_model=SAM3_MODEL, clip_bpe=CLIP_BPE, mock=False,
             body_image=None, shape_images=()) -> dict:
    """``body_image`` is a local photo used instead of the Qwen image. ``shape_images`` are further photos of the
    same person, used for the body shape only (shape_pool.py). Both are arguments, not request fields, so that
    HTTP clients cannot make the server open local files."""
    if body_image is not None:
        body_image = Path(body_image).resolve()
        if not body_image.is_file():
            raise ValueError("body image must be an existing local image")
    shape_images = [Path(p).resolve() for p in shape_images or ()]
    if shape_images and body_image is None:
        raise ValueError("shape images show the person in the body image, so a body image is needed too")
    if len(shape_images) > MAX_SHAPE_IMAGES or not all(p.is_file() for p in shape_images):
        raise ValueError("shape images must be at most %d existing local images" % MAX_SHAPE_IMAGES)
    head_id = request.get("head_id")
    head = service.head_file(head_id, "head.json").parent
    from ..reconstruction.job import publish_direct_rig
    publish_direct_rig(head)  # portrait heads made before their rig was published on creation
    if not (head / "rig/rig.glb").is_file():
        raise ValueError(f"head {head_id} has no facial rig; build one with: rig --head {head_id}")
    for name in ("portrait.png", "rig/rig.glb", "rig/rig.json", "rig/features.json"):
        if "/" in name:
            service.rig_file(head_id, name.split("/", 1)[1])
        else:
            service.head_file(head_id, name)
    model_dir = Path(model_dir)
    sam3_model = Path(sam3_model)
    clip_bpe = Path(clip_bpe)
    rig_python = Path(rig_python) if rig_python else DEFAULT_RIG_PYTHON
    avail = availability(model_dir, rig_python, mock)
    if not avail["available"]:
        reason = ("body model or rig interpreter missing: " + ", ".join(avail["missing"])) \
                 if avail["missing"] else avail["reason"]
        raise ValueError(reason)
    from . import model as body_models
    body_model = body_models.get(request.get("body_model")).name
    if request.get("metahuman") and body_model != "gnm":
        raise ValueError("the MetaHuman rig needs body_model gnm")
    if body_model == "soma" and not mock:
        from . import soma_backend
        soma_backend.python()  # fail early if no SOMA-X interpreter is configured
    if body_model == "gnm" and not mock:
        from . import gnm_backend
        gnm_backend.python()
    hair = request.get("hair") or "auto"
    if hair not in ("auto", "shell", "none"):
        raise ValueError("hair must be auto, shell or none")
    coat_back = request.get("coat_back") or "plain"
    if coat_back not in ("plain", "auto"):
        raise ValueError("coat_back must be plain or auto")
    clothes_sheet = bool(request.get("clothes_sheet"))
    collar_band = bool(request.get("collar_band"))
    body_height = request.get("body_height")
    if body_height is not None:
        body_height = float(body_height)
        if not 1.2 <= body_height <= 2.3:
            raise ValueError("body height must be 1.2 to 2.3 metres")
    fit_outline = bool(request.get("fit_outline"))
    if fit_outline and body_model != "gnm":
        raise ValueError("fitting to the outline needs the gnm body model")
    posture = request.get("posture")
    if posture not in (None, "auto", "upright", "estimated"):
        raise ValueError("posture must be auto, upright or estimated")
    quality = request.get("quality", "standard")
    if quality not in ("preview", "standard", "high"):
        raise ValueError("quality must be preview, standard or high")
    outfit = " ".join(str(request.get("outfit", "plain fitted shirt, trousers and shoes")).split())[:300]
    if not outfit:
        raise ValueError("outfit must be nonempty")
    seed = int(request.get("seed", 11))
    steps = int(request.get("steps", 24))
    attempts = max(1, min(3, int(request.get("attempts", 3))))
    qwen_preset = _qwen_preset(request.get("qwen_preset", "auto"), gpu.gpu_status())
    names = request.get("garments", ["shirt", "pants", "shoes"])
    if not isinstance(names, list) or len(names) > 5 or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("garments must be a list of at most five phrases")
    out = head / (".body-" + uuid.uuid4().hex[:12])
    out.mkdir()
    try:
        started = time.perf_counter()
        if body_image is not None:
            progress(.025, "cutting the person out of the photo")
            generated = _photo_image(body_image, out, mock, cancel, sam3_model, clip_bpe)
        else:
            generated = _generate_image(head, out, outfit, seed, attempts, steps, python,
                                        qwen_preset, mock, progress, cancel)
        progress(.12, "SAM 3D Body mesh and pose")
        focal = None
        if (posture or body_models.get(body_model).posture) != "estimated":
            from .posture import focal as posture_focal
            with Image.open(out / "body_image.png") as im:
                focal = posture_focal(*im.size)
        sam = _sam_body(out, generated["bbox"], model_dir, mock, cancel, focal)
        if shape_images:
            sam["shape_photos"] = _shape_photos(shape_images, out, model_dir, mock, progress, cancel,
                                                sam3_model, clip_bpe, focal)
        progress(.37, "Pixal3D whole-body appearance")
        pixal = None
        try:
            pixal = _pixal(out, out / "body_image.png", "pixal3d_full.glb", quality, mock, cancel)
        except gpu.Cancelled:
            raise
        except (RuntimeError, OSError, ValueError) as exc:
            pixal = {"status": "fallback_photo", "reason": str(exc)}
        garment_report = _garments(out, names, mock, cancel, progress, sam3_model, clip_bpe)
        if hair != "none" and body_model == "gnm" and not mock:
            progress(.75, "segmenting hair")
            _hair(out, cancel, sam3_model, clip_bpe)
        (out / "head_photo.png").unlink(missing_ok=True)
        progress(.77, f"assembling {body_models.get(body_model).label} body and facial rig")
        res = {"preview": 1024, "standard": 2048, "high": 4096}[quality]
        cmd = [str(rig_python), "-m", "server.vhuman.body.assemble", str(head),
               "--out", str(out), "--mhr-assets", str(model_dir / "safetensors"),
               "--head-assets", str(model_dir / "safetensors/sam3d_body_mhr_head.safetensors"),
               "--res", str(res), "--body-model", body_model]
        cmd += ["--coat-back", coat_back, "--hair", "shell" if hair == "shell" else "strands"]
        if clothes_sheet:
            cmd += ["--clothes-sheet"]
        if collar_band:
            cmd += ["--collar-band"]
        if posture:
            cmd += ["--posture", posture]
        if body_height is not None:
            cmd += ["--body-height", f"{body_height:.4f}"]
        if fit_outline:
            cmd += ["--fit-outline"]
        with gpu.device_session(2048, cancel) if gpu.backend() == "cuda" else nullcontext():
            _run(cmd, cancel, timeout=1200)
        report = json.loads((out / "body_report.json").read_text())
        if request.get("metahuman"):
            progress(.95, "converting to MetaHuman bones")
            _run([str(rig_python), "-m", "server.vhuman.body.metahuman_rig", str(out)], cancel, timeout=600)
            report["metahuman"] = json.loads((out / "metahuman_map.json").read_text())["report"]
        report["generation"] = generated
        report["sam3d_body"] = sam
        report["pixal3d_run"] = {k: pixal.get(k) for k in ("runner", "seconds", "status", "reason") if k in pixal}
        report["garment_attempts"] = garment_report
        report["provenance"] = {"head_id": head_id, "body_model": body_model, "sam3d_body_model_dir": str(model_dir),
                                "mhr_assets": str(model_dir / "safetensors"),
                                "sam3_model": str(sam3_model) if names else None,
                                "clip_bpe": str(clip_bpe) if names else None}
        report["total_seconds"] = round(time.perf_counter() - started, 2)
        (out / "body_report.json").write_text(json.dumps(report, indent=1, default=float))
        if cancel.is_set():
            raise gpu.Cancelled('cancelled')
        published = head / "body"
        previous = head / (".body-previous-" + uuid.uuid4().hex[:8])
        if published.exists():
            published.rename(previous)
        try:
            if (previous/'motions').exists():
                (previous/'motions').rename(out/'motions')
            out.rename(published)
        except BaseException:
            if (out/'motions').exists() and previous.exists():
                (out/'motions').rename(previous/'motions')
            if previous.exists():
                previous.rename(published)
            raise
        if previous.exists():
            shutil.rmtree(previous)
        progress(.99, "avatar ready")
        return {"id": head_id, "seconds": report["total_seconds"],
                "glb_url": f"/v1/heads/{head_id}/body/avatar.glb",
                "usd_url": f"/v1/heads/{head_id}/body/avatar_usd.zip",
                "report_url": f"/v1/heads/{head_id}/body/body_report.json"}
    finally:
        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
