"""GNM Body implementation of the BodyModel backend.

The native MHR decoder evaluates the SAM 3D Body prediction; gnm_runner.py then
fits GNM Body to that mesh. PyTorch lives only in the runner's interpreter
(VHUMAN_GNM_PYTHON), so this module stays framework-free.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..service import ROOT
from . import mhr
from .mhr import ASSET_FILES, resolve_assets  # noqa: F401  (re-exported: MHR assets drive the fit)

PREFIX = "gnm_"
LANDMARKS = Path(__file__).with_name("gnm_landmarks.json")
_VERTICES, _JOINTS = 37105, 88


def python() -> str:
    exe = os.environ.get("VHUMAN_GNM_PYTHON") or str(ROOT / "tmp/vhuman-cpu-venv/bin/python")
    if not Path(exe).is_file():
        raise RuntimeError("GNM Body fitting needs a Python with torch and scipy: set VHUMAN_GNM_PYTHON=/path/to/python")
    from ..face_assets import asset_path
    if not asset_path("gnm_body").is_file():
        raise RuntimeError(f"GNM Body weights are missing: {asset_path('gnm_body')}; run python3 -m server.vhuman.face_assets")
    return exe


def decode(assets, params, identity, face=None, *, skeleton_only=False, backend=None, device=None, threads=8,
           outline=None):
    if face is not None:
        raise ValueError("GNM Body does not take MHR facial coefficients; faces use the vhuman face rig")
    exe = python()
    source, state, source_rig, source_report = mhr.decode(assets, params, identity, backend=backend, device=device, threads=threads)
    params = np.asarray(params)
    same = bool((params[:, 136:] == params[:1, 136:]).all()) and np.asarray(identity).ndim == 1
    temp = ROOT / "tmp/vhuman-runtime"
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gnm-", dir=temp) as directory:
        directory = Path(directory)
        np.save(directory / "source.npy", source, allow_pickle=False)
        np.save(directory / "state.npy", state, allow_pickle=False)
        cmd = [exe, "-m", "server.vhuman.body.gnm_runner", "--vertices", str(directory / "source.npy"),
               "--state", str(directory / "state.npy"), "--joint-names", json.dumps(source_rig["names"]),
               "--output-dir", str(directory), "--device", os.environ.get("VHUMAN_GNM_DEVICE", "cpu"),
               "--threads", str(threads)]
        # One subject's motion frames share a shape even if SAM's scale estimate drifts between them.
        if np.asarray(identity).ndim != 1:
            cmd.append("--per-frame-shape")
        if outline is not None:
            alpha, camera = outline
            np.savez(directory / "outline.npz", alpha=np.asarray(alpha), focal_px=camera["focal_px"],
                     cam_t=np.asarray(camera["cam_t"], np.float64))
            cmd += ["--outline", str(directory / "outline.npz")]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=ROOT,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if proc.returncode:
            raise RuntimeError("GNM Body runner failed: " + proc.stderr[-4000:])
        report = json.loads(proc.stdout.strip().splitlines()[-1])
        out_state = np.load(directory / "skeleton.npy", allow_pickle=False)
        vertices = np.load(directory / "vertices.npy", allow_pickle=False)
        with np.load(directory / "rig.npz", allow_pickle=False) as z:
            rig = {k: z[k] for k in z.files}
    rig["names"] = [PREFIX + n for n in report.pop("names")]
    rig["gnm"] = {k: rig.pop(k) for k in ("identity", "rotations", "translation")}
    rig["provenance"] = {"model": "GNM Body v4", "unit": "m"}
    if out_state.shape != (len(params), _JOINTS, 8) or not np.isfinite(out_state).all():
        raise ValueError("invalid GNM Body skeleton output")
    if vertices.shape != (len(params), _VERTICES, 3) or not np.isfinite(vertices).all():
        raise ValueError("invalid GNM Body vertex output")
    report.update(requested_backend=backend, source_scales_shared=same, mhr_decoder=source_report)
    return (None if skeleton_only else vertices), out_state, rig, report


def faces(head_assets):
    raise NotImplementedError("GNM Body faces come from decode(): use rig['faces']")


def landmark_mapping(head_assets=None):
    """One-hot [5, V+J]: nose vertex, eyeball joints, ear vertices (see gnm_landmarks.json)."""
    out = np.zeros((5, _VERTICES + _JOINTS))
    out[np.arange(5), json.loads(LANDMARKS.read_text())["indices"]] = 1.0
    return out
