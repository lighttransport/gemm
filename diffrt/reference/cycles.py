"""Render a diffrt scene (npz cache) with Blender Cycles as the reference image.

Blender: $VHUMAN_BLENDER or /mnt/nvme02/tmp/blender-5.2.3-linux-x64/blender. HIP needs the ROCm
runtime on LD_LIBRARY_PATH ($VHUMAN_BLENDER_LD_LIBRARY_PATH, default /opt/rocm/core-10.0/lib).
Only one GPU job at a time on this host: run Cycles HIP renders before torch fits, or use device='cpu'.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .. import SCRATCH
from ..camera import View, cycles_camera
from ..scene_usd import SceneTensors, save_npz

DEFAULT_BLENDER = os.environ.get('VHUMAN_BLENDER', '/mnt/nvme02/tmp/blender-5.2.3-linux-x64/blender')
DEFAULT_ROCM_LIB = os.environ.get('VHUMAN_BLENDER_LD_LIBRARY_PATH', '/opt/rocm/core-10.0/lib')
SCRIPT = Path(__file__).with_name('cycles_openpbr.py')


def render(scene: SceneTensors, view: View, out_dir: Path, *, env_color=(1., 1., 1.), env_strength=1.0,
           env_image: Path | None = None, samples=256, device='cpu', sss_method='RANDOM_WALK', max_bounces=4,
           filter_width=1.0, name='beauty', blender=DEFAULT_BLENDER, timeout=3600, extra: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / 'scene.npz'
    save_npz(scene, npz)
    request = dict(npz=str(npz), out=str(out_dir / name), hw=list(view.hw), camera=cycles_camera(view.camera, view.hw),
                   env=dict(color=list(env_color), strength=float(env_strength), image=str(env_image) if env_image else None),
                   samples=int(samples), device=device, sss_method=sss_method, max_bounces=int(max_bounces),
                   filter_width=float(filter_width), **(extra or {}))
    req_path = out_dir / f'{name}.request.json'
    req_path.write_text(json.dumps(request, indent=1))
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = DEFAULT_ROCM_LIB + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env.setdefault('TMPDIR', str(SCRATCH))
    cmd = [str(blender), '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(SCRIPT), '--', str(req_path)]
    log = out_dir / f'{name}.blender.log'
    with log.open('w') as fh:
        subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    exr = out_dir / f'{name}.exr'
    if not exr.is_file():
        raise RuntimeError(f'Cycles produced no {exr}; see {log}')
    return exr
