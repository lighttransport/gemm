"""Bounded, serial Cycles review of a reconstructed portrait."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from .vram import guarded_worker
from ..reconstruction.offline_render import DEFAULT_BLENDER


class RenderWorker(subprocess.Popen):
    """Reap a stuck audio backend only after Cycles publishes its final receipt."""
    completed = None

    def poll(self):
        status = super().poll()
        if status is None and (Path(self.args[-1]).parent/'render_result.json').is_file():
            if self.completed is None:
                self.completed = time.monotonic()
            elif time.monotonic()-self.completed > 5:
                # kill() itself calls poll(), so disable the timeout first.
                self.completed = float('inf')
                self.kill()
                self.wait()
                return 0
        return status


def render(root, out, camera, device, budget, preview, *, ear_detail=False, fusion=None, albedo_gain=None):
    script = Path(__file__).resolve().parents[1]/'reconstruction/cycles_scene.py'
    attempts = []
    for backend in ([device, 'cpu'] if device != 'cpu' else ['cpu']):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp)
            source = fusion or (root/'auricle' if ear_detail else root)
            shutil.copytree(source/'scene', work, dirs_exist_ok=True)
            request = dict(out=tmp, camera=camera, device=backend, preset='draft', quality='full',
                           samples=8 if preview else 64, resolution=512 if preview else 1024)
            request['material_overrides'] = json.loads((root/'placement/report.json').read_text())['material_overrides']
            scene = json.loads((work/'scene.json').read_text())
            if scene.get('face_hair'):
                request['face_hair'] = scene['face_hair']
            optical = scene.get('optical_eyes', {}).get('personalization') or {}
            if optical.get('appearance_v2'):
                from .photo_light import eye_options
                overrides = request['material_overrides'] = eye_options(root)['material_overrides']
                for key, value in [('peri_meniscus', 1.), ('peri_margin', 1.), ('peri_caruncle', 1.),
                                   ('eye_limbus_width', .16), ('eye_wet_coat', 1.)]:
                    overrides.setdefault(key, value)
            if albedo_gain is not None:
                request['albedo_gain'] = [float(v) for v in albedo_gain]
            if fusion:
                for atlas in source.glob('*.png'):
                    if atlas.stem in ('ear_left','ear_right','side_left','side_right'):
                        shutil.copyfile(atlas, work/atlas.name)
            if ear_detail or fusion:
                shutil.copyfile(source/'ear_color.png', work/'ear_color.png')
                request['ear_color'] = True
            path = work/'request.json'
            path.write_text(json.dumps(request))
            command = [str(DEFAULT_BLENDER), '-b', '-noaudio', '-t', '8', '--factory-startup',
                       '--python-exit-code', '1', '-P', str(script), '--', str(path)]
            env = dict(os.environ, TMPDIR=tmp, XDG_CACHE_HOME=tmp)
            if backend == "cpu":
                worker = RenderWorker(command, env=env)
                while (code := worker.poll()) is None:
                    time.sleep(.2)
                if code:
                    raise subprocess.CalledProcessError(code, command)
            else:
                paths = sorted(Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_used'))
                def sample():
                    if backend == 'hip':
                        try:
                            return int(paths[0].read_text()) / 2**30 if len(paths) == 1 else None
                        except (OSError, ValueError):
                            return None
                    try:
                        import pynvml
                        pynvml.nvmlInit()
                        try:
                            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                            return pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**30
                        finally:
                            pynvml.nvmlShutdown()
                    except Exception:
                        return None
                attempt = guarded_worker(command, sampler=sample, budget_gb=budget, reserve_gb=2.,
                                         launch=lambda cmd: RenderWorker(cmd, env=env))
                attempts.append(dict(device=backend, **attempt))
                if not attempt['accepted']:
                    continue
            for name in ('beauty.png', 'beauty.exr'):
                shutil.copyfile(work/name, out/name)
            result = json.loads((work/'render_result.json').read_text())
            scores = compare_eyes(root, out, out/'beauty.png') if camera == 'portrait' else {}
            return dict(eye_crops=scores, camera=camera, attempts=attempts, device=backend, samples=result['samples'],
                        resolution=result['resolution'], device_name=result['device'])


def compare_eyes(root, out, render_path):
    """Compare matched camera crops in source pixels. Preserve exposure differences."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import map_coordinates, sobel

    target = np.asarray(Image.open(root/'assets/candidate/portrait.png').convert('RGB'), float)
    rendered = np.asarray(Image.open(render_path).convert('RGB'), float)
    h, w = target.shape[:2]
    scale = len(rendered)/h
    # Vertical sensor fit with square render, no camera rotation or crop.
    yy, xx = np.indices((h, w))
    coords = np.stack([(yy+.5)*scale-.5, (xx+.5+(h-w)/2)*scale-.5])
    aligned = np.stack([map_coordinates(c, coords, order=1) for c in rendered.transpose(2, 0, 1)], -1)
    eyes = json.loads((root/'eyes/report.json').read_text())
    scores = {}
    for name in ('left', 'right'):
        if 'box' not in eyes[name]:
            continue
        x, y, size = eyes[name]['box']
        sl = np.s_[y:y+size, x:x+size]
        a, b = target[sl], aligned[sl]
        if not a.size:
            continue
        def edges(rgb):
            lum = rgb.mean(-1)
            return np.hypot(sobel(lum, axis=0), sobel(lum, axis=1))
        residual = np.abs(a-b)
        scores[name] = dict(mae_rgb8=float(residual.mean()),
                            edge_mae=float(np.abs(edges(a)-edges(b)).mean()))
        sheet = np.concatenate([a, b, np.minimum(residual*3, 255)], axis=1)
        Image.fromarray(sheet.round().astype(np.uint8)).resize((576, 192)).save(out/f'{name}_comparison.png')
    return scores
