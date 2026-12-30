"""Blender entry point for sequential portrait finishing and resumable rendering."""
from pathlib import Path
import sys
import json
import hashlib
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eye_camera import prepare


def device(scene, backend):
    if backend == 'CPU':
        scene.cycles.device = 'CPU'
        return
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = backend
    prefs.refresh_devices()
    for item in prefs.devices:
        item.use = item.type == backend
    if not any(item.use for item in prefs.devices):
        raise RuntimeError('No device for '+backend)
    scene.cycles.device = 'GPU'


def run(stage, folder, step=2, width=640, samples=6, backend='CPU'):
    scene = bpy.context.scene
    folder.mkdir(exist_ok=True, parents=True)
    rig = folder/'portrait.blend'
    if stage not in scene:
        if rig.exists() or 'P'+str(int(stage[1:])-1) not in scene:
            raise ValueError('Expected previous stage and new destination')
        scene.frame_set(1)
        if stage in ('P19', 'P20', 'P21', 'P22', 'P23', 'P24'):
            from eye_milestones import advance_milestone
            advance_milestone(scene, folder, stage)
        elif stage in ('P11', 'P12', 'P13', 'P14', 'P15', 'P16', 'P17', 'P18'):
            import importlib
            passes = {'P11': 'eye_precision', 'P12': 'eye_layers', 'P13': 'eye_fibers',
                      'P14': 'eye_dynamics', 'P15': 'eye_delivery_finish', 'P16': 'eye_soft_detail',
                      'P17': 'eye_attachment', 'P18': 'eye_microfinish'}
            importlib.import_module(passes[stage]).build(scene, folder)
        elif stage == 'P6':
            from eye_macro import macro
            macro(scene)
        else:
            from eye_progression import advance
            advance(scene, stage, folder)
        scene.frame_set(1)
        bpy.ops.wm.save_as_mainfile(filepath=str(rig.resolve()))
    elif Path(bpy.data.filepath) != rig.resolve():
        raise ValueError('Resume from the matching saved scene')
    if not step:
        return
    height = width*9//16 if width in (1920, 3840) else width*5//8
    prepare(scene, width, height, samples)
    device(scene, backend)
    if stage in ('P9', 'P10'):
        scene.cycles.pixel_filter_type = 'BLACKMAN_HARRIS'
        scene.cycles.filter_width = 1.55
    settings = dict(stage=stage, width=width, height=height, samples=samples, step=step,
                    backend=backend, frames=scene.frame_end,
                    rig=hashlib.sha256(rig.read_bytes()).hexdigest())
    manifest = folder/'render_settings.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('Refusing to mix incompatible frames')
    manifest.write_text(json.dumps(settings, indent=2))
    raw = folder/'raw'
    raw.mkdir(exist_ok=True)
    for i, frame in enumerate(range(1, scene.frame_end+1, step), 1):
        path = raw/f'{i:04d}.png'
        # Only resume complete PNGs. A terminated render may leave a partial file.
        if not path.exists() or not path.read_bytes().endswith(b'IEND\xaeB`\x82'):
            scene.frame_set(frame)
            scene.render.filepath = str(path.resolve())
            bpy.ops.render.render(write_still=True)
            print('DONE', frame, flush=True)


if __name__ == '__main__':
    stage, folder, *args = sys.argv[sys.argv.index('--')+1:]
    run(stage, Path(folder), *map(int, args[:3]), *args[3:])
