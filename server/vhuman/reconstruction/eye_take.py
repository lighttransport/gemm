"""Transfer normalized tracker controls, preserving the authored action as a backup."""
import json
from pathlib import Path
import sys

import numpy as np


def samples(track, count):
    if len(track) < 2 or count < 2:
        raise ValueError('Need at least two samples')
    keys = set(track[0])
    if any(set(row) != keys for row in track):
        raise ValueError('Inconsistent channels')
    t = np.linspace(0., 1., count)
    fields = {}
    for k in keys:
        values = np.array([v[k] for v in track], float)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite control')
        fields[k] = np.interp(t, np.linspace(0., 1., len(track)), values)
    return fields


def apply_take(scene, path, count):
    data = json.loads(path.read_text())
    control = scene.objects['Eye Controls']
    channels = samples(data['controls'], count)
    allowed = {'yaw', 'pitch', 'blink', 'left_blink', 'right_blink', 'left_brow_offset',
               'right_brow_offset', 'soft_smile', 'brow_lift'}
    if set(channels) != allowed:
        raise ValueError('Expected tracker eye controls')
    # Suppress sub-percent neutral tracker noise. Blender shape keys
    # snap tiny positive values to zero near their slider minimum.
    smile = channels['soft_smile']
    channels['soft_smile'] = np.clip((smile-.005)/.995, 0., 1.)
    if 'optical_detail' in scene:
        if __package__:
            from .eye_optical_detail import wetness
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from eye_optical_detail import wetness
        for side in ('left', 'right'):
            closure = channels['blink']+channels[side+'_blink']
            channels[side+'_film_refresh'] = list(wetness(closure, scene.render.fps/scene.render.fps_base))
    source = control.animation_data.action
    source.use_fake_user = True
    control.animation_data.action = None
    target = scene.objects['Gaze Target']
    target['fixation'] = 0.
    target.update_tag()
    control['pupil_auto'] = 1.
    control['pupil'] = control['light_yaw'] = 0.
    control['light_gain'] = 1.
    scene.frame_end = count
    for i in range(count):
        for key, values in channels.items():
            control[key] = float(values[i])
            control.keyframe_insert(f'["{key}"]', frame=i+1)
    control.animation_data.action.name = 'Tracked eyes '+path.stem
    scene.frame_set(1)
    return data


def check(scene, path):
    """Compare observed lid separation to the animated inner tear curves."""
    data = json.loads(path.read_text())
    frames = data['frames']
    apply_take(scene, path, len(frames))
    result = {}
    positions = {}
    for frame in range(1, len(frames)+1):
        scene.frame_set(frame)
        graph = __import__('bpy').context.evaluated_depsgraph_get()
        for side in ['left', 'right']:
            rims = []
            for suffix in ('_tearline_upper', '_tearline'):
                ob = scene.objects[side+suffix].evaluated_get(graph)
                p = np.empty((len(ob.data.vertices), 3), np.float32)
                ob.data.vertices.foreach_get('co', p.ravel())
                strip = p.reshape(-1, 8, 3).mean(1)
                rims.append(strip[len(strip)//2-1:len(strip)//2+2, 1].mean())
            positions.setdefault(side, []).append(float((rims[0]-rims[1])*1000))
    for side, opening in positions.items():
        observed = [row[side] for row in frames]
        result[side] = dict(frames=len(frames), min_mm=min(opening), max_mm=max(opening),
                            correlation=float(np.corrcoef(opening, observed)[0, 1]))
    return result


if __name__ == '__main__':
    import bpy
    option, destination, *paths = sys.argv[sys.argv.index('--')+1:]
    scene = bpy.context.scene
    if option == 'check':
        for obj in scene.objects:
            for mod in obj.modifiers:
                mod.show_viewport = False
        results = {Path(p).stem: check(scene, Path(p)) for p in paths}
        Path(destination).write_text(json.dumps(results, indent=2, allow_nan=False))
    elif option == 'bake' and len(paths) == 2:
        if Path(destination).exists():
            raise ValueError('Use a fresh output')
        apply_take(scene, Path(paths[0]), int(paths[1]))
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(destination).resolve()))
    else:
        raise ValueError('Expected check OUTPUT.json TRACK... or bake OUTPUT.blend TRACK COUNT')
