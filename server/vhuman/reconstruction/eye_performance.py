"""Bake a repeatable, editable eight-second performance into a fresh Blender rig."""
import math
from pathlib import Path
import random
import sys

import numpy as np


def adapt(gains, fps):
    """Delayed first-order artistic response, with slower reopening."""
    delay = round(.2*fps)
    state = 0.
    for i in range(len(gains)):
        gain = gains[i-delay] if i >= delay else 1.
        target = np.clip(-.25*math.log2(max(gain, .0625)), -1., 1.)
        tau = .28 if target < state else .65
        state += (target-state)*(-math.expm1(-1/(fps*tau)))
        yield float(state)


def aim(axis, direction):
    """Solve Ry(yaw) Rx(-pitch) for the captured optical axis in joint space."""
    x, y, z = axis/np.linalg.norm(axis)
    a, b, c = direction/np.linalg.norm(direction)
    pitch = math.asin(np.clip(b/math.hypot(y, z), -1., 1.))-math.atan2(y, z)
    yaw = math.atan2(a, c)-math.atan2(x, z*math.cos(pitch)-y*math.sin(pitch))
    return np.degrees([yaw, pitch])


def ramp(t, start, duration):
    x = min(1., max(0., (t-start)/duration))
    return x*x*(3.-2.*x)


def performance(eyes, fps, blink_limit, seed=17):
    rng = random.Random(seed)
    times = np.arange(round(8*fps))/fps
    gains = [1.-.8*ramp(t, 1., .16)+3.*ramp(t, 4., .16)-2.2*ramp(t, 6., .16)
             for t in times]
    # Target 32 cm forward from the midpoint, preserving the fitted gaze outside fixation.
    centre = np.mean([v[0] for v in eyes.values()], axis=0)
    target = centre+np.array([.025, -.035, .32])
    angles = {side: aim(basis.T@axis, basis.T@(target-origin))
              for side, (origin, axis, basis) in eyes.items()}
    if any(np.any(abs(pair) > [19., 15.]) for pair in angles.values()):
        raise ValueError('near target outside rig limits')
    events = []
    start = .35
    while start < 7.6:
        events.append((start, rng.uniform(-.28, .28), rng.uniform(-.16, .16)))
        start += rng.uniform(.38, .92)
    blinks = [(t+rng.uniform(-.08, .08), rng.uniform(.12, .18)) for t in (1.91, 5.54)]
    for t, gain, pupil in zip(times, gains, adapt(gains, fps)):
        focus = ramp(t, 1.95, .24)-ramp(t, 5.58, .26)
        blink = max(ramp(t, start, .075)-ramp(t, start+.105, duration)
                    for start, duration in blinks)
        yaw = pitch = 0.
        for start, dx, dy in events:
            pulse = ramp(t, start, .045)-ramp(t, start+.09, .22)
            yaw += dx*pulse
            pitch += dy*pulse
        row = dict(light_gain=gain, pupil=pupil, blink=blink_limit*blink, yaw=yaw, pitch=pitch)
        for side, pair in angles.items():
            row[side+'_yaw'], row[side+'_pitch'] = focus*pair
        yield row


def bake(out):
    import bpy
    scene = bpy.context.scene
    control = bpy.data.objects['Eye Controls']
    if out.exists() or control.animation_data and control.animation_data.action:
        raise ValueError('use an unanimated rig and a new output file')
    eyes = {}
    for side in ('left', 'right'):
        shell = bpy.data.objects[f'eye2_{side}_shell']
        basis = np.asarray(bpy.data.objects[side+' eye axes'].matrix_world)[:3, :3]
        eyes[side] = np.array(shell['eye_center']), np.array(shell['eye2_axis']), basis
    limit = control.id_properties_ui('blink').as_dict()['max']
    control['pupil_auto'] = 0.
    fps = scene.render.fps/scene.render.fps_base
    rows = list(performance(eyes, fps, limit))
    for frame, row in enumerate(rows, 1):
        for name, value in row.items():
            control[name] = float(value)
            control.keyframe_insert(data_path=f'["{name}"]', frame=frame)
    scene.frame_start, scene.frame_end = 1, len(rows)
    for t, label in [(1, 'Dim'), (2, 'Near focus'), (4, 'Bright'), (5.6, 'Release'), (6, 'Restore light')]:
        scene.timeline_markers.new(label, frame=1+round(fps*t))
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))


if __name__ == '__main__':
    bake(Path(sys.argv[sys.argv.index('--')+1]))
