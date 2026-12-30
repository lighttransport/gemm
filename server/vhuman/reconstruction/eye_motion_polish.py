"""Bake a near response and partial return-saccade blink into the P3 portrait."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .eye_optical_detail import wetness
    from .eye_performance import ramp
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eye_optical_detail import wetness
    from eye_performance import ramp


def refine(channels, depth, fps):
    """Depth is gaze target Z in metres. Preserve the original light adaptation."""
    values = {k: np.array(v, dtype=float) for k, v in channels.items()}
    near = 0.
    for i in range(len(depth)):
        t = i/fps
        z = depth[max(0, i-round(.18*fps))]
        demand = np.clip((depth[0]-z)/.09, 0., 1.)
        near += (demand-near)*(-np.expm1(-1/(fps*.21)))
        unrest = .012*np.sin(4.4*t)+.006*np.sin(7.7*t)
        fade = ramp(t, 0., .45)-ramp(t, 3.55, .36)
        values['pupil'][i] = np.clip(values['pupil'][i]+fade*(unrest-.055*near), -1., 1.)
        # Use the same corrective shapes and lash attachments as a full blink.
        def partial(delay):
            return ramp(t, 3.28+delay, .091)-ramp(t, 3.371+delay, .19)
        values['blink'][i] += .32*partial(0.)
        values['right_blink'][i] += .30*partial(.011)-.32*partial(0.)
    for side in ('left', 'right'):
        closure = values['blink']+values[side+'_blink']
        values[side+'_film_refresh'] = list(wetness(closure, fps))
    return values


def build(destination):
    import bpy
    scene = bpy.context.scene
    if destination.exists() or 'optical_detail' not in scene or 'motion_polish' in scene:
        raise ValueError('Expected a fresh P3.6 portrait and new destination')
    fps = scene.render.fps/scene.render.fps_base
    if scene.frame_start != 1 or abs(scene.frame_end/fps-4.) > .001:
        raise ValueError('Expected four-second take')
    ctrl = scene.objects['Eye Controls']
    target = scene.objects['Gaze Target']
    frames = range(1, scene.frame_end+1)

    def read(obj, path, index, default):
        anim = obj.animation_data
        for layer in anim.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    if bag.slot == anim.action_slot:
                        curve = bag.fcurves.find(path, index=index)
                        if curve:
                            return [curve.evaluate(f) for f in frames]
        return [default]*len(frames)

    channels = {key: read(ctrl, f'["{key}"]', 0, ctrl[key])
                for key in ('pupil', 'blink', 'right_blink', 'left_blink')}
    depth = read(target, 'location', 2, target.location.z)
    if np.ptp(depth) < .08:
        raise ValueError('Expected animated focus depth')
    for key, samples in refine(channels, depth, fps).items():
        for frame, value in zip(frames, samples):
            ctrl[key] = float(value)
            ctrl.keyframe_insert(f'["{key}"]', frame=frame)
    scene['motion_polish'] = 'Near response, pupil unrest and partial blink'
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(destination.resolve()))


if __name__ == '__main__':
    build(Path(sys.argv[-1]))
