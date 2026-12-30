"""Editable fixation motion for a four-second head_turn rig."""
import math

import numpy as np

if __package__:
    from .eye_performance import adapt, ramp
else:
    from eye_performance import adapt, ramp


def motion(origin, fps, count, blink_limit=.95):
    times = np.arange(count)/fps
    gains = [1+.45*(ramp(t, .5, .23)-ramp(t, 1.48, .28))
             -.32*(ramp(t, 2.1, .26)-ramp(t, 3.05, .28)) for t in times]
    # Match the original head aim offsets. Add a small corrective saccade and
    # slow accommodation in depth, without changing the eye rotation limits.
    goals = [(.34, (.072, .029, .02)), (1.42, (-.059, -.022, .04)),
             (2.58, (.045, .012, -.09)), (3.32, (0., 0., 0.))]
    for t, gain, pupil in zip(times, gains, adapt(gains, fps)):
        target = np.array(origin, float)
        prev = np.zeros(3)
        for start, goal in goals:
            d = np.asarray(goal)-prev
            duration = .062+.32*np.linalg.norm(d[:2])
            shift = 1.025*ramp(t, start, duration)-.025*ramp(t, start+duration, .09)
            target[:2] += shift*d[:2]
            target[2] += ramp(t, start, .23)*d[2]
            prev = np.asarray(goal)
        fade = ramp(t, 0., .22)-ramp(t, 3.55, .35)
        target[:2] += fade*.00038*np.array([math.sin(t*8), math.sin(t*6)])
        for start, direction in [(.84, 1), (1.97, -1), (2.99, 1)]:
            target[:2] += direction*np.array([.0014, -.0006])*(
                ramp(t, start, .045)-ramp(t, start+.12, .15))
        def closure(delay):
            return blink_limit*(ramp(t, 1.367+delay, .082)-ramp(t, 1.489+delay, .163))
        blink = closure(0.)
        yield target, dict(blink=blink, right_blink=closure(.012)-blink,
                           pupil=pupil, light_gain=gain, light_yaw=12*math.sin(t*2)*fade,
                           left_brow_offset=.16*(ramp(t, .36, .29)-ramp(t, 1., .28)),
                           right_brow_offset=-.13*(ramp(t, 1.41, .19)-ramp(t, 2.25, .36)))


def apply(scene):
    target, ctrl = scene.objects['Gaze Target'], scene.objects['Eye Controls']
    origin = tuple(target.location)
    fps = scene.render.fps/scene.render.fps_base
    ctrl['pupil_auto'] = 0.
    if abs(scene.frame_end/fps-4.) > .001:
        raise ValueError('Expected the four-second head turn')
    limit = ctrl.id_properties_ui("blink").as_dict()["max"]
    for frame, (position, values) in enumerate(motion(origin, fps, scene.frame_end, limit), 1):
        target.location = position
        target.keyframe_insert('location', frame=frame)
        for prop, value in values.items():
            ctrl[prop] = float(value)
            ctrl.keyframe_insert(f'["{prop}"]', frame=frame)
