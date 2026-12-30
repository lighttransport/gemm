"""Editable orbital correctives and extended fixation sequence."""
import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates
    from .eye_performance import ramp
else:
    from eye_finish import coordinates, set_coordinates
    from eye_performance import ramp


def muscle(p, center):
    x, y, z = ((p-center)*1000).T
    front = np.clip((z-2)/7, 0, 1)
    u = np.exp(-(x/15)**4)*front
    lower = u*np.exp(-((y+8)/3.2)**2)
    upper = u*np.exp(-((y-8)/3.5)**2)
    radial = np.sqrt((x/17)**2+(y/11)**2)
    ring = front*np.exp(-((radial-1)/.34)**2)
    squeeze = np.stack([-.011*x*ring, .28*lower-.17*upper,
                        .15*lower+.075*ring+.12*upper*np.sin(1.7*y)], axis=1)
    slide = np.stack([x*0, .22*upper+.10*lower, .09*upper], axis=1)
    brow = front*np.exp(-(x/21)**4-((y-30)/8)**2)
    wrinkle = np.stack([x*0, .14*brow, .11*brow*np.sin(1.56*y+.006*x*x)], axis=1)
    return [d*.001 for d in (squeeze, slide, wrinkle)]


def corrective(obj, name, base, delta, ctrl, expression, **props):
    key = obj.shape_key_add(name=name, from_mix=False)
    key.slider_min = -1.
    set_coordinates(key.data, base+delta)
    driver = key.driver_add('value').driver
    for alias, prop in props.items():
        var = driver.variables.new()
        var.name = alias
        var.type = 'SINGLE_PROP'
        var.targets[0].id = ctrl
        var.targets[0].data_path = f'["{prop}"]'
    driver.expression = expression
    if not driver.is_simple_expression:
        raise ValueError(expression)


def tail(t, lag=0.):
    gaze = ramp(t, .18, .115)-ramp(t, 1.25, .14)
    blink = ramp(t, 1.19+lag, .09)-ramp(t, 1.31+lag, .18)
    smile = ramp(t, .3, .48)-ramp(t, 1.44, .46)
    return gaze, blink, smile


def extend(scene, ctrl):
    scene.frame_set(96)
    target = scene.objects['Gaze Target']
    origin = np.array(target.location)
    state = {s: ctrl[s+'_film_refresh'] for s in ('left', 'right')}
    initial = {k: ctrl[k] for k in ('soft_smile', 'brow_lift', 'pupil')}
    scene.frame_end = 144
    for frame in range(97, 145):
        t = (frame-96)/24
        gaze, blink, smile = tail(t)
        target.location = origin+gaze*np.array([-.053, .033, -.043])
        target.keyframe_insert('location', frame=frame)
        values = dict(blink=blink, right_blink=tail(t, .012)[1]-blink,
                      brow_lift=.36*smile, soft_smile=.48*smile, pupil=-.028*gaze)
        for k, v in initial.items():
            values[k] += v*(1-ramp(t, 0., .27))
        for side in state:
            state[side] = max(blink+values.get(side+'_blink', 0.), state[side]*np.exp(-1/(.53*24)))
            values[side+'_film_refresh'] = state[side]
        for k, value in values.items():
            ctrl[k] = float(value)
            ctrl.keyframe_insert(f'["{k}"]', frame=frame)


def act(scene):
    ctrl = scene.objects['Eye Controls']
    skin = scene.objects['skin']
    base = coordinates(skin.data.shape_keys.reference_key.data)
    for side, sign in [('left', 1), ('right', -1)]:
        center = np.array(scene.objects['eye2_'+side+'_shell']['eye_center'])
        squeeze, slide, wrinkle = muscle(base, center)
        close = dict(b='blink', d=side+'_blink')
        corrective(skin, side+' orbital compression', base, squeeze, ctrl,
                   'min(1,max(0,b+d)+.35*s)', s='soft_smile', **close)
        corrective(skin, side+' lid slide', base, slide, ctrl,
                   'min(1,max(-1,(p+q)/16))*(1-min(1,max(0,b+d)))',
                   p='pitch', q=side+'_pitch', **close)
        corrective(skin, side+' forehead', base, wrinkle, ctrl,
                   'min(1,max(-1,l+o))', l='brow_lift', o=side+'_brow_offset')
        for name in ('Lash motion', 'Fine lash motion'):
            obj = scene.objects[name]
            hair = coordinates(obj.data.shape_keys.reference_key.data).reshape(-1, 10, 3)
            delta = np.zeros_like(hair)
            tip = np.maximum(0, (np.arange(10)-1)/8)**2
            row = np.where(hair[:, 0, 1] > .003, 1., -1.)
            own = sign*hair[:, 0, 0] > 0
            delta[own, :, 1] = .00042*row[own, None]*tip
            delta[own, :, 2] = .00014*tip
            corrective(obj, side+' lash contact', hair, delta, ctrl,
                       'min(1,max(0,(b+d-.65)/.35))*min(1,max(0,(b+d-.65)/.35))', **close)
        for suffix, amount in [('', .14), ('_upper', .07)]:
            obj = scene.objects[side+'_tearline'+suffix]
            rings = coordinates(obj.data.shape_keys.reference_key.data).reshape(-1, 8, 3)
            u = np.linspace(0., 1., len(rings))[:, None, None]
            delta = (rings-rings.mean(1, keepdims=True))*amount*np.sin(np.pi*u)
            corrective(obj, 'Post blink reservoir', rings, delta, ctrl,
                       'max(0,w-min(1,max(0,b+d)))', w=side+'_film_refresh', **close)
    extend(scene, ctrl)
    scene['P7'] = True


def advance(scene, stage, folder):
    if stage == 'P7':
        act(scene)
    elif stage == 'P8':
        from eye_identity import apply
        apply(scene, folder/'identity.npz')
    elif stage in ('P9', 'P10'):
        scene[stage] = True
    else:
        raise ValueError(stage)
