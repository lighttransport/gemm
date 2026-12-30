"""P14. Extend the fixation sequence and bake lagged orbital controls."""
import numpy as np

if __package__:
    from .eye_progression import corrective, ramp, coordinates
    from .eye_groom import key_follow
else:
    from eye_progression import corrective, ramp, coordinates
    from eye_groom import key_follow


def gestures(t):
    # Dwell between saccades. Depth drives both vergence and the near response.
    offsets = [[0, 0, 0], [48, 16, -40], [-42, -32, 38], [0, 10, -74],
               [-49, 28, -16], [53, -19, 22], [0, -25, -54], [0, 0, 0]]
    position = np.zeros(3)
    for onset, a, b in zip((.35, 1.45, 2.6, 3.95, 5.25, 6.5, 8.), offsets, offsets[1:]):
        position += ramp(t, onset, .14)*np.subtract(b, a)
    def blink(lag):
        return sum(size*(ramp(t, start+lag, .10)-ramp(t, start+.13+lag, .18))
                   for start, size in [(1.37, 1), (3.4, .49), (5.19, 1), (5.58, .86), (7.91, 1)])
    smile = .55*(ramp(t, 2., .57)-ramp(t, 4.8, .76))
    brow = .42*(ramp(t, .42, .48)-ramp(t, 1.98, .55))+.35*smile
    return .001*position, dict(blink=blink(0), right_blink=blink(.012)-blink(0),
                               brow_lift=brow, soft_smile=smile)


def relax(old, goal, dt):
    return goal+(old-goal)*np.exp(-dt/(.043 if goal > old else .097))


def row_contact(points, upper, radius):
    """Test opposing lash shafts at quarter segments, keeping the roots fixed."""
    t = np.linspace(1, 9, 33)
    k = np.minimum(t.astype(int), 8)
    def sample(data):
        return data[:, k]+(data[:, k+1]-data[:, k])*(t-k)[None, :, None]
    cloud = sample(points)
    width = sample(radius[..., None])[..., 0]
    correction = np.zeros_like(points)
    for i in np.flatnonzero(upper):
        near = (~upper) & (abs(points[:, 0, 0]-points[i, 0, 0]) < .004)
        if not near.any():
            continue
        diff = cloud[i, :, None, None, :]-cloud[near][None, ...]
        limit = width[i, :, None, None]+width[near][None, ...]
        contact = (diff*diff).sum(-1) < limit**2
        if contact.any():
            u, v, w = np.where(contact)
            correction[i, 2:, 1] = .00015
            correction[np.flatnonzero(near)[np.unique(v)], 2:, 1] = -.00015
    correction *= np.linspace(0, 1, 10)[None, :, None]
    return correction


def lashes(scene, ctrl):
    scene.frame_set(36)
    for name, hair in [('Lash motion', 'lash'), ('Fine lash motion', 'Fine lashes')]:
        obj = scene.objects[name]
        hidden = obj.hide_get()
        obj.hide_set(False)
        ev = obj.evaluated_get(__import__('bpy').context.evaluated_depsgraph_get())
        p = coordinates(ev.data.vertices).reshape(-1, 10, 3)
        rest = coordinates(obj.data.shape_keys.reference_key.data).reshape(p.shape)
        widths = np.empty(p.shape[:2], 'f')
        scene.objects[hair].data.attributes['radius'].data.foreach_get('value', widths.ravel())
        adjust = row_contact(p, rest[:, 0, 1] > .003, widths)
        obj['row_contacts'] = int((abs(adjust[:, -1, 1]) > 0).sum())
        for side, sign in [('left', 1), ('right', -1)]:
            change = adjust*(rest[:, :1, :1]*sign > 0)
            corrective(obj, side+' opposing lashes', rest, change, ctrl,
                       'min(1,max(0,5*(b+d-.8)))', b='blink', d=side+'_blink')
        obj.hide_set(hidden)


def build(scene, folder):
    ctrl = scene.objects['Eye Controls']
    target = scene.objects['Gaze Target']
    skin = scene.objects['skin']
    scene.frame_set(144)
    origin = np.array(target.location)
    dt = scene.render.fps_base/scene.render.fps
    sides = ('left', 'right')
    state = {s: ctrl[s+'_film_refresh'] for s in sides}
    pupil = ctrl['pupil']
    scene.frame_end = 360
    for f in range(145, 361):
        shift, values = gestures((f-144)*dt)
        target.location = origin+shift
        target.keyframe_insert('location', frame=f)
        pupil = relax(pupil, 1.54*shift[2], dt)
        values['pupil'] = pupil
        for side in sides:
            close = values['blink']+values.get(side+'_blink', 0.)
            state[side] = max(close, state[side]*np.exp(-dt/.53))
            values[side+'_film_refresh'] = state[side]
        for name, v in values.items():
            ctrl[name] = float(v)
            ctrl.keyframe_insert(f'["{name}"]', frame=f)
    state = dict.fromkeys(sides, 0.)
    base = coordinates(skin.data.shape_keys.reference_key.data)
    anim = ctrl.animation_data
    curves = {curve.data_path: curve for layer in anim.action.layers for strip in layer.strips
              for bag in strip.channelbags if bag.slot == anim.action_slot for curve in bag.fcurves}
    def value(channel, frame):
        curve = curves.get(f'["{channel}"]')
        return curve.evaluate(frame) if curve else ctrl[channel]
    for f in range(1, 361):
        for side in sides:
            close = np.clip(value('blink', f)+value(side+'_blink', f), 0., 1.)
            goal = min(1., close+.4*value('soft_smile', f))
            state[side] = relax(state[side], goal, dt)
            ctrl[side+'_tension'] = float(state[side])
            ctrl.keyframe_insert(f'["{side}_tension"]', frame=f)
    for side in sides:
        center = np.array(scene.objects['eye2_'+side+'_shell']['eye_center'])
        x, y, z = ((base-center)*1000).T
        ring = np.sqrt((x/16)**2+(y/11)**2)
        weight = np.clip((z-1)/6, 0, 1)*np.exp(-((ring-1)/.34)**2)
        # Remove normal motion from the sliding component, then lift very
        # slightly away from the shell to preserve the existing contact gap.
        r = base-center
        n = r/np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-9)
        pull = np.column_stack((-.004*x, -.008*y, x*0))
        slide = pull-n*np.sum(n*pull, axis=1, keepdims=True)
        delta = .001*weight[:, None]*(slide+.061*n)
        corrective(skin, side+' orbicularis return', base, delta, ctrl, 'w', w=side+'_tension')
        down = scene.objects['Vellus']
        if down.data.shape_keys:
            roots = coordinates(down.data.vertices).reshape(-1, 8, 3).mean(1)
            ids = [np.argmin(np.sum((base-root)**2, 1)) for root in roots]
            key_follow(down, side+' orbicularis return', coordinates(down.data.vertices)
                       +np.repeat(delta[ids], 8, axis=0), ctrl, f'["{side}_tension"]')
    lashes(scene, ctrl)
    scene['P14'] = True
