"""Incremental finishing on a packed P18 portrait."""
import json
import numpy as np
from eye_finish import coordinates, set_coordinates, poses, surface, multiply_color
from eye_macro import pixels, smooth
from eye_periocular import texture
from eye_progression import corrective


def advance_milestone(scene, folder, stage):
    source = folder.parent/'inputs'
    rows = json.loads((source/'identity.json').read_text())
    ctrl = scene.objects['Eye Controls']
    skin = scene.objects['skin']
    base = coordinates(skin.data.shape_keys.reference_key.data)
    for side, row in rows.items():
        shell = scene.objects['eye2_'+side+'_shell']
        center = np.array(shell['eye_center'])
        axis = np.array(shell['eye2_axis'])
        if stage == 'P19':
            iris = scene.objects['eye2_'+side+'_iris']
            radius = np.linalg.norm(np.cross(coordinates(iris.data.vertices)-center, axis), axis=1)
            u = (radius-radius.min())/np.ptp(radius)
            pigment = 1-.21*np.exp(-(u/.065)**2)-.13*np.exp(-((u-.78)/.11)**2)
            multiply_color(iris, np.repeat(pigment[:, None], 3, axis=1), 'Radial pigment')
            shader = surface(iris)
            shader.inputs['Subsurface Scale'].default_value = .00019
            shader.inputs['Subsurface Weight'].default_value = .13
            layers = next(n for n in shell.active_material.node_tree.nodes if n.label == shell.name+' vascular depths')
            data = pixels(layers.image)
            data[..., :3] = .58*data[..., :3]+.42*smooth(data[..., :3])
            layers.image = texture(data, side+' capillary diffusion')
            for suffix in ('', '_upper'):
                obj = scene.objects[side+'_tearline'+suffix]
                for block in poses(obj):
                    p = coordinates(block).reshape(-1, 8, 3)
                    t = np.linspace(0, 1, len(p))
                    nasal = np.argmin(abs(p[:, :, 0].mean(1)))
                    taper = np.exp(-((t-t[nasal])/.19)**2)*np.sin(np.pi*t)
                    p -= .34*taper[:, None, None]*(p-p.mean(1, keepdims=True))
                    set_coordinates(block, p)
        if stage == 'P20':
            margin = scene.objects[side+'_lid_margin']
            for block in poses(margin):
                p = coordinates(block).reshape(-1, 24, 3)
                scale = .5*(row['rim_scale']-1)*np.sin(np.linspace(0, np.pi, len(p)))**2
                p += scale[:, None, None]*(p-p.mean(1, keepdims=True))
                set_coordinates(block, p)
            corner = scene.objects[side+'_caruncle']
            for block in poses(corner):
                p = coordinates(block)
                p[:, 2] += .00008*np.sin((p[:, 1]-p[:, 1].mean())*2400)
                set_coordinates(block, p)
            x, y, z = ((base-center)*1000).T
            mask = np.clip((z-2)/6, 0, 1)*np.exp(-(x/17)**4)
            bag = mask*np.exp(-((y+10+.012*x*x)/3.6)**2)
            crease = mask*np.exp(-((y-10+.01*x*x)/2.8)**2)
            multiply_color(skin, 1-bag[:, None]*[.024,.064,.054], side+' trough tint')
            delta = np.zeros_like(base)
            delta[:, 2] = .00019*bag+.00012*crease*np.sin(2*y+.025*x*x)
            corrective(skin, side+' lid gathering', base, delta, ctrl,
                       'min(1,.26+.46*s+.44*max(0,b+d))', s='soft_smile', b='blink', d=side+'_blink')
    if stage == 'P19':
        directions = json.loads((source/'reflection.json').read_text())
        glints = [d for d in directions.values() if d]
        if glints and 'Portrait fill' in scene.objects:
            lamp = scene.objects['Portrait fill']
            mean = np.mean(glints, axis=0)
            lamp.location = .84*mean/np.linalg.norm(mean)
            lamp.rotation_euler = (-lamp.location).to_track_quat('-Z', 'Y').to_euler()
            lamp.data.size = float(np.clip(np.std(glints, axis=0).sum(), .13, .32))
            lamp.data.energy = .72
            lamp.visible_glossy = True
        if stage == 'P23' and row.get('joint') and row['supported_arc'] >= .4:
            joint = row['joint']
            radius = np.median(np.linalg.norm(coordinates(shell.data.vertices)-center,axis=1))
            offset = np.asarray(joint['center_m'])-center
            scale = joint['radius_m']/radius
            # Preserve established placement corrections and refuse large
            # adjustments on a previously contact-tested rig.
            if np.linalg.norm(offset) < .0003 and abs(scale-1) < .012:
                for part in ('shell','chamber','iris','pupil_cup'):
                    obj = scene.objects['eye2_'+side+'_'+part]
                    for data in poses(obj):
                        set_coordinates(data, (coordinates(data)-center)*scale+center+offset)
                    obj['eye_center'] = joint['center_m']
                shell['fit_applied'] = True
            else:
                shell['fit_applied'] = False
            shell['iris_confidence'] = float(row['supported_arc'])
        if stage == 'P24':
            ctrl[side+'_fold_gain'] = 1.
            ctrl.id_properties_ui(side+'_fold_gain').update(min=0.,max=1.)
            keys = skin.data.shape_keys
            driver = keys.animation_data.drivers.find(keys.key_blocks[side+' lid gathering'].path_from_id('value')).driver
            var = driver.variables.new()
            var.name = 'gain'
            var.type = 'SINGLE_PROP'
            var.targets[0].id = ctrl
            var.targets[0].data_path = f'["{side}_fold_gain"]'
            driver.expression = 'gain*('+driver.expression+')'
    if stage == 'P21':
        groom(scene, source)
    if stage == 'P22':
        performance(scene)
    scene[stage] = True


def groom(scene, source):
    from eye_groom import evidence, lash_groups
    from eye_dynamics import row_contact
    import bpy
    rng = np.random.default_rng(21)
    for label, hair in [('Lash motion','lash'), ('Fine lash motion','Fine lashes')]:
        obj = scene.objects[label]
        p = coordinates(obj.data.shape_keys.reference_key.data).reshape(-1,10,3)
        groups, upper = lash_groups(p)
        u = np.linspace(0,1,10)[None,:,None]
        row = np.where(upper,1.,-1.)[:,None,None]
        turn = rng.normal(0,.00023,(len(p),1,3))*[1,.56,.29]
        t = np.maximum(0,(9*u-1)/8)
        delta = t*t*turn+.12*t*t*(p[groups]-p)
        delta[:,:,1:2] += .00023*row*np.sin(np.pi*t)
        if hair == 'Fine lashes':
            delta[:,:,1:2] += .00016*row*(1-u)**2
            delta[:,:,2] += .00005
        for data in poses(obj):
            set_coordinates(data, coordinates(data)+delta.reshape(-1,3))
        layer = scene.objects[hair]
        layer.visible_shadow = True
        attr = layer.data.attributes['radius'].data
        radii = np.empty(p.shape[:2], 'f')
        attr.foreach_get('value', radii.ravel())
        radii *= rng.uniform(.86,1.09,(len(p),1))*(1-.22*u[...,0]**3)
        attr.foreach_set('value',radii.ravel())
        hidden = obj.hide_get()
        obj.hide_set(False)
        scene.frame_set(36)
        ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        correction = row_contact(coordinates(ev.data.vertices).reshape(p.shape), upper, radii)
        for sign, side in [(1,'left'),(-1,'right')]:
            corrective(obj, side+' residual lash clearance', p+delta,
                       correction*(sign*p[:,:1,:1]>0), scene.objects['Eye Controls'],
                       'min(1,max(0,6*(b+d-.83)))', b='blink', d=side+'_blink')
        obj.hide_set(hidden)
        scene.frame_set(1)
    brow = scene.objects['Brow undercoat']
    p = coordinates(brow.data.vertices).reshape(-1,6,4,3)
    confidence, co, si = evidence(p[:,0].mean(1), source/'evidence.npz')
    angle = .5*np.arctan2(-si,co)
    tangents = np.column_stack([np.cos(angle),np.sin(angle),np.zeros(len(angle))])
    fly = rng.random(len(p)) < .06
    offset = (.00036*confidence[:,None]*tangents+
              rng.normal(size=(len(p),3))*(.00008+.00029*fly[:,None]))
    change = np.linspace(0,1,6)[None,:,None,None]**2*offset[:,None,None,:]
    for data in poses(brow):
        set_coordinates(data, coordinates(data).reshape(p.shape)+change)
    multiply_color(brow, np.repeat(rng.uniform(.79,1.19,(len(p),1)),24,axis=0)*np.ones(3),
                   'Secondary hair pigment')


def performance(scene):
    from eye_dynamics import gestures, relax
    ctrl = scene.objects['Eye Controls']
    target = scene.objects['Gaze Target']
    scene.frame_set(144)
    origin = np.array(target.location)
    pupil = ctrl['pupil']
    film = {s:ctrl[s+'_film_refresh'] for s in ('left','right')}
    for frame in range(145,361):
        t = (frame-144)/24
        shift, values = gestures(t)
        micro = sum(np.exp(-((t-a)/.057)**2)*v for a,v in
                    [(1.,1.),(2.24,-1.),(3.08,.75),(4.61,-1.),(6.18,.83),(7.3,-.6)])
        shift += .001*np.array([.33*np.sin(4*t)+.91*micro,.24*np.sin(6*t)-.4*micro,0.])
        target.location = origin+shift
        target.keyframe_insert('location', frame=frame)
        pupil = relax(pupil, 1.76*shift[2], 1/24)
        values['pupil'] = pupil
        right = gestures(max(0,t-.009))[1]
        values['right_blink'] = right['blink']+right['right_blink']-values['blink']
        for side in film:
            close = np.clip(values['blink']+values.get(side+'_blink',0.),0,1)
            film[side] = max(close,film[side]*np.exp(-1/(24*(.52+.11*close))))
            values[side+'_film_refresh'] = film[side]
        for name,value in values.items():
            ctrl[name] = float(value)
            ctrl.keyframe_insert(f'["{name}"]',frame=frame)
    scene.frame_set(1)
