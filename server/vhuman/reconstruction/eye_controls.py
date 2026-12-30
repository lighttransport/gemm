"""Native Blender drivers for portrait eye rotations and sampled lid motion."""
from itertools import product

import numpy as np


def samples(max_blink):
    if not .5 <= max_blink <= 1.:
        raise ValueError('expected a blink limit between .5 and 1')
    return [dict(yaw=y, pitch=p, blink=b)
            for y, p, b in product((0., -20., 20.), (0., -16., 16.), (0., max_blink/2, max_blink))]


def weight_expression(pose, max_blink):
    """Trilinear basis. Keep expressions within Blender's simple driver subset."""
    factors = []
    for name, lo, hi in axes(max_blink):
        step = (hi-lo)/2
        x = f'min({hi},max({lo},{name}+d{name}))'
        factors.append(f'max(0,1-abs({x}-({pose[name]}))/{step})')
    return '*'.join(factors)


def axes(max_blink):
    return [('yaw', -20., 20.), ('pitch', -16., 16.), ('blink', 0., max_blink)]


def drive(curve, controller, side, names, expression):
    driver = curve.driver
    driver.type = 'SCRIPTED'
    for name in names:
        for variable, prop in ((name, name), ('d'+name, side+'_'+name)):
            target = driver.variables.new()
            target.name = variable
            target.type = 'SINGLE_PROP'
            target.targets[0].id = controller
            target.targets[0].data_path = f'["{prop}"]'
    driver.expression = expression
    if not driver.is_simple_expression:
        raise ValueError('eye rig requires a simple driver expression')


class EyeControls:
    def __init__(self, objects, alignment, track, max_blink):
        import bpy
        from mathutils import Matrix

        self.poses = samples(max_blink)
        if [p.get('controls') for p in track['poses']] != self.poses:
            raise ValueError('expected a complete eye control grid')
        self.max_blink = max_blink

        def empty(name):
            obj = bpy.data.objects.new(name, None)
            bpy.context.collection.objects.link(obj)
            obj.empty_display_size = .008
            return obj

        self.control = control = empty('Eye Controls')
        control.empty_display_type = 'CIRCLE'
        control.empty_display_size = .032
        control.show_in_front = True
        control.lock_location = control.lock_rotation = control.lock_scale = (True,)*3
        for obj in objects.values():
            if obj is not None and obj.hide_render:
                obj.hide_set(True)
        for prefix in ('', 'left_', 'right_'):
            for name, lo, hi in axes(max_blink):
                prop = prefix+name
                control[prop] = 0.
                description = ('Add to '+name if prefix else 'Both eyes') + (
                    ' (closure)' if name == 'blink' else ' (degrees)')
                control.id_properties_ui(prop).update(min=-hi if prefix else lo, max=hi,
                                                       description=description, default=0.)
        centres = []
        for side, joint in [('left', 2), ('right', 3)]:
            parts = [obj for obj in objects.values() if obj is not None and obj.get('eye_joint') == joint]
            if not parts:
                raise ValueError('missing layered eye: '+side)
            centre = np.asarray(parts[0]['eye_center'])
            centres.append(centre)
            # A fixed parent maps the local XYZ rotation to the GNM bind axes.
            bind = empty(side+' eye axes')
            bind.matrix_world = Matrix(alignment.tolist()).to_4x4()
            bind.location = centre
            pivot = empty(side+' eye rotation')
            pivot.parent = bind
            pivot.rotation_mode = 'XYZ'
            for i, name, limit, sign in [(0, 'pitch', 16., -1), (1, 'yaw', 20., 1)]:
                expr = f'{sign}*radians(min({limit},max(-{limit},{name}+d{name})))'
                drive(pivot.driver_add('rotation_euler', i), control, side, [name], expr)
            bpy.context.view_layer.update()
            for obj in parts:
                obj.parent = pivot
                obj.matrix_parent_inverse = pivot.matrix_world.inverted()
            bind.hide_set(True)
            pivot.hide_set(True)
        middle = np.mean(centres, axis=0)
        self.midpoint = middle[0]
        control.location = middle+[0., .065, .045]
        # Open in the portrait's Y-up coordinates, with the control above the eyes.
        for area in bpy.context.screen.areas:
            space = area.spaces.active
            if area.type == 'VIEW_3D':
                space.clip_start = .001
                space.region_3d.view_perspective = 'ORTHO'
                space.region_3d.view_rotation = (1., 0., 0., 0.)
                space.region_3d.view_location = middle+[0., .015, 0.]
                space.region_3d.view_distance = .15
                space.overlay.show_floor = False
                space.overlay.show_relationship_lines = False
                space.shading.color_type = 'MATERIAL'
            elif area.type == 'PROPERTIES':
                space.context = 'OBJECT'
        bpy.ops.object.select_all(action='DESELECT')
        control.select_set(True)
        bpy.context.view_layer.objects.active = control

    def add_keys(self, obj, positions):
        """Split skin and strand samples at the midline for independent winks."""
        neutral = positions[0].reshape(-1, 3)
        if np.array_equal(positions, np.broadcast_to(positions[0], positions.shape)):
            return
        obj.shape_key_add(name='Basis').data.foreach_set('co', neutral.astype(np.float32).ravel())
        left = neutral[:, 0] > self.midpoint
        for side, mask in [('left', left), ('right', ~left)]:
            if not mask.any():
                continue
            for i, pose in enumerate(self.poses[1:], 1):
                points = positions[i].reshape(-1, 3)
                if np.array_equal(points[mask], neutral[mask]):
                    continue
                key = obj.shape_key_add(name=f'{side} {i:02d}', from_mix=False)
                coords = np.where(mask[:, None], points, neutral)
                key.data.foreach_set('co', coords.astype(np.float32).ravel())
                drive(key.driver_add('value'), self.control, side, pose,
                      weight_expression(pose, self.max_blink))


def pupil_drivers(control, objects):
    """Keyable offsets plus a consensual, bounded response to relative light gain."""
    for name, description in [('pupil', 'Both pupils, negative constricts and positive dilates'),
                              ('left_pupil', 'Left pupil offset'), ('right_pupil', 'Right pupil offset'),
                              ('pupil_auto', 'Response to light gain, zero for manual control')]:
        auto = name == 'pupil_auto'
        control[name] = float(auto)
        control.id_properties_ui(name).update(min=0. if auto else -1., max=1.,
                                              default=float(auto), description=description)
    for side in ('left', 'right'):
        for part in ('iris', 'pupil_cup'):
            keys = objects[f'eye2_{side}_{part}'].data.shape_keys.key_blocks
            for name, sign in [('Constrict', -1), ('Dilate', 1)]:
                driver = keys[name].driver_add('value').driver
                driver.type = 'SCRIPTED'
                for variable, prop in [('p', 'pupil'), ('offset', side+'_pupil'),
                                       ('response', 'pupil_auto'), ('gain', 'light_gain')]:
                    var = driver.variables.new()
                    var.name = variable
                    var.type = 'SINGLE_PROP'
                    var.targets[0].id = control
                    var.targets[0].data_path = f'["{prop}"]'
                # A quarter of the travel per exposure stop. At gain one
                # the inferred portrait opening is exactly the basis shape.
                driver.expression = f'min(1,max(0,{sign}*(p+offset-response*0.25*log(max(gain,0.0625))/log(2))))'
                if not driver.is_simple_expression:
                    raise ValueError('pupil driver requires a simple expression')
