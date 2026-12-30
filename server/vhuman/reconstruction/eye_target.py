"""Add a movable world-space target to a fresh interactive portrait rig."""
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def empty(name, position, size):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.location = position
    obj.empty_display_size = size
    return obj


def aim_driver(control, prop, marker, target, expression):
    driver = control.driver_add(f'["{prop}"]').driver
    for name in 'xyz':
        var = driver.variables.new()
        var.name = name
        var.type = 'TRANSFORMS'
        source = var.targets[0]
        source.id = marker
        source.transform_type = 'LOC_'+name.upper()
        source.transform_space = 'LOCAL_SPACE'
    var = driver.variables.new()
    var.name = 'weight'
    var.targets[0].id = target
    var.targets[0].data_path = '["fixation"]'
    driver.expression = 'weight*degrees('+expression+')'
    if not driver.is_simple_expression:
        raise ValueError('unsupported gaze driver')


def build(out):
    scene = bpy.context.scene
    control = scene.objects['Eye Controls']
    if out.exists() or control.animation_data or 'Gaze Target' in scene.objects:
        raise ValueError('use a fresh eye rig and new output file')
    shells = {side: scene.objects[f'eye2_{side}_shell'] for side in ('left', 'right')}
    middle = sum((Vector(o['eye_center']) for o in shells.values()), Vector())*.5
    head = empty('Head pivot', middle+Vector((0., 0., -.06)), .015)
    target = empty('Gaze Target', middle+Vector((0., -.035, .45)), .025)
    target.empty_display_type = 'SPHERE'
    target.show_in_front = True
    for key, value in [('fixation', 1.), ('head_follow', .4)]:
        target[key] = value
        target.id_properties_ui(key).update(min=0., max=1., default=value)
    bpy.context.view_layer.update()
    for obj in list(scene.objects):
        if obj.parent or obj in (head, target) or obj.type in ('LIGHT', 'CAMERA'):
            continue
        obj.parent = head
        obj.matrix_parent_inverse = head.matrix_world.inverted()
    track = head.constraints.new('DAMPED_TRACK')
    track.target = target
    track.track_axis = 'TRACK_Z'
    driver = track.driver_add('influence').driver
    for name in ('fixation', 'head_follow'):
        var = driver.variables.new()
        var.name = name
        var.targets[0].id = target
        var.targets[0].data_path = f'["{name}"]'
    driver.expression = 'fixation*head_follow'
    for side, shell in shells.items():
        # Read the world target in each moving joint's unrotated bind axes.
        bind = scene.objects[side+' eye axes']
        marker = empty(side+' local fixation', Vector(), .001)
        marker.parent = bind
        marker.constraints.new('COPY_LOCATION').target = target
        marker.hide_set(True)
        axis = bind.matrix_basis.to_3x3().inverted()@Vector(shell['eye2_axis'])
        axis.normalize()
        # Rx(-pitch) preserves X. Account for that residual when solving yaw.
        x, y, z = axis
        length = 'sqrt(max(1e-12,x*x+y*y+z*z))'
        pitch = f'asin(min(1,max(-1,y/({length}*{(y*y+z*z)**.5}))))-atan2({y},{z})'
        yaw = f'atan2(x,z)-asin(min(1,max(-1,{x}*{length}/sqrt(max(1e-12,x*x+z*z)))))'
        aim_driver(control, side+'_pitch', marker, target, pitch)
        aim_driver(control, side+'_yaw', marker, target, yaw)
    bpy.ops.object.select_all(action='DESELECT')
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))


if __name__ == '__main__':
    build(Path(sys.argv[sys.argv.index('--')+1]))
