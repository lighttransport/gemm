"""Bake staggered target motion and anchor the lower neck on a gaze-target rig."""
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def ease(x):
    t = min(1., max(0., x))
    return t*t*t*(10.+t*(-15.+6.*t))


def build(path):
    scene = bpy.context.scene
    target = scene.objects['Gaze Target']
    head = scene.objects['Head pivot']
    skin = scene.objects['skin']
    if path.exists() or target.animation_data:
        raise ValueError('use a fresh target rig and a new file')
    target['fixation'] = 0.
    target.update_tag()
    bpy.context.view_layer.update()
    anchor = bpy.data.objects.new('Neck base', None)
    bpy.context.collection.objects.link(anchor)
    anchor.hide_set(True)
    # Y-up portrait metres. Keep the jaw rigid and distribute the inverse
    # head rotation down the neck until the cut edge is stationary.
    bottom = min(v.co.y for v in skin.data.vertices)
    top = head.location.y-.113
    if bottom >= top-.025:
        raise ValueError('portrait needs a longer neck')
    group = skin.vertex_groups.new(name='Neck anchor')
    for v in skin.data.vertices:
        weight = ease((top-v.co.y)/(.78*(top-bottom)))
        if weight:
            group.add([v.index], weight, 'REPLACE')
    hook = skin.modifiers.new('Neck counterrotation', 'HOOK')
    hook.object = anchor
    hook.matrix_inverse = anchor.matrix_world.inverted()@skin.matrix_world
    hook.vertex_group = group.name
    hook.falloff_type = 'NONE'
    skin.modifiers.move(len(skin.modifiers)-1, 0)
    follow = bpy.data.objects.new('Head aim', None)
    bpy.context.collection.objects.link(follow)
    follow.empty_display_size = .025
    head.constraints[0].target = follow
    target['fixation'] = 1.
    target['head_follow'] = .62
    target.update_tag()
    origin = target.location.copy()
    fps = scene.render.fps/scene.render.fps_base
    scene.frame_end = round(4*fps)
    control = scene.objects['Eye Controls']
    turns = [(.34, (.072, .029, .02)), (1.42, (-.059, -.022, .04)),
             (2.58, (.045, .012, -.09)), (3.32, (0., 0., 0.))]
    for frame in range(1, scene.frame_end+1):
        time = (frame-1)/fps
        for obj, delay, duration in [(target, 0., .15), (follow, .105, .46)]:
            position = origin.copy()
            previous = Vector()
            for start, offset in turns:
                position += (Vector(offset)-previous)*ease((time-start-delay)/duration)
                previous = Vector(offset)
            obj.location = position
            obj.keyframe_insert('location', frame=frame)
        control['blink'] = .95*(ease((time-1.38)/.08)-ease((time-1.49)/.15))
        control.keyframe_insert('["blink"]', frame=frame)
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()))


if __name__ == '__main__':
    build(Path(sys.argv[sys.argv.index('--')+1]))
