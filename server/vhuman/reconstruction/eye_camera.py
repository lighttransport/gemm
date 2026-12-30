"""Pack an editable review scene with a keyed portrait and close-up camera."""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def frame_camera(cam, point, angle, width, distance=.42, elevation=0.):
    az = math.radians(angle)
    el = math.radians(elevation)
    offset = Vector((math.sin(az)*math.cos(el), math.sin(el), math.cos(az)*math.cos(el)))
    cam.location = point+offset*distance
    cam.rotation_euler = (-el, az, 0.)  # Portrait space is Y-up.
    cam.data.lens = cam.data.sensor_width*distance/width


def camera(scene):
    data = bpy.data.cameras.new('Eye review')
    cam = bpy.data.objects.new('Eye review', data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    data.sensor_fit = 'HORIZONTAL'
    data.clip_start = .005
    return cam


def prepare(scene, width, height, samples):
    render = scene.render
    scene.cycles.device = 'CPU'
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 7
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_auto_tile = False
    scene.cycles.use_denoising = True
    scene.cycles.use_animated_seed = False
    render.use_persistent_data = True
    render.use_compositing = False
    render.resolution_x, render.resolution_y = width, height
    render.resolution_percentage = 100
    render.image_settings.file_format = 'PNG'
    render.image_settings.color_mode = 'RGB'
    for mod in scene.objects['skin'].modifiers:
        if mod.type == 'SUBSURF':
            mod.render_levels = 1
            mod.use_adaptive_subdivision = False


def midpoint(scene):
    return sum((Vector(scene.objects[f'eye2_{s}_shell']['eye_center'])
                for s in ('left', 'right')), Vector())*.5


def plan(scene):
    cam = camera(scene)
    center = midpoint(scene)
    # Three shots. Preserve the original camera for photo-space comparisons.
    for start, name in [(1, 'Portrait'), (25, 'Blink'), (57, 'Left iris')]:
        scene.timeline_markers.new(name, frame=start)
    for i in range(1, scene.frame_end+1):
        if i >= 57:
            scene.frame_set(i)
        if i < 25:
            t = (i-1)/23
            frame_camera(cam, center+Vector((0, -.045, .015)), -12+13*t, .44-.056*t, .71)
        elif i < 57:
            t = (i-25)/31
            frame_camera(cam, center+Vector((0, -.003, .015)), 9-20*t, .16-.015*t)
        else:
            t = (i-57)/max(scene.frame_end-57, 1)
            eye = scene.objects['eye2_left_shell']
            point = eye.matrix_world@Vector(eye['eye_center'])
            frame_camera(cam, point+Vector((0, .002, .014)), -12+39*t, .068, .27, 2.)
        for prop in ('location', 'rotation_euler'):
            cam.keyframe_insert(prop, frame=i)
        cam.data.keyframe_insert('lens', frame=i)
    scene.frame_set(1)


def macro_light(scene):
    """Small rectangular softbox for the moving macro camera only."""
    data = bpy.data.lights.new('Macro softbox', 'AREA')
    light = bpy.data.objects.new('Macro softbox', data)
    scene.collection.objects.link(light)
    data.shape = 'RECTANGLE'
    data.size = .11
    data.size_y = .074
    center = midpoint(scene)
    light.location = center+Vector((-.095, .096, .44))
    light.rotation_euler = (center-light.location).to_track_quat('-Z', 'Y').to_euler()
    for frame, power in [(1, 0.), (56, 0.), (57, .65), (96, .65)]:
        data.energy = power
        data.keyframe_insert('energy', frame=frame)
    scene.frame_set(1)


def pack(scene, path):
    if 'P1' not in scene or path.exists():
        raise ValueError('Expected the P1 rig and a fresh destination')
    plan(scene)
    macro_light(scene)
    prepare(scene, 576, 360, 8)
    scene['P2'] = True
    scene.render.filepath = '//render/'
    bpy.ops.file.pack_all()
    missing = [im.name for im in bpy.data.images if im.users and im.source == 'FILE'
               and not im.packed_file and im.filepath]
    if missing:
        raise RuntimeError(f'Unpacked files: {missing}')
    bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()))


def review(scene, folder):
    folder.mkdir(exist_ok=True, parents=True)
    prepare(scene, 480, 300, 8)
    cam = camera(scene)
    center = midpoint(scene)
    scene.frame_set(1)
    ctrl = scene.objects['Eye Controls']
    def still(name):
        path = folder/(name+'.png')
        if not path.exists():
            scene.render.filepath = str(path.resolve())
            bpy.ops.render.render(write_still=True)
    for angle in [0, -15, 15, -30, 30, -45, 45, -90, 90]:
        frame_camera(cam, center+Vector((0, -.004, .014)), angle, .188)
        still('angle_'+str(angle))
    # Hold the expression fixed as the fitted environment turns.
    ctrl.animation_data.action = None
    frame_camera(cam, center+Vector((0, -.004, .014)), 0, .188)
    for angle in (-90, 90, 180):
        ctrl['light_yaw'] = float(angle)
        ctrl.update_tag()
        bpy.context.view_layer.update()
        still('light_'+str(angle))


def movie(scene, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for i in range(1, scene.frame_end+1):
        path = folder/f'{i:04d}.png'
        if not path.exists():
            scene.frame_set(i)
            scene.render.filepath = str(path.resolve())
            bpy.ops.render.render(write_still=True)
            print('DONE', i, flush=True)


if __name__ == '__main__':
    action, output = sys.argv[sys.argv.index('--')+1:]
    {'pack': pack, 'review': review, 'movie': movie}[action](bpy.context.scene, Path(output))
