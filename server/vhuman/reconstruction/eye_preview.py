"""Render the four-second portrait action from the same close-up camera at each stage."""
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector


def render(directory):
    directory.mkdir(exist_ok=True, parents=True)
    scene = bpy.context.scene
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 6
    scene.cycles.max_bounces = 6
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_auto_tile = False
    scene.render.use_persistent_data = True
    scene.render.use_compositing = False
    scene.render.resolution_x = 512
    scene.render.resolution_y = 320
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    cam = scene.camera
    cam.data.shift_x = cam.data.shift_y = 0
    center = sum((Vector(scene.objects['eye2_'+s+'_shell']['eye_center'])
                  for s in ('left', 'right')), Vector())*.5
    cam.location = center+Vector((0, -.012, .415))
    cam.rotation_euler = (0, 0, 0)
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.lens = cam.data.sensor_width*.4/.176
    for mod in scene.objects['skin'].modifiers:
        if mod.type == 'SUBSURF':
            mod.render_levels = 1
            mod.use_adaptive_subdivision = False
    for frame in range(1, scene.frame_end+1):
        path = directory/f'{frame:04d}.png'
        if path.exists():
            continue
        start = time.monotonic()
        scene.frame_set(frame)
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
        print('DONE', frame, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
