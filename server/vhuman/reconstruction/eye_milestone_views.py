"""Matched review renders in a disposable CPU-only Blender session."""
import sys
from pathlib import Path
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eye_camera import camera, frame_camera, midpoint, prepare
from eye_reference_views import render


def views(scene, root, staged, identity, mode):
    out = root/'review'
    out.mkdir(exist_ok=True, parents=True)
    def still(path):
        if path.exists() and path.read_bytes().endswith(b'IEND\xaeB`\x82'):
            return
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
    if mode == 'stress':
        folder = root/'stress/raw'
        folder.mkdir(exist_ok=True, parents=True)
        prepare(scene, 1920, 1080, 3)
        for i in range(72):
            scene.frame_set(241+i)
            still(folder/f'{i+1:04d}.png')
        return
    scene.frame_set(73)
    if mode == '4k':
        prepare(scene, 3840, 2160, 8)
        still(root/'macro_4k.png')
        return
    prepare(scene, 1280, 800, 24)
    still(out/'macro.png')
    render(scene, out, staged, identity)
    cam = camera(scene)
    ctrl = scene.objects['Eye Controls']
    ctrl.animation_data.action = None
    for angle in (-55,55):
        frame_camera(cam, midpoint(scene)+Vector((0,-.003,.013)), angle,.151)
        ctrl['light_yaw'] = float(-angle*2)
        ctrl.update_tag()
        prepare(scene, 640,400,8)
        still(out/f'angle_{angle}.png')


if __name__ == '__main__':
    folder, staged, identity, mode = sys.argv[-4:]
    views(bpy.context.scene, Path(folder), Path(staged), Path(identity), mode)
