"""Render fitted, unseen and high-resolution reference views in a disposable session."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eye_camera import camera, frame_camera, midpoint, prepare


def render(scene, out, staged, identity, hdr=None):
    out.mkdir(parents=True, exist_ok=True)
    original = scene.camera

    def still(name, width, height, spp):
        path = out/(name+'.png')
        if path.exists():
            return
        prepare(scene, width, height, spp)
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
        print('DONE', name, flush=True)

    scene.frame_set(1)
    target = scene.objects['Gaze Target']
    target['fixation'] = 0.
    target.update_tag()
    cam = camera(scene)
    params = json.loads((staged/'scene.json').read_text())['camera']
    cam.location = params['origin']
    cam.rotation_euler = Matrix(params['rotation']).transposed().to_euler()
    boxes = [v['box'] for v in json.loads(identity.read_text()).values()]
    xy = np.array([np.array(box[:2])+box[2]/2 for box in boxes])
    x, y = xy.mean(0).round().astype(int)
    w = int(2*np.ceil((np.ptp(xy[:, 0])+1.35*max(v[2] for v in boxes))/2))
    h = 2*int(.21*w)
    cam.data.lens = params['focal']*cam.data.sensor_width/w
    cam.data.shift_x = (x-params['cx'])/w
    cam.data.shift_y = (params['cy']-y)/w
    (out/'crop.json').write_text(json.dumps([int(x-w//2), int(y-h//2), w, h]))
    still('source', w, h, 32)
    if hdr is None:
        return
    ctrl = scene.objects['Eye Controls']
    action = ctrl.animation_data.action
    ctrl.animation_data.action = None
    focus = midpoint(scene)+Vector((0, -.003, .013))
    for angle, elev, yaw in [(-78, 16, 127), (80, -12, -112)]:
        frame_camera(cam, focus, angle, .154, elevation=elev)
        ctrl['light_yaw'] = float(yaw)
        ctrl.update_tag()
        for spp in (6, 32):
            still(f'novel_{angle}_{spp}', 640, 400, spp)
    ctrl.animation_data.action = action
    scene.camera = original
    target['fixation'] = 1.
    target.update_tag()
    scene.frame_set(73)
    still('macro_1080', 1920, 1080, 16)
    still('macro_4k', 3840, 2160, 12)
    # A new HDR invalidates the fitted lamp refinement. Use only world lighting
    # for this stress pair, removing the procedural emission contributions.
    image = bpy.data.images.load(str(hdr.resolve()))
    env = [n for n in scene.world.node_tree.nodes if n.type == 'TEX_ENVIRONMENT']
    if not env:
        raise ValueError('Expected a world environment')
    for n in env:
        n.image = image
    for mat in bpy.data.materials:
        if mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == 'EMISSION':
                    socket = node.inputs['Strength']
                    for link in list(socket.links):
                        mat.node_tree.links.remove(link)
                    socket.default_value = 0.
    for spp in (6, 32):
        still(f'heldout_hdr_{spp}', 640, 400, spp)


if __name__ == '__main__':
    render(bpy.context.scene, *map(Path, sys.argv[sys.argv.index('--')+1:]))
