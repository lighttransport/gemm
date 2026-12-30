"""Run in Blender after reopening an optical-detail scene with auto-exec disabled."""
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_eye_controls import verify_mirror_rays


def check(scene):
    ctrl = scene.objects['Eye Controls']
    shots = scene.camera
    total = errors = 0
    frames = [1, 25, 36, 40, 73, 96]
    if 'motion_polish' in scene:
        frames[-1:-1] = [82, 87]
    for frame, camera in [(f, shots) for f in frames]+[(96, scene.objects['portrait_camera'])]:
        scene.camera = camera
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        for side in ('left', 'right'):
            wet = ctrl[side+'_film_refresh']
            blink = np.clip(ctrl['blink']+ctrl[side+'_blink'], 0, 1)
            assert 0 <= wet <= 1 and wet >= blink-1e-5
            if frame == 40:
                assert wet > .55 and wet > blink
            if frame == 82:
                assert .25 < blink < .33
            if frame == 87:
                assert blink < .01 and wet > .15
            if 'P5' in scene:
                for suffix, dry, fresh in [('_tearline', .052, .023), ('_tearline_upper', .062, .032),
                                           ('_lid_margin', .105, .059)]:
                    tree = scene.objects[side+suffix].active_material.node_tree
                    slots = tree.nodes['Principled BSDF'].inputs
                    prefix = 'Coat ' if suffix == '_lid_margin' else ''
                    roughness = slots[prefix+'Roughness']
                    assert not roughness.is_linked
                    np.testing.assert_allclose(roughness.default_value,
                                               dry+(fresh-dry)*max(wet, blink), atol=1e-6)
                    np.testing.assert_allclose(slots[prefix+'IOR'].default_value, 1.336)
            mat = scene.objects[f'eye2_{side}_shell'].active_material
            node = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'
                        and n.inputs['Transmission Weight'].default_value > .9)
            np.testing.assert_allclose(node.inputs['Roughness'].default_value,
                                       .015*(1-.45*max(wet, blink)), atol=1e-6)
        count, mismatches = verify_mirror_rays(scene, ctrl['light_yaw'])
        total += count
        errors += mismatches
        print(camera.name, frame, count, mismatches, flush=True)
    scene.camera = shots
    print('Mirror rays', total, 'mismatches', errors)
    if errors or not total:
        raise ValueError('Mirror visibility mismatch or empty probe')


if __name__ == '__main__':
    check(bpy.context.scene)
