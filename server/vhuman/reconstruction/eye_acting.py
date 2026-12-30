"""P1 pass on a P0 portrait scene. No frame handlers or external driver scripts."""
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eye_groom
import eye_motion_detail
import eye_skin_detail


def build(output):
    scene = bpy.context.scene
    if output.exists() or 'P0' not in scene or 'P1' in scene:
        raise ValueError('Use the P0 scene and a fresh destination')
    scene.frame_set(1)
    eye_groom.groom(scene, output.parent/'evidence.npz')
    eye_groom.lashes(scene)
    eye_skin_detail.detail(scene)
    eye_motion_detail.apply(scene)
    scene['P1'] = True
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()))


if __name__ == '__main__':
    build(Path(sys.argv[sys.argv.index('--')+1]))
