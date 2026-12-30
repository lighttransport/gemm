"""One Blender session from staged portrait or checkpoint to an editable P10 file."""
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))


def build(out, track):
    destination = out/'portrait.blend'
    if destination.exists():
        raise FileExistsError(destination)
    scene = bpy.context.scene
    work = out/'work'
    if 'P9' not in scene:
        if 'P5' not in scene:
            import eye_sequence
            import eye_calibrate
            import eye_camera
            import eye_periocular
            import eye_optical_detail
            import eye_motion_polish
            import eye_portrait_detail
            import eye_waterline
            if 'P3' not in scene:
                eye_sequence.build(work/'scene/request.json', work)
                scene = bpy.context.scene
                if not (work/'audit/default_hdri').exists():
                    eye_calibrate.calibrate(scene, work, work/'scene', work/'audit', 'portrait')
                else:
                    scene['default_hdri'] = True
                eye_camera.pack(scene, work/'P2.blend')
                eye_periocular.build(work/'P3.blend')
            eye_optical_detail.build(work/'tissue.npz', work/'optics.blend')
            eye_motion_polish.build(work/'motion.blend')
            eye_portrait_detail.build(work/'P4.blend')
            eye_waterline.build(work/'P5.blend')
        from eye_progression import act
        from eye_identity import apply
        from eye_macro import macro
        macro(scene)
        act(scene)
        scene.frame_set(1)
        apply(scene, work/'identity.npz')
        scene['P9'] = True
    if track:
        from eye_take import apply_take
        apply_take(scene, Path(track), scene.frame_end)
        scene['retargeted'] = True
    scene['P10'] = True
    scene.frame_set(1)
    scene.render.filepath = '//raw/'
    bpy.ops.wm.save_as_mainfile(filepath=str(destination.resolve()))


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--')+1:]
    build(Path(args[0]), args[1] if len(args) > 1 else None)
