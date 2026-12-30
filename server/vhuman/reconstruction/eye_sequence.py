"""Build the complete native portrait rig in one Blender invocation."""
import json
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cycles_scene
import eye_acting
import eye_expression
import eye_finish
import eye_target
import head_turn


def build(request, output):
    config = json.loads(request.read_text())
    if not config.get('interactive_eyes') or not config.get('scene_only'):
        raise ValueError('Stage the interactive eye rig first')
    if not (output/'P1/evidence.npz').exists():
        raise FileNotFoundError('Run eye_evidence for the staged scene')
    output.mkdir(exist_ok=True, parents=True)
    (output/'P0').mkdir(exist_ok=True)
    assets = request.parent/'scene_assets.npz'
    if any(output.glob('**/final.blend')):
        raise ValueError('Use a fresh sequence folder')
    cycles_scene.run(config)
    eye_target.build(output/'target.blend')
    head_turn.build(output/'turn.blend')
    eye_expression.build(assets, output/'expression.blend')
    eye_finish.build('P0', output/'P0/final.blend', assets)
    eye_acting.build(output/'P1/final.blend')
    print('Maximum closure', bpy.context.scene.objects['Eye Controls'].id_properties_ui('blink').as_dict()['max'])


if __name__ == '__main__':
    build(*map(Path, sys.argv[sys.argv.index('--')+1:]))
