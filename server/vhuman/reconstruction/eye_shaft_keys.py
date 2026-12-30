"""Add isolated opposing-shaft correctives to a saved performance."""
from pathlib import Path
import sys
import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from eye_finish import coordinates, set_coordinates


def apply(scene, path):
    with np.load(path) as data:
        for tag in data.files:
            name, number = tag.rsplit('_',1)
            obj = scene.objects['Lash motion' if name == 'lash' else 'Fine lash motion']
            base = coordinates(obj.data.shape_keys.reference_key.data)
            key = obj.shape_key_add(name='Blink clearance '+number, from_mix=False)
            set_coordinates(key.data,base+data[tag].reshape(-1,3))
            for dt, value in [(-1,0.),(0,1.),(1,0.)]:
                key.value = value
                key.keyframe_insert('value',frame=int(number)+dt)
    scene['shaft_clearance'] = True
    scene.frame_set(1)


if __name__ == '__main__':
    src, out = map(Path,sys.argv[-2:])
    if out.exists():
        raise FileExistsError(out)
    apply(bpy.context.scene,src)
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))
