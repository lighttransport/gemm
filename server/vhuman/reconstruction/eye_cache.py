"""Sample the evaluated Y-up rig into a portable, topology-checked eye cache."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eye_finish import coordinates


def topology(obj, folder):
    mesh = obj.data
    result = {}
    sizes = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('loop_total', sizes)
    ids = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get('vertex_index', ids)
    result.update(counts=sizes, indices=ids)
    if obj.name == 'Follicles' and obj.active_material:
        node = obj.active_material.node_tree.nodes['Principled BSDF']
        result['tint'] = np.asarray(node.inputs['Base Color'].default_value[:3])
    if mesh.uv_layers.active:
        uv = np.empty((len(ids), 2), np.float32)
        mesh.uv_layers.active.data.foreach_get('uv', uv.ravel())
        result['st'] = uv
    if 'eye2_alpha' in mesh.attributes:
        alpha = np.empty(len(mesh.vertices), np.float32)
        mesh.attributes['eye2_alpha'].data.foreach_get('value', alpha)
        result['opacity'] = alpha
    if obj.active_material and obj.active_material.node_tree:
        for node in obj.active_material.node_tree.nodes:
            if node.type != 'TEX_IMAGE' or not node.image:
                continue
            image = node.image
            if any(tag in image.name for tag in ('skin_basecolor.png', 'iris_albedo.png',
                                                 'sclera_albedo.png', 'ear_color.png')):
                dest = folder/(obj.name+'.png')
                if image.packed_file and bytes(image.packed_file.data).startswith(b'\x89PNG'):
                    dest.write_bytes(image.packed_file.data)
                else:
                    image.save(filepath=str(dest))
                break
    return result


def morphs(scene, folder):
    """Isolate evaluated unit changes, with the subdivision and hooks in place."""
    skin = scene.objects['skin']
    keys = skin.data.shape_keys
    selected = ['brow_lift', 'soft_smile', 'left orbital compression', 'right orbital compression',
                'left lid slide', 'right lid slide', 'Frontal compression', 'left lid gathering', 'right lid gathering',
                'left orbicularis return', 'right orbicularis return']
    selected = [n for n in selected if n in keys.key_blocks]
    scene.frame_set(1)
    def points():
        obj = skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return coordinates(obj.data.vertices)@np.asarray(obj.matrix_world.to_3x3()).T
    offsets = {}
    for name in selected:
        key = keys.key_blocks[name]
        driver = keys.animation_data.drivers.find(key.path_from_id('value'))
        if driver is None or driver.mute or key.mute:
            continue
        old = key.value
        driver.mute = True
        try:
            key.value = 0.
            base = points()
            key.value = 1.
            offsets[name] = (points()-base).astype('f')
        finally:
            key.value = old
            driver.mute = False
    if offsets:
        np.savez(folder/'morphs.npz', **offsets)
    return list(offsets)


def extract(scene, folder):
    folder.mkdir(exist_ok=True, parents=True)
    if 'P8' not in scene:
        raise ValueError('Expected identity-calibrated rig')
    stamp = folder/'source.sha256'
    digest = hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
    if stamp.exists() and stamp.read_text() != digest:
        raise ValueError('Cache belongs to another rig')
    resume = stamp.exists()
    stamp.write_text(digest)
    names = ['skin', 'brow', 'Brow undercoat']
    names.extend(n for n in ("Vellus", "Follicles") if n in scene.objects)
    for side in ('left', 'right'):
        names.extend(f'eye2_{side}_{part}' for part in ('shell', 'iris', 'pupil_cup'))
        names.extend(f'{side}_{part}' for part in ('lid_margin', 'caruncle', 'tearline',
                     'tearline_upper', 'tearline_lining', 'tearline_upper_lining'))
    lashes = {'lash': 'Lash motion', 'Fine lashes': 'Fine lash motion'}
    for name in lashes.values():
        scene.objects[name].hide_set(False)
    joints = ['Head pivot', 'left eye rotation', 'right eye rotation']
    for mod in scene.objects['skin'].modifiers:
        mod.show_viewport = mod.type in ('SUBSURF', 'HOOK')
        if mod.type == 'SUBSURF':
            mod.levels = 1
    shapes = morphs(scene, folder) if "P15" in scene else []
    iris_names = [n for n in names if n.endswith('_iris')] if 'P24' in scene else []
    sizes = {}
    for frame in range(1, scene.frame_end+1):
        path = folder/f'{frame:04d}.npz'
        if resume and frame > 1 and path.exists():
            import zipfile
            try:
                with zipfile.ZipFile(path) as archive:
                    if archive.testzip() is None and all(n+'.npy' in archive.namelist() for n in sizes):
                        continue
            except (zipfile.BadZipFile, EOFError):
                pass
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        matrices = np.array([scene.objects[n].matrix_world for n in joints])
        data = dict(joints=matrices, camera=np.array(scene.camera.matrix_world),
                    lens=scene.camera.data.lens, sensor=scene.camera.data.sensor_width)
        if shapes:
            keys = scene.objects['skin'].data.shape_keys.key_blocks
            data['morph_weights'] = np.array([keys[n].value for n in shapes], 'f')
        if iris_names:
            data['iris_weights'] = np.array([scene.objects[n].data.shape_keys.key_blocks[k].value
                                             for n in iris_names for k in ('Constrict','Dilate')], 'f')
            if frame == 1:
                for n in iris_names:
                    ob = scene.objects[n]
                    keys = ob.data.shape_keys.key_blocks
                    rot = np.asarray(ob.matrix_world.to_3x3()).T
                    np.save(folder/(n+'_offsets.npy'), np.stack([
                        (coordinates(keys[k].data)-coordinates(keys[0].data))@rot
                        for k in ('Constrict','Dilate')]).astype('f'))
        for name in names+list(lashes):
            obj = scene.objects[lashes.get(name, name)].evaluated_get(graph)
            mesh = obj.data
            if frame == 1:
                sizes[name] = len(mesh.vertices)
                if name in lashes:
                    radius = scene.objects[name].data.attributes['radius'].data
                    r = np.empty(len(radius), np.float32)
                    radius.foreach_get('value', r)
                    spec = dict(widths=2*r, counts=np.full(len(r)//10, 10, np.int32))
                else:
                    spec = topology(obj, folder)
                np.savez(folder/(name+'.npz'), **spec)
            if len(mesh.vertices) != sizes[name]:
                raise ValueError('Changing topology on '+name)
            matrix = np.array(obj.matrix_world)
            data[name] = (coordinates(mesh.vertices)@matrix[:3, :3].T+matrix[:3, 3]).astype(np.float32)
        tmp = path.with_suffix('.partial.npz')
        np.savez(tmp, **data)
        tmp.replace(path)
        if frame % 12 == 0:
            print('Cached frame', frame, flush=True)
    (folder/'index.json').write_text(json.dumps(dict(sizes=sizes, shapes=shapes, iris_names=iris_names, frames=scene.frame_end,
                                                    fps=scene.render.fps/scene.render.fps_base)))


if __name__ == '__main__':
    extract(bpy.context.scene, Path(sys.argv[-1]))
