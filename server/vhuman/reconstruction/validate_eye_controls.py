"""Run in background Blender with an exported interactive eye scene open."""
import json
from pathlib import Path

import bpy
import numpy as np


def verify_reflections(scene, control, request):
    """Compare live visibility with independent world-space BVH rays."""
    if 'light_yaw' not in control:
        def studio_energy(gain):
            control['light_gain'] = gain
            control.update_tag()
            bpy.context.view_layer.update()
            background = scene.world.node_tree.nodes['Background']
            return np.array([scene.objects[k].data.energy for k in ('key', 'fill', 'rim')]
                            + [background.inputs['Strength'].default_value])

        base = studio_energy(1.)
        assert np.all(base > 0.)
        np.testing.assert_allclose(studio_energy(.25), base*.25)
        np.testing.assert_allclose(studio_energy(1.), base)
        return
    hdri = request['hdri']
    control['light_yaw'] = 23.
    control['light_gain'] = .6
    control.update_tag()
    bpy.context.view_layer.update()
    nodes = scene.world.node_tree.nodes
    mapping = next(n for n in nodes if n.type == 'MAPPING')
    np.testing.assert_allclose(mapping.inputs['Rotation'].default_value[2],
                               np.radians(hdri.get('rotation_deg', 0.)+23.), atol=1e-6)
    np.testing.assert_allclose(nodes['Background'].inputs['Strength'].default_value,
                               hdri.get('strength', 1.)*.6, atol=1e-6)
    if 'Eye occlusion cage' not in scene.objects:
        return
    verify_mirror_rays(scene, 23.)


def verify_mirror_rays(scene, angle):
    """Check the actual shot camera against world-space blocker geometry."""
    from mathutils.bvhtree import BVHTree

    camera = scene.camera.matrix_world.translation
    graph = bpy.context.evaluated_depsgraph_get()
    blockers, receivers = [], []
    for obj in scene.objects:
        strip = obj.name.endswith(('_tearline', '_tearline_upper'))
        if obj.hide_render and obj.name != 'Eye occlusion cage':
            continue
        if obj.name == 'Eye occlusion cage' or '_tearline' in obj.name or '_lid_margin' in obj.name:
            mesh = obj.evaluated_get(graph)
            points = [mesh.matrix_world@v.co for v in mesh.data.vertices]
            blockers.append((strip, BVHTree.FromPolygons(points, [p.vertices[:] for p in mesh.data.polygons])))
        if strip or obj.name in ('eye2_left_shell', 'eye2_right_shell'):
            receivers.append((strip, obj.evaluated_get(graph)))
    assert len(receivers) >= 2
    total = mismatches = 0
    for strip, obj in receivers:
        nodes = obj.data.materials[0].node_tree.nodes
        turn = next(n for n in nodes if n.type == 'VECTOR_ROTATE')
        np.testing.assert_allclose(turn.inputs['Angle'].default_value, np.radians(angle), atol=1e-6)
        attrs = obj.data.attributes['eye_mirror_visibility'].data
        trees = [tree for film, tree in blockers if not (strip and film)]
        errors = 0
        indices = range(0, len(attrs), max(1, len(attrs)//600))
        for index in indices:
            vertex = obj.data.vertices[index]
            point = obj.matrix_world@vertex.co
            normal = (obj.matrix_world.to_3x3()@vertex.normal).normalized()
            incoming = (point-camera).normalized()
            ray = incoming.reflect(normal)
            visible = incoming.dot(normal) < 0 and not any(
                tree.ray_cast(point+ray*.0001, ray, .3)[0] is not None for tree in trees)
            errors += int(visible != bool(attrs[index].value))
        total += len(indices)
        mismatches += errors
        # Grazing rays can round differently after a coordinate change.
        if errors > 1:
            raise ValueError(f'{obj.name} visibility mismatch on {errors}/{len(indices)} samples')

    return total, mismatches


def verify_pupils(control):
    """Check the actual aperture and backing surface with auto-execution disabled."""
    def measure(side):
        graph = bpy.context.evaluated_depsgraph_get()
        sizes = []
        for part in ('iris', 'pupil_cup'):
            obj = bpy.data.objects[f'eye2_{side}_{part}'].evaluated_get(graph)
            axis = np.asarray(obj['eye2_axis'])
            xyz = np.empty(len(obj.data.vertices)*3, np.float32)
            obj.data.vertices.foreach_get('co', xyz)
            r = np.linalg.norm(np.cross(xyz.reshape(-1, 3)-obj['eye_center'], axis), axis=1)
            sizes.append(r.min() if part == 'iris' else r.max())
        if not 0 < sizes[0] < sizes[1]:
            raise ValueError(f'{side} pupil cup does not cover the iris opening')
        return sizes[0]

    def pose(**values):
        for key, value in values.items():
            control[key] = float(value)
        control.update_tag()
        bpy.context.view_layer.update()
        return np.array([measure(side) for side in ('left', 'right')])

    neutral = pose(light_gain=1.)
    bright = pose(light_gain=4.)
    dim = pose(light_gain=.25)
    assert np.all(bright < neutral) and np.all(dim > neutral)
    np.testing.assert_allclose(pose(pupil_auto=0.), neutral, atol=1e-7)
    split = pose(left_pupil=1., right_pupil=-1.)
    assert split[0] > dim[0] and split[1] < bright[1]
    np.testing.assert_allclose(split[1], .55*neutral[1], atol=1e-7)
    np.testing.assert_allclose(pose(left_pupil=0., right_pupil=0., pupil_auto=1., light_gain=1.),
                               neutral, atol=1e-7)
    print('Pupil radii in mm, bright / fitted / dim', 1000*np.stack([bright, neutral, dim]))


def validate():
    folder = Path(bpy.data.filepath).parent
    poses = folder.parent/'poses'
    samples = json.loads((poses/'motion.json').read_text())['poses']
    vertices = np.load(poses/'motion.npz')['vertices']
    with np.load(folder/'scene_assets.npz') as data:
        ids = data['skin_native_ids']
        faces, rest = data['skin_triangles'], data['skin_positions']
    skin = vertices[:, ids]
    hair = np.load(folder/'face_hair.npz')['lash_animation'].reshape(len(samples), -1, 3)
    control = bpy.data.objects['Eye Controls']
    modifiers = bpy.data.objects['skin'].modifiers
    for modifier in modifiers:
        modifier.show_viewport = modifier.name == 'Eyelid strain'
    live = 'Eyelid strain' in modifiers
    if live:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from periocular import upper_lid_stretch
        with np.load(folder/'scene_assets.npz') as data:
            paths = [data[f'{side}_tearline_upper_positions'].reshape(-1, 8, 3).mean(1)
                     for side in ('left', 'right')]

    def verify_strain(mesh, points):
        def attribute(name):
            values = np.empty(len(points), np.float32)
            mesh.attributes[name].data.foreach_get('value', values)
            return values

        def areas(v):
            a, b, c = v[faces].astype(float).transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
            return np.bincount(faces.ravel(), np.repeat(area, 3), minlength=len(v))

        region = attribute('lid_fold_mask') > .01
        assert region.any()
        ratio = areas(points)/np.maximum(areas(rest), 1e-15)
        np.testing.assert_allclose(attribute('lid_area_ratio')[region], ratio[region], atol=2e-5, rtol=1e-5)
        np.testing.assert_allclose(attribute('upper_lid_stretch'),
                                   upper_lid_stretch(rest, points, faces, paths), atol=2e-5)

    def check(left, right, values):
        for name, value in values.items():
            control[name] = float(value)
        control.update_tag()
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        for name, reference in [('skin', skin), ('lash', hair)]:
            obj = bpy.data.objects[name].evaluated_get(graph)
            points = obj.data.attributes['position'].data
            actual = np.empty(len(points)*3, np.float32)
            points.foreach_get('vector', actual)
            if live and name == 'skin':
                verify_strain(obj.data, actual.reshape(-1, 3))
            expected = np.where(reference[0, :, :1] > midpoint, reference[left], reference[right])
            np.testing.assert_allclose(actual.reshape(-1, 3)[:len(expected)], expected, atol=1e-6, rtol=0)
        for side, index in [('left', left), ('right', right)]:
            obj = bpy.data.objects[f'eye2_{side}_shell'].evaluated_get(graph)
            matrix = np.asarray(obj.matrix_world)
            centre = np.asarray(obj['eye_center'])
            np.testing.assert_allclose(matrix[:3, :3]@centre+matrix[:3, 3], centre, atol=1e-7)
            yaw, pitch = np.radians([samples[index]['controls'][k] for k in ('yaw', 'pitch')])
            sy, cy, sp, cp = np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch)
            expected = np.array([[cy, -sy*sp, sy*cp], [0., cp, sp], [-sy, -cy*sp, cy*cp]])
            np.testing.assert_allclose(matrix[:3, :3], basis@expected@basis.T, atol=1e-6)

    midpoint = np.mean([bpy.data.objects[f'eye2_{s}_shell']['eye_center'][0] for s in ('left', 'right')])
    basis = np.asarray(bpy.data.objects['left eye axes'].matrix_world)[:3, :3]
    for i, pose in enumerate(samples):
        check(i, i, pose['controls'])
    check(0, 0, samples[0]['controls'])
    check(8, 0, {'left_'+k: v for k, v in samples[8]['controls'].items()})
    verify_pupils(control)
    request = json.loads((folder/'request.json').read_text())
    verify_reflections(bpy.context.scene, control, request)
    bpy.context.scene.camera.location.x += .1
    check(0, 0, {'left_'+k: 0. for k in samples[0]['controls']})
    verify_reflections(bpy.context.scene, control, request)
    print('Validated both optical pivots, skin and lashes at all grid poses and a unilateral blink.')


if __name__ == '__main__':
    validate()
