"""Check saved Blender portrait motion, including first subdivision and lash tips."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eye_finish import coordinates
from eye_clearance import Relief, Sweep, tube


def polar(points, origin, axis):
    xyz = points-origin
    r = np.linalg.norm(xyz, axis=1)
    return np.arccos(np.clip(xyz@axis/np.maximum(r, 1e-9), -1., 1.)), r


def evaluate(scene, exterior, detailed=False, swept=False):
    skin = scene.objects['skin']
    attr = skin.data.attributes.new('Exterior audit', 'FLOAT', 'POINT')
    attr.data.foreach_set('value', exterior.astype(np.float32))
    layers = {'lash': scene.objects['Lash motion']}
    if 'Fine lash motion' in scene.objects:
        layers['fine_lash'] = scene.objects['Fine lash motion']
    sizes = {}
    if detailed:
        for name, source in [('lash', 'lash'), ('fine_lash', 'Fine lashes')]:
            data = scene.objects[source].data.attributes['radius'].data
            sizes[name] = np.empty(len(data), np.float32)
            data.foreach_get('value', sizes[name])
    for obj in layers.values():
        obj.hide_set(False)
    for mod in skin.modifiers:
        mod.show_viewport = mod.type in ('HOOK', 'SUBSURF')
        if mod.type == 'SUBSURF':
            mod.levels = 1
    ctrl = scene.objects['Eye Controls']
    shells = {}
    for side in ('left', 'right'):
        obj = scene.objects['eye2_'+side+'_shell']
        theta, r = polar(coordinates(obj.data.vertices), np.array(obj['eye_center']),
                         np.array(obj['eye2_axis']))
        order = theta.argsort()
        shells[side] = obj, theta[order], r[order]
    records = []
    previous = {}
    envelopes = {s: Sweep(t, r) for s, (_, t, r) in shells.items()} if swept else {}
    times = list(range(1, scene.frame_end+1))
    if swept:
        times += [i+.5 for i in times[:-1] if 33 <= i <= 42 or 78 <= i <= 88 or 122 <= i <= 134
                  or any(0 <= i-144-t*24 <= 8 for t in (1.37, 3.4, 5.19, 5.58, 7.91))]
    for frame in sorted(times):
        scene.frame_set(int(frame), subframe=frame%1)
        graph = bpy.context.evaluated_depsgraph_get()
        def world(obj):
            ev = obj.evaluated_get(graph)
            matrix = np.array(ev.matrix_world)
            return coordinates(ev.data.vertices)@matrix[:3, :3].T+matrix[:3, 3]
        xyz = world(skin)
        lashes = [(name, world(obj).reshape(-1, 10, 3)[:, 2:].reshape(-1, 3))
                  for name, obj in layers.items()]
        if frame == 1:
            rest = xyz.copy()
            coverage = np.empty(len(xyz), np.float32)
            skin.evaluated_get(graph).data.attributes['Exterior audit'].data.foreach_get('value', coverage)
            outside = coverage > .999
            if not .5 < outside.mean() < 1.:
                raise ValueError('Expected a mixed exterior/interior skin mesh')
            if detailed:
                relief = Relief(skin.evaluated_get(graph).data, outside, skin.active_material.node_tree.nodes)
        clouds = [('skin', xyz[outside], None)]+[(name, cloud, None) for name, cloud in lashes]
        if detailed:
            clouds.append(('relief', relief.points(scene, skin.evaluated_get(graph), xyz), None))
            for name, layer in layers.items():
                clouds.append((name+'_tube', *tube(world(layer), sizes[name])))
        entry = dict(frame=frame, neck_mm=float(abs(xyz[rest[:, 1]<-.214]-rest[rest[:, 1]<-.214]).max()*1000),
                     pupil=ctrl['pupil'], gain=ctrl['light_gain'])
        for side, (obj, angles, radii) in shells.items():
            center = obj.matrix_world@Vector(obj['eye_center'])
            axis = (obj.matrix_world.to_3x3()@Vector(obj['eye2_axis'])).normalized()
            goal = scene.objects['Gaze Target'].location-center
            entry[side+'_miss_mm'] = axis.cross(goal).length*1000
            for name, cloud, widths in clouds:
                head_forward = np.array(scene.objects['Head pivot'].matrix_world.to_3x3())[:, 2]
                front = ((cloud-np.array(center))*head_forward).sum(1)
                mask = (front > 0.) & (abs(cloud[:, 0]-center.x)<.025)
                if swept and name != 'skin':
                    key = side+'_'+name+'_unresolved'
                    # Undo the complete eyeball rotation and express the
                    # optical axis as +Z for the angular shell lookup.
                    rotation = np.array(obj.matrix_world.to_3x3())
                    z = np.array(obj['eye2_axis'])
                    z /= np.linalg.norm(z)
                    x = np.cross([0., 1., 0.], z)
                    x /= np.linalg.norm(x)
                    basis = rotation@np.stack([x, np.cross(z, x), z], axis=1)
                    local = (cloud-np.array(center))@basis
                    entry[key] = 0
                    continuous = name == 'relief' and '--triangles' in sys.argv
                    if continuous:
                        entry[side+'_surface_unresolved'] = 0
                    if key in previous:
                        before, old = previous[key]
                        both = old | mask
                        w = widths[both] if widths is not None else np.zeros(both.sum())
                        entry[key] = envelopes[side].unresolved(before[both], local[both], w)
                        if continuous:
                            tri = relief.tri_indices
                            active = tri[both[tri].any(1)]
                            entry[side+'_surface_unresolved'] = envelopes[side].triangles(
                                before[active], local[active])
                    previous[key] = local, mask
                points = cloud[mask]
                theta, r = polar(points, np.array(center), np.array(axis))
                dist = r-np.interp(theta, angles, radii)
                if widths is not None:
                    dist -= widths[mask]
                entry[side+'_'+name+'_mm'] = float(dist.min()*1000)
                if frame in (1, 18, 36, 73) and name == 'skin':
                    local = (points[dist.argmin()]-np.array(center))@np.array(scene.objects['Head pivot'].matrix_world.to_3x3())
                    print(frame, side, 'closest skin wrt eye mm', local*1000, dist.min()*1000, flush=True)
            entry[side+'_blink'] = ctrl['blink']+ctrl[side+'_blink']
        for name in ('brow_lift', 'soft_smile'):
            for ob in (skin, scene.objects['brow']):
                assert abs(ob.data.shape_keys.key_blocks[name].value-ctrl[name]) < 1e-5
        if 'P4' in scene:
            guide = scene.objects['brow'].data.shape_keys.key_blocks
            fine = scene.objects['Brow undercoat'].data.shape_keys.key_blocks
            error = max(abs(key.value-fine[key.name].value) for key in guide)
            if error > 1e-5 or abs(fine['Full density'].value-ctrl['brow_density']) > 1e-5:
                raise ValueError(f'Brow animation mismatch at frame {frame}')
            entry['brow_driver_error'] = error
        assert np.isfinite(list(entry.values())).all()
        records.append(entry)
    return records


if __name__ == '__main__':
    values = evaluate(bpy.context.scene, np.load(sys.argv[sys.argv.index('--')+2]),
                      detailed='--detailed' in sys.argv, swept='--swept' in sys.argv)
    Path(sys.argv[sys.argv.index('--')+1]).write_text(json.dumps(values, indent=2))
    for k in values[0]:
        a = [v[k] for v in values]
        print(k, min(a), max(a))
        if k.endswith('_unresolved') and max(a):
            raise ValueError(f'Unresolved sweep for {k} at {values[a.index(max(a))]["frame"]}')
        if '--detailed' in sys.argv and k.endswith(('_relief_mm', '_tube_mm', '_skin_mm')) and min(a) <= 0:
            raise ValueError(f'{k} contact at frame {values[a.index(min(a))]["frame"]}')
