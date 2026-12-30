"""Add expressive brow and cheek controls to a GNM head_turn Blender scene."""
import sys
from pathlib import Path

import numpy as np


def landmarks(assets):
    rows = np.loadtxt(Path(__file__).parent/'data/gnm_landmarks68.txt')
    lookup = {k: j for j, k in enumerate(assets['skin_native_ids'].ravel())}
    rows = rows[[21, 20, 19, 18, 17, 22, 23, 24, 25, 26, 48, 54]]
    ids = np.array([[lookup[k] for k in row[::2]] for row in rows])
    return (assets['skin_positions'][ids]*rows[:, 1::2, None]).sum(1)


def fields(points, anchors):
    """Shared local-space displacements in metres, gated away from lid margins."""
    x, y, z = points.T
    raise_delta = np.zeros_like(points)
    smile = np.zeros_like(points)
    for side, arc, corner in zip((-1, 1), anchors[:10].reshape(2, 5, 3), anchors[10:]):
        def falloff(center, widths):
            return np.exp(-np.square((points-center)/widths).sum(1))

        brow = falloff(arc[2], (.031, .019, .030))*np.clip((y-.010)/.009, 0, 1)
        raise_delta[:, 1] += .0024*brow
        raise_delta[:, 0] += side*.00055*brow
        cheek = falloff(arc[2]+[side*.008, -.054, -.005], (.022, .018, .026))
        cheek *= np.clip((-.009-y)/.012, 0, 1)
        lip = falloff(corner, (.014, .012, .020))
        smile[:, 0] += side*.0011*lip
        smile[:, 1] += .002*lip+.0012*cheek
        smile[:, 2] += .0007*cheek
    return {'brow_lift': raise_delta, 'soft_smile': smile}


def groom(skin, anchors):
    import bpy
    from mathutils.bvhtree import BVHTree

    surface = BVHTree.FromPolygons([v.co for v in skin.data.vertices],
                                   [p.vertices[:] for p in skin.data.polygons])
    rng = np.random.default_rng(23)
    vertices, faces = [], []
    for side, arc in zip((-1, 1), anchors[:10].reshape(2, 5, 3)):
        # Flatten the medial end and taper the lateral tail.
        arc = arc.copy()
        arc[0, 1] += .004
        curve = np.polynomial.Polynomial.fit(side*arc[:, 0], arc[:, 1], 3)
        for t in rng.uniform(.015, .91, 295):
            start = side*((1-t)*arc[0, 0]+t*arc[-1, 0])
            offset = rng.normal(0, .00195)*(1-.46*t)
            length = rng.uniform(.003, .006)
            rise = (.0046*np.exp(-4*t)-offset*.34+rng.normal(0, .00055))
            strand = []
            for u in np.linspace(0, 1, 6):
                x = start+length*u*(.55+t*.55)
                y = curve(x)+offset+rise*u*(1.5-.5*u)
                hit = surface.ray_cast((side*x, y, .15), (0, 0, -1))[0]
                if hit is None:
                    break
                strand.append(np.array(hit)+[0, 0, .00012+.00045*u*(2-u)])
            if len(strand) != 6:
                continue
            width = rng.uniform(.000040, .000078)*min(1., .55+5*t, 1.62-t)
            for j, (p, tangent) in enumerate(zip(strand, np.gradient(strand, axis=0))):
                normal = np.array([-tangent[1], tangent[0], 0])
                normal /= np.linalg.norm(normal)
                radius = width*(1-.92*j/5)
                base = len(vertices)
                for k in range(4):
                    angle = k*np.pi/2
                    vertices.append(p+radius*(normal*np.cos(angle)+[0, 0, np.sin(angle)]))
                    if j:
                        a, b = base+k, base+(k+1)%4
                        faces.append((a-4, b-4, b, a))
    mesh = bpy.data.meshes.new('Brow fibers')
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new('brow', mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = skin.parent
    obj.matrix_parent_inverse = skin.matrix_parent_inverse.copy()
    obj.matrix_basis = skin.matrix_basis.copy()
    mat = bpy.data.materials.new('Brown brow fibers')
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (.035, .015, .009, 1)
    shader.inputs['Roughness'].default_value = .58
    mesh.materials.append(mat)
    obj.shape_key_add(name='Basis', from_mix=False)
    return obj


def curl_lashes(paths, upper, variation):
    """Rotate distal segments in the local YZ plane, keeping lengths and roots."""
    segments = np.diff(paths, axis=1)
    u = np.linspace(0, 1, segments.shape[1])
    angle = np.where(upper, .41, -.13)[:, None]*variation[:, None]*u
    y, z = segments[:, :, 1:].copy().transpose(2, 0, 1)
    segments[:, :, 1] = y*np.cos(angle)+z*np.sin(angle)
    segments[:, :, 2] = z*np.cos(angle)-y*np.sin(angle)
    result = paths.copy()
    result[:, 1:] = paths[:, :1]+segments.cumsum(axis=1)
    return result


def refine_lashes(scene):
    lash = scene.objects['lash'].data
    keys = scene.objects['Lash motion'].data.shape_keys.key_blocks
    points = np.empty((len(lash.curves), 10, 3), np.float32)
    keys[0].data.foreach_get('co', points.ravel())
    upper = points[:, 0, 1] > .003
    variation = np.random.default_rng(24).uniform(.7, 1.25, len(upper))
    for key in keys:
        key.data.foreach_get('co', points.ravel())
        key.data.foreach_set('co', curl_lashes(points, upper, variation).ravel())
    radii = lash.attributes['radius'].data
    values = np.empty(points.shape[:2], np.float32)
    radii.foreach_get('value', values.ravel())
    values *= np.where(upper, 1.85, 1.35)[:, None]*variation[:, None]**.4
    radii.foreach_set('value', values.ravel())


def drive_creases(scene, control):
    # Region order matches the skin_detail maps in cycles_scene.
    for regions, expression in [
            ((0,), '.65*max(lift,0)'),
            ((1,), 'max(-lift,0)'),
            ((2, 3), '.28*blink+.32*smile'),
            ((4, 5), '.15*blink+.55*smile'),
            ((7, 8), '.25*smile')]:
        for index in regions:
            prop = f'wrinkle_{index}'
            if prop not in scene:
                raise ValueError('Expected the portrait skin detail rig')
            driver = scene.driver_add(f'["{prop}"]').driver
            for alias, name in [('lift', 'brow_lift'), ('blink', 'blink'),
                                ('smile', 'soft_smile')]:
                if alias in expression:
                    var = driver.variables.new()
                    var.name = alias
                    var.type = 'SINGLE_PROP'
                    var.targets[0].id = control
                    var.targets[0].data_path = f'["{name}"]'
            driver.expression = expression


def build(source, output):
    import bpy

    scene = bpy.context.scene
    scene.frame_set(1)
    skin, control = scene.objects['skin'], scene.objects['Eye Controls']
    if 'brow' in scene.objects or 'brow_lift' in control:
        raise ValueError('Expected a fresh head turn without reconstructed brows')
    with np.load(source) as assets:
        anchors = landmarks(assets)
        if len(skin.data.vertices) != len(assets['skin_positions']):
            raise ValueError('Use the scene assets matching the head rig')
    brow = groom(skin, anchors)
    refine_lashes(scene)
    for name, minimum in [('brow_lift', -.5), ('soft_smile', 0.)]:
        control[name] = 0.
        control.id_properties_ui(name).update(min=minimum, max=1.)
    drive_creases(scene, control)
    for obj in (skin, brow):
        points = np.array([v.co[:] for v in obj.data.shape_keys.reference_key.data])
        for name, delta in fields(points, anchors).items():
            key = obj.shape_key_add(name=name, from_mix=False)
            key.slider_min = -.5 if name == 'brow_lift' else 0.
            key.data.foreach_set('co', (points+delta).astype(np.float32).ravel())
            driver = key.driver_add('value').driver
            driver.type = 'AVERAGE'
            var = driver.variables.new()
            var.type = 'SINGLE_PROP'
            var.targets[0].id = control
            var.targets[0].data_path = f'["{name}"]'
    for seconds, lift, smile in [(0, 0, 0), (.32, 0, 0), (.68, .9, 0), (1.23, .35, 0),
                                 (1.48, -.32, 0), (2.32, -.18, 0), (2.93, .45, .8),
                                 (3.35, .22, .9), (3.95, 0, 0)]:
        frame = min(scene.frame_end, 1+round(seconds*scene.render.fps/scene.render.fps_base))
        for name, value in [('brow_lift', lift), ('soft_smile', smile)]:
            control[name] = float(value)
            control.keyframe_insert(f'["{name}"]', frame=frame)
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()))


if __name__ == '__main__':
    build(*map(Path, sys.argv[sys.argv.index('--')+1:]))
