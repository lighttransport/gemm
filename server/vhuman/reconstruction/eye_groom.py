"""Condition the fallback brow groom on the source and bind roots to the skin."""
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates, surface, multiply_color
else:
    from eye_finish import coordinates, set_coordinates, surface, multiply_color


def evidence(roots, archive):
    with np.load(archive) as data:
        cam = json.loads(str(data['camera']))
        regions = data['regions']
    p = (roots-cam['origin'])@np.asarray(cam['rotation']).T
    x = (cam['focal']*p[:, 0]-cam.get('skew', 0)*p[:, 1])/(-p[:, 2])+cam['cx']
    y = (cam.get('focal_y') or cam['focal'])*p[:, 1]/p[:, 2]+cam['cy']
    result = np.zeros((len(p), 3))
    for xx, yy, *channels in regions:
        i = np.rint((x-xx.min())/np.ptp(xx)*(xx.shape[1]-1)).astype(int)
        j = np.rint((y-yy.min())/np.ptp(yy)*(yy.shape[0]-1)).astype(int)
        inside = (i >= 0) & (i < xx.shape[1]) & (j >= 0) & (j < yy.shape[0])
        result[inside] = np.stack(channels)[:, j[inside], i[inside]].T
    return result.T


def root_binding(skin, roots):
    from mathutils.bvhtree import BVHTree
    xyz = coordinates(skin.data.vertices)
    triangles = np.array([t.vertices[:] for t in skin.data.loop_triangles])
    tree = BVHTree.FromPolygons(xyz.tolist(), triangles.tolist(), all_triangles=True)
    hits = [tree.find_nearest(root) for root in roots]
    ids = triangles[[hit[2] for hit in hits]]
    closest = np.array([hit[0][:] for hit in hits])
    a, b, c = xyz[ids].transpose(1, 0, 2)
    uv = (np.linalg.pinv(np.stack([b-a, c-a], axis=2))@(closest-a)[..., None])[..., 0]
    weights = np.column_stack([1-uv.sum(axis=1), uv])
    if np.max(np.linalg.norm(closest-roots, axis=1)) > .002:
        raise ValueError('Groom off surface')
    return ids, weights


def key_follow(obj, name, xyz, source, path, minimum=0.):
    keys = obj.data.shape_keys.key_blocks
    key = keys.get(name) or obj.shape_key_add(name=name, from_mix=False)
    key.slider_min = minimum
    set_coordinates(key.data, xyz.reshape(-1, 3))
    key.driver_remove('value')
    driver = key.driver_add('value').driver
    driver.type = 'AVERAGE'
    var = driver.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id_type = source.id_type
    var.targets[0].id = source
    var.targets[0].data_path = path


def groom(scene, archive):
    skin = scene.objects['skin']
    ctrl = scene.objects['Eye Controls']
    brow = scene.objects['brow']
    hair = coordinates(brow.data.vertices).reshape(-1, 6, 4, 3)
    center = hair.mean(axis=2, keepdims=True)
    roots = center[:, 0, 0]
    confidence, cos2, sin2 = evidence(roots, archive)
    ids, weights = root_binding(skin, roots)
    # Keep a faint editable fallback in regions where the photo shows no strong hair.
    rng = np.random.default_rng(251)
    strength = np.clip(.19+.85*confidence+rng.normal(0, .07, len(roots)), .06, 1.)
    tangent = center[:, -1, 0]-roots
    angle = np.arctan2(tangent[:, 1], tangent[:, 0])
    turn = .5*np.arctan2(-sin2, cos2)-angle
    turn = np.clip((turn+np.pi/2)%np.pi-np.pi/2, -.32, .32)*confidence
    delta = center-roots[:, None, None]
    center[:, :, 0, 0] -= delta[:, :, 0, 1]*turn[:, None]
    center[:, :, 0, 1] += delta[:, :, 0, 0]*turn[:, None]
    thickness = hair-(roots[:, None, None]+delta)
    full = center+thickness
    hair = center+thickness*strength[:, None, None, None]
    for target in (brow.data.vertices, brow.data.shape_keys.key_blocks[0].data):
        set_coordinates(target, hair.reshape(-1, 3))
    ctrl['brow_density'] = 0.
    ctrl.id_properties_ui('brow_density').update(min=0., max=1.)
    key_follow(brow, 'Full density', full, ctrl, '["brow_density"]')
    color = rng.uniform(.7, 1.65, (len(hair), 1))*np.array([[1., 1., 1.]])
    multiply_color(brow, np.repeat(color, 24, axis=0), 'Brow melanin')
    anisotropy(surface(brow)).default_value = .38
    for poly in brow.data.polygons:
        poly.use_smooth = True
    skin_keys = skin.data.shape_keys
    base = coordinates(skin_keys.key_blocks[0].data)
    lift = coordinates(skin_keys.key_blocks['brow_lift'].data)-base
    for side, sign in [('left', 1.), ('right', -1.)]:
        name = side+'_brow_offset'
        ctrl[name] = 0.
        ctrl.id_properties_ui(name).update(min=-.5, max=.5)
        key_follow(skin, name, base+lift*np.clip(.5+sign*base[:, :1]/.018, 0., 1.),
                   ctrl, f'["{name}"]', -.5)
    for key in list(skin_keys.key_blocks)[1:]:
        move = ((coordinates(key.data)-base)[ids]*weights[..., None]).sum(1)
        if np.max(abs(move)) > 1e-9 or key.name in brow.data.shape_keys.key_blocks:
            key_follow(brow, key.name, hair+move[:, None, None], skin_keys,
                       key.path_from_id('value'), key.slider_min)
    print('Brow evidence mean and maximum', confidence.mean(), confidence.max(), flush=True)


def lash_groups(base):
    upper = base[:, 0, 1] > .003
    group = np.arange(len(base))
    for sign in (-1, 1):
        for top in (False, True):
            ids = np.flatnonzero((base[:, 0, 0]*sign > 0) & (upper == top))
            ids = ids[np.argsort(abs(base[ids, 0, 0]))]
            for j in range(0, len(ids), 4):
                bundle = ids[j:j+4]
                group[bundle] = bundle[len(bundle)//2]
    return group, upper


def bundle(points, group, upper):
    u = np.linspace(0., 1., points.shape[1])[None, :]
    influence = np.where(upper, .46, .22)[:, None]*u**2
    move = (points[group]-points)*influence[..., None]
    # Bound each tip correction even when neighbouring lashes diverge.
    return points+move*np.minimum(1., .00062/np.maximum(np.linalg.norm(move, axis=-1, keepdims=True), 1e-9))


def lashes(scene):
    obj = scene.objects['lash']
    keys = scene.objects['Lash motion'].data.shape_keys.key_blocks
    shape = len(obj.data.curves), 10, 3
    group, upper = lash_groups(coordinates(keys[0].data).reshape(shape))
    for key in keys:
        p = coordinates(key.data).reshape(shape)
        set_coordinates(key.data, bundle(p, group, upper))
    shader = surface(obj)
    shader.inputs['Roughness'].default_value = .43
    anisotropy(shader).default_value = .52
    obj.visible_shadow = True


def anisotropy(shader):
    return next(i for i in shader.inputs if i.name.startswith('Anisotropic') and i.name != 'Anisotropic Rotation')
