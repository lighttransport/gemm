"""Opt-in finishing passes for the layered, animated GNM portrait."""
from pathlib import Path
import sys

import numpy as np


def coordinates(data):
    xyz = np.empty((len(data), 3), np.float32)
    data.foreach_get('co', xyz.ravel())
    return xyz


def set_coordinates(data, xyz):
    if not np.isfinite(xyz).all():
        raise ValueError('Invalid eye coordinates')
    data.foreach_set('co', xyz.astype(np.float32).ravel())


def poses(obj):
    yield obj.data.vertices
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks:
            yield key.data


def signal(socket, control, expression, **props):
    driver = socket.driver_add('default_value').driver
    for name, prop in props.items():
        var = driver.variables.new()
        var.name = name
        var.type = 'SINGLE_PROP'
        var.targets[0].id = control
        var.targets[0].data_path = f'["{prop}"]'
    driver.expression = expression
    if not driver.is_simple_expression:
        raise ValueError(expression)


def surface(obj):
    return obj.active_material.node_tree.nodes['Principled BSDF']


def multiply_color(obj, gain, label):
    tree = obj.active_material.node_tree
    socket = surface(obj).inputs['Base Color']
    mix = tree.nodes.new('ShaderNodeMixRGB')
    mix.label = label
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1.
    if socket.links:
        tree.links.new(socket.links[0].from_socket, mix.inputs[1])
    else:
        mix.inputs[1].default_value = socket.default_value
    attr = obj.data.attributes.new(label, 'FLOAT_VECTOR', 'POINT')
    attr.data.foreach_set('vector', gain.astype(np.float32).ravel())
    read = tree.nodes.new('ShaderNodeAttribute')
    read.attribute_name = attr.name
    tree.links.new(read.outputs['Vector'], mix.inputs[2])
    tree.links.new(mix.outputs[0], socket)


def stroma(xyz, centre, axis):
    """A shallow, angularly periodic collarette and crypt relief. Pin both edges."""
    local = xyz-centre
    u = np.cross([0., 1., 0.], axis)
    u /= np.linalg.norm(u)
    x, y = local@u, local@np.cross(axis, u)
    radius = np.hypot(x, y)
    r = (radius-radius.min())/np.ptp(radius)
    a = np.arctan2(y, x)
    band = np.exp(-((r-.26-.03*np.sin(13*a))/.07)**2)
    streak = np.sin(123*a+2*np.sin(31*a)+3*r)*np.sin(37*a-2*r)
    crypt = np.maximum(0., np.cos(23*a+np.sin(11*a)))**6*band
    fade = np.sin(np.pi*r)
    relief = fade*(.000031*band-.000049*crypt+.000012*streak-.000062*fade)
    light = 1+fade*(.12*band-.24*crypt+.13*streak)-.13*r**4
    return relief[:, None]*axis, np.repeat(light[:, None], 3, axis=1)


def meniscus(points, upper):
    rings = points.reshape(-1, 8, 3)
    centre = rings.mean(1, keepdims=True)
    # Preserve each attachment, soften changes of thickness along the strip.
    delta = rings-centre
    smooth = delta.copy()
    smooth[1:-1] = .25*delta[:-2]+.5*delta[1:-1]+.25*delta[2:]
    taper = np.sin(np.linspace(0, np.pi, len(rings)))[:, None, None]
    return (centre+delta+taper*((.93 if upper else 1.12)*smooth-delta)).reshape(-1, 3)


def optics(scene):
    control = scene.objects['Eye Controls']
    skin = scene.objects['skin']
    xyz = coordinates(skin.data.vertices)
    tint = np.ones_like(xyz)
    for side in ('left', 'right'):
        shell = scene.objects[f'eye2_{side}_shell']
        centre, axis = np.array(shell['eye_center']), np.array(shell['eye2_axis'])
        iris = scene.objects[f'eye2_{side}_iris']
        delta, color = stroma(coordinates(iris.data.vertices), centre, axis)
        for data in poses(iris):
            set_coordinates(data, coordinates(data)+delta)
        multiply_color(iris, color, 'Stromal relief')
        surface(iris).inputs['Subsurface Weight'].default_value = .045
        attrs = shell.data.attributes['eye2_blend'].data
        blend = np.empty(len(attrs), np.float32)
        attrs.foreach_get('value', blend)
        # Broaden partial coverage symmetrically, preserving the half-opacity edge.
        a, b = blend**.81, (1-blend)**.81
        attrs.foreach_set('value', a/(a+b))
        sclera = surface(shell)
        sclera.inputs['Coat IOR'].default_value = 1.336
        sclera.inputs['Subsurface Weight'].default_value = .07
        glass = shell.active_material.node_tree.nodes['Principled BSDF.001']
        for socket, base in [(sclera.inputs['Coat Roughness'], .046),
                             (glass.inputs['Roughness'], .018)]:
            signal(socket, control, f'{base}*(1-.35*min(1,max(0,b+d)))',
                   b='blink', d=side+'_blink')
        # A short optical path through the wet inner rim, without opaque shadow strips.
        for upper in (False, True):
            name = side+'_tearline'+('_upper' if upper else '')
            tear = scene.objects[name]
            for data in poses(tear):
                set_coordinates(data, meniscus(coordinates(data), upper))
            tear.visible_shadow = False
            tear.data.materials[0] = tear.active_material.copy()
            signal(surface(tear).inputs['Roughness'], control,
                   '.066-.024*min(1,max(0,b+d))', b='blink', d=side+'_blink')
            for obj in (tear, scene.objects[name+'_lining']):
                for poly in obj.data.polygons:
                    poly.use_smooth = True
        for suffix in ('caruncle', 'lid_margin', 'tearline_lining'):
            node = surface(scene.objects[side+'_'+suffix])
            node.inputs['Coat Weight'].default_value = .42
            node.inputs['Coat Roughness'].default_value = .095
            node.inputs['Coat IOR'].default_value = 1.336
        # Desaturate only the anterior infraorbital skin, away from the opening.
        mask = np.exp(-np.square((xyz-centre-[0., -.014, .015])/[.017,.008,.019]).sum(1))
        tint += mask[:, None]*[-.035,.095,.065]
    multiply_color(skin, tint, 'Infraorbital balance')


def contact_basis(scene, assets):
    """Rebase legacy expression keys and compensate for Catmull-Clark shrinkage."""
    if __package__:
        from .eye_expression import fields, landmarks
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from eye_expression import fields, landmarks
    skin = scene.objects['skin']
    keys = skin.data.shape_keys
    base = coordinates(keys.reference_key.data)
    with np.load(assets) as data:
        if not np.allclose(data['skin_positions'], coordinates(skin.data.vertices), atol=.002):
            raise ValueError('Use matching portrait assets')
        anchors = landmarks(data)
    for name, offset in fields(base, anchors).items():
        key = keys.key_blocks[name]
        print(name, 'rebase mm', np.max(abs(coordinates(key.data)-base-offset))*1000, flush=True)
        set_coordinates(key.data, base+offset)
    # Apply the same offsets to *every* key, preserving relative driver deltas.
    # The inner lining row remains seated inside the sphere.
    def advance(points):
        weight = np.zeros(len(points))
        for side in ('left', 'right'):
            centre = np.array(scene.objects[f'eye2_{side}_shell']['eye_center'])
            local = points-centre
            q = np.sum((local/[.019, .012, .012]-[0., 0., 1.1])**2, axis=1)
            weight += np.exp(-q*q)
        return .00017*weight

    for name in ['skin', 'Lash motion']+[
            side+'_'+part for side in ('left', 'right') for part in
            ('tearline', 'tearline_upper', 'tearline_lining', 'tearline_upper_lining',
             'lid_margin', 'caruncle')]:
        obj = scene.objects[name]
        points = coordinates(obj.data.shape_keys.reference_key.data if obj.data.shape_keys
                             else obj.data.vertices)
        if name == 'Lash motion':
            dz = np.repeat(advance(points[::10]), 10)
        elif name.endswith('_lining'):
            dz = advance(points)
            dz[len(dz)//2:] = 0.
        elif 'tearline' in name:
            dz = np.repeat(advance(points.reshape(-1, 8, 3).mean(1)), 8)
        else:
            dz = advance(points)
        for data in poses(obj):
            p = coordinates(data)
            p[:, 2] += dz
            set_coordinates(data, p)
        # In the sampled grid the blink index varies fastest. The lid crosses
        # the bulge at closure, where subdivision shortens its arc the most.
        if obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks:
                side, _, index = key.name.partition(' ')
                if side not in ('left', 'right') or not index.isdigit():
                    continue
                blink = (int(index)%3)*.5
                if not blink:
                    continue
                p = coordinates(key.data)
                active = (points[:, 0] > 0) == (side == 'left')
                p[active, 2] += dz[active]*3.45*blink**2
                set_coordinates(key.data, p)


def build(stage, output, assets):
    import bpy
    scene = bpy.context.scene
    scene.frame_set(1)
    if output.exists() or stage in scene:
        raise ValueError('Use a fresh stage and output')
    if stage == 'P0':
        contact_basis(scene, assets)
        optics(scene)
    else:
        raise ValueError(stage)
    scene[stage] = True
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()))


if __name__ == '__main__':
    stage, path, assets = sys.argv[sys.argv.index('--')+1:]
    build(stage, Path(path), Path(assets))
