"""P6: bounded optical and dermal changes on the packed portrait."""
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .eye_finish import coordinates, poses, set_coordinates, surface
    from .eye_periocular import texture
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eye_finish import coordinates, poses, set_coordinates, surface
    from eye_periocular import texture


def pixels(image):
    w, h = image.size
    data = np.empty((h, w, 4), np.float32)
    image.pixels.foreach_get(data.ravel())
    return data


def smooth(a):
    # Wrapped azimuth, clamped latitude.
    b = (np.roll(a, 1, 1)+2*a+np.roll(a, -1, 1))*.25
    return (np.vstack([b[:1], b[:-1]])+2*b+np.vstack([b[1:], b[-1:]]))*.25


def tissue(data, iris):
    out = data.copy()
    if iris:
        r = 1.25*(1-(np.arange(len(data))+.5)/len(data))[:, None]
        ridge = np.exp(-((r-.35)/.22)**2)
        for k in (0, 2):
            a = data[..., k]
            out[..., k] += (.32+.48*ridge)*(a-smooth(a))+.22*ridge*(a-.5)
    else:
        for k, strength in enumerate((.69, .87, 1.08)):
            a = data[..., k]
            out[..., k] = strength*(.23*a+.77*smooth(smooth(a)))
    return out.clip(0, 1)


def soften(socket, factor, tree):
    if not socket.links:
        socket.default_value *= factor
        return
    node = tree.nodes.new('ShaderNodeMath')
    node.operation = 'MULTIPLY'
    node.inputs[1].default_value = factor
    tree.links.new(socket.links[0].from_socket, node.inputs[0])
    tree.links.new(node.outputs[0], socket)


def macro(scene):
    skin = scene.objects['skin']
    tree = skin.active_material.node_tree
    for node in list(tree.nodes):
        if node.type == 'NORMAL_MAP':
            soften(node.inputs['Strength'], .68, tree)
        if node.type == 'DISPLACEMENT':
            soften(node.inputs['Scale'], .72, tree)
            node['macro_relief'] = .72
    shader = surface(skin)
    shader.inputs['Coat Weight'].default_value = .065
    shader.inputs['Coat Roughness'].default_value = .29
    soften(shader.inputs['Subsurface Weight'], 1.12, tree)
    # Leave the fitted hair shafts in place, broaden the root and blend
    # the melanin toward the surrounding skin at the follicle.
    for name in ('lash', 'Fine lashes'):
        obj = scene.objects[name]
        data = obj.data.attributes['radius'].data
        radii = np.empty(len(data), np.float32)
        data.foreach_get('value', radii)
        radii.reshape(-1, 10)[:, :3] *= [1.18, 1.09, 1.02]
        data.foreach_set('value', radii)
    lash = scene.objects['lash']
    tree = lash.active_material.node_tree
    root = tree.nodes.new('ShaderNodeHairInfo')
    tint = tree.nodes.new('ShaderNodeMixRGB')
    tint.inputs[1].default_value = (.083, .031, .018, 1.)
    color = surface(lash).inputs['Base Color']
    if color.links:
        tree.links.new(color.links[0].from_socket, tint.inputs[2])
    else:
        tint.inputs[2].default_value = color.default_value
    ramp = tree.nodes.new('ShaderNodeMath')
    ramp.operation = 'MULTIPLY'
    ramp.inputs[1].default_value = 6.
    ramp.use_clamp = True
    tree.links.new(root.outputs['Intercept'], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], tint.inputs[0])
    tree.links.new(tint.outputs[0], color)
    for side in ('left', 'right'):
        for part, tag in [('iris', ' microstructure'), ('shell', ' vascular depths')]:
            obj = scene.objects[f'eye2_{side}_{part}']
            nodes = obj.active_material.node_tree.nodes
            node = next(n for n in nodes if n.label == obj.name+tag)
            node.image = texture(tissue(pixels(node.image), part == 'iris'), 'P6 '+node.label)
            if part == 'shell':
                attr = obj.data.attributes['eye2_blend'].data
                a = np.empty(len(attr), np.float32)
                attr.foreach_get('value', a)
                attr.foreach_set('value', a**.89/(a**.89+(1-a)**.89))
                surface(obj).inputs['Coat Weight'].default_value = .94
                for n in nodes:
                    if n.label == 'Superficial vessels':
                        n.inputs['Distance'].default_value = .000006
        corner = scene.objects[side+'_caruncle']
        corner.data.materials[0] = corner.active_material.copy()
        surface(corner).inputs['Subsurface Weight'].default_value = .16
        surface(corner).inputs['Subsurface Radius'].default_value = (.00074, .00036, .00024)
        surface(corner).inputs['Subsurface Scale'].default_value = 1.
        for suffix in ('', '_upper'):
            tear = scene.objects[side+'_tearline'+suffix]
            for data in poses(tear):
                rings = coordinates(data).reshape(-1, 8, 3)
                delta = rings-rings.mean(1, keepdims=True)
                t = np.linspace(0., 1., len(rings))[:, None, None]
                # Smooth cross sections without displacing the tracked centerline.
                rings[1:-1] += .18*(delta[:-2]+delta[2:]-2*delta[1:-1])
                rings += .095*np.sin(np.pi*t)**2*delta
                set_coordinates(data, rings)
    scene['P6'] = True
