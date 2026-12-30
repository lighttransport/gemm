"""P4 secondary brow fibers, irregular lash tips and orbital skin finish."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates, poses, surface
    from .eye_periocular import texture
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eye_finish import coordinates, set_coordinates, poses, surface
    from eye_periocular import texture


def undercoat(points, rest):
    """Interpolate adjacent animated guides with fixed weights across all poses."""
    rng = np.random.default_rng(413)
    centers = points.mean(2, keepdims=True)
    roots = rest[:, 0].mean(1)
    distance = np.linalg.norm(roots[:, None]-roots, axis=-1)
    np.fill_diagonal(distance, np.inf)
    neighbor = distance.argmin(1)
    mix = rng.uniform(.24, .53, (len(points), 1, 1, 1))
    curve = centers+mix*(centers[neighbor]-centers)
    u = np.linspace(0, 1, 6)[None, :, None, None]
    shortening = rng.uniform(.08, .34, mix.shape)
    # Slide tips down their guide, retaining curvature around the orbital rim.
    curve = curve+np.gradient(curve, axis=1)*(-5*u*shortening)
    bend = rng.normal(size=(len(points), 1, 1, 3))*[.00019, .00036, .00009]
    curve += u**2*bend
    thickness = rng.uniform(.52, .83, mix.shape)
    return curve+thickness*(points-centers)


def brows(scene):
    brow = scene.objects['brow']
    fine = brow.copy()
    fine.data = brow.data.copy()
    fine.name = 'Brow undercoat'
    scene.collection.objects.link(fine)
    rest = coordinates(brow.data.shape_keys.reference_key.data).reshape(-1, 6, 4, 3)
    for name, data in [(None, fine.data.vertices)]+[(k.name, k.data) for k in fine.data.shape_keys.key_blocks]:
        hair = coordinates(data).reshape(rest.shape)
        strand = undercoat(hair, rest)
        # Retain the portrait's sparse default. The full-density key restores
        # the secondary coat without overriding the source-conditioned slider.
        if name != 'Full density':
            center = strand.mean(2, keepdims=True)
            strand = center+.34*(strand-center)
        set_coordinates(data, strand)
    if len(fine.data.shape_keys.animation_data.drivers) != len(brow.data.shape_keys.animation_data.drivers):
        raise ValueError('Missing brow animation')
    print('Secondary brow count', len(rest), flush=True)


def tips(points, seed):
    """Rotate distal segments in the local lash frame, preserving arc lengths."""
    rng = np.random.default_rng(seed)
    segments = np.diff(points, axis=1)
    lengths = np.linalg.norm(segments, axis=-1, keepdims=True)
    direction = segments/np.maximum(lengths, 1e-12)
    lateral = np.cross(direction, [0., 1., 0.])
    lateral /= np.maximum(np.linalg.norm(lateral, axis=-1, keepdims=True), 1e-9)
    u = np.linspace(0, 1, segments.shape[1])[None, :, None]
    a, b, c = rng.normal(size=(3, len(points), 1, 1))
    tilt = (.125*a*u**2+.065*b*np.sin(2*np.pi*u)*u)*lateral
    tilt += .105*c*u**2*np.cross(direction, lateral)
    tangent = direction+tilt
    delta = lengths*tangent/np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)
    result = points.copy()
    result[:, 2:] = points[:, 1:2]+np.cumsum(delta[:, 1:], axis=1)
    return result


def pores(width=2048):
    """Irregular pore depressions and raised rims in the 160 x 80 mm rest atlas."""
    rng = np.random.default_rng(411)
    h = width//2
    height = np.zeros((h, width), np.float32)
    x, y = rng.uniform([0, 0], [width, h], (69000, 2)).T
    radius = rng.uniform(.046, .108, len(x))*width/160
    eccentricity = rng.uniform(.7, 1.32, len(x))
    for j in range(-4, 5):
        for i in range(-4, 5):
            a, b = x.astype(int)+i, y.astype(int)+j
            d = ((a-x)**2*eccentricity+(b-y)**2/eccentricity)/radius**2
            np.add.at(height, (b%h, a%width), .14*np.exp(-d*.38)-.51*np.exp(-d*1.45))
    return np.clip(.5+height, 0., 1.)


def skin_finish(skin):
    tree = skin.active_material.node_tree
    new, link = tree.nodes.new, tree.links.new
    grain = next(n for n in tree.nodes if n.label == 'Fine orbital grain')
    mask = grain.inputs['Strength'].links[0].from_socket
    atlas = next(n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image
                 and n.image.name == 'Orbital attenuation and grain')
    tex = new('ShaderNodeTexImage')
    tex.image = texture(np.repeat(pores()[..., None], 4, axis=2), 'Orbital pore relief')
    tex.extension = 'CLIP'
    link(atlas.inputs['Vector'].links[0].from_socket, tex.inputs['Vector'])
    # Reduce coarse normal contrast under grazing light, keeping geometry unchanged.
    for node in list(tree.nodes):
        if node.type == 'NORMAL_MAP' and node.inputs['Strength'].links:
            weight = new('ShaderNodeMath')
            weight.operation = 'MULTIPLY_ADD'
            weight.inputs[1].default_value = -1.32
            weight.inputs[2].default_value = 1.
            weight.use_clamp = True
            link(mask, weight.inputs[0])
            scale = new('ShaderNodeMath')
            scale.operation = 'MULTIPLY'
            link(node.inputs['Strength'].links[0].from_socket, scale.inputs[0])
            link(weight.outputs[0], scale.inputs[1])
            link(scale.outputs[0], node.inputs['Strength'])
    bump = new('ShaderNodeBump')
    bump.label = 'Subtle pore rims'
    bump.inputs['Distance'].default_value = .000034
    link(mask, bump.inputs['Strength'])
    link(tex.outputs['Color'], bump.inputs['Height'])
    link(grain.outputs[0], bump.inputs['Normal'])
    link(bump.outputs[0], surface(skin).inputs['Normal'])
    rough = surface(skin).inputs['Roughness']
    variation = new('ShaderNodeMath')
    variation.operation = 'MULTIPLY_ADD'
    variation.inputs[1].default_value = -.17
    variation.inputs[2].default_value = .15
    link(tex.outputs['Color'], variation.inputs[0])
    mix = new('ShaderNodeMath')
    mix.operation = 'MULTIPLY_ADD'
    mix.use_clamp = True
    link(variation.outputs[0], mix.inputs[0])
    link(mask, mix.inputs[1])
    link(rough.links[0].from_socket, mix.inputs[2])
    link(mix.outputs[0], rough)


def build(destination):
    import bpy
    scene = bpy.context.scene
    if destination.exists() or 'motion_polish' not in scene or 'P4' in scene:
        raise ValueError('Expected P3.9 and fresh destination')
    scene.frame_set(1)
    brows(scene)
    for seed, name in enumerate(('Lash motion', 'Fine lash motion'), 412):
        for data in poses(scene.objects[name]):
            set_coordinates(data, tips(coordinates(data).reshape(-1, 10, 3), seed))
    skin_finish(scene.objects['skin'])
    scene['P4'] = 'Brow undercoat, irregular lash tips and pore relief'
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(destination.resolve()))


if __name__ == '__main__':
    build(Path(sys.argv[-1]))
