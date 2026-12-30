"""Surface-locked periocular creases and regional highlight control."""
import numpy as np

if __package__:
    from .eye_finish import coordinates, signal, surface
else:
    from eye_finish import coordinates, signal, surface


def crease_map(centres, width=1024):
    """Three channels: lid fold, lower trough, smile compression. Positions in mm."""
    y, x = np.mgrid[-40:40:complex(width//2), -80:80:complex(width)]
    height = np.zeros((*x.shape, 4), np.float32)
    for cx, cy, _ in np.asarray(centres)*1000:
        a = np.sign(cx)*(x-cx)
        b = y-cy
        envelope = np.exp(-(a/14)**4)
        upper = b-10.2+.021*(a-1)**2-.45*np.sin(a*.23)
        lower = b+10.6-.017*(a+1)**2
        height[..., 0] += envelope*np.exp(-(upper/.48)**2)
        height[..., 1] += envelope*np.exp(-(lower/.74)**2)
        tail = np.exp(-((a-22)/5.6)**2)
        for slope in (-.52, -.19, .17):
            dist = b-slope*(a-13)+.25*np.cos(.64*a)
            height[..., 2] += tail*np.exp(-(dist/.39)**2)
    height[..., 3] = 1.
    return height.clip(0, 1)


def detail(scene):
    import bpy
    skin = scene.objects['skin']
    ctrl = scene.objects['Eye Controls']
    centres = [scene.objects['eye2_'+side+'_shell']['eye_center'] for side in ('left', 'right')]
    xyz = coordinates(skin.data.vertices)
    uv = xyz/[.16, .08, 1]+[.5, .5, 0]
    # Surface coordinates remain attached under shape keys and the neck hook.
    uv[:, 2] = np.clip((xyz[:, 2]-np.mean(centres, axis=0)[2]+.016)/.016, 0., 1.)
    packed = skin.data.attributes.new('Rest orbital coordinates', 'FLOAT_VECTOR', 'POINT')
    packed.data.foreach_set('vector', uv.astype(np.float32).ravel())
    tree = skin.active_material.node_tree
    link = tree.links.new
    new = tree.nodes.new
    rest = new('ShaderNodeAttribute')
    rest.attribute_name = packed.name
    split = new('ShaderNodeSeparateXYZ')
    link(rest.outputs['Vector'], split.inputs[0])
    tex = new('ShaderNodeTexImage')
    tex.extension = 'CLIP'
    image = bpy.data.images.new('Local crease masks', width=1024, height=512, alpha=True)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(crease_map(centres).ravel())
    image.pack()
    tex.image = image
    link(rest.outputs['Vector'], tex.inputs[0])
    rgb = new('ShaderNodeSeparateColor')
    link(tex.outputs['Color'], rgb.inputs[0])
    node = surface(skin)
    normal = node.inputs['Normal']
    previous = normal.links[0].from_socket if normal.links else None
    for i, (depth, expr, props) in enumerate([
            (.000095, '(.6+.18*lift)*(1-.85*b)', dict(lift='brow_lift', b='blink')),
            (.000071, '.45+.45*s', dict(s='soft_smile')),
            (.000108, '.04+.77*s+.14*b', dict(s='soft_smile', b='blink'))]):
        bump = new('ShaderNodeBump')
        bump.invert = True
        link(rgb.outputs[i], bump.inputs['Height'])
        if previous is not None:
            link(previous, bump.inputs['Normal'])
        link(split.outputs['Z'], bump.inputs['Strength'])
        signal(bump.inputs['Distance'], ctrl, f'{depth}*({expr})', **props)
        previous = bump.outputs['Normal']
    link(previous, normal)
    # Preserve high-frequency albedo and pore maps, soften only orbital highlights.
    mask = np.zeros(len(xyz), np.float32)
    for centre in centres:
        mask += np.exp(-np.square((xyz-centre-[0., 0., .017])/[.021, .017, .019]).sum(1))
    region = skin.data.attributes.new('Orbital skin', 'FLOAT', 'POINT')
    region.data.foreach_set('value', mask.clip(0, 1))
    attr = new('ShaderNodeAttribute')
    attr.attribute_name = region.name
    for socket, target in [('Roughness', .46), ('Subsurface Weight', .12)]:
        dest = node.inputs[socket]
        mix = new('ShaderNodeMath')
        mix.operation = 'MULTIPLY'
        mix.inputs[1].default_value = .28
        link(attr.outputs['Fac'], mix.inputs[0])
        blend = new('ShaderNodeMixRGB')
        link(mix.outputs[0], blend.inputs[0])
        if dest.links:
            link(dest.links[0].from_socket, blend.inputs[1])
        else:
            blend.inputs[1].default_value = (dest.default_value,)*3+(1.,)
        blend.inputs[2].default_value = (target,)*3+(1.,)
        link(blend.outputs['Color'], dest)
