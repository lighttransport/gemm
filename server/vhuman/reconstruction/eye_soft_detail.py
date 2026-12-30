"""P16. Soften high frequency vascular contrast and fan the lower lashes."""
import numpy as np

if __package__:
    from .eye_finish import coordinates, poses, set_coordinates
    from .eye_groom import lash_groups
    from .eye_macro import pixels, smooth
    from .eye_periocular import texture
else:
    from eye_finish import coordinates, poses, set_coordinates
    from eye_groom import lash_groups
    from eye_macro import pixels, smooth
    from eye_periocular import texture


def soften(data, albedo):
    # Periodic in longitude only. Preserve broad tint, attenuate sharp red
    # traces in both the baked color and superficial height/absorption layer.
    out = data.copy()
    broad = smooth(smooth(smooth(data[..., :3])))
    if albedo:
        red = data[..., 0]-.5*(data[..., 1]+data[..., 2])
        tint = broad[..., 0]-.5*(broad[..., 1]+broad[..., 2])
        blend = np.clip(.42+6*(red-tint), .18, .89)
        out[..., :3] += blend[..., None]*(broad-data[..., :3])
    else:
        out[..., 0] = .16*data[..., 0]+.56*broad[..., 0]
        out[..., 1:3] = .46*data[..., 1:3]+.51*broad[..., 1:3]
    return out


def lower_fan(points, seed):
    group, upper = lash_groups(points)
    rng = np.random.default_rng(seed)
    length = np.linalg.norm(np.diff(points, axis=1), axis=2, keepdims=True)
    direction = np.diff(points, axis=1)/np.maximum(length, 1e-10)
    u = np.linspace(0., 1., 9)[None, :, None]
    # Shared curl within a follicle group with a smaller independent spread.
    a = rng.uniform(-.32, .32, (len(points), 1, 1))
    spread = .68*a[group]+.32*a
    curl = rng.uniform(.18, .52, a.shape)
    tangent = direction.copy()
    tangent[..., :1] += spread*u+.10*np.sign(points[:, :1, :1])*u
    tangent[..., 1:2] += curl*u**2
    tangent[..., 2:] += .23*np.sin(np.pi*u)+.14*u
    tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1e-10)
    result = points.copy()
    result[:, 2:] = points[:, 1:2]+np.cumsum((length*tangent)[:, 1:], axis=1)
    result[upper] = points[upper]
    return result


def build(scene, folder):
    import bpy
    for side in ('left', 'right'):
        obj = scene.objects['eye2_'+side+'_shell']
        nodes = obj.active_material.node_tree.nodes
        color = next(n for n in nodes if n.type == 'TEX_IMAGE' and n.image
                     and 'sclera_albedo.png' in n.image.name)
        fine = next(n for n in nodes if n.label == obj.name+' vascular depths')
        for node in (color, fine):
            original = node.image
            data = soften(pixels(original), node == color)
            if node == color:
                # Write scene-linear pixel values into a matching sRGB buffer.
                image = bpy.data.images.new('P16 '+side+'_sclera_albedo.png',
                                            width=data.shape[1], height=data.shape[0], alpha=False)
                image.colorspace_settings.name = original.colorspace_settings.name
                image.pixels.foreach_set(data.ravel())
                image.pack()
                node.image = image
            else:
                node.image = texture(data, 'P16 '+side+' vascular depths')
    for seed, name in enumerate(('Lash motion', 'Fine lash motion'), 16):
        obj = scene.objects[name]
        base = coordinates(obj.data.shape_keys.reference_key.data).reshape(-1, 10, 3)
        change = (lower_fan(base, seed)-base).reshape(-1, 3)
        # A common rest offset preserves the relative motion of every driver,
        # including additive keys and the closure-specific contact correction.
        for block in poses(obj):
            set_coordinates(block, coordinates(block)+change)
    scene['P16'] = True
