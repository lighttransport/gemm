"""P17. Packed scleral layers, lid folds and animated follicle collars."""
import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates, signal, surface
    from .eye_periocular import texture
else:
    from eye_finish import coordinates, set_coordinates, signal, surface
    from eye_periocular import texture


def crease(upper, roots, width=2048):
    """Rest-space upper fold and local root occlusion in millimetres."""
    y, x = np.ogrid[-40:40:complex(width//2), -80:80:complex(width)]
    order = upper[:, 0].argsort()
    mid = (upper[:, 0].max()+upper[:, 0].min())*.5
    u = np.sign(mid)*(x-mid)/(.5*np.ptp(upper[:, 0]))
    taper = np.maximum(0., 1-u*u)
    hi = np.interp(x, upper[order, 0], upper[order, 1])
    v = y-hi-2.4-2.6*taper-.55*u-.10*np.sin(x*1.2)
    out = np.ones((width//2, width, 4), 'f')
    out[..., 0] = np.sqrt(taper)*np.exp(-(v/.51)**2)
    out[..., 1] = np.sqrt(taper)*np.exp(-((v+.85)/.83)**2)
    out[..., 2] = 0.
    for a, b, _ in roots:
        i, j = np.searchsorted(x[0], a), np.searchsorted(y[:, 0], b)
        r = int(np.ceil(width*.7/160))
        ys, xs = slice(max(0, j-r), j+r), slice(max(0, i-r), i+r)
        local = out[ys, xs, 2]
        np.maximum(local, np.exp(-((x[:, xs]-a)/.21)**2-((y[ys]-b)/.16)**2), out=local)
    return out


def collars(paths):
    root = paths[:, 0]
    d = paths[:, 1]-root
    axis = d/np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-10)
    across = np.cross(axis, [1., 0., 0.])
    parallel = np.linalg.norm(across, axis=1) < .1
    across[parallel] = np.cross(axis[parallel], [0., 1., 0.])
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-10)
    up = np.cross(axis, across)
    ring = np.stack((across, up, -across, -up), axis=1)
    return np.concatenate((root[:, None]-.12*d[:, None]+.000106*ring,
                           root[:, None]+.48*d[:, None]+.000044*ring), axis=1)


def build(scene, folder):
    import bpy
    motion = scene.objects['Lash motion'].data.shape_keys.key_blocks
    follicle = scene.objects['Follicles']
    base = coordinates(motion[0].data).reshape(-1, 10, 3)
    set_coordinates(follicle.data.vertices, collars(base))
    for key in follicle.data.shape_keys.key_blocks:
        paths = coordinates(motion[key.name].data).reshape(base.shape)
        set_coordinates(key.data, collars(paths))
    for poly in follicle.data.polygons:
        poly.use_smooth = True
    surface(follicle).inputs['Base Color'].default_value = (.092, .035, .021, 1.)
    skin = scene.objects['skin']
    tree = skin.active_material.node_tree
    new, link = tree.nodes.new, tree.links.new
    old = next(n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image
               and n.image.name == 'Fitted orbital creases')
    rest = old.inputs['Vector'].links[0].from_socket
    depth = new('ShaderNodeSeparateXYZ')
    link(rest, depth.inputs[0])
    def math(op, a, b):
        node = new('ShaderNodeMath')
        node.operation = op
        for i, arg in enumerate((a, b)):
            if isinstance(arg, float):
                node.inputs[i].default_value = arg
            else:
                link(arg, node.inputs[i])
        return node.outputs[0]
    for side, sign in [('left', 1), ('right', -1)]:
        shell = scene.objects['eye2_'+side+'_shell']
        nodes = shell.active_material.node_tree.nodes
        for suffix in ('sclera_albedo.png', 'sclera_height.png'):
            node = next(n for n in nodes if n.type == 'TEX_IMAGE' and n.image and suffix in n.image.name)
            image = bpy.data.images.load(str((folder/(side+'_'+suffix)).resolve()), check_existing=False)
            image.colorspace_settings.name = node.image.colorspace_settings.name
            image.pack()
            node.image = image
        layer = next(n for n in nodes if n.label == shell.name+' vascular depths')
        layer.image = texture(np.load(folder/(side+'_depths.npy')), 'P17 vessels '+side)
        tear = scene.objects[side+'_tearline_upper'].data.shape_keys.reference_key
        upper = coordinates(tear.data).reshape(-1, 8, 3).mean(1)
        roots = base[sign*base[:, 0, 0] > 0, 0]
        image = new('ShaderNodeTexImage')
        image.image = texture(crease(upper*1000, roots*1000), side+' fold and roots')
        image.extension = 'CLIP'
        link(rest, image.inputs[0])
        channels = new('ShaderNodeSeparateColor')
        link(image.outputs[0], channels.inputs[0])
        fold, ridge, dots = list(channels.outputs)[:3]
        strength = new('ShaderNodeValue').outputs[0]
        signal(strength, scene.objects['Eye Controls'],
               '(1-.86*min(1,max(0,b+d)))*(1-.26*max(0,l))',
               b='blink', d=side+'_blink', l='brow_lift')
        weight = math('MULTIPLY', depth.outputs[2], strength)
        groove = math('SUBTRACT', fold, math('MULTIPLY', ridge, .32))
        shade = math('MULTIPLY', weight, math('ADD', math('MULTIPLY', groove, .25),
                                               math('MULTIPLY', dots, .38)))
        shader = surface(skin)
        color = shader.inputs['Base Color']
        mix = new('ShaderNodeMixRGB')
        mix.blend_type = 'MULTIPLY'
        mix.inputs[2].default_value = (.31, .19, .14, 1.)
        link(shade, mix.inputs[0])
        link(color.links[0].from_socket, mix.inputs[1])
        link(mix.outputs[0], color)
        normal = shader.inputs['Normal']
        bump = new('ShaderNodeBump')
        bump.invert = True
        bump.inputs['Distance'].default_value = .00018
        bump.inputs['Strength'].default_value = .62
        link(math('MULTIPLY', groove, weight), bump.inputs['Height'])
        link(normal.links[0].from_socket, bump.inputs['Normal'])
        link(bump.outputs[0], normal)
    scene['P17'] = True


def audit(cache):
    """Measure attachment drift and collapsed collar cross sections per pose."""
    import json
    frames = json.loads((cache/'index.json').read_text())['frames']
    worst, smallest = 0., np.inf
    for f in range(1, frames+1):
        with np.load(cache/f'{f:04d}.npz') as data:
            paths = data['lash'].reshape(-1, 10, 3)
            rings = data['Follicles'].reshape(-1, 2, 4, 3)
        ref = paths[:, :1]+np.array([-.12, .48])[None, :, None]*(paths[:, 1:2]-paths[:, :1])
        drift = np.linalg.norm(rings.mean(2)-ref, axis=2)
        area = .5*np.linalg.norm(np.cross(rings[:, :, 2]-rings[:, :, 0],
                                          rings[:, :, 3]-rings[:, :, 1]), axis=2)
        if not np.isfinite(drift).all() or not np.isfinite(area).all() or area.min() <= 0 or drift.max() > 1e-6:
            raise ValueError(f'Invalid lash attachment at frame {f}')
        worst = max(worst, float(drift.max()))
        smallest = min(smallest, float(area.min()))
    result = dict(frames=frames, follicles=len(rings), max_drift_mm=1000*worst,
                  min_cross_section_mm2=1e6*smallest)
    (cache.parent/'attachments.json').write_text(json.dumps(result, indent=2))
    return result
