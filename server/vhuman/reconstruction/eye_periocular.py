"""P3.1–3.3 close-up pass for a packed P2 portrait. Coordinates are Y-up metres."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates, poses, surface
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eye_finish import coordinates, set_coordinates, poses, surface


def masks(rims, width=1536):
    """Localized normal and height attenuation, plus folds following the fitted rims."""
    y, x = np.mgrid[-40:40:complex(width//2), -80:80:complex(width)]
    result = np.zeros((*x.shape, 4), np.float32)
    folds = np.zeros_like(result)
    for lower, upper in rims:
        def curve(points):
            order = points[:, 0].argsort()
            return np.interp(x, points[order, 0], points[order, 1])
        mid = (lower[:, 0].min()+lower[:, 0].max())*.5
        radius = np.ptp(lower[:, 0])*.5
        u = np.sign(mid)*(x-mid)/radius
        lo, hi = curve(lower), curve(upper)
        v = y-(lo+hi)*.5
        region = np.exp(-((u/1.72)**4+(v/15.)**4))
        trough = lo-y
        bag = np.exp(-((trough-5.)/4.3)**2-(u/1.12)**4)
        result[..., 0] += .40*region+.18*bag
        result[..., 1] += .19*region+.34*bag
        result[..., 2] += bag
        # Fold height tapers into both corners. The inner tear trough fades
        # before reaching the tail. The red and green channels drive independent
        # existing blink and smile bump nodes.
        taper = np.clip(1-u*u, 0, 1)
        ridge = y-hi-2.4-2.6*taper-.55*u
        fold = trough-3.0-1.6*taper-.6*u
        folds[..., 0] += np.sqrt(taper)*np.exp(-(ridge/.58)**2)
        folds[..., 1] += taper**.65*(.62-.23*u)*np.exp(-(fold/.88)**2)
        for slope in (-.54, -.18, .16):
            dist = v-slope*(u-1)*radius+.18*np.sin(x*.88)
            folds[..., 2] += np.exp(-((u-1.57)/.34)**2-(dist/.46)**2)
    # A single non-repeating band of skin grain in rest coordinates.
    rng = np.random.default_rng(28)
    grain = rng.standard_normal(x.shape)
    smooth = (np.roll(grain, 1, 0)+np.roll(grain, -1, 0)+
              np.roll(grain, 1, 1)+np.roll(grain, -1, 1))*.25
    result[..., 3] = .5+.12*(grain-smooth)
    folds[..., 3] = 1.
    return result.clip(0, 1), folds.clip(0, 1)


def texture(data, name):
    import bpy
    h, w, _ = data.shape
    image = bpy.data.images.new(name, width=w, height=h, alpha=True)
    image.colorspace_settings.name = 'Non-Color'
    image.alpha_mode = 'CHANNEL_PACKED'
    image.pixels.foreach_set(data.astype(np.float32).ravel())
    image.pack()
    return image


def skin_detail(skin, rims):
    detail, folds = masks(rims)
    tree = skin.active_material.node_tree
    new, link = tree.nodes.new, tree.links.new
    original = next(n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image
                    and n.image.name == 'Local crease masks')
    original.image = texture(folds, 'Fitted orbital creases')
    maps = new('ShaderNodeTexImage')
    maps.image = texture(detail, 'Orbital attenuation and grain')
    maps.extension = 'CLIP'
    rest = original.inputs['Vector'].links[0].from_socket
    link(rest, maps.inputs['Vector'])
    channels = new('ShaderNodeSeparateColor')
    link(maps.outputs['Color'], channels.inputs[0])
    depth = new('ShaderNodeSeparateXYZ')
    link(rest, depth.inputs[0])

    def product(a, b):
        op = new('ShaderNodeMath')
        op.operation = 'MULTIPLY'
        link(a, op.inputs[0])
        link(b, op.inputs[1])
        return op.outputs[0]

    soften, relief, bag = [product(channels.outputs[i], depth.outputs['Z']) for i in range(3)]

    def attenuate(socket, weight):
        op = new('ShaderNodeMath')
        op.operation = 'SUBTRACT'
        op.inputs[0].default_value = 1.
        link(weight, op.inputs[1])
        out = op.outputs[0]
        if socket.links:
            out = product(out, socket.links[0].from_socket)
        else:
            constant = new('ShaderNodeValue')
            constant.outputs[0].default_value = socket.default_value
            out = product(out, constant.outputs[0])
        link(out, socket)

    for node in list(tree.nodes):
        if node.type == 'NORMAL_MAP':
            attenuate(node.inputs['Strength'], soften)
        elif node.type == 'DISPLACEMENT':
            attenuate(node.inputs['Scale'], relief)
        elif node.type == 'BUMP' and node.inputs['Height'].links:
            source = node.inputs['Height'].links[0].from_node
            if source.type == 'TEX_IMAGE' and source.image.name.startswith('periocular_height'):
                attenuate(node.inputs['Strength'], soften)
    normal = surface(skin).inputs['Normal']
    bump = new('ShaderNodeBump')
    bump.label = 'Fine orbital grain'
    bump.inputs['Distance'].default_value = .000023
    link(soften, bump.inputs['Strength'])
    link(maps.outputs['Alpha'], bump.inputs['Height'])
    link(normal.links[0].from_socket, bump.inputs['Normal'])
    link(bump.outputs[0], normal)
    # A weak local correction for purple lower-lid shading.
    color = surface(skin).inputs['Base Color']
    tint = new('ShaderNodeMixRGB')
    tint.blend_type = 'MULTIPLY'
    tint.inputs[2].default_value = (1., 1.12, 1.04, 1.)
    link(bag, tint.inputs[0])
    link(color.links[0].from_socket, tint.inputs[1])
    link(tint.outputs[0], color)


def contour(points, ring_size, scale):
    p = points.reshape(-1, ring_size, 3)
    mid = p.mean(1, keepdims=True)
    t = np.linspace(0., 1., len(p))
    weight = np.sin(np.pi*t)**.7
    return (p+(p-mid)*weight[:, None, None]*np.asarray(scale)).reshape(-1, 3)


def lids(scene):
    rims = []
    for side in ('left', 'right'):
        def rim(suffix):
            keys = scene.objects[side+'_tearline'+suffix].data.shape_keys
            return coordinates(keys.reference_key.data).reshape(-1, 8, 3).mean(1)*1000
        rims.append((rim(''), rim('_upper')))
        margin = scene.objects[side+'_lid_margin']
        for data in poses(margin):
            set_coordinates(data, contour(coordinates(data), 24, (.07, .26, .12)))
        # Round the open return towards the globe without moving its two edges.
        for suffix in ('', '_upper'):
            lining = scene.objects[side+'_tearline'+suffix+'_lining']
            mod = lining.modifiers.new('Round inner lid', 'SUBSURF')
            mod.levels = mod.render_levels = 1
            mod.boundary_smooth = 'PRESERVE_CORNERS'
        corner = scene.objects[side+'_caruncle']
        surface(corner).inputs['Coat Roughness'].default_value = .145
        surface(corner).inputs['Coat Weight'].default_value = .34
        for polygon in corner.data.polygons:
            polygon.use_smooth = True
    return rims


def style(base):
    """Stable per-fiber parameters shared across all key poses."""
    rng = np.random.default_rng(283)
    top = base[:, 0, 1] > .003
    n = len(base)
    leader = np.arange(n)
    for sign in (-1, 1):
        for row in (True, False):
            ids = np.flatnonzero((sign*base[:, 0, 0] > 0) & (top == row))
            ids = ids[np.argsort(abs(base[ids, 0, 0]))]
            while len(ids):
                chunk = ids[:rng.integers(1, 6)]
                leader[chunk] = rng.choice(chunk)
                ids = ids[len(chunk):]
    fine = rng.random(n) < np.where(top, .31, .42)
    length = np.clip(rng.normal(.99, .065, n)-fine*.19, .65, 1.1)
    fan = rng.normal(0., .066, n)
    curl = rng.normal(-.025, .105, n)+np.where(top, -.11, .06)*fine
    thickness = rng.uniform(.79, 1.13, n)*np.where(fine, .68, 1.)
    return leader, length, fan, curl, thickness


def reshape(points, params):
    leader, length, fan, curl, _ = params
    segments = np.diff(points, axis=1)
    u = np.linspace(0., 1., segments.shape[1])
    # Smoothly fan the free ends. Keep the first segment and follicle fixed.
    yaw = fan[:, None]*u
    pitch = curl[:, None]*u
    x, y, z = segments.transpose(2, 0, 1)
    xx = x*np.cos(yaw)+z*np.sin(yaw)
    zz = z*np.cos(yaw)-x*np.sin(yaw)
    dy = y*np.cos(pitch)+zz*np.sin(pitch)
    dz = zz*np.cos(pitch)-y*np.sin(pitch)
    scale = 1+(length[:, None]-1)*np.minimum(1, 4*u)
    paths = points.copy()
    paths[:, 1:] = points[:, :1]+np.cumsum(np.stack([xx, dy, dz], axis=2)*scale[..., None], axis=1)
    shift = (paths[leader]-paths)*(.19*np.linspace(0., 1., paths.shape[1])**2)[None, :, None]
    shift[:, :2] = 0
    return paths+shift*np.minimum(1., .00038/np.maximum(np.linalg.norm(shift, axis=2, keepdims=True), 1e-9))


def groom(scene):
    lash = scene.objects['lash']
    motion = scene.objects['Lash motion']
    shape = (len(lash.data.curves), 10, 3)
    params = style(coordinates(motion.data.shape_keys.reference_key.data).reshape(shape))
    for data in poses(motion):
        points = coordinates(data).reshape(shape)
        set_coordinates(data, reshape(points, params))
    radii = lash.data.attributes['radius'].data
    values = np.empty(shape[:2], np.float32)
    radii.foreach_get('value', values.ravel())
    values *= params[-1][:, None]*(1-.43*np.linspace(0., 1., 10)**3)
    radii.foreach_set('value', values.ravel())
    mat = surface(lash)
    mat.inputs['Roughness'].default_value = .51
    mat.inputs['Specular IOR Level'].default_value = .28


def fine_roots(neutral):
    """Choose intervals within a single lid and a stable interpolation weight."""
    rng = np.random.default_rng(282)
    roots = neutral[:, 0]
    pairs = []
    for side in (-1, 1):
        for upper in (True, False):
            ids = np.flatnonzero((roots[:, 0]*side > 0) & ((roots[:, 1] > .003) == upper))
            ids = ids[np.argsort(abs(roots[ids, 0]))]
            for a, b in zip(ids[:-1], ids[1:]):
                if (np.linalg.norm(roots[a]-roots[b]) < .0012 and
                        rng.random() < (.56 if upper else .31)):
                    pairs.append((a, b))
    a, b = np.asarray(pairs, int).reshape(-1, 2).T
    n = len(a)
    return (a, b, rng.uniform(.24, .76, n), rng.uniform(.56, .84, n),
            rng.normal(0., .145, n), np.where(roots[a, 1] > .003, 1., -1.))


def fine_paths(paths, params):
    a, b, weight, length, slope, sign = params
    path = paths[a]+(paths[b]-paths[a])*weight[:, None, None]
    root = path[:, :1].copy()
    d = (path-root)*length[:, None, None]
    # Fine hairs leave the same moving rim but fan into a shorter second layer.
    t = np.linspace(0., 1., path.shape[1])[None, :]
    depth = d[:, :, 2].copy()
    d[:, :, 0] += slope[:, None]*depth*t
    d[:, :, 1] += sign[:, None]*depth*(.12-.26*t)
    return root+d


def fine_layer(scene):
    import bpy
    if __package__:
        from .eye_groom import key_follow
    else:
        from eye_groom import key_follow
    source = scene.objects['Lash motion']
    keys = source.data.shape_keys
    base = coordinates(keys.reference_key.data).reshape(-1, 10, 3)
    params = fine_roots(base)
    points = fine_paths(base, params)
    if not len(points):
        raise ValueError('No adjacent lash roots found')
    mesh = bpy.data.meshes.new('Fine lash motion')
    mesh.from_pydata(points.reshape(-1, 3).tolist(), [], [])
    driver = source.copy()
    driver.data = mesh
    driver.name = mesh.name
    scene.collection.objects.link(driver)
    driver.hide_render = True
    driver.hide_set(True)
    driver.shape_key_add(name='Basis', from_mix=False)
    for key in list(keys.key_blocks)[1:]:
        xyz = fine_paths(coordinates(key.data).reshape(base.shape), params)
        key_follow(driver, key.name, xyz, keys, key.path_from_id('value'))
    lash = scene.objects['lash']
    layer = lash.copy()
    data = bpy.data.hair_curves.new('Fine lashes')
    data.add_curves([10]*len(points))
    data.attributes['position'].data.foreach_set('vector', points.astype(np.float32).ravel())
    widths = np.where(params[-1] > 0, .000029, .000017)*params[3]/.7
    radii = widths[:, None]*np.linspace(1., .065, 10)
    data.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', radii.astype(np.float32).ravel())
    data.materials.append(lash.active_material)
    layer.data = data
    layer.name = data.name
    scene.collection.objects.link(layer)
    follow = layer.modifiers['Follow eyelids']
    follow.node_group = follow.node_group.copy()
    info = next(n for n in follow.node_group.nodes if n.type == 'OBJECT_INFO')
    info.inputs['Object'].default_value = driver
    print('Fine lash count', len(points), flush=True)


def build(destination):
    import bpy
    scene = bpy.context.scene
    if 'P2' not in scene or 'P3' in scene or destination.exists():
        raise ValueError('Use a P2 scene and a new destination')
    scene.frame_set(1)
    skin_detail(scene.objects['skin'], lids(scene))
    groom(scene)
    fine_layer(scene)
    scene['P3'] = 'Skin, lid margins, lash variation'
    bpy.ops.wm.save_as_mainfile(filepath=str(destination.resolve()))


if __name__ == '__main__':
    build(Path(sys.argv[sys.argv.index('--')+1]))
