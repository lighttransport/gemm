"""P18. Lid grain, meniscus curvature and source-weighted brow coverage."""
import json
import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates, poses, surface
    from .eye_groom import evidence
    from .eye_periocular import texture
else:
    from eye_finish import coordinates, set_coordinates, poses, surface
    from eye_groom import evidence
    from eye_periocular import texture


def lid_grain(rims, width=3072):
    """Short interrupted striae parallel to each rest rim, in millimetres."""
    rng = np.random.default_rng(186)
    out = np.full((width//2, width, 4), .5, 'f')
    out[..., 3] = 1.
    out[..., 1] = 0.
    x = np.linspace(-80., 80., width)
    y = np.linspace(-40., 40., width//2)
    for points, sign in rims:
        order = points[:, 0].argsort()
        lo, hi = points[order[[0, -1]], 0]
        cols = np.flatnonzero((x > lo-2) & (x < hi+2))
        rows = np.flatnonzero((y > points[:, 1].min()-13) & (y < points[:, 1].max()+13))
        xx = x[cols]
        v = sign*(y[rows, None]-np.interp(xx, points[order, 0], points[order, 1]))
        u = (2*xx-hi-lo)/(hi-lo+4.)
        mask = np.clip(1-u**4, 0, 1)*np.clip(v/.9, 0, 1)*np.exp(-((v-3)/5.5)**2)
        field = rng.normal(0, .062, v.shape)
        for _ in range(13):
            freq = rng.uniform(6., 19.)
            phase = rng.uniform(-np.pi, np.pi)
            wave = freq*v+rng.uniform(-2, 2)*xx+1.3*np.sin(.9*xx+phase)
            field += .051*np.sin(wave+phase)*np.cos(xx*rng.uniform(.5, 2.)+phase)
        idx = np.ix_(rows, cols)
        out[..., 0][idx] += mask*field
        out[..., 1][idx] += mask
        out[..., 2][idx] += mask*rng.normal(0., .14, mask.shape)
    return out.clip(0., 1.)


def meniscus(points, upper):
    """Round the octagonal profile and vary film thickness along the rim."""
    rings = points.reshape(-1, 8, 3)
    center = rings.mean(1, keepdims=True)
    t = np.linspace(0., 1., len(rings))[:, None, None]
    amplitude = .045 if upper else .085
    wave = np.sin(7*np.pi*t+.4)+.44*np.sin(15*np.pi*t)
    scale = 1+np.sin(np.pi*t)**2*(amplitude*(1+wave))
    return (center+(rings-center)*scale).reshape(-1, 3)


def density_delta(base, full, confidence, secondary):
    """Move only the cross sections toward the full-density key."""
    factor = (.19+.36*np.sqrt(np.clip(confidence, 0, 1)))*(.9 if secondary else .56)
    change = full-base
    return (change-change.mean(2, keepdims=True))*factor[:, None, None, None]


def skin_finish(skin, rims):
    tree = skin.active_material.node_tree
    new, link = tree.nodes.new, tree.links.new
    old = next(n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image
               and n.image.name == 'Fitted orbital creases')
    rest = old.inputs['Vector'].links[0].from_socket
    atlas = new('ShaderNodeTexImage')
    atlas.image = texture(lid_grain(rims), 'P18 eyelid microstructure')
    atlas.extension = 'EXTEND'
    link(rest, atlas.inputs[0])
    split = new('ShaderNodeSeparateColor')
    link(atlas.outputs[0], split.inputs[0])
    depth = new('ShaderNodeSeparateXYZ')
    link(rest, depth.inputs[0])
    shader = surface(skin)
    bump = new('ShaderNodeBump')
    bump.label = 'Lid microfolds'
    bump.inputs['Distance'].default_value = .000041
    link(depth.outputs[2], bump.inputs['Strength'])
    link(split.outputs[0], bump.inputs['Height'])
    normal = shader.inputs['Normal']
    link(normal.links[0].from_socket, bump.inputs['Normal'])
    link(bump.outputs[0], normal)
    rough = shader.inputs['Roughness']
    variation = new('ShaderNodeMath')
    variation.operation = 'MULTIPLY_ADD'
    variation.inputs[1].default_value = .31
    variation.inputs[2].default_value = -.155
    link(split.outputs[2], variation.inputs[0])
    add = new('ShaderNodeMath')
    add.operation = 'MULTIPLY_ADD'
    add.use_clamp = True
    link(variation.outputs[0], add.inputs[0])
    link(depth.outputs[2], add.inputs[1])
    link(rough.links[0].from_socket, add.inputs[2])
    link(add.outputs[0], rough)


def build(scene, folder):
    rims = []
    for side in ('left', 'right'):
        for upper in (False, True):
            obj = scene.objects[side+'_tearline'+('_upper' if upper else '')]
            rest = coordinates(obj.data.shape_keys.reference_key.data)
            rims.append((rest.reshape(-1, 8, 3).mean(1)*1000, 1 if upper else -1))
            for block in poses(obj):
                set_coordinates(block, meniscus(coordinates(block), upper))
            for poly in obj.data.polygons:
                poly.use_smooth = True
            if not any(m.type == 'SUBSURF' for m in obj.modifiers):
                mod = obj.modifiers.new('Smooth tear reflections', 'SUBSURF')
                mod.levels = mod.render_levels = 1
                # Visibility rays must use the final smoothed vertex normals.
                obj.modifiers.move(len(obj.modifiers)-1, 0)
    skin_finish(scene.objects['skin'], rims)
    report = {}
    for name in ('brow', 'Brow undercoat'):
        obj = scene.objects[name]
        keys = obj.data.shape_keys.key_blocks
        base = coordinates(keys[0].data).reshape(-1, 6, 4, 3)
        full = coordinates(keys['Full density'].data).reshape(base.shape)
        confidence = evidence(base[:, 0].mean(1), folder.parent/'evidence.npz')[0]
        delta = density_delta(base, full, confidence, name != 'brow')
        for block in [obj.data.vertices]+[k.data for k in keys if k.name != 'Full density']:
            set_coordinates(block, coordinates(block)+delta.reshape(-1, 3))
        def width(p):
            return float(np.linalg.norm(p-p.mean(2, keepdims=True), axis=3).mean()*1e6)
        report[name] = dict(strands=len(base), before_um=width(base), after_um=width(base+delta))
    (folder/'coverage.json').write_text(json.dumps(report, indent=2))
    scene['P18'] = True
