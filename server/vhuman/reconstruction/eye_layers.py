"""P12. Geometric and optical priors on the animated eye."""
import json
import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates, poses, signal, surface
    from .eye_macro import pixels, smooth
    from .eye_periocular import texture
else:
    from eye_finish import coordinates, set_coordinates, poses, signal, surface
    from eye_macro import pixels, smooth
    from eye_periocular import texture


def sag(r, radius=7.8, q=-.26):
    """Change from spherical to prolate sag, in mm. Blend at the limbus."""
    r = np.clip(r, 0., 5.8)
    def depth(k):
        return r*r/(radius+np.sqrt(radius**2-(1+k)*r*r))
    return (depth(q)-depth(0))*np.clip((5.8-r)/1.6, 0, 1)**2


def vascular(data, seed):
    rng = np.random.default_rng(seed)
    h, w = data.shape[:2]
    field = np.zeros((h, w), np.float32)
    def branch(x, y, dx, length, depth):
        n = max(5, int(length*max(h, w)))
        t = np.linspace(0, 1, n)
        a = x+length*(dx*t+.018*np.sin(9*t))
        b = y+length*t
        for offset in (-1, 0, 1):
            np.maximum.at(field, ((b*h).astype(int).clip(0, h-1),
                                  ((a*w).astype(int)+offset)%w),
                          (.21+.10*depth)*(1-.7*t)*(1-.55*abs(offset)))
        if depth:
            for sign in [-1, 1]:
                k = int(rng.uniform(.4, .86)*n)
                branch(a[k], b[k], dx+sign*rng.uniform(.08, .28), .43*length, depth-1)
    for u in rng.random(39):
        branch(u, .60, rng.uniform(-.12, .12), rng.uniform(.12, .21), 2)
    out = data.copy()
    out[..., 0] = np.maximum(data[..., 0], smooth(field))
    out[..., 2] = np.maximum(data[..., 2], smooth(smooth(field))*.6)
    return out


def glint(rgb, circle):
    """Estimate distant source direction by reflection about the surface normal."""
    x, y, r = circle
    j, i = np.indices(rgb.shape[:2])
    u, v = (i+.5-x)/r, (y-j-.5)/r
    bright = (u*u+v*v < .8) & (rgb.min(2) > .78)
    if not 1 <= bright.sum() <= .08*np.pi*r*r:
        return None
    xy = np.array([u[bright].mean(), v[bright].mean()])*5.8/7.8
    n = np.r_[xy, np.sqrt(1-xy@xy)]
    return (2*n[2]*n-[0, 0, 1]).tolist()


def build(scene, folder):
    import bpy
    ctrl = scene.objects['Eye Controls']
    evidence = folder.parent/'P11'/'identity.json'
    rows = json.loads(evidence.read_text())
    source = folder.parent/'source.png'
    rgb = None
    if source.exists():
        img = bpy.data.images.load(str(source.resolve()))
        rgb = pixels(img)[::-1, :, :3]
        bpy.data.images.remove(img)
    estimates = {}
    for seed, side in enumerate(('left', 'right')):
        circle = rows[side]['circle']
        estimates[side] = glint(rgb, circle) if circle and rgb is not None else None
        obj = scene.objects['eye2_'+side+'_shell']
        axis, c = np.array(obj['eye2_axis']), np.array(obj['eye_center'])
        p = coordinates(obj.data.vertices)
        d = p-c
        r = np.linalg.norm(np.cross(d, axis), axis=1)
        p += axis*(.001*sag(1000*r)*(d@axis > 0))[:, None]
        set_coordinates(obj.data.vertices, p)
        obj.data.update()
        tree = obj.active_material.node_tree
        node = next(n for n in tree.nodes if n.label == obj.name+' vascular depths')
        node.image = texture(vascular(pixels(node.image), seed), 'Conjunctiva '+side)
        add = tree.nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        uv = node.inputs[0]
        tree.links.new(uv.links[0].from_socket if uv.links else
                       tree.nodes.new('ShaderNodeTexCoord').outputs['UV'], add.inputs[0])
        shift = tree.nodes.new('ShaderNodeCombineXYZ')
        for k, prop in enumerate(('yaw', 'pitch')):
            signal(shift.inputs[k], ctrl, 'max(-.006,min(.006,-.00023*(a+b)))',
                   a=prop, b=side+'_'+prop)
        tree.links.new(shift.outputs[0], add.inputs[1])
        tree.links.new(add.outputs[0], uv)
        iris = scene.objects['eye2_'+side+'_iris']
        for name, amount in [('Constrict', -.000026), ('Dilate', .000044)]:
            data = iris.data.shape_keys.key_blocks[name].data
            xyz = coordinates(data)
            radius = np.linalg.norm(np.cross(xyz-c, axis), axis=1)
            v = (radius-radius.min())/np.ptp(radius)
            set_coordinates(data, xyz+axis*(amount*np.sin(np.pi*v)**2)[:, None])
        shader = surface(iris)
        shader.inputs['Subsurface Weight'].default_value = .095
        shader.inputs['Subsurface Scale'].default_value = .00014
        shader.inputs['Subsurface Radius'].default_value = (1., .68, .42)
        for suffix, sign in [('', 1), ('_upper', -1)]:
            tear = scene.objects[side+'_tearline'+suffix]
            data = tear.data.shape_keys.key_blocks['Post blink reservoir'].data
            rings = coordinates(data).reshape(-1, 8, 3)
            t = np.linspace(0, 1, len(rings))
            flux = sign*.12*np.sin(2*np.pi*t)
            area = ((rings-rings.mean(1, keepdims=True))**2).sum((1, 2))
            flux -= (flux@area)/(np.sin(np.pi*t)@area)*np.sin(np.pi*t)
            rings += (rings-rings.mean(1, keepdims=True))*(np.sqrt(1+flux)-1)[:, None, None]
            set_coordinates(data, rings)
        margin = scene.objects[side+'_lid_margin']
        for data in poses(margin):
            rings = coordinates(data).reshape(-1, 24, 3)
            rings[2:-2:2, 5:7] += .23*(rings[2:-2:2].mean(1, keepdims=True)-rings[2:-2:2, 5:7])
            set_coordinates(data, rings)
    (folder/'reflection.json').write_text(json.dumps(estimates, indent=2))
    scene['P12'] = True
