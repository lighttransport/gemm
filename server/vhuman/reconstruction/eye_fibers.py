"""P13. Source-conditioned relief, animated follicles and facial down."""
import json
import numpy as np

if __package__:
    from .eye_finish import coordinates, poses, set_coordinates, surface
    from .eye_groom import evidence, key_follow
    from .eye_macro import pixels, smooth
    from .eye_progression import corrective
else:
    from eye_finish import coordinates, poses, set_coordinates, surface
    from eye_groom import evidence, key_follow
    from eye_macro import pixels, smooth
    from eye_progression import corrective


def regional(p, rgb, cam):
    q = (p-cam['origin'])@np.array(cam['rotation']).T
    u = cam['cx']-cam['focal']*q[:, 0]/q[:, 2]
    v = cam['cy']+cam['focal']*q[:, 1]/q[:, 2]
    gray = rgb.mean(2)
    band = abs(gray-smooth(smooth(gray)))
    for _ in range(5):
        band = smooth(band)
    i, j = np.rint(u).astype(int), np.rint(v).astype(int)
    x, y, z = (p*1000).T
    gate = np.clip((z+75)/38, 0, 1)*np.clip((y+50)/25, 0, 1)
    valid = (i >= 0) & (j >= 0) & (i < gray.shape[1]) & (j < len(gray))
    contrast = np.zeros_like(x)
    contrast[valid] = np.clip(band[j[valid], i[valid]]/.017, 0, 1)
    broad = np.maximum(np.clip((y-17)/19, 0, 1), np.clip((abs(x)-45)/12, 0, 1))
    attenuation = gate*(.11+.39*broad)*(1-.5*contrast)
    oil = .047+gate*(.036*np.exp(-(x/22)**2)+.028*np.exp(-((y-34)/18)**2))
    return np.column_stack((1-attenuation, oil, 1+.10*gate*(1-broad)))


def condition(scene, skin, p, rgb, cam):
    values = regional(p, rgb, cam)
    attr = skin.data.attributes.new('Regional finish', 'FLOAT_VECTOR', 'POINT')
    attr.data.foreach_set('vector', values.astype('f').ravel())
    tree = skin.active_material.node_tree
    node = tree.nodes.new('ShaderNodeAttribute')
    node.attribute_name = attr.name
    split = tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(node.outputs['Vector'], split.inputs[0])
    shader = surface(skin)
    tree.links.new(split.outputs[1], shader.inputs['Coat Weight'])
    def scale(socket, channel):
        op = tree.nodes.new('ShaderNodeMath')
        op.operation = 'MULTIPLY'
        if socket.links:
            tree.links.new(socket.links[0].from_socket, op.inputs[0])
        else:
            op.inputs[0].default_value = socket.default_value
        tree.links.new(split.outputs[channel], op.inputs[1])
        tree.links.new(op.outputs[0], socket)
    scale(shader.inputs['Subsurface Weight'], 2)
    for node in list(tree.nodes):
        if node.type == 'DISPLACEMENT':
            scale(node.inputs['Scale'], 0)
        if node.type == 'NORMAL_MAP':
            scale(node.inputs['Strength'], 0)
    x, y, z = (p*1000).T
    band = np.exp(-((y-30)/9)**2-(x/52)**4)*np.clip((z+70)/35, 0, 1)
    delta = np.column_stack((0*x, -.00005*band*(y-30), .000086*band*np.sin(1.3*y+.003*x*x)))
    corrective(skin, 'Frontal compression', p, delta, scene.objects['Eye Controls'],
               'min(1,max(0,l+.3*s))', l='brow_lift', s='soft_smile')


def strands(scene, source, ids, offsets, name, color):
    import bpy
    keys = source.data.shape_keys
    p = coordinates(keys.reference_key.data)
    xyz = offsets+p[ids, None, :]
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.parent = source.parent
    obj.matrix_world = source.matrix_world.copy()
    faces = [(i+j, i+(j+1)%4, i+4+(j+1)%4, i+4+j)
             for i in range(0, len(ids)*8, 8) for j in range(4)]
    mesh.from_pydata(xyz.reshape(-1, 3).tolist(), [], faces)
    mesh.update()
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mesh.materials.append(mat)
    surface(obj).inputs['Base Color'].default_value = (*color, 1.)
    surface(obj).inputs['Roughness'].default_value = .53
    obj.shape_key_add(name='Basis')
    for key in list(keys.key_blocks)[1:]:
        movement = (coordinates(key.data)-p)[ids]
        if np.any(movement):
            key_follow(obj, key.name, xyz+movement[:, None, :], keys, key.path_from_id('value'), key.slider_min)


def build(scene, folder):
    import bpy
    skin = scene.objects['skin']
    p = coordinates(skin.data.shape_keys.reference_key.data)
    root = folder.parent
    img = bpy.data.images.load(str((root/'source.png').resolve()))
    rgb = pixels(img)[::-1, :, :3]
    bpy.data.images.remove(img)
    with np.load(root/'evidence.npz') as a:
        cam = json.loads(str(a['camera']))
    condition(scene, skin, p, rgb, cam)
    x, y, z = (p*1000).T
    candidates = np.flatnonzero(np.load(root/'exterior.npy') & (z > -52) & (abs(x) < 65)
                                & (((y < -9) & (y > -43) & (abs(x) > 22)) | ((y > 24) & (y < 53))))
    rng = np.random.default_rng(78)
    ids = rng.choice(candidates, min(900, len(candidates)), replace=False)
    quad = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    def make(source, ids, delta, width, name, color):
        offsets = np.empty((len(ids), 8, 3))
        offsets[:, :4] = quad*width
        offsets[:, 4:] = quad*(.16*width)+delta[:, None, :]
        strands(scene, source, ids, offsets, name, color)
    delta = rng.uniform([-.00022, -.00068, .00026], [.00022, -.00023, .00052], (len(ids), 3))
    make(skin, ids, delta, .000012, 'Vellus', (.39, .21, .115))
    motion = scene.objects['Lash motion']
    hair = coordinates(motion.data.vertices).reshape(-1, 10, 3)
    make(motion, np.arange(len(hair))*10, .42*(hair[:, 1]-hair[:, 0]), .000088,
         'Follicles', (.134, .046, .031))
    for name in ('brow', 'Brow undercoat'):
        obj = scene.objects[name]
        roots = coordinates(obj.data.vertices).reshape(-1, 6, 4, 3)[:, 0].mean(1)
        conf, co, si = evidence(roots, root/'evidence.npz')
        for data in poses(obj):
            a = coordinates(data).reshape(-1, 6, 4, 3)
            center = a.mean(2, keepdims=True)
            tangent = center[:, -1, 0]-center[:, 0, 0]
            angle = .5*np.arctan2(-si, co)-np.arctan2(tangent[:, 1], tangent[:, 0])
            turn = conf*np.clip((angle+np.pi/2)%np.pi-np.pi/2, -.13, .13)
            d = center-center[:, :1]
            out = center+(a-center)*(.84+.22*conf[:, None, None, None])
            out[..., :2] += d[..., [1, 0]]*[-1, 1]*turn[:, None, None, None]
            set_coordinates(data, out)
    for mat in {scene.objects[n].active_material for n in ('lash', 'Fine lashes')}:
        tree = mat.node_tree
        info = tree.nodes.new('ShaderNodeHairInfo')
        fade = tree.nodes.new('ShaderNodeMath')
        fade.operation = 'MULTIPLY_ADD'
        fade.inputs[1].default_value = -.29
        fade.inputs[2].default_value = 1.
        tree.links.new(info.outputs['Intercept'], fade.inputs[0])
        tree.links.new(fade.outputs[0], tree.nodes['Principled BSDF'].inputs['Alpha'])
    scene['P13'] = True
