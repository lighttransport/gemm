"""P3.4–3.6 optical pass for a packed, animated layered portrait."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .eye_finish import signal, surface
    from .eye_periocular import texture
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eye_finish import signal, surface
    from eye_periocular import texture


def follow_camera(scene):
    """Use the shot camera for mirror rays, including after a camera switch."""
    for name, receiver in [('Corneal visibility', 'eye2_left_shell'),
                           ('Tear film visibility', 'left_tearline')]:
        graph = scene.objects[receiver].modifiers[name].node_group
        cameras = [node for node in graph.nodes if node.type == 'OBJECT_INFO'
                   and node.inputs['Object'].default_value is not None
                   and node.inputs['Object'].default_value.type == 'CAMERA']
        if len(cameras) != 1:
            raise ValueError(f'Expected one fixed camera on {name}')
        info = cameras[0]
        active = graph.nodes.new('GeometryNodeInputActiveCamera')
        active.location = info.location.x-210, info.location.y
        graph.links.new(active.outputs[0], info.inputs['Object'])


def layers(tree, array, name):
    rgba = np.ones((*array.shape[:2], 4), np.float32)
    rgba[:, :, :3] = array
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.label = name
    tex.image = texture(rgba, name)
    tex.interpolation = 'Linear'
    split = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(tex.outputs['Color'], split.inputs[0])
    return split.outputs


def gain(tree, socket, terms):
    """Multiply the existing fitted signal by one plus a sum of spectral contributions."""
    total = tree.nodes.new('ShaderNodeCombineXYZ')
    for axis in total.inputs:
        axis.default_value = 1.
    base = total.outputs[0]
    for field, rgb in terms:
        scale = tree.nodes.new('ShaderNodeVectorMath')
        scale.operation = 'SCALE'
        scale.inputs[0].default_value = rgb
        tree.links.new(field, scale.inputs['Scale'])
        add = tree.nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        tree.links.new(base, add.inputs[0])
        tree.links.new(scale.outputs[0], add.inputs[1])
        base = add.outputs[0]
    multiply = tree.nodes.new('ShaderNodeVectorMath')
    multiply.operation = 'MULTIPLY'
    tree.links.new(socket.links[0].from_socket, multiply.inputs[0])
    tree.links.new(base, multiply.inputs[1])
    tree.links.new(multiply.outputs[0], socket)


def bump(tree, target, field, distance, title):
    node = tree.nodes.new('ShaderNodeBump')
    node.label = title
    node.inputs['Distance'].default_value = distance
    if target.links:
        tree.links.new(target.links[0].from_socket, node.inputs['Normal'])
    tree.links.new(field, node.inputs['Height'])
    tree.links.new(node.outputs['Normal'], target)


def iris(obj, data):
    tree = obj.active_material.node_tree
    channels = layers(tree, data, obj.name+' microstructure')
    def centered(channel):
        op = tree.nodes.new('ShaderNodeMath')
        op.operation = 'SUBTRACT'
        op.inputs[1].default_value = .5
        tree.links.new(channel, op.inputs[0])
        return op.outputs[0]
    shader = surface(obj)
    gain(tree, shader.inputs['Base Color'], [
        (centered(channels[0]), (1.06, 1.08, 1.03)),
        (centered(channels[1]), (.27, .015, -.25))])
    bump(tree, shader.inputs['Normal'], channels[2], .000032, 'Crypt and fibre relief')


def sclera(obj, data):
    tree = obj.active_material.node_tree
    fine, deep, halo = layers(tree, data, obj.name+' vascular depths')
    shader = surface(obj)
    gain(tree, shader.inputs['Base Color'], [
        (fine, (.02, -.16, -.15)), (deep, (-.08, -.21, -.13)),
        (halo, (.03, -.21, -.20))])
    # Keep fine vessels below the wet interface. Only the broad tissue halo
    # perturbs its reflection, so capillary edges do not sparkle like glass.
    bump(tree, shader.inputs['Normal'], fine, .000012, 'Superficial vessels')
    bump(tree, shader.inputs['Coat Normal'], halo, .000006, 'Wet conjunctiva')
    scatter = tree.nodes.new('ShaderNodeMath')
    scatter.operation = 'MULTIPLY_ADD'
    scatter.inputs[1].default_value = .14
    scatter.inputs[2].default_value = shader.inputs['Subsurface Weight'].default_value
    tree.links.new(deep, scatter.inputs[0])
    tree.links.new(scatter.outputs[0], shader.inputs['Subsurface Weight'])


def wetness(blinks, fps):
    """A keyed tear-film prior. Refresh at closure, then decay after reopening."""
    state = 0.
    decay = np.exp(-1./(.53*fps))
    for value in blinks:
        state = max(float(np.clip(value, 0., 1.)), state*decay)
        yield state


def film(scene, side, history):
    obj = scene.objects[f'eye2_{side}_shell']
    tree = obj.active_material.node_tree
    control = scene.objects['Eye Controls']
    name = side+'_film_refresh'
    control[name] = 0.
    control.id_properties_ui(name).update(min=0., max=1.)
    for i, value in enumerate(wetness(history, scene.render.fps/scene.render.fps_base), 1):
        control[name] = float(value)
        control.keyframe_insert(f'["{name}"]', frame=i)
    # The fitted transmission IOR models the bulk cornea. The external
    # highlight sees the air/tear interface instead.
    if 'Fresnel' in tree.nodes:
        tree.nodes['Fresnel'].inputs['IOR'].default_value = 1.336
    glass = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'
                 and n.inputs['Transmission Weight'].default_value > .9)
    for socket, roughness in [(glass.inputs['Roughness'], .015),
                              (surface(obj).inputs['Coat Roughness'], .041)]:
        socket.driver_remove('default_value')
        signal(socket, control, f'{roughness}*(1-.45*max(w,min(1,b+d)))',
               w=name, b='blink', d=side+'_blink')


def build(archive, destination):
    import bpy
    scene = bpy.context.scene
    if destination.exists() or 'P3' not in scene or 'optical_detail' in scene:
        raise ValueError('Expected a fresh P3.3 portrait and new output file')
    scene.frame_set(1)
    if 'default_hdri' not in scene:
        follow_camera(scene)
    control = scene.objects['Eye Controls']
    action = control.animation_data.action
    slot = control.animation_data.action_slot
    curves = {curve.data_path: curve for layer in action.layers for strip in layer.strips
              for bag in strip.channelbags if bag.slot == slot for curve in bag.fcurves}
    with np.load(archive) as arrays:
        for side in ('left', 'right'):
            eye = scene.objects['eye2_'+side+'_iris']
            eye['optical_seed'] = int(arrays[side+'_seed'])
            iris(eye, arrays[side+'_iris'])
            sclera(scene.objects['eye2_'+side+'_shell'], arrays[side+'_vessels'])
            def channel(prop, frame):
                path = f'["{prop}"]'
                return curves[path].evaluate(frame) if path in curves else control[prop]
            values = [channel('blink', f)+channel(side+'_blink', f)
                      for f in range(1, scene.frame_end+1)]
            film(scene, side, values)
    scene['optical_detail'] = 'Polar iris, active camera, refreshed tear film, vascular layers'
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(destination.resolve()))


if __name__ == '__main__':
    build(*map(Path, sys.argv[sys.argv.index('--')+1:]))
