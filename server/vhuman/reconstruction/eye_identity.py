"""Apply supported polar measurements and calibrated neutral aim to a P7 rig."""
import json
import numpy as np

if __package__:
    from .eye_finish import coordinates, surface
    from .eye_performance import aim
    from .eye_periocular import texture
else:
    from eye_finish import coordinates, surface
    from eye_performance import aim
    from eye_periocular import texture


def apply(scene, path):
    ctrl = scene.objects['Eye Controls']
    with np.load(path) as arrays:
        records = json.loads(str(arrays['report']))
        for side, row in records.items():
            shell = scene.objects['eye2_'+side+'_shell']
            fit = row['sphere']
            shell['fitted_radius_m'] = fit['radius_m']
            shell['fitted_center_m'] = fit['center_m']
            shell['supported_arc'] = row['supported_arc']
            if row['circle'] is None:
                continue
            obj = scene.objects['eye2_'+side+'_iris']
            contrast(obj, side, arrays[side])
            # Calibrate only the unfixed source pose. Live fixation keeps its
            # exact target and the contact-tested shell center and radius.
            basis = np.array(scene.objects[side+' eye axes'].matrix_basis.to_3x3())
            angles = aim(basis.T@np.array(shell['eye2_axis']), basis.T@np.array(fit['axis']))
            for name, value in zip(('yaw', 'pitch'), angles):
                curve = ctrl.animation_data.drivers.find(f'["{side}_{name}"]')
                driver = curve.driver
                expr = driver.expression+f'+(1-weight)*({float(value):.7f})'
                if len(expr) >= 255:
                    raise ValueError('Source pose exceeds driver length')
                driver.expression = expr
                if not driver.is_simple_expression:
                    raise ValueError(expr)
    ctrl['brow_density'] = float(np.clip(np.mean([v['brow'] for v in records.values()])-.035, 0., .62))
    for layer, source in [('lash', 'Lash motion'), ('Fine lashes', 'Fine lash motion')]:
        roots = coordinates(scene.objects[source].data.shape_keys.reference_key.data)[::10]
        radii = scene.objects[layer].data.attributes['radius'].data
        values = np.empty(len(radii), np.float32)
        radii.foreach_get('value', values)
        for side, sign in [('left', 1), ('right', -1)]:
            selected = roots[:, 0]*sign > 0
            values.reshape(-1, 10)[selected] *= np.clip(.79+.34*records[side]['lash'], .8, 1.08)
        radii.foreach_set('value', values)
    scene['P8'] = True


def contrast(obj, side, detail):
    tree = obj.active_material.node_tree
    rgba = np.ones((*detail.shape, 4), np.float32)
    rgba[..., :3] += .74*detail[..., None]
    rgba[..., :3] *= .8
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = texture(rgba, side+' observed stromal contrast')
    multiply = tree.nodes.new('ShaderNodeMixRGB')
    multiply.blend_type = 'MULTIPLY'
    multiply.inputs[0].default_value = 1.
    gain = tree.nodes.new('ShaderNodeVectorMath')
    gain.operation = 'SCALE'
    gain.inputs['Scale'].default_value = 1.25
    tree.links.new(tex.outputs[0], gain.inputs[0])
    color = surface(obj).inputs['Base Color']
    tree.links.new(color.links[0].from_socket, multiply.inputs[1])
    tree.links.new(gain.outputs[0], multiply.inputs[2])
    tree.links.new(multiply.outputs[0], color)
