"""Transfer P11 observations to a packed portrait without disturbing fixation."""
import json
import numpy as np

if __package__:
    from .eye_identity import contrast
    from .eye_finish import poses, coordinates, set_coordinates
    from .eye_performance import aim
    from .eye_periocular import texture
else:
    from eye_identity import contrast
    from eye_finish import poses, coordinates, set_coordinates
    from eye_performance import aim
    from eye_periocular import texture


def build(scene, folder):
    ctrl = scene.objects['Eye Controls']
    # Export evaluated controls for the numeric multi-portrait replay.
    skin = scene.objects['skin']
    flags = [mod.show_viewport for mod in skin.modifiers]
    frames = []
    try:
        for mod in skin.modifiers:
            mod.show_viewport = False
        for frame in range(1, scene.frame_end+1):
            scene.frame_set(frame)
            frames.append({side: {k: float(ctrl[k]+ctrl[side+'_'+k])
                                  for k in ('yaw', 'pitch', 'blink')} for side in ('left', 'right')})
    finally:
        for mod, flag in zip(skin.modifiers, flags):
            mod.show_viewport = flag
        scene.frame_set(1)
    (folder.parent/'controls.json').write_text(json.dumps(frames))
    with np.load(folder/'identity.npz') as data:
        for side, row in json.loads(str(data['report'])).items():
            margin = scene.objects[side+'_lid_margin']
            for block in poses(margin):
                rings = coordinates(block).reshape(-1, 24, 3)
                center = rings.mean(1, keepdims=True)
                factor = (row['rim_scale']-1)*np.sin(np.linspace(0., np.pi, len(rings)))**2
                rings[..., 1] += factor[:, None]*(rings[..., 1]-center[..., 1])
                set_coordinates(block, rings)
            if 'joint' not in row:
                continue
            fit = row['joint']
            shell = scene.objects[f'eye2_{side}_shell']
            shell['fitted_radius_m'] = fit['radius_m']
            shell['fitted_center_m'] = fit['center_m']
            obj = scene.objects[f'eye2_{side}_iris']
            nodes = obj.active_material.node_tree.nodes
            tag = side+' observed stromal contrast'
            prior = next((n for n in nodes if n.type == 'TEX_IMAGE' and n.image and n.image.name == tag), None)
            shell['supported_arc'] = row['supported_arc']
            if prior is None:
                contrast(obj, side, data[side])
            else:
                rgba = np.ones((*data[side].shape, 4), np.float32)
                rgba[..., :3] = .8*(1+.74*data[side][..., None])
                prior.image = texture(rgba, 'P11 '+tag)
            basis = np.array(scene.objects[side+' eye axes'].matrix_basis.to_3x3())
            angles = aim(basis.T@np.array(shell['eye2_axis']), basis.T@np.array(fit['axis']))
            if np.max(abs(angles)) < 6.:
                for name, value in zip(('yaw','pitch'), angles):
                    d = ctrl.animation_data.drivers.find(f'["{side}_{name}"]').driver
                    d.expression = d.expression.split('+(1-weight)*')[0]+f'+(1-weight)*({value:.7f})'
                    if not d.is_simple_expression:
                        raise ValueError(d.expression)
    scene['P11'] = True
