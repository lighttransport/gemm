"""P5 lower lid section, tear recovery and regional relief for the packed P4 rig."""
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .eye_finish import coordinates, set_coordinates, poses, surface, signal, multiply_color
    from .eye_periocular import texture
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eye_finish import coordinates, set_coordinates, poses, surface, signal, multiply_color
    from eye_periocular import texture


def relief(atlas):
    """Extend attenuation onto the temples and upper cheek in the 160 x 80 mm atlas."""
    h, w = atlas.shape[:2]
    y, x = np.ogrid[-40:40:complex(h), -80:80:complex(w)]
    lateral = np.exp(-((abs(x)-51)/24)**4-((y+3)/31)**4)
    cheek = np.exp(-((abs(x)-32)/19)**4-((y+19)/14)**4)
    # Keep the clip border neutral and the bridge and central lid unchanged.
    fade = np.clip((80-abs(x))/10, 0, 1)*np.clip((40-abs(y))/9, 0, 1)
    weight = fade*np.maximum(.58*lateral, .43*cheek)
    result = atlas.copy()
    result[..., 1] += (1-atlas[..., 1])*weight
    result[..., 0] += (1-atlas[..., 0])*weight*.55
    return result


def margin_weights(rest):
    rings = rest.reshape(-1, 24, 3)
    center = rings.mean(1)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
    t = arc/arc[-1]
    # The existing punctum sits at 87% of the temple-to-nose path.
    return np.sin(np.pi*t)**2*np.clip((.82-t)/.12, 0., 1.)


def shelf(points, weight):
    """Flatten the round lower margin superiorly and round its anterior lip."""
    rings = points.reshape(-1, 24, 3)
    center = rings.mean(1, keepdims=True)
    offset = rings-center
    radius = np.maximum(abs(offset[..., 1]).max(1, keepdims=True), 1e-9)
    top = np.clip(offset[..., 1]/radius, 0., 1.)
    delta = np.zeros_like(offset)
    delta[..., 1] = -.22*radius*top**3
    delta[..., 2] = .15*offset[..., 2]*top
    delta -= delta.mean(1, keepdims=True)
    return (rings+weight[:, None, None]*delta).reshape(-1, 3)


def finish(scene, side):
    ctrl = scene.objects['Eye Controls']
    margin = scene.objects[side+'_lid_margin']
    rest = coordinates(margin.data.shape_keys.reference_key.data)
    weight = margin_weights(rest)
    for data in poses(margin):
        set_coordinates(data, shelf(coordinates(data), weight))
    margin.data.materials[0] = margin.active_material.copy()
    rings = rest.reshape(-1, 24, 3)
    y = rings[..., 1]-rings[..., 1].mean(1, keepdims=True)
    inner = np.clip(.5+y/.00045, 0., 1.)*weight[:, None]
    multiply_color(margin, 1+inner.reshape(-1, 1)*[.08, -.09, -.055], 'Waterline flush')
    # The lower reservoir stays smoother than the thinner upper film.
    for suffix, dry, refreshed in [('_tearline', .052, .023), ('_tearline_upper', .062, .032),
                                   ('_lid_margin', .105, .059)]:
        obj = scene.objects[side+suffix]
        shader = surface(obj)
        coat = suffix == '_lid_margin'
        shader.inputs['Coat IOR' if coat else 'IOR'].default_value = 1.336
        socket = shader.inputs['Coat Roughness' if coat else 'Roughness']
        socket.driver_remove('default_value')
        signal(socket, ctrl, f'{dry}-({dry}-{refreshed})*min(1,max(w,b+d))',
               w=side+'_film_refresh', b='blink', d=side+'_blink')


def build(destination):
    import bpy
    scene = bpy.context.scene
    if destination.exists() or 'P4' not in scene or 'P5' in scene:
        raise ValueError('Expected P4 and a fresh destination')
    scene.frame_set(1)
    nodes = scene.objects['skin'].active_material.node_tree.nodes
    name = 'Orbital attenuation and grain'
    atlas = next(n for n in nodes if n.type == 'TEX_IMAGE' and n.image and n.image.name == name)
    old = atlas.image
    w, h = old.size
    data = np.empty((h, w, 4), np.float32)
    old.pixels.foreach_get(data.ravel())
    old.name = 'P4 attenuation'
    atlas.image = texture(relief(data), name)
    for side in ('left', 'right'):
        finish(scene, side)
    scene.render.resolution_x = 864
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene['P5'] = 'Lower waterline, post-blink tear roughness and regional skin relief'
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(destination.resolve()))


if __name__ == '__main__':
    build(Path(sys.argv[-1]))
