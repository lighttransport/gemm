"""P15. Combine the portrait's low-frequency light and binocular highlights."""
import json
import numpy as np


def key_direction(light, reflections):
    axis = np.array(light['key'])
    glints = [np.array(v) for v in reflections.values() if v is not None]
    if len(glints) == 2 and glints[0]@glints[1] > .9:
        mean = np.mean(glints, axis=0)
        if axis@mean > .65:
            axis = .65*axis+.35*mean
    length = np.linalg.norm(axis)
    return axis/length if length > .1 and axis[2] > 0 else None


def build(scene, folder):
    import bpy
    light = json.loads((folder/'light.json').read_text())
    reflections = json.loads((folder.parent/'P12'/'reflection.json').read_text())
    axis = key_direction(light, reflections)
    if axis is not None:
        # Only a broad diffuse fill. Retain the fitted environment and its
        # ray-validated corneal reflections when moving the light.
        data = bpy.data.lights.new('Portrait fill', 'AREA')
        data.shape = 'DISK'
        data.size = .61
        data.energy = 1.25
        obj = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(obj)
        obj.location = axis*.84
        obj.rotation_euler = (-obj.location).to_track_quat('-Z', 'Y').to_euler()
        obj.visible_glossy = False
        obj.visible_transmission = False
        scene['portrait_key'] = axis.tolist()
    scene['P15'] = True
