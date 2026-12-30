"""Measure visible shell coverage against frozen source masks by camera rays."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


def opening(scene, staged, evidence):
    scene.frame_set(1)
    scene.objects['Gaze Target']['fixation'] = 0.
    scene.objects['Gaze Target'].update_tag()
    for mod in scene.objects['skin'].modifiers:
        mod.show_viewport = mod.type in ('HOOK','SUBSURF')
        if mod.type == 'SUBSURF':
            mod.levels = 1
    graph = bpy.context.evaluated_depsgraph_get()
    def tree(name):
        obj = scene.objects[name].evaluated_get(graph)
        return BVHTree.FromPolygons([obj.matrix_world@v.co for v in obj.data.vertices],
                                    [p.vertices[:] for p in obj.data.polygons])
    skin = tree('skin')
    camera = json.loads((staged/'scene.json').read_text())['camera']
    origin = Vector(camera['origin'])
    rotation = np.asarray(camera['rotation']).T
    report = {}
    with np.load(evidence) as data:
        for side, record in json.loads(str(data['report'])).items():
            x,y,w = record['box']
            shell = tree('eye2_'+side+'_shell')
            actual = np.zeros((w,w),bool)
            for j,i in np.ndindex(w,w):
                v = (camera['cy']-y-j-.5)/(camera.get('focal_y') or camera['focal'])
                u = (x+i+.5-camera['cx']+camera.get('skew',0)*v)/camera['focal']
                ray = Vector(rotation@[u,v,-1.]).normalized()
                distance = shell.ray_cast(origin,ray)[3]
                if distance is not None:
                    actual[j,i] = skin.ray_cast(origin,ray,distance)[0] is None
            mask = data[side+'_mask'].astype(bool)
            report[side] = dict(overlap=float((mask&actual).sum()/max(1,(mask|actual).sum())),
                                visible_pixels=int(actual.sum()))
    return report


if __name__ == '__main__':
    staged, evidence, dest = map(Path, sys.argv[-3:])
    dest.write_text(json.dumps(opening(bpy.context.scene, staged, evidence),indent=2))
