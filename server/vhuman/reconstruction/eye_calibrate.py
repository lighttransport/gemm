"""Bounded per-eye reflectance fit. Evaluate the proposal against a matched camera crop."""
import json
from pathlib import Path
import sys

import numpy as np


def region_masks(shape, aperture, circle, xy):
    h, w = shape
    y, x = np.mgrid[:h, :w]+.5
    x, y = x-xy[0], y-xy[1]
    cols, top, bottom = np.asarray(aperture).T
    cx, cy, r = circle
    ok = ((x > cols[0]) & (x < cols[-1]) & (y > np.interp(x, cols, top)+.14*r)
          & (y < np.interp(x, cols, bottom)-.14*r))
    d = np.hypot(x-cx, y-cy)/r
    return {'iris': ok & (d > .58) & (d < .87),
            'shell': ok & (d > 1.28) & (d < 1.95)}


def color_stat(rgb, mask):
    # Channel medians reject compact corneal reflections.
    if np.count_nonzero(mask) < 30:
        raise ValueError('Insufficient source coverage')
    return np.median(rgb[mask], axis=0)


def proposal(want, got):
    # Constrain exposure compensation and chromatic adaptation separately.
    log_ratio = np.log((want+.005)/(got+.005))
    neutral = log_ratio.mean()
    return np.exp(np.clip(neutral*.6, -.19, .19)+np.clip((log_ratio-neutral)*.45, -.085, .085))


def image_rgb(path):
    import bpy
    im = bpy.data.images.load(str(path.resolve()), check_existing=False)
    try:
        w, h = im.size
        pixels = np.empty((h, w, 4), np.float32)
        im.pixels.foreach_get(pixels.ravel())
        return pixels[::-1, :, :3].copy()
    finally:
        bpy.data.images.remove(im)


def calibrate(scene, folder, staged, audit, subject):
    import bpy
    from mathutils import Matrix
    from eye_camera import camera, prepare

    record = json.loads((audit/(subject+'.json')).read_text())
    evidence = json.loads((audit/'support.json').read_text())[subject]
    cam = json.loads((staged/'scene.json').read_text())['camera']
    original = scene.camera
    scene.frame_set(1)
    target = scene.objects['Gaze Target']
    fixation = target['fixation']
    target['fixation'] = 0.
    target.update_tag()
    bpy.context.view_layer.update()
    photo = image_rgb(staged/'accessory_source.png')
    x, y = np.mean([np.array(record[s]['box'][:2])+record[s]['box'][2]/2
                    for s in ['left', 'right']], axis=0).round().astype(int)
    w, h = 384, 152
    left, top = x-w//2, y-h//2
    ref = photo[top:top+h, left:left+w]
    if ref.shape[:2] != (h, w) or cam.get('skew') or cam.get('focal_y') not in (None, cam['focal']):
        raise ValueError('Expected a frontal portrait with square pixels')
    obj = camera(scene)
    obj.location = cam['origin']
    obj.rotation_euler = Matrix(cam['rotation']).transposed().to_euler()
    obj.data.lens = cam['focal']*obj.data.sensor_width/w
    obj.data.shift_x = (x-cam['cx'])/w
    obj.data.shift_y = (cam['cy']-y)/w
    prepare(scene, w, h, 32)

    def render(label):
        path = folder/(label+'.png')
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)
        return image_rgb(path)

    baseline = render('source_view')
    fits = []
    for side in ('left', 'right'):
        if evidence[side]['supported_arc_fraction'] < .4:
            continue
        row = record[side]
        xy = np.asarray(row['box'][:2])-[left, top]
        masks = region_masks((h, w), row['aperture'], evidence[side]['iris']['circle'], xy)
        for part, mask in masks.items():
            if mask.sum() < 30:
                continue
            source, before = [color_stat(img, mask) for img in (ref, baseline)]
            gain = proposal(source, before)
            tree = scene.objects[f'eye2_{side}_{part}'].active_material.node_tree
            socket = tree.nodes['Principled BSDF'].inputs['Base Color']
            node = tree.nodes.new('ShaderNodeVectorMath')
            node.operation = 'MULTIPLY'
            node.label = 'Bounded portrait reflectance'
            node.inputs[1].default_value = gain
            tree.links.new(socket.links[0].from_socket, node.inputs[0])
            tree.links.new(node.outputs[0], socket)
            fits.append((side+'_'+part, node, mask, source, before, gain))
    candidate = render('candidate')
    results = {}
    for key, node, mask, source, before, gain in fits:
        after = color_stat(candidate, mask)
        err0, err1 = [float(abs(v-source).mean()) for v in (before, after)]
        keep = err1 < .98*err0
        if not keep:
            node.inputs[1].default_value = (1., 1., 1.)
        results[key] = dict(before=err0, after=err1, kept=keep, gain=gain.tolist(),
                            samples=int(mask.sum()))
    render('selected')
    (folder/'calibration.json').write_text(json.dumps(results, indent=2))
    target['fixation'] = fixation
    target.update_tag()
    scene.camera = original
    bpy.data.objects.remove(obj, do_unlink=True)
    scene.frame_set(1)


if __name__ == '__main__':
    import bpy
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eye_camera import pack
    out, stage, reports, name = sys.argv[sys.argv.index('--')+1:]
    calibrate(bpy.context.scene, Path(out), Path(stage), Path(reports), name)
    pack(bpy.context.scene, Path(out)/'final.blend')
