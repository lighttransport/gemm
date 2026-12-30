"""Sample portrait detail at GNM landmarks. Low contrast means unknown hair flow."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from .eye_expression import landmarks
from .reference import Camera


def brow_field(rgb):
    # Remove broad lighting before measuring narrow dark structures. The structure
    # tensor gives an unoriented tangent, avoiding sign flips at vertical strands.
    y = rgb @ np.array([.2126, .7152, .0722])
    low = gaussian_filter(y, 3.)
    dark = np.maximum(0., (low-gaussian_filter(y, .65))/(low+.06))
    gy, gx = np.gradient(dark)
    xx, xy, yy = [gaussian_filter(v, 2.) for v in (gx*gx, gx*gy, gy*gy)]
    amplitude = np.hypot(xx-yy, 2*xy)
    coherence = amplitude/(xx+yy+.000004)
    strength = np.clip((gaussian_filter(dark, 2.)-.012)/.052, 0., 1.)
    return np.stack((strength*coherence, (yy-xx)/(amplitude+1e-9),
                     -2*xy/(amplitude+1e-9)))


def project(scene, output):
    config = json.loads((scene/'scene.json').read_text())
    params = dict(config['camera'])
    params.pop('units', None)
    params['rotation'] = np.array(params['rotation'])
    camera = Camera(**params)
    rgb = np.asarray(Image.open(scene/'accessory_source.png').convert('RGB'), float)/255
    with np.load(scene/'scene_assets.npz') as assets:
        anchors = landmarks(assets)[:10].reshape(2, 5, 3)
    xy, depth = camera.project(anchors)
    if np.any(depth <= 0):
        raise ValueError('Invalid portrait camera')
    field = brow_field(rgb)
    # Export only narrow per-brow windows, never the original portrait.
    regions = []
    for arc in xy:
        x, y = np.meshgrid(np.linspace(arc[:, 0].min(), arc[:, 0].max(), 128),
                           np.linspace(arc[:, 1].min()-20, arc[:, 1].max()+20, 64))
        sample = np.stack([map_coordinates(channel, [y, x], order=1) for channel in field])
        regions.append(np.array([x, y, *sample], np.float32))
    np.savez_compressed(output, regions=regions, camera=json.dumps(config['camera']))
    return [round(float(r[2].mean()), 4) for r in regions]


if __name__ == '__main__':
    print(project(*map(Path, sys.argv[1:])))
