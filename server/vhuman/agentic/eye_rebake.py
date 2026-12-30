"""Rebuild the three scleral maps from one shared vessel tree per side."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ..eye2 import geometry, textures
from ..eye2.bake import linear_to_srgb_u8, u16


def maps(scene, out):
    out.mkdir(exist_ok=True, parents=True)
    report = {}
    for side in ('left', 'right'):
        info = json.loads((scene/f'eye2_{side}.json').read_text())
        dims = geometry.Dims(**{k: info['dims'][k] for k in geometry.Dims.__annotations__}).check()
        params = json.loads((scene/info['params']).read_text())
        m = info['measured']
        tint = np.array(params['cornea'].get('limbus_color', [.85, .89, 1.]))
        colors = textures.ScleraColors(np.array(m['near']), np.array(m['far']), tint)
        h, w = 1024, 3072
        albedo, height, deep, fine, branches = textures.sclera_maps(
            dims, colors, info['seed'], vascularity=info['vascularity'], coverage=info['coverage'],
            h=h, w=w, periph_red=.25 if m['source'] in ('ue_basecolor', 'portrait') else 1.,
            neutral_band=m['source'] != 'portrait')
        if len(branches) != info['vessels']['count']:
            raise ValueError('Different vessel tree from the staged portrait')
        mode = ('nearest', 'wrap')
        # Blur in linear light before quantization. Longitude wraps at the seam.
        diffuse = gaussian_filter(albedo, (.85, 1.15, 0), mode=(*mode, 'nearest'))
        Image.fromarray(linear_to_srgb_u8(.22*albedo+.78*diffuse)).save(out/f'{side}_sclera_albedo.png')
        u16(height).save(out/f'{side}_sclera_height.png')
        _, theta = textures.sclera_dirs(dims, h, w)
        arc = (theta-dims.theta_limbus)*dims.R/dims.scale
        fade = textures.smoothstep(.0004, .0028, arc)*textures.smoothstep(.023, .017, arc)
        layers = [gaussian_filter(field, sigma, mode=mode) for field, sigma in
                  [(fine, (.65, .9)), (deep, (1.6, 3.3)), (fine, (2., 3.9))]]
        rgba = np.ones((h, w, 4), 'f')
        rgba[..., :3] = (np.stack(layers, axis=2)*fade[..., None]*[.54, .80, .89])[::-1]
        np.save(out/f'{side}_depths.npy', rgba)
        report[side] = dict(seed=info['seed'], branches=len(branches),
                            crossings=textures.crossings(branches), previous=info['vessels']['crossings'])
        print(side, report[side], flush=True)
    (out/'vessels.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    maps(*map(Path, sys.argv[1:]))
