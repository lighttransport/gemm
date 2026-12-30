"""Generate UV-locked optical detail for a matched pair of layered portrait eyes."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ..eye2 import geometry, textures


def iris_detail(seed, height=384, width=2048):
    """Return zero-centred stromal contrast, pigment bias and shallow relief in RGB."""
    rng = np.random.default_rng(seed)
    # Blender pixel order, starting at v=0 (outside the visible annulus).
    r = (1.-(np.arange(height)[:, None]+.5)/height)*geometry.IRIS_V_SPAN
    u = (np.arange(width)[None, :]+.5)/width

    def band(count, phase):
        lattice = rng.normal(size=count)
        return map_coordinates(lattice, [phase*count], order=3, mode='grid-wrap')

    # Separate broad pigment sectors from finer, branching fibres. Use the
    # same angular lattice before and after a split to keep forks connected.
    tilt = band(13, u)*.007+band(41, u)*.0018
    phase = u+tilt*(r-.35)+.002*band(24, u)*np.sin(6*r)
    # Break up spoke-like bands along their length. The smooth 2D field
    # wraps only in azimuth, so the pupil and outer iris stay independent.
    def variation(rows, cols):
        samples = rng.normal(size=(rows, cols))
        radial = r*(rows-1)/geometry.IRIS_V_SPAN
        table = map_coordinates(samples, np.broadcast_arrays(radial, phase*cols),
                                order=1, mode='grid-wrap')
        return table

    phase += .00155*variation(9, 36)
    sector = band(26, phase)
    bundles = band(97, phase)
    fork = .004*np.maximum(0, r-.32)
    fine = band(295, np.concatenate((phase+fork, phase-fork)))
    fine = .5*(fine[:height]+fine[height:])
    rim = .31+.044*band(21, u)+.019*band(70, u)
    ridge = np.exp(-((r-rim)/.066)**2)
    crypts = np.zeros_like(phase)
    # A tapered opening with a bright lip follows the noncircular collarette.
    for center in rng.uniform(0., 1., 29):
        dx = (phase-center+.5)%1.-.5
        rr = (r-rim-rng.uniform(-.04, .12))/rng.uniform(.040, .125)
        field = (dx/rng.uniform(.0026, .008))**2+rr*rr
        crypts += .49*np.exp(-((field-1.)/.54)**2)-1.4*np.exp(-1.5*field)
    furrow = np.zeros_like(phase)
    for radius in (.665, .81, .90):
        groove = r-radius-.012*band(8, u)
        furrow += np.exp(-(groove/.019)**2)*np.clip(band(9, u)+.4, 0, 1)
    fade = np.clip((1.-r)/.15, 0, 1)*np.clip(r/.09, 0, 1)
    density = np.clip(.63+.32*variation(6, 29), .15, .98)
    fiber = .25*sector+density*bundles+.49*fine+.36*variation(22, 132)
    light = fiber+.72*ridge+1.45*crypts-.71*furrow
    pigment = sector+.7*ridge+.28*bundles
    relief = fiber*.45+ridge+crypts-.55*furrow
    def encode(channel):
        centered = channel-channel.mean(1, keepdims=True)
        bounded = np.tanh(.65*centered)
        return .5+.44*fade*(bounded-bounded.mean(1, keepdims=True))
    return np.stack([encode(a) for a in (light, pigment, relief)], axis=2).clip(0., 1.).astype(np.float32)


def vessel_detail(info, height=768, width=2048):
    """Regrow the original branches. Use separate masks for blood at two depths."""
    dims = geometry.Dims(**{k: info['dims'][k] for k in geometry.Dims.__annotations__})
    dims.check()
    vessels = textures.grow_vessels(dims, info['seed'], coverage=info['coverage'],
                                    vascularity=info['vascularity'])
    if len(vessels) != info['vessels']['count']:
        raise ValueError('Sclera seed or growth version does not match the original bake')
    directions, theta = textures.sclera_dirs(dims, height, width)
    fine = textures.rasterize(vessels, dims, directions, deep=False, soft=.25)
    deep = textures.rasterize(vessels, dims, directions, deep=True, soft=1.5)
    mode = ('nearest', 'wrap')
    halo = gaussian_filter(fine, (1.5, 2.6), mode=mode)
    arc = (theta-dims.theta_limbus)*dims.R/dims.scale
    # Keep opacity and glints clear over the cornea and the limbal seam.
    fade = textures.smoothstep(.0004, .0028, arc)*textures.smoothstep(.023, .017, arc)
    layers = [fine, gaussian_filter(deep, (1.2, 2.2), mode=mode), halo]
    return np.stack([np.clip(fade*x, 0., 1.) for x in layers], axis=2)[::-1].astype(np.float32)


def bake(scene, output):
    layers = {}
    for side in ('left', 'right'):
        info = json.loads((scene/f'eye2_{side}.json').read_text())
        layers[side+'_iris'] = iris_detail(info['seed'])
        layers[side+'_vessels'] = vessel_detail(info)
        layers[side+'_seed'] = info['seed']
        print(side, info['vessels']['count'], 'vessels', flush=True)
    np.savez_compressed(output, **layers)


if __name__ == '__main__':
    bake(*map(Path, sys.argv[1:]))
