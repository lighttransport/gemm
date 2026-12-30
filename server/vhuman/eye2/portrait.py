"""Adapt staged portrait albedos to the polar coordinates of the layered eyeball."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..eye import params
from . import geometry as G


def source(base, side):
    path = Path(base)/f'{side}_iris.png'
    return path if path.is_file() else Path(base)/'iris.png'


def measure(base, side, settings, white):
    """Read the actual per-eye bake, after contamination gates and colour calibration."""
    from .bake import srgb_to_linear
    path = source(base, side)
    rgb = srgb_to_linear(np.asarray(Image.open(path).convert('RGB'))/255.)
    h, w = rgb.shape[:2]
    y, x = np.ogrid[:h, :w]
    radius = np.hypot((x+.5)*2/w-1, (y+.5)*2/h-1)
    pupil = float(np.clip(params.pupil_ratio(settings), .05, .58))
    t = (radius-pupil)/(1-pupil)

    def zone(a, b):
        return np.maximum(.001, np.median(rgb[(t >= a) & (t < b)], axis=0)).tolist()

    return dict(source='portrait', pupil_frac=pupil, inner=zone(.12, .32), outer=zone(.42, .72),
                rim=zone(.79, .93), near=list(white), far=list(white)), rgb


def personalize(albedo, rgb, pupil):
    """Preserve the annular colour profile and bounded fibre contrast, tapering into the procedural root."""
    h, w = albedo.shape[:2]
    t = (np.arange(h)[:, None]+.5)/h*G.IRIS_V_SPAN
    phi = (np.arange(w)+.5)*2*np.pi/w
    r = pupil+(1-pupil)*t
    # Same orientation as the Blender UVs on geometry.iris_disk.
    uv = np.stack([r*np.cos(phi), r*np.sin(phi)], -1)
    grid = np.float32((uv+1)*np.array(rgb.shape[1::-1])*.5-.5)
    sampled = cv2.remap(rgb, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    median = np.maximum(.001, np.median(sampled, axis=1, keepdims=True))
    detail = np.clip(sampled/median, .6, 1.5)
    fibre = albedo/np.maximum(.001, np.median(albedo, axis=1, keepdims=True))
    target = median*detail**.7*np.clip(fibre, .4, 2.)**.5
    mix = np.clip((t-.03)/.1, 0, 1)*np.clip((.99-t)/.14, 0, 1)
    return np.clip(albedo+(target-albedo)*mix[..., None], 0, 1)


def fibre_bundles(albedo, height, seed, amount):
    """Add correlated radial relief and colour at frequencies visible in a portrait crop."""
    from ..eye.noise import spectral
    h, w = height.shape
    t = (np.arange(h)[:, None]+.5)/h*G.IRIS_V_SPAN
    # Angular bundles survive filtering when the fine fibres are subpixel.
    bundles = spectral((h, w), seed, beta=1., aniso=(1., 18.), kmin=24., kmax=92., salt=81)
    envelope = np.clip((t-.04)/.16, 0, 1)*np.clip((.96-t)/.2, 0, 1)
    weight = envelope*np.clip(amount, 0., 1.)
    signal = np.clip(bundles, -2., 2.)*weight

    def filter_angle(values, blend):
        # Filter only along azimuth, wrapping across the UV seam. Retain the
        # radial boundaries of the collarette and pupillary ruff.
        sigma = w/320.
        pad = int(np.ceil(3*sigma))
        kernel = cv2.getGaussianKernel(2*pad+1, sigma).T
        wrapped = np.concatenate([values[:, -pad:], values, values[:, :pad]], axis=1)
        smooth = cv2.filter2D(wrapped, -1, kernel)[:, pad:-pad]
        return values+(smooth-values)*blend

    base = filter_angle(albedo, weight[..., None])
    relief = filter_angle(height, weight)
    # Preserve the measured radial colour profile and leave the ruff and root alone.
    textured = base*np.exp(.20*signal[..., None])
    median = np.median(textured, axis=1, keepdims=True)
    gain = np.divide(np.median(albedo, axis=1, keepdims=True), median,
                     out=np.ones_like(median), where=median > 1e-6)
    return np.clip(textured*gain, 0, 1).astype(np.float32), np.clip(relief+.10*signal, -1, 1).astype(np.float32)


def stage(out, side, white, scene):
    """Reuse the reconstruction's layered bake for further views of the same optical inputs."""
    import hashlib
    import json
    import shutil
    from .bake import ASSET_VERSION, build_eye

    prefix = f'eye2_{side}'
    suffixes = ('.json', '.npz', '_iris_albedo.png', '_iris_height.png',
                '_sclera_albedo.png', '_sclera_height.png')
    metadata = scene/(prefix+'.json')
    if (scene.resolve() != out.resolve() and (scene/'eye_params.json').is_file()
            and all((scene/(prefix+s)).is_file() for s in suffixes)):
        info = json.loads(metadata.read_text())
        measured = info['measured']
        if (info['version'] == ASSET_VERSION and info['fast'] and measured.get('source') == 'portrait'
                and measured['near'] == list(white) and info['side'] == side
                and (scene/'eye_params.json').read_bytes() == (out/'eye_params.json').read_bytes()
                and info['source_sha256'] == hashlib.sha256(source(out, side).read_bytes()).hexdigest()):
            for suffix in suffixes:
                shutil.copyfile(scene/(prefix+suffix), out/(prefix+suffix))
            return info
    return build_eye(out, side, portrait_white=white, fast=True)
