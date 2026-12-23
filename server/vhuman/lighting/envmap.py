"""Estimated light as an upright 2:1 HDR map: +Y up, the photo's camera a quarter from the right edge. Render it with hdri_up='y'."""
import json
from pathlib import Path
import cv2, numpy as np


def directions(height):
    """Unit direction (H, 2H, 3) every pixel stands for, and its solid angle (H, 2H)."""
    v = (np.arange(height)+.5)/height; u = (np.arange(2*height)+.5)/(2*height); lat = np.pi*(.5-v)[:, None]; turn = 2*np.pi*(u-.5)[None]
    d = np.stack([np.cos(lat)*np.cos(turn), np.broadcast_to(np.sin(lat), (height, 2*height)), np.cos(lat)*np.sin(turn)], -1)
    return d, np.broadcast_to(np.cos(lat)*(np.pi/height)**2, (height, 2*height))


def build(light, lamps=(), *, height=256, soft=14., least=2.5):
    """Radiance map (H, 2H, 3) of fit.light. Lamps seen in the eyes keep the size they have there, the rest is spread `soft` degrees wide."""
    d, area = directions(height); out = np.zeros(d.shape); flat = d.reshape(-1, 3); w = area.reshape(-1); size = {}
    for v in light['lamps']:
        seen = [o for o in lamps if v['source'] == 'eyes' and np.allclose(o['direction'], v['direction'])]
        size[tuple(np.round(v['direction'], 6))] = max(seen[0]['spread'], least) if seen else soft*.6
    for p, e in zip(light['directions'], light['energy']):
        if e.sum() <= 0:
            continue
        s = np.radians(size.get(tuple(np.round(p, 6)), soft)); lobe = np.exp((np.clip(flat@p, -1, 1)-1)/s**2); out += (e*(lobe/max((lobe*w).sum(), 1e-12))[:, None]).reshape(out.shape)
    return out


def irradiance(image, normals):
    """Light (N, 3) that falls on surfaces with these normals, no shadows."""
    d, area = directions(image.shape[0]); return np.clip(np.asarray(normals)@d.reshape(-1, 3).T, 0, None)@(image*area[..., None]).reshape(-1, 3)


def save(folder, image, light, *, report=None):
    """light.hdr and light.json in folder."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(folder/'light.hdr'), np.float32(image[..., ::-1])):
        raise OSError(f'cannot write {folder}/light.hdr')
    lamps = [dict(direction=[round(float(x), 4) for x in v['direction']], energy=[float(x) for x in v['energy']], share=round(v['share'], 3), source=v['source']) for v in light['lamps']]
    (folder/'light.json').write_text(json.dumps(dict(schema='vhuman.photo_light.v1', up='y', units='radiance; photo (linear) = skin colour * irradiance / pi', lamps=lamps,
        main=[round(float(x), 4) for x in light['main']], main_share=round(light['main_share'], 3), limits='one photo: only light that reaches the visible face; brightness relative to the estimated skin colour', report=report or {}), indent=2))
    return folder/'light.hdr'
