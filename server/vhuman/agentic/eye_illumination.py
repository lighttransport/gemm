"""Estimate scleral reflectance on a curved surface, keeping shading out of albedo."""
import cv2
import numpy as np

from ..lighting import envmap
from .eye_observation import LUMA


def sample(image, mask, circle, light, ratio):
    """Normalize visible white sectors by their diffuse irradiance. Frontal sphere approximation."""
    if light is None or not circle:
        return None
    cx, cy, r = circle
    clear = cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 3) > max(1., .09*r)
    y, x = np.nonzero(clear)
    u, v = (x+.5-cx)/r, (cy-y-.5)/r
    dist = np.hypot(u, v)
    valid = (dist > 1.18) & (dist < 2.1) & (dist*ratio < .9)
    if valid.sum() < max(24, .15*r*r):
        return None
    xy = np.column_stack((u[valid], v[valid]))*ratio
    # Quantize to limit the number of hemisphere integrals for large close-ups.
    cells, index = np.unique(np.rint(xy*8), axis=0, return_inverse=True)
    cells /= 8
    normals = np.column_stack((cells, np.sqrt(np.maximum(0., 1.-(cells*cells).sum(1)))))
    small = cv2.resize(light, (128, 64), interpolation=cv2.INTER_AREA) if len(light) > 64 else light
    irradiance = (envmap.irradiance(small, normals)/np.pi)[index.ravel()]
    pixels = image[y[valid], x[valid]]
    use = (irradiance.min(1) > .04) & (pixels.max(1) < .96)
    if use.sum() < max(20, .6*len(pixels)):
        return None
    level = (pixels[use]/irradiance[use])@LUMA
    q50, q85 = np.quantile(level, [.5, .85])
    if not .12 < q85 < .85 or q50 < .35*q85:
        return None
    return dict(level=float(q85), median=float(q50), pixels=int(use.sum()))


def gain(samples, white):
    """Require bilateral evidence. A shadow or clipped reflection cannot set both eyes' pigmentation."""
    levels = [s['level'] for s in samples if s]
    if len(levels) != 2 or np.ptp(levels) > .12:
        return 1.
    return float(np.clip((np.mean(levels)/max(.05, np.dot(white, LUMA)))**.3, .9, 1.06))


def fitted_directions(scene, camera, fitting, offsets):
    """Reproject measured glints through each fitted corneal cap in world space."""
    from PIL import Image
    from ..lighting import eyes
    from .lid_shade_fit import linear
    image = linear(Image.open(scene/'accessory_source.png').convert('RGB'))
    found = []
    with np.load(scene/'scene_assets.npz', allow_pickle=False) as data:
        for side, fit in fitting.items():
            if not fit['accepted'] or fit['target_radius_px'] < 7:
                continue
            v = np.float64(data[f'{side}_cornea_positions'])
            design = np.column_stack([2*v, np.ones(len(v))])
            sol = np.linalg.lstsq(design, (v*v).sum(1), rcond=None)[0]
            radius = np.sqrt(sol[3]+sol[:3]@sol[:3])
            ball = sol[:3]-camera['origin']+offsets.get(f'eye_offset_{side}_m', [0.]*3)
            lamps = eyes.catchlights(image, ball, fit['target_px'], 2*fit['target_radius_px'],
                                     camera['focal'], [camera['cx'], camera['cy']], camera['rotation'],
                                     eye=(radius, 0., 0.), reach=.86, least=.12)
            found.append([l for l in lamps if l['pixels'] >= 2 and l['direction'][2] > .2
                          and abs(l['direction'][1]) < .8])
    return reflection_shapes(found)


def reflection_shapes(per_eye):
    """Pair distinct eyes one-to-one. Unpaired spots can refine existing shapes only."""
    remaining = list(per_eye[1]) if len(per_eye) == 2 else []
    lamps = []
    for a in per_eye[0] if per_eye else ():
        row = dict(direction=a['direction'].tolist(), eyes=1)
        lamps.append(row)
        if not remaining:
            continue
        dots = [a['direction']@b['direction'] for b in remaining]
        if max(dots) < np.cos(np.radians(22)):
            continue
        b = remaining.pop(int(np.argmax(dots)))
        axis = a['direction']+b['direction']
        major = max((a, b), key=lambda v: v['pixels'])
        grow = 1.4 if major['pixels'] <= 2 else 1.
        hu, hv = (grow*max(a[k], b[k]) for k in ('half_u', 'half_v'))
        solid = 4*np.radians(hu)*np.radians(hv)
        energy = solid*.5*(a['radiance']+b['radiance'])
        row.update(direction=(axis/np.linalg.norm(axis)).tolist(), eyes=2, half_u=float(hu), half_v=float(hv),
                   angle=major['angle'], energy=energy.tolist())
    lamps.extend(dict(direction=b['direction'].tolist(), eyes=1) for b in remaining)
    return lamps
