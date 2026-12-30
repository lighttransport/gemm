"""Per-eye visible evidence, independent geometry fits and polar residual maps."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .eye_bench import rings_of
from .eye_observation import boundary
from .eye_recheck import local_mask
from ..reconstruction import lid_line
from ..reconstruction.eye_evidence import brow_field
from ..reconstruction.portrait_optics import shell_frame
from ..reconstruction.reference import Camera


def polar(gray, mask, circle, pupil=.42, size=(192, 512)):
    """Reject highlights and remove broad log luminance before sampling the annulus."""
    cx, cy, radius = circle
    r = 1.25*(1-(np.arange(size[0])[:, None]+.5)/size[0])
    angle = 2*np.pi*(np.arange(size[1])[None, :]+.5)/size[1]
    rho = radius*(pupil+(1-pupil)*r)
    xy = np.stack([cx+rho*np.cos(angle)-.5, cy-rho*np.sin(angle)-.5], axis=2).astype(np.float32)
    log = np.log(.04+gray)
    fine = log-cv2.GaussianBlur(log, (0, 0), max(.85, radius*.13))
    valid = cv2.erode((mask & (gray < .72)).astype(np.uint8), np.ones((3, 3), np.uint8))
    seen = cv2.remap(valid, xy, None, cv2.INTER_NEAREST).astype(bool) & (r > .12) & (r < .84)
    detail = cv2.remap(fine, xy, None, cv2.INTER_LINEAR)
    residual = np.where(seen, np.clip(detail, -.24, .24), 0.)
    return residual.astype(np.float32), float(seen.sum()/max(1, np.broadcast_to((r > .12) & (r < .84), size).sum()))


def geometry(scene, side, measured):
    params = json.loads((scene/'scene.json').read_text())['camera']
    params.pop('units', None)
    params['rotation'] = np.array(params['rotation'])
    cam = Camera(**params)
    with np.load(scene/'scene_assets.npz') as assets:
        center, radius, axis = shell_frame(assets, side, {})
        points = assets[side+'_sclera_positions'].astype(float)
    # Fit geometric rather than algebraic sphere error, suppressing the limbus.
    def error(v):
        return np.linalg.norm(points-v[:3], axis=1)-v[3]
    fit = least_squares(error, np.r_[center, radius], loss='soft_l1', f_scale=.00015)
    c, r = fit.x[:3], fit.x[3]
    result = dict(center_m=c.tolist(), radius_m=float(r), axis=axis.tolist(),
                  median_error_mm=float(np.median(abs(fit.fun))*1000))
    if measured is not None:
        ray = cam.rays(np.asarray(measured[:2]))
        d = np.array(cam.origin)-c
        b = d@ray
        disc = b*b-d@d+(.8*r)**2
        if disc > 0:
            target = d+(-b-np.sqrt(disc))*ray
            target /= np.linalg.norm(target)
            result['axis_delta_deg'] = float(np.degrees(np.arccos(np.clip(target@axis, -1, 1))))
            if result['axis_delta_deg'] < 6.:
                result['axis'] = target.tolist()
    return result


def narrow_opening(first, second, span):
    """Fuse reflected detector evidence only for corroborated, narrow apertures."""
    if first.sum() > .16*span*span or not second.any():
        return first
    agreement = (first & second).sum()/max(1, (first | second).sum())
    if agreement < .60:
        return first
    # Preserve common pixels. Admit an ambiguous edge only when contiguous
    # with a supported column, so a detached lash cannot enlarge the mask.
    common = first & second
    reach = max(1, round(.016*span))
    near = cv2.dilate(common.astype(np.uint8), np.ones((2*reach+1,)*2, np.uint8))
    return (first | second) & (near != 0)


def observe(path, scene=None):
    photo = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    rings = rings_of(photo)
    traces = lid_line.openings(photo, rings, lid_line.weights_file())
    reflected = {k: np.column_stack([photo.shape[1]-p[:, 0], p[:, 1]]) for k, p in rings.items()}
    # The detector already canonicalizes orientation. A second exposure
    # opens up the shadow cast by the upper lid in a downcast gaze.
    lifted = np.uint8(255*np.power(photo[:, ::-1]/255., .65))
    reverse = lid_line.openings(lifted, reflected, lid_line.weights_file())
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    flow = brow_field(photo/255.)[0]
    rows, maps = {}, {}
    for side, ring in rings.items():
        span = np.ptp(ring[:, 0])
        w = int(np.ceil(1.55*span))
        x, y = np.floor(ring.mean(0)-w/2).astype(int)
        if min(x, y) < 0 or y+w > len(gray) or x+w > gray.shape[1]:
            raise ValueError('Eye outside portrait crop')
        mask, box, status = traces[side]
        visible = local_mask(mask, box, (int(x), int(y), w))
        other, bounds, detector = reverse[side]
        mirrored = local_mask(other, bounds, (int(photo.shape[1]-x-w), int(y), w))[:, ::-1]
        before = int(visible.sum())
        if status['source'] == detector['source'] == 'network':
            visible = narrow_opening(visible, mirrored, span)
        crop = gray[y:y+w, x:x+w]
        center = ring.mean(0)-[x, y]
        found = []
        for offset in (0., .065, -.065):
            result = boundary(crop, visible, [center[0], center[1]+offset*span, .21*span])
            if result:
                found.append(result)
        best = max(found, key=lambda f: f['support'], default=None)
        support = best['support'] if best else 0.
        initial_support = support
        if support < .4 and visible.sum() > 60:
            lo, hi = np.percentile(crop[visible], [5, 95])
            if hi-lo > .045:
                normalized = np.clip((crop-lo)/(hi-lo), 0., 1.).astype(np.float32)
                for offset in (0., .065, -.065):
                    candidate = boundary(normalized, visible, [center[0], center[1]+offset*span, .21*span])
                    if candidate and candidate['support'] > support:
                        best, support = candidate, candidate['support']
        circle = best['circle'] if best and support >= .4 else None
        detail, coverage = (polar(crop, visible, circle) if circle else
                            (np.zeros((192, 512), np.float32), 0.))
        hair = flow[y:y+w, x:x+w]
        u, v = np.meshgrid(np.arange(w), np.arange(w))
        band = (abs(u-center[0]) < .56*span) & (v < center[1]-.23*span)
        edge = cv2.dilate(visible.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~visible
        def average(area):
            return float(hair[area].mean()) if area.any() else 0.
        row = dict(initial_arc=initial_support, initial_px=before, visible_px=int(visible.sum()), detector=status, supported_arc=support,
                   sampled_annulus=coverage, brow=average(band), lash=average(edge),
                   circle=None if circle is None else [circle[0]+x, circle[1]+y, circle[2]],
                   hidden='procedural prior', box=[int(x), int(y), w])
        if scene:
            row['sphere'] = geometry(scene, side, row['circle'])
        rows[side] = row
        maps[side] = detail
        maps[side+'_mask'] = visible
    return rows, maps


def bake(scene, folder):
    records, arrays = observe(scene/'accessory_source.png', scene)
    np.savez_compressed(folder/'identity.npz', report=json.dumps(records), **arrays)
    (folder/'identity.json').write_text(json.dumps(records, indent=2))


def cohort(root, folder):
    results = {}
    for scene in sorted(root.glob('*_off/render_1024')):
        name = scene.parent.name[:-4]
        rows, _ = observe(scene/'accessory_source.png', scene)
        results[name] = rows
        print(name, [round(r['supported_arc'], 2) for r in rows.values()], flush=True)
    (folder/'cohort.json').write_text(json.dumps(results, indent=2))
