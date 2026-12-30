"""Local photographic evidence for lid relief and strand distribution. Coordinates in photo pixels."""
import json

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd

from ..reconstruction.reference import Camera, photo_camera
from ..rig import bake
from .eye_observation import LUMA


def lash_roots(signal, mask, start, aspect):
    """Follow isolated dark ridges outward, extrapolating back to the lid edge."""
    peaks = (signal > .028) & (signal == nd.maximum_filter1d(signal, 3, axis=1))
    peaks &= nd.maximum_filter1d(mask, 3, axis=1)
    labels, count = nd.label(peaks[:12], np.ones((3, 3)))
    roots = []
    for label in range(1, count+1):
        y, x = np.nonzero(labels == label)
        if len(y) < 4 or y.min() > 5 or x.min() == 0 or x.max() == 23 or len(np.unique(y)) != len(y):
            continue
        slope, intercept = np.polyfit(y, x, 1)
        if np.max(np.abs(x-(slope*y+intercept))) > .85:
            continue
        # The first sample is .012 lid widths away, with .148 across 19 intervals.
        origin = intercept-slope*(.012*19/.148)
        if not 0 <= origin <= 23:
            continue
        roots.append(dict(at=float(.08+.90*(start+origin)/119),
                          angle=float(np.clip(np.degrees(np.arctan(slope*aspect)), -20, 20)),
                          confidence=min(1., (len(y)-1)/(7+y.min().item()))))
    return roots


def upper_lash_guides(strip, start, aspect):
    """Integrate interrupted strokes just above a dark upper lid band."""
    # Test the centre against both flanks to reject a single edge. The first
    # row is .012 lid widths above the rim, with .148 across 19 intervals.
    y = np.arange(13)[None, :, None]
    angles = np.arange(-20, 21, 5)
    slope = np.tan(np.radians(angles))[:, None, None]/aspect
    x = np.arange(strip.shape[1])+(y+.012*19/.148)*slope

    def sample(offset):
        return nd.map_coordinates(strip, [np.broadcast_to(y, x.shape), x+offset], order=1)

    contrast = np.minimum(sample(-2.5), sample(2.5))-sample(0)
    supported = contrast > .018
    valid = np.all((x >= 2.5) & (x <= strip.shape[1]-3.5), axis=1)
    valid &= (supported.sum(1) >= 6) & (supported[:, :6].sum(1) >= 2)
    # Cap the contribution of a single row so a glint cannot dominate.
    score = np.where(valid, np.clip(contrast, 0., .065).mean(1), 0.)
    strength = score.max(0)
    roots = []
    for k in np.argsort(-strength):
        if strength[k] < .024:
            break
        if any(abs(k-other) < 4 for other in roots):
            continue
        roots.append(k)
    return [dict(at=float(.08+.90*(start+k)/119), angle=float(angles[score[:, k].argmax()]),
                 confidence=float(min(.45, strength[k]*10))) for k in roots]


def lash_segments(gray, ring, upper, *, reject=None, detected=None):
    """Sample a strip outside the lid from medial to lateral. Thin dark strokes crossing the lid only."""
    width = np.linalg.norm(ring[0]-ring[8])
    if width < 55:
        return []
    path = ring[8::-1] if upper else ring[[*range(8, 16), 0]]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    points = np.array([np.interp(np.linspace(.08, .98, 120)*arc[-1], arc, c) for c in path.T]).T
    t = np.gradient(points, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    normal = t[:, ::-1]*[1, -1]*np.sign(path[-1, 0]-path[0, 0])*(1 if upper else -1)
    grid = points+width*np.linspace(.012, .16, 20)[:, None, None]*normal
    strip = cv2.remap(gray, np.float32(grid-.5), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dy, dx = np.gradient(strip)
    signal = np.maximum(nd.gaussian_filter1d(strip, 2., axis=1)-strip, 0.)
    strokes = (signal > .028) & (np.abs(dx) > .6*np.abs(dy))
    forbidden = cv2.remap(np.uint8(reject), np.float32(grid-.5), None, cv2.INTER_NEAREST) if reject is not None else None
    result = []
    for i in range(0, 120, 24):
        sl = np.s_[:, i:i+24]
        mask = strokes[sl]
        if (forbidden is not None and forbidden[sl].any()) or mask.sum() < 12 or mask.mean() > .4 or mask[:8].sum() < 5:
            result.append(None)
            continue
        if detected is not None:
            points = np.floor(grid[sl][mask]).astype(int)
            x, y = points.T
            ok = (x >= 0) & (y >= 0) & (x < gray.shape[1]) & (y < gray.shape[0])
            detected[y[ok], x[ok]] = 1.
        reach = np.quantile(np.nonzero(mask)[0], .8)
        lean = -np.sum((dx*dy)[sl][mask])/max(1e-6, np.sum(dx[sl][mask]**2))
        result.append(dict(density=float(np.clip(.72+mask.mean()*3, .8, 1.2)),
                           length=float(np.clip(.7+reach/40, .8, 1.15)),
                           angle=float(np.clip(np.degrees(np.arctan(lean)), -12, 12)),
                           width=float(np.clip(.75+np.median(signal[sl][mask])*4, .85, 1.15))))
        aspect = (.90*arc[-1]/119)/(.148*width/19)
        roots = lash_roots(signal[sl], mask, i, aspect)
        if upper and not roots:
            roots = upper_lash_guides(strip[sl], i, aspect)
        if roots:
            result[-1]['roots'] = roots
    return result


def normal_height(normals, pixels_mm):
    """Band-limited Poisson integration in the camera plane. Positive height faces the viewer."""
    n = np.float32(normals)
    valid = np.clip((n[..., 2]-.55)/.25, 0., 1.)
    slope = n[..., :2]*[-1, 1]/np.maximum(n[..., 2:], .5)
    slope = (slope-nd.gaussian_filter(slope, (pixels_mm*3, pixels_mm*3, 0)))*valid[..., None]
    h, w = valid.shape
    ky, kx = np.ogrid[:h, :w]
    ky = 2*np.pi*np.fft.fftfreq(h)[ky]*pixels_mm
    kx = 2*np.pi*np.fft.fftfreq(w)[kx]*pixels_mm
    k2 = kx*kx+ky*ky
    div = 1j*(kx*np.fft.fft2(slope[..., 0])+ky*np.fft.fft2(slope[..., 1]))
    return np.fft.ifft2(-div*np.exp(-.08*k2)/(k2+.25)).real*valid


def relief_patch(photo, ring, normals=None, hair=None):
    """Return metric height and confidence. Leave the lid edge and the brow untouched."""
    width = np.linalg.norm(ring[0]-ring[8])
    ppm = width/30
    mask = np.zeros(photo.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(np.rint(ring))], 1)
    distance = nd.distance_transform_edt(mask == 0)/ppm
    yy, xx = np.indices(mask.shape)
    axis = (ring[0]-ring[8])/width
    u = ((xx-ring[8, 0])*axis[0]+(yy-ring[8, 1])*axis[1])/width
    v = ((yy-ring[8, 1])*axis[0]-(xx-ring[8, 0])*axis[1])*np.sign(axis[0])/ppm
    ramp = lambda x: np.clip(x, 0., 1.)
    region = ramp((distance-1.4)/1.6)*ramp((12-distance)/4)*ramp((u+.1)*7)*ramp((1.32-u)*6)
    region *= ramp((v+9)/3)*ramp((15-v)/4)
    gray = photo@LUMA
    chroma = photo/np.maximum(photo.sum(-1, keepdims=True), .1)
    pigment = np.max(np.abs(chroma-nd.gaussian_filter(chroma, (ppm, ppm, 0))), axis=-1)
    region *= ramp(1-pigment/.04)*ramp((gray-.08)/.15)
    if hair is not None:
        region *= ramp(1-4*hair)
    strength = np.zeros_like(gray)
    for sigma in (max(.7, .35*ppm), .85*ppm, 1.5*ppm):
        xx, xy, yy = (nd.gaussian_filter(gray, sigma, order=o)*sigma**2 for o in ((0, 2), (1, 1), (2, 0)))
        delta = np.hypot(xx-yy, 2*xy)
        major, minor = (xx+yy+delta)/2, (xx+yy-delta)/2
        # Reject vertical strokes, isolated spots and edges without a dark valley.
        valley = nd.gaussian_filter(gray, 2*sigma)-nd.gaussian_filter(gray, sigma)
        strength = np.maximum(strength, np.minimum(major-2*np.abs(minor), valley)*ramp(yy/(major.clip(.001))))
    confidence = region*ramp((strength-.004)/.024)
    height = -.075*confidence
    if normals is not None:
        height += np.clip(normal_height(normals, ppm), -.18, .18)*region*ramp(strength/.009)
    return np.float32(nd.gaussian_filter(height, max(.6, ppm*.35))*region*.001), np.float32(confidence)


def build(candidate, picture, rings, *, relief, hair, reject=None):
    photo = np.float32(picture)/255
    gray = photo@LUMA
    report = {}
    detected = np.zeros_like(gray)
    height, confidence = np.zeros_like(gray), np.zeros_like(gray)
    if hair:
        report['lashes'] = {s: {lid: lash_segments(gray, ring, lid == 'upper', reject=reject, detected=detected) for lid in ('upper', 'lower')}
                            for s, ring in rings.items()}
    if relief:
        normals = coverage = None
        if (candidate/'learned_normals_0.npz').exists():
            with np.load(candidate/'learned_normals_0.npz', allow_pickle=False) as z:
                normals = cv2.resize(np.float32(z['normals']), picture.shape[1::-1])
        if (candidate/'learned_hair_0.png').exists():
            layers = np.asarray(Image.open(candidate/'learned_hair_0.png').convert('RGB').resize(picture.shape[1::-1]))
            coverage = np.max(layers[..., :2], -1)/255
        if reject is not None:
            coverage = np.maximum(coverage if coverage is not None else 0., reject)
        for ring in rings.values():
            w = np.linalg.norm(ring[0]-ring[8])
            if w < 45:
                continue
            lo = np.maximum(0, np.floor(ring.min(0)-.6*w).astype(int))
            hi = np.ceil(ring.max(0)+.6*w).astype(int)
            region = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
            h, c = relief_patch(photo[region], ring-lo, None if normals is None else normals[region],
                                None if coverage is None else coverage[region])
            height[region] += h
            confidence[region] = np.maximum(confidence[region], c)
    remove = hair and detected.any() and (candidate/'skin_facial_hair.png').exists()
    if relief or remove:
        details = project(candidate, height, confidence, detected if remove else None, relief=relief)
        if relief:
            report['relief'] = dict(details, learned_normals=normals is not None)
        if remove:
            report['lash_mask'] = 'lash_replacement.png'
    (candidate/'eye_region.json').write_text(json.dumps(report, indent=2))


def project(candidate, height, confidence, detected=None, *, relief=True):
    """Project only visible near-eye triangles through the fitted camera into the original skin UVs."""
    from ..reconstruction.reference import rasterize
    cam = Camera.from_dict(photo_camera(candidate))
    with np.load(candidate/'geometry.npz', allow_pickle=False) as z:
        vertices, tri, uv = z['captured'][0], z['triangles'], z['triangle_uvs']
    seen = np.asarray(Image.open(candidate/'skin_confidence.png').convert('L'))/255.
    res = len(seen)
    out, mask = np.zeros_like(seen, dtype=np.float32), np.zeros_like(seen, dtype=np.float32)
    scale = height.shape[1]/(2*cam.cx)
    pixels, _ = cam.project(vertices)
    screen = pixels[tri]*scale
    erase = np.zeros_like(out)
    y, x = np.nonzero(confidence if detected is None else confidence+detected)
    if len(x):
        keep = ((screen.max(1) >= [x.min(), y.min()]) & (screen.min(1) <= [x.max(), y.max()])).all(1)
        coords = uv[keep].reshape(-1, 2)
        ids, b = bake.rasterize_uv(coords, np.arange(len(coords)).reshape(-1, 3), res)
        i, j = np.nonzero(ids >= 0)
        xyz = (vertices[tri[keep][ids[i, j]]]*b[i, j, :, None]).sum(1)
        xy, z = cam.project(xyz)
        size = (round(2*cam.cx), round(2*cam.cy))
        front = rasterize(vertices, tri, cam, size)[2]
        def sample(field, xy, order=1):
            return nd.map_coordinates(field, (xy[:, 1]-.5, xy[:, 0]-.5), order=order, mode='constant')
        visible = np.abs(sample(front, xy, 0)-z) < .0015
        weight = visible*np.clip(seen[i, j]*2, 0, 1)
        out[i, j] = sample(height, xy*scale)*weight
        mask[i, j] = sample(confidence, xy*scale)*weight
        if detected is not None:
            erase[i, j] = sample(detected, xy*scale)*weight
    if detected is not None:
        Image.fromarray(np.uint8(erase*255)).save(candidate/'lash_replacement.png')
    if relief:
        np.save(candidate/'periocular_height.npy', out)
        Image.fromarray(np.uint8(mask*255)).save(candidate/'periocular_confidence.png')
    return dict(active_texels=int(np.count_nonzero(mask)), peak_mm=float(np.abs(out).max()*1000))
