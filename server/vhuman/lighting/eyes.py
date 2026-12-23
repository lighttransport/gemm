"""Lamps and windows from their mirror images on the cornea.

The cornea is close to a ball of 7.8 mm radius that is alike in all adults, as is the visible iris (11.7 mm wide), so the size of the iris in
the photo gives the distance and the ball its mirror directions (Nishino & Nayar, Eyes for Relighting, 2004)."""
import cv2, numpy as np

HUMAN = (.0078, .0117, .0051)                   # radius of the corneal ball, width of the iris, from the plane of the iris' edge to the middle of the ball: metres
UE_EYE = (.0075, .0117, .0073)                  # the same for MetaHuman eyes, fitted to renders with known lights (2026-12-23)
F0 = .025                                       # reflectance of the cornea head-on (index 1.376)
LUM = np.array([.2126, .7152, .0722])


def rays(xy, focal, centre, rotation):
    """World directions (N, 3) of pixels. rotation: rows are the camera's right, up and backward axes; image y points down."""
    xy = np.asarray(xy, float); d = np.stack([(xy[..., 0]-centre[0])/focal, -(xy[..., 1]-centre[1])/focal, -np.ones(xy.shape[:-1])], -1)
    return (d/np.linalg.norm(d, axis=-1, keepdims=True))@np.asarray(rotation)


def cornea(iris_xy, iris_px, axis, focal, centre, rotation, eye=HUMAN):
    """Centre of the corneal ball relative to the camera, world axes. axis: unit optical axis, out of the eye. It points about 5 degrees further
    out than the eye looks; the line from the middle of the eyeball to the middle of the iris has it."""
    depth = focal*eye[1]/iris_px; view = rays(np.array([iris_xy]), focal, centre, rotation)[0]; back = np.asarray(rotation)[2]
    return view*depth/max(-(view@back), 1e-6)-np.asarray(axis, float)*eye[2]


def mirror(xy, ball, focal, centre, rotation, eye=HUMAN):
    """Direction each pixel reflects (N, 3), unit, away from the eye, and the cosine at the surface. nan where the ray misses the ball."""
    d = rays(xy, focal, centre, rotation); b = d@ball; disc = b*b-(ball@ball-eye[0]**2)
    with np.errstate(invalid='ignore'):
        n = (d*(b-np.sqrt(disc))[..., None]-ball)/eye[0]
    cos = -(d*n).sum(-1)
    return d+2*cos[..., None]*n, cos


def fresnel(cos):
    return F0+(1-F0)*(1-np.clip(cos, 0, 1))**5


def catchlights(image, ball, iris_xy, iris_px, focal, centre, rotation, *, eye=HUMAN, visible=None, reach=.9, least=.35, clip=.98):
    """[lamp] seen in one eye, strongest first. image: linear RGB. visible: weight of pixels that show the eyeball (lids and lashes 0).
    reach: how far from the middle of the iris to look, in iris radii (beyond it the surface is no longer the ball).
    A lamp: direction (3), spread (degrees, rms), solid_angle (sr), radiance (3, scene units), clipped (share of its light in clipped pixels)."""
    h, w = image.shape[:2]; r = iris_px/2*reach; x0, x1 = int(max(iris_xy[0]-r-1, 0)), int(min(iris_xy[0]+r+2, w)); y0, y1 = int(max(iris_xy[1]-r-1, 0)), int(min(iris_xy[1]+r+2, h))
    if x1-x0 < 4 or y1-y0 < 4:
        return []
    yy, xx = np.mgrid[y0:y1, x0:x1]; inside = np.hypot(xx+.5-iris_xy[0], yy+.5-iris_xy[1]) < r
    if visible is not None:
        inside &= cv2.erode(np.uint8(visible > .5), np.ones((3, 3), np.uint8))[y0:y1, x0:x1] > 0      # the wet edge of a lid shines too
    if inside.sum() < 12:
        return []
    rgb = image[y0:y1, x0:x1]; level = rgb@LUM; base = np.percentile(level[inside], 40); noise = 1.48*np.median(abs(level[inside]-np.median(level[inside])))
    over = np.where(inside, level-base, 0); top = over.max(); xy = np.stack([xx+.5, yy+.5], -1)
    if top <= max(6*noise, .5*base, 1e-6):              # an iris without a lamp in it: its own pattern
        return []
    out, cos = mirror(xy, ball, focal, centre, rotation, eye)
    step = [mirror(xy+np.array(d), ball, focal, centre, rotation, eye)[0] for d in ((.5, 0), (-.5, 0), (0, .5), (0, -.5))]
    area = np.linalg.norm(np.cross(step[0]-step[1], step[2]-step[3]), axis=-1)       # solid angle a pixel reflects
    light = np.maximum(rgb-np.median(rgb[inside & (level <= base+noise)], 0) if (inside & (level <= base+noise)).any() else rgb, 0)/fresnel(cos)[..., None]
    count, label, _, _ = cv2.connectedComponentsWithStats(np.uint8((over > max(least*top, 5*noise)) & np.isfinite(area)), connectivity=8); found = []
    for i in range(1, count):
        m = label == i; near = cv2.dilate(np.uint8(m), np.ones((3, 3), np.uint8)).astype(bool) & np.isfinite(area) & inside & ((label == 0) | m)
        e = (light[near]@LUM)*area[near]; total = e.sum()
        ring = cv2.dilate(np.uint8(m), np.ones((5, 5), np.uint8)).astype(bool) & ~cv2.dilate(np.uint8(m), np.ones((3, 3), np.uint8)).astype(bool); seen = (ring & inside).sum()/max(ring.sum(), 1)
        if total <= 0 or seen < .6 or level[m].max() < 2*np.median(level[ring & inside]):       # cut off by a lid or the edge of the iris: no whole lamp
            continue
        d = (out[near]*e[:, None]).sum(0)/total; d /= np.linalg.norm(d); turn = np.arccos(np.clip(out[near]@d, -1, 1))
        found.append(dict(direction=d, spread=float(np.degrees(np.sqrt((e*turn**2).sum()/total))), solid_angle=float(area[m].sum()),
                          radiance=(light[near]*area[near][:, None]).sum(0)/area[m].sum(), flux=float(total), pixels=int(m.sum()),
                          clipped=float(e[(rgb[near].max(-1) >= clip)].sum()/total)))
    return sorted(found, key=lambda v: -v['flux'])


def merge(per_eye, *, within=14.):
    """One list of lamps from those of each eye. A lamp both eyes show counts fully, one that a single eye shows is kept with `eyes` = 1."""
    out = []
    for lamps in per_eye:
        for lamp in lamps:
            turn = [np.degrees(np.arccos(np.clip(o['direction']@lamp['direction'], -1, 1))) for o in out]
            if turn and min(turn) < within and out[int(np.argmin(turn))]['eyes'] == 1:
                o = out[int(np.argmin(turn))]; d = o['direction']+lamp['direction']; o.update(direction=d/np.linalg.norm(d), eyes=2, flux=(o['flux']+lamp['flux'])/2,
                    radiance=(o['radiance']+lamp['radiance'])/2, solid_angle=(o['solid_angle']+lamp['solid_angle'])/2, spread=max(o['spread'], lamp['spread']), clipped=max(o['clipped'], lamp['clipped']))
            else:
                out.append(dict(lamp, eyes=1))
    return sorted(out, key=lambda v: -v['flux'])
