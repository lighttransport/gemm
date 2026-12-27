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


def find_iris(image, xy, px, *, reach=.65, sizes=(.92, .96, 1., 1.04, 1.08)):
    """(centre (2), width, contrast) of the iris near xy, about px wide, from its left and right edge: the iris is darker than the white beside
    it, and the lids do not cover it there. image: linear RGB. contrast: jump of log brightness over the edge."""
    r = px/2; pad = int(np.ceil(r*(2.2+2*reach))); x0, y0 = (np.floor(xy)-pad).astype(int); part = image[max(y0, 0):y0+2*pad+1, max(x0, 0):x0+2*pad+1]@LUM; x0, y0 = max(x0, 0), max(y0, 0)
    log = cv2.GaussianBlur(np.log(np.maximum(part, 1e-3)).astype(np.float32), (0, 0), max(.03*px, .5)); a = np.radians(np.arange(-38, 39, 4)); a = np.concatenate([a, np.pi-a]); half = len(a)//2
    # first a wide look, then the steepest place of the edge itself
    for span, stride, band, widths in ((reach*r, max(px/60, .5), .12, np.array(sizes)*px), (.13*r, max(px/200, .1), .05, None)):
        if widths is None:
            xy0, widths = best[1], best[2]*np.linspace(.95, 1.05, 9)
        else:
            xy0 = np.asarray(xy, float)
        step = np.arange(-span, span+1e-6, stride); cx, cy = np.meshgrid(xy0[0]-x0+step, xy0[1]-y0+step); best = (-9., None, None, 0.)
        for wide in widths:
            def at(k):
                x, y = (np.float32((c[..., None]+k*wide/2*f(a)-.5).reshape(len(step), -1)) for c, f in ((cx, np.cos), (cy, np.sin)))
                return cv2.remap(log, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(*cx.shape, -1)
            jump = np.clip(at(1+band)-at(1-band), -1, 1.5); left, right = jump[..., half:].mean(-1), jump[..., :half].mean(-1)
            score = np.minimum(left, right)+.25*(left+right)-.15*(np.hypot(cx-xy[0]+x0, cy-xy[1]+y0)/r)**2; i = np.unravel_index(score.argmax(), score.shape)
            if score[i] > best[0]:
                best = (float(score[i]), np.array([cx[i]+x0, cy[i]+y0]), float(wide), float(min(left[i], right[i])))
    return best[1], best[2], best[3]


def looking_at(eye, target, side, *, outward=5.):
    """Optical axis of an eye that looks at target. side: +1 when `out of the face` is +x for this eye (the subject's left), else -1."""
    d = np.asarray(target, float)-eye; d /= np.linalg.norm(d); a = np.radians(outward)*side
    return np.array([d[0]*np.cos(a)+d[2]*np.sin(a), d[1], -d[0]*np.sin(a)+d[2]*np.cos(a)])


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
        u = np.cross([0, 1, 0], d)
        if np.linalg.norm(u) < 1e-6: u = np.cross([1, 0, 0], d)
        u /= np.linalg.norm(u); v = np.cross(d, u)
        a = np.nan_to_num((out[m]-d)@u); b = np.nan_to_num((out[m]-d)@v); wt = np.clip(np.nan_to_num(over[m]), 0, 3)
        cov = np.array([[(wt*a*a).sum(), (wt*a*b).sum()], [(wt*a*b).sum(), (wt*b*b).sum()]])/max(wt.sum(), 1e-9)
        eig, axes = np.linalg.eigh(np.maximum(cov, 0))
        # half-extents of a soft-edged superellipse covering the catchlight (1.3 rms keeps it from growing past a clipped crescent)
        half_u, half_v = np.clip(np.degrees(np.sqrt(np.maximum(np.nan_to_num(eig), 0)))*1.3, 1.5, 24.)
        angle = float(np.degrees(np.arctan2(axes[1, 1], axes[0, 1])))
        found.append(dict(direction=d, spread=float(np.degrees(np.sqrt((e*turn**2).sum()/total))), solid_angle=float(area[m].sum()),
                          radiance=(light[near]*area[near][:, None]).sum(0)/area[m].sum(), flux=float(total), pixels=int(m.sum()),
                          clipped=float(e[(rgb[near].max(-1) >= clip)].sum()/total),
                          half_u=float(max(half_u, half_v)), half_v=float(min(half_u, half_v)), angle=angle))
    whole = []                                          # lashes cut a window into pieces: small ones beside a large one belong to it
    for v in sorted(found, key=lambda v: -v['flux']):
        o = next((o for o in whole if v['flux'] < .15*o['flux'] and v['direction']@o['direction'] > np.cos(np.radians(25))), None)
        if o is None:
            whole.append(v); continue
        d = o['direction']*o['flux']+v['direction']*v['flux']; sr = o['solid_angle']+v['solid_angle']
        o.update(direction=d/np.linalg.norm(d), radiance=(o['radiance']*o['solid_angle']+v['radiance']*v['solid_angle'])/sr, solid_angle=sr, flux=o['flux']+v['flux'],
                 pixels=o['pixels']+v['pixels'], half_u=max(o['half_u'], v['half_u']), half_v=max(o['half_v'], v['half_v']), angle=o['angle'])
    return whole


def merge(per_eye, *, within=14.):
    """One list of lamps from those of each eye. A lamp both eyes show counts fully, one that a single eye shows is kept with `eyes` = 1."""
    out = []
    for lamps in per_eye:
        for lamp in lamps:
            turn = [np.degrees(np.arccos(np.clip(o['direction']@lamp['direction'], -1, 1))) for o in out]
            if turn and min(turn) < within and out[int(np.argmin(turn))]['eyes'] == 1:
                o = out[int(np.argmin(turn))]; d = o['direction']+lamp['direction']; o.update(direction=d/np.linalg.norm(d), eyes=2, flux=(o['flux']+lamp['flux'])/2,
                    radiance=(o['radiance']+lamp['radiance'])/2, solid_angle=(o['solid_angle']+lamp['solid_angle'])/2, spread=max(o['spread'], lamp['spread']), clipped=max(o['clipped'], lamp['clipped']),
                    half_u=max(o.get('half_u', 0.), lamp.get('half_u', 0.)), half_v=max(o.get('half_v', 0.), lamp.get('half_v', 0.)), angle=o.get('angle', 0.))
            else:
                out.append(dict(lamp, eyes=1))
    return sorted(out, key=lambda v: -v['flux'])
