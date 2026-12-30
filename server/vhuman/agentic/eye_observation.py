"""Measurements in image space. All inputs are linear RGB unless marked otherwise."""
import cv2
import numpy as np
from scipy.optimize import least_squares

LUMA = np.float32([.2126, .7152, .0722])


def boundary(gray, mask, seed, *, pupil=False):
    """Fit an apparent circle from opposing visible arcs. Never return the seed as a fallback."""
    x, y, r = seed
    if r < 6:
        return None
    theta = np.arange(144)*np.pi/72
    unit = np.stack([np.cos(theta), np.sin(theta)], 1)
    radii = np.linspace(*((.15, .65) if pupil else (.68, 1.32)), 81)
    grid = np.float32([x-.5, y-.5] + r*radii[:, None, None]*unit)
    values = cv2.remap(gray, grid, None, cv2.INTER_LINEAR)
    inside = cv2.remap(np.uint8(mask), grid, None, cv2.INTER_NEAREST) > 0
    # Require evidence on both sides of an edge. Reject bright specular peaks.
    d = values[8:]-values[:-8]
    valid = inside[8:] & inside[:-8] & (values[8:] < .93)
    if pupil and inside.any():
        # An unsaturated reflection can supply a stronger edge than the pupil.
        # Discard entire rays through its core, including the soft halo.
        limit = max(.45, np.median(values[inside])*1.9)
        glare = np.any(inside & (values > limit), axis=0)
        if glare.mean() > .25:  # broad pale iris, not a compact highlight
            glare[:] = False
        valid[:, glare] = False
    elif pupil:
        return None
    k = np.where(valid, d, -1).argmax(0)
    good = d[k, np.arange(len(k))] > (.055 if pupil else .035)
    good &= valid[k, np.arange(len(k))]

    def fit_arc(indices, good, minimum, samples=radii):
        if good.sum() < minimum:
            return None
        points = unit[good]*samples[indices[good], None]
        residual = lambda v: np.linalg.norm(points-v[:2], axis=1)-v[2]
        fit = least_squares(residual, [0, 0, .35 if pupil else 1.], loss='soft_l1', f_scale=.025)
        a, b, radius = fit.x
        support = points[np.abs(residual(fit.x)) < .055]-fit.x[:2]
        if len(support) < minimum or np.hypot(a, b) > .19 or not radii[2] < radius < radii[-3]:
            return None
        if np.any(np.ptp(support, axis=0) < radius*np.array([1.65, .7])):
            return None
        return dict(circle=[x+a*r, y+b*r, radius*r], support=len(support)/len(theta))

    direct = fit_arc(k+4, good, 24)
    if direct or not pupil or r < 12:
        return direct
    # Soft pupil transitions can span more than .05 iris radii. Require a
    # sustained step across .10 radii, with flatter shoulders on both sides.
    # Pool adjacent rays to suppress isolated fibres and glints.
    extended = np.linspace(.05, .75, 113)
    grid = np.float32([x-.5, y-.5] + r*extended[:, None, None]*unit)
    values = cv2.remap(gray, grid, None, cv2.INTER_LINEAR)
    inside = cv2.remap(np.uint8(mask), grid, None, cv2.INTER_NEAREST) > 0
    smooth = np.median([np.roll(values, shift, axis=1) for shift in range(-2, 3)], axis=0)
    step = smooth[24:-8]-smooth[8:-24]
    shoulders = np.abs(smooth[8:-24]-smooth[:-32])+np.abs(smooth[32:]-smooth[24:-8])
    clear = inside[:-32] & inside[8:-24] & inside[16:-16] & inside[24:-8] & inside[32:]
    clear[:, glare] = False
    score = np.where(clear & (smooth[24:-8] < .85) & (step > 1.25*shoulders), step-.5*shoulders, -1.)
    peak = score.argmax(0)
    accepted = (score.max(0) > .028) & (step[peak, np.arange(len(peak))] > .04)
    result = fit_arc(peak+16, accepted, 48, extended)
    if result:
        result['soft_edge'] = True
    return result


def observe(image, mask, seed):
    gray = np.sqrt(np.maximum(np.float32(image) @ LUMA, 0))
    limbus = boundary(gray, mask, seed)
    if not limbus:
        return dict(reason='insufficient opposing limbus arcs')
    x, y, r = limbus['circle']
    pupil = boundary(gray, mask, limbus['circle'], pupil=True)
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    u, v = (xx+.5-x)/r, (yy+.5-y)/r
    dist = np.hypot(u, v)
    safe = cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 3) > .065*r
    disk = safe & (dist < 1)
    levels = gray[disk]
    if len(levels) < 32:
        return dict(reason='occluded iris')
    glare = disk & (gray > max(.45, np.median(levels)*1.9, np.quantile(levels, .96)))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(np.uint8(glare))
    lamps = []
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        if 2 <= area < .12*r*r:
            lamps.append(dict(xy=((centres[i]+.5-[x, y])/r).tolist(), area=area/r**2,
                              peak=float(gray[labels == i].max()**2)))
    use = disk & ~glare
    def ring(lo, hi):
        g = gray[use & (dist >= lo) & (dist < hi)]
        return float(np.median(g)) if len(g) >= 8 else None
    radial = [ring(a, a+.1) for a in (.4, .5, .6, .7, .8, .9)]
    annulus = use & (dist > .55) & (dist < .85)
    detail = gray-cv2.GaussianBlur(gray, (0, 0), max(.8, r*.06))
    white = safe & (dist > 1.17) & (dist < 2.2)
    result = dict(limbus, pupil_ratio=pupil['circle'][2]/r if pupil else None, radial=radial,
                  limbal_contrast=radial[2]-radial[-1] if None not in radial else None,
                  texture_std=float(detail[annulus].std()) if annulus.sum() >= 16 else None, lamps=lamps)
    if pupil and pupil.get('soft_edge'):
        result['pupil_soft_edge'] = True
    if white.sum() >= max(12, .06*r*r):
        levels = gray[white]
        q90, q98 = np.quantile(levels, [.9, .98])
        bright = image[white][(levels >= q90) & (levels <= q98)]
        if len(bright):
            result['bright_white'] = np.median(bright, 0).tolist()
        result['white_gradient'] = float(np.quantile(levels, .85)-np.quantile(levels, .15))
    return result


def surroundings(image, ring):
    """Directional contrast proxies in an eye-aligned crop. Assume 30 mm canthus distance."""
    ring = np.asarray(ring)
    axis = ring[0]-ring[8]
    up = np.array([axis[1], -axis[0]])*np.sign(axis[0])
    y, x = np.mgrid[-140:120, -30:231]
    grid = np.float32(ring[8]-.5+(axis*x[..., None]-up*y[..., None])/200)
    g = cv2.remap(np.sqrt(np.maximum(image@LUMA, 0)).astype(np.float32), grid, None, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
    def blur(mm):
        return cv2.GaussianBlur(g, (0, 0), mm*200/30/2.355)
    layers = [blur(mm) for mm in (.5, 2, 8, 16)]
    low = (y > 50) & (y < 110) & (x > 0) & (x < 200)
    ridge = layers[1]-layers[0]
    brow = g[:72, 30:230]
    dark = brow < np.median(g)*.73
    dy, dx = np.gradient(brow)
    angle = np.arctan2((2*dx*dy)[dark].sum(), (dx**2-dy**2)[dark].sum())/2
    # Sample at the observed lid rather than a fixed height above the canthi.
    middle = ring[1:8]-ring[8]
    edge = -middle@up/(axis@axis)*200+140
    along = middle@axis/(axis@axis)*200
    column = np.arange(30, 230)
    centre = np.interp(column-30, along[::-1], edge[::-1])
    band = ridge[np.clip(np.rint(centre+np.arange(-54, 4)[:, None]).astype(int), 0, len(g)-1), column]
    profile = band[:44, 50:150].mean(1)
    return dict(under_eye_std=[float((b-a)[low].std()) for a, b in zip(layers, layers[1:])],
                crease_mm=float((54-profile.argmax())*.15) if profile.max() > .01 else None,
                crease_contrast=float(profile.max()), brow_coverage=float(dark.mean()),
                brow_axis_rad=float(angle) if dark.sum() > 30 else None,
                brow_profile=[float(v.mean()) for v in np.array_split(dark, 8, axis=1)],
                lash_contrast=[float(np.quantile(v, .95)) for v in np.array_split(band[44:], 5, axis=1)])


def compare(photo, beauty, want, got, seed, ring, lab):
    a, b = (observe(im, mask, seed) for im, mask in ((photo, want), (beauty, got)))
    row = dict(photo=a, render=b, skin_photo=surroundings(photo, ring), skin_render=surroundings(beauty, ring))
    pa, pb = row['skin_photo'], row['skin_render']
    row['brow_profile_mae'] = float(np.mean(np.abs(np.subtract(pa['brow_profile'], pb['brow_profile']))))
    row['lash_contrast_mae'] = float(np.mean(np.abs(np.subtract(pa['lash_contrast'], pb['lash_contrast']))))
    if pa['crease_mm'] is not None and pb['crease_mm'] is not None:
        row['crease_error_mm'] = abs(pa['crease_mm']-pb['crease_mm'])
    if 'circle' in a and 'circle' in b:
        row['reflections'] = lamp_errors(a, b)
        p, q = np.array(a['circle']), np.array(b['circle'])
        row.update(offset_pct=float(100*np.linalg.norm(p[:2]-q[:2])/np.linalg.norm(ring[0]-ring[8])),
                   diameter_ratio=float(q[2]/p[2]))
        if a['pupil_ratio'] and b['pupil_ratio']:
            row['pupil_error'] = abs(a['pupil_ratio']-b['pupil_ratio'])
        if 'bright_white' in a and 'bright_white' in b:
            row['bright_white_lab'] = float(np.linalg.norm(lab(a['bright_white'])-lab(b['bright_white'])))
    return row


def lamp_errors(photo, render):
    """One-to-one matching within 0.20 apparent iris radii, plus unmatched highlight counts."""
    from scipy.optimize import linear_sum_assignment
    a, b = photo['lamps'], render['lamps']
    pairs = []
    if a and b:
        xy = lambda lamps: np.array([v['xy'] for v in lamps])
        cost = np.linalg.norm(xy(a)[:, None]-xy(b), axis=-1)
        for i, j in zip(*linear_sum_assignment(np.where(cost <= .2, cost, 100.))):
            if cost[i, j] <= .2:
                pairs.append(dict(offset=float(cost[i, j]), area_ratio=b[j]['area']/a[i]['area'],
                                  peak_ratio=b[j]['peak']/a[i]['peak']))
    return dict(matched=pairs, missed=len(a)-len(pairs), extra=len(b)-len(pairs))
