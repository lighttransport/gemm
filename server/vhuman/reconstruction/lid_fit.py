"""Fit the opening between the eyelids to its outline in the photo.

The face fit has few shapes for the lids, so eyes come out too narrow, too open or too high. Here the lids slide over the eyeball: every point near the eye keeps
its distance from the centre of the eyeball and turns around it until the opening, as the camera of the photo sees it, matches the traced one. The shift
fades out towards the brow and the cheek, and nothing else moves.
"""
import cv2
import numpy as np

ZOOM = 8                                       # mask pixels per photo pixel
REACH = .060                                   # only skin within this distance of the eyeball's centre can cover the eye, metres
FULL, FADE, SPREAD = .003, .015, 3.            # the lid moves as one piece up to FULL from its edge and not at all from FADE on, metres; large shifts fade over SPREAD times their size
LID = .004                                     # the visible edge of a lid lies up to this far from where its skin ends, metres
SAMPLES = 25                                   # columns between the corners
INNER = .15                                    # share of the way that the inner corner goes sideways to the photo's: the traced corner includes the pink tissue, which is
#                                                skin of the head (its colour comes from the photo). Up and down it goes all the way
EDGE_ON = .35                                  # cosine to the camera below which the lid counts as seen edge-on
OUTER, NOSE = 0, 8                             # corners in a ring of lid points: outer corner, upper lid, inner corner, lower lid


def near_faces(points, triangles, skin, centre, camera):
    """Skin triangles between the eye and the camera."""
    t = triangles[skin[triangles].all(1)]; c = points[t].mean(1)-centre; view = camera.origin-centre; view = view/np.linalg.norm(view)
    return t[(np.linalg.norm(c, axis=1) < REACH) & (c@view > -.002)]


def opening(points, faces, camera, box):
    """Mask (ZOOM pixels per photo pixel) of the largest hole in the skin inside box = (x0, y0, x1, y1), photo pixels."""
    x0, y0, x1, y1 = box; size = int(round((y1-y0)*ZOOM)), int(round((x1-x0)*ZOOM)); p = (camera.project(points[faces].reshape(-1, 3))[0].reshape(-1, 3, 2)-[x0, y0])*ZOOM-.5
    cover = np.zeros(size, np.uint8)
    for t in np.int32(np.round(p*16)):
        cv2.fillConvexPoly(cover, t, 1, shift=4)
    n, label, stat, _ = cv2.connectedComponentsWithStats(1-cover, connectivity=4); inside = [i for i in range(1, n) if stat[i, 0] > 0 and stat[i, 1] > 0 and stat[i, 0]+stat[i, 2] < size[1] and stat[i, 1]+stat[i, 3] < size[0]]
    return label == max(inside, key=lambda i: stat[i, cv2.CC_STAT_AREA]) if inside else np.zeros(size, bool)


def box_of(ring, margin=.6):
    ring = np.asarray(ring); w = np.ptp(ring[:, 0]); lo, hi = ring.min(0)-margin*w, ring.max(0)+margin*w
    return tuple(float(v) for v in (*np.floor(lo), *np.ceil(hi)))


def lines(mask, axis):
    """Corners and lid lines of an opening. axis: unit vector outer corner -> inner corner, mask pixels. Returns (2 corners, upper [SAMPLES, 2], lower)."""
    y, x = np.nonzero(mask); p = np.stack([x, y], -1).astype(float); along = p@axis; across = p@np.array([-axis[1], axis[0]])*np.sign(axis[0] or 1)            # across grows downwards
    a, b = along.min(), along.max(); k = np.clip(((along-a)/max(b-a, 1e-6)*60).astype(int), 0, 59); up = np.array([across[k == i].min() if (k == i).any() else np.nan for i in range(60)]); low = np.array([across[k == i].max() if (k == i).any() else np.nan for i in range(60)])
    s = (np.arange(60)+.5)/60; ok = np.isfinite(up); u = np.linspace(0, 1, SAMPLES); normal = np.array([-axis[1], axis[0]])*np.sign(axis[0] or 1)
    ends = [across[along <= a+1].mean(), across[along >= b-1].mean()]; at = lambda v: np.interp(u, np.r_[0, s[ok], 1], np.r_[ends[0], v[ok], ends[1]]); line = lambda v: (a+u*(b-a))[:, None]*axis+v[:, None]*normal
    return line(at(up)), line(at(low))


def fill(ring, box):
    """Mask of a traced opening, with a smooth line through its points."""
    from scipy.interpolate import PchipInterpolator
    ring = np.asarray(ring, float); n = len(ring); parts = []
    for ids in (np.arange(OUTER, NOSE+1), np.r_[np.arange(NOSE, n), OUTER]):
        q = ring[ids]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; parts.append(PchipInterpolator(t, q)(np.linspace(0, t[-1], 60))[:-1])
    mask = np.zeros((int(round((box[3]-box[1])*ZOOM)), int(round((box[2]-box[0])*ZOOM))), np.uint8); cv2.fillPoly(mask, [np.int32(np.round(((np.concatenate(parts)-box[:2])*ZOOM-.5)*16))], 1, shift=4); return mask > 0


def overlap(a, b):
    return float((a & b).sum()/max((a | b).sum(), 1))


def slide(points, centre, camera, shift):
    """Move points by `shift` photo pixels, each over its own sphere around centre. Where the sphere turns away from the camera the change of depth fades to
    zero and then reverses, so that neighbours stay together."""
    pixels, depth = camera.project(points); view = camera.rays(pixels); flat = camera.rays(pixels+shift); flat = camera.origin+flat*(np.linalg.norm(points-camera.origin, axis=1)/(flat*view).sum(1))[:, None]-points
    arm = points-centre; radius = np.linalg.norm(arm, axis=1, keepdims=True); normal = arm/np.maximum(radius, 1e-9); front = -(normal*view).sum(1, keepdims=True); steady = front**2+EDGE_ON**2
    new = arm+flat+view*((flat*normal).sum(1, keepdims=True)*front/steady); keep = front**2/steady
    return centre+new*(1+keep*(radius/np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)-1))


def aim_lines(goal, first, axis, inner_last):
    """Lid lines to reach: the traced ones, but ending near the head's own inner corner. goal, first: [upper/lower, SAMPLES, 2] of the photo and the head."""
    normal = np.array([-axis[1], axis[0]])*np.sign(axis[0] or 1); along = goal@axis; k = -1 if inner_last else 0; end = along[0, k]-(1-INNER)*(along[0, k]-first[0, k]@axis); u = np.linspace(0, 1, SAMPLES)
    a, b = (along[0, 0], end) if inner_last else (end, along[0, -1]); at = a+u*(b-a); up, low = (np.interp(at, along[i], goal[i]@normal) for i in (0, 1)); mid = (up+low)/2; left = (1-u) if inner_last else u
    close = np.sqrt(np.clip(left/.12, 0, 1)); return np.stack([at[:, None]*axis+(mid+(v-mid)*close)[:, None]*normal for v in (up, low)])


def rim_distance(points, triangles, skin, centre, ids):
    """Distance in space from the edge where the skin ends inside the lids. Zero for all points if the skin has no such edge."""
    t = triangles[skin[triangles].all(1)]; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1); e, count = np.unique(e, axis=0, return_counts=True); rim = np.unique(e[count == 1])
    rim = rim[np.linalg.norm(points[rim]-centre, axis=1) < .022]; return np.linalg.norm(points[ids][:, None]-points[rim][None], axis=-1).min(1) if len(rim) else np.zeros(len(ids))


def fit_eye(points, triangles, skin, centre, camera, target, box, *, lining=None, rounds=6):
    """points: posed head [n, 3]; skin: mask of the outer skin; lining: mask of the skin that goes on inside the lids and
    behind the eyeball, which only follows; target: mask of the opening in the
    photo. Returns (points, report)."""
    every = skin if lining is None else skin | lining
    faces = near_faces(points, triangles, skin, centre, camera); ids = np.flatnonzero(every & (np.linalg.norm(points-centre, axis=1) < REACH)); start = opening(points, faces, camera, box); report = dict(before=overlap(start, target))
    if start.sum() < 50 or target.sum() < 50:
        return points, dict(report, accepted=False, reason='no opening to compare')
    ty, tx = np.nonzero(target); axis = np.linalg.svd(np.stack([tx-tx.mean(), ty-ty.mean()], -1)[::7], full_matrices=False)[2][0]; axis *= np.sign(axis[0]) or 1; inner_last = centre[0] < 0           # the right eye's inner corner is on the right of the photo
    first = np.stack(lines(start, axis)); aim = aim_lines(np.stack(lines(target, axis)), first, axis, inner_last); best, moved = points, points; score = report['before']; space = rim_distance(points, triangles, skin, centre, ids)-LID
    for _ in range(rounds):
        now = np.stack(lines(opening(moved, faces, camera, box), axis))
        d = cv2.GaussianBlur((aim-now)/ZOOM, (5, 1), 1.2, borderType=cv2.BORDER_REPLICATE); edge = now.reshape(-1, 2)/ZOOM+box[:2]; push = d.reshape(-1, 2); mm = np.linalg.norm(points[ids]-camera.origin, axis=1).mean()/camera.focal                       # metres per photo pixel
        pixels = camera.project(moved[ids])[0]; far = np.linalg.norm(pixels[:, None]-edge[None], axis=-1)*mm; w = np.exp(-((far-far.min(1, keepdims=True))/.0025)); w /= w.sum(1, keepdims=True); r = np.maximum(far.min(1), space); total = np.linalg.norm(w@(aim-first).reshape(-1, 2)/ZOOM, axis=1)*mm; t = np.clip((r-FULL)/(np.maximum(FADE, FULL+SPREAD*total)-FULL), 0, 1); fade = 1-t*t*(3-2*t)
        moved = moved.copy(); moved[ids] = slide(moved[ids], centre, camera, (w@push)*fade[:, None]*.9); got = overlap(opening(moved, faces, camera, box), target)
        if got > score+1e-4:
            best, score = moved, got
    normal = lambda p: np.cross(p[faces[:, 1]]-p[faces[:, 0]], p[faces[:, 2]]-p[faces[:, 0]]); a, b = normal(points), normal(best); area = np.linalg.norm(b, axis=1)/np.maximum(np.linalg.norm(a, axis=1), 1e-12); turned = ((a*b).sum(1) < 0)
    return best, dict(report, after=score, accepted=bool(score > report['before']), moved_mm=float(np.linalg.norm(best-points, axis=1).max()*1000), flipped=int(turned.sum()), smallest_area=float(np.quantile(area, .001)), clearance_mm=float((np.linalg.norm(best[ids]-centre, axis=1).min())*1000))


def fit_head(full, neutral, joints, triangles, skin_ids, camera, photo, weights=None, lining=None):
    """Fit the lids of both eyes to the front photo. full: posed GNM head [n, 3]; joints: of the neutral head; photo: uint8 RGB;
    lining: mask of all skin, with the part inside the lids. Returns (new head, report).

    Only the pose of the photo changes. The neutral head keeps its lids, so blinks and other expressions still close the eye."""
    from ..agentic.eye_bench import rings_of
    from .lid_line import openings
    from .offline_assets import follow_eye_sockets
    try:
        rings = rings_of(photo)
    except ValueError as error:
        return full, dict(applied=False, reason=str(error))
    full = np.asarray(full); start = full.astype(float); skin = np.zeros(len(full), bool); skin[skin_ids] = True;  centres, _ = follow_eye_sockets(joints, neutral, full); new = start.copy(); report = {}
    for side, (mask, box, how) in openings(photo, rings, weights).items():
        got, r = fit_eye(start, triangles, skin, centres[dict(left=2, right=3)[side]], camera, mask, box, lining=lining); report[side] = dict(r, outline=how)
        if r['accepted']:
            new += got-start
    applied = any(r['accepted'] for r in report.values())
    return (new.astype(full.dtype) if applied else full), dict(applied=applied, eyes=report)
