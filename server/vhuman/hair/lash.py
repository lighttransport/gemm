"""Eyelashes on the edge of the eye openings of a GNM head.

Optional measurements adjust groups along each lid. Individual hairs remain anatomical
priors and the strands are marked as unobserved. Each is rooted on the lid edge and turns with the lid, so it follows blinks.
"""
import numpy as np

from . import strands

#            hairs, length (mm) at inner corner / two thirds out / outer corner, angle (deg) at root and tip: up (+) or down from straight ahead
LIDS = dict(upper=(120, (3.5, 6.2, 4.5), (-2., 60.)), lower=(70, (2., 3.4, 2.6), (-4., -34.)))
WIDTH = 6e-5            # metres at the root
POINTS = 10
INNER = .08             # the inner corner has no lashes
SWING = 1.7             # how much further an upper lash turns than its root


def openings(vertices, triangles):
    """Lid edges of both eyes: {(side, lid): vertex numbers from the inner to the outer corner}. side +1 is the person's left.
    vertices: any GNM head facing +z, y up; triangles: its skin."""
    e = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1); edges, count = np.unique(e, axis=0, return_counts=True)
    next_to = {}
    for a, b in edges[count == 1]:
        next_to.setdefault(int(a), []).append(int(b)); next_to.setdefault(int(b), []).append(int(a))
    out, seen = {}, set()
    for first in next_to:
        if first in seen:
            continue
        loop, previous, here = [first], None, first
        while True:
            step = [n for n in next_to[here] if n != previous and n not in loop]
            if not step:
                break
            previous, here = here, step[0]; loop.append(here)
        seen.update(loop); q = vertices[loop]; size = np.ptp(q, axis=0); side = int(np.sign(q[:, 0].mean()))
        if not (.015 < size[0] < .045 and .003 < size[1] < .02 and abs(q[:, 0].mean()) > .015):
            continue                    # mouth, nostrils, neck
        i, j = sorted((int(np.abs(q[:, 0]).argmin()), int(np.abs(q[:, 0]).argmax())))
        paths = [loop[i:j+1], (loop[j:]+loop[:i+1])]
        paths.sort(key=lambda p: -vertices[p, 1].mean())
        for lid, path in zip(('upper', 'lower'), paths):
            out[side, lid] = np.array(path if abs(vertices[path[0], 0]) < abs(vertices[path[-1], 0]) else path[::-1])
    if len(out) != 4:
        raise ValueError(f'expected two eye openings, found {len(out)//2}')
    return out


def in_front(q, vertices, triangles, *, step=1.5e-4, rounds=12, whole=False):
    """Moves what is under the lid skin forwards: from the first such point the rest of the hair goes along, so it keeps its shape.
    whole: move all of it instead, so it keeps its length too.
    Forwards and not along the skin's normal, which at the lid edge points into the eye."""
    q = q.copy(); near = triangles[np.linalg.norm(vertices[triangles].mean(1)[:, None]-q[::8, 0][None], axis=-1).min(1) < .025]
    for _ in range(rounds):
        low = strands.height(q[:, 1:], vertices, near) < -1e-4
        if not low.any():
            break
        if whole:
            q[low.any(1), :, 2] += step
        else:
            q[:, 1:, 2] += step*np.maximum.accumulate(low, axis=1)
    return q


def _flex(rest, root, turn, swing, yaw):
    """Rotate segments individually so a descending lid can uncurl the tips."""
    d = np.diff(rest, axis=1)
    distal = np.linspace(0., 1., d.shape[1])
    tilt = turn[:, None] + .55*swing[:, None]*distal**2
    x, y, z = d.transpose(2, 0, 1)
    h = y*np.cos(tilt)+z*np.sin(tilt)
    depth = z*np.cos(tilt)-y*np.sin(tilt)
    a = yaw[:, None]
    segments = np.stack([x*np.cos(a)+depth*np.sin(a), h, depth*np.cos(a)-x*np.sin(a)], -1)
    return np.concatenate([root[:, None], root[:, None]+segments.cumsum(1)], axis=1)


def pose(s, head, bind, triangles, *, reference=None):
    """(S, P, 3) lashes with the lids of `head` moved from `bind`, the head they were grown on; both in the same head pose. A lash turns as
    far as its root has turned about the eye (the lid edge's own triangles tilt unevenly in a blink), upper ones further, and what the
    other lid would cover moves in front of it. Bake the result as morph targets for a runtime."""
    rest = strands.pose(s, bind); root = strands.anchors(head, s.corners, s.weights)+(rest[:, 0]-strands.anchors(bind, s.corners, s.weights))
    upper = rest[:, -1, 1] > rest[:, 0, 1]; rings = openings(bind, np.asarray(triangles))
    centre = {side: bind[np.r_[rings[side, 'upper'], rings[side, 'lower']]].mean(0)-[0, 0, .012] for side in (1, -1)}
    c = np.array([centre[1 if x > 0 else -1] for x in rest[:, 0, 0]])
    about = lambda p: np.arctan2(p[:, 1]-c[:, 1], p[:, 2]-c[:, 2])
    turn = (about(root)-about(rest[:, 0]))*np.where(upper, SWING, 1.); cos, sin = np.cos(turn)[:, None], np.sin(turn)[:, None]
    if reference is not None:
        # Measure only animation on top of the fitted portrait.
        offset = strands.anchors(head-reference, s.corners, s.weights)
        swing = np.minimum(about(root)-about(root-offset), 0.)*upper
        yaw = np.clip(offset[:, 0]/.012, -.18, .18)
        return in_front(_flex(rest, root, turn.ravel(), swing, yaw), head, np.asarray(triangles), whole=True)
    d = rest-rest[:, :1]; q = root[:, None]+np.stack([d[..., 0], cos*d[..., 1]+sin*d[..., 2], cos*d[..., 2]-sin*d[..., 1]], -1)
    return in_front(q, head, np.asarray(triangles), whole=True)


def guide_roots(s, segments):
    """Concentrate nearby strands around observed strokes without changing strand count."""
    positions = s.copy()
    centres = np.linspace(.17, .89, len(segments))
    angles = np.interp(s, centres, [(item or {}).get('angle', 0.) for item in segments])
    for i, item in enumerate(segments):
        tracks = (item or {}).get('roots', [])
        if not tracks:
            continue
        lo, hi = .08+.90*np.array([24*i, 24*i+24])/119
        inside = (s >= lo) & (s < hi)
        delta = np.array([r['at'] for r in tracks])-s[inside, None]
        nearest = np.argmin(np.abs(delta), axis=1)
        distance = delta[np.arange(len(nearest)), nearest]
        strength = np.array([r['confidence'] for r in tracks])[nearest]*np.exp(-.5*(distance/.025)**2)
        positions[inside] += .4*strength*distance
        angles[inside] += .6*strength*(np.array([r['angle'] for r in tracks])[nearest]-angles[inside])
    return positions, angles


def lashes(vertices, triangles, *, evidence=None, eyes=(), colour=(.012, .008, .006), seed=0, length=1., amount=1.):
    """Strands of both eyes, upper and lower, on this head. eyes: (centre, radius) spheres the lashes stay outside of. length and amount scale the usual values."""
    rng = np.random.default_rng(seed); v = np.asarray(vertices, float); triangles = np.asarray(triangles); rings = openings(v, triangles)
    third = {}
    for a, b, c in triangles:
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            third[min(x, y), max(x, y)] = z
    roots, corners, weights, widths = [], [], [], []
    for (side, lid), path in rings.items():
        count, lengths, (a0, a1) = LIDS[lid]; n = int(round(count*amount))
        segments = (evidence or {}).get('left' if side > 0 else 'right', {}).get(lid, [])
        if any(segments):
            density = np.array([(item or {}).get('density', 1.) for item in segments])
            n = int(round(n*density.mean()))
        line = v[path]; step = np.linalg.norm(np.diff(line, axis=0), axis=1); run = np.r_[0, np.cumsum(step)]; total = run[-1]
        s = np.clip(INNER+(1-INNER)*(np.arange(n)+rng.uniform(-.3, 1.3, n))/n, 0, .995)
        if any(segments):
            cumulative = np.r_[0, np.cumsum(density)]
            s = np.interp((s-INNER)/(1-INNER), cumulative/cumulative[-1], np.linspace(INNER, .995, len(cumulative)))
        # Retain clump membership when a small root shift crosses a clump boundary.
        original = s
        if any(segments):
            s, measured_lean = guide_roots(s, segments)
        k = np.clip(np.searchsorted(run, s*total, 'right')-1, 0, len(step)-1); u = (s*total-run[k])/step[k]
        at = line[k]*(1-u[:, None])+line[k+1]*u[:, None]
        centre = v[np.r_[rings[side, 'upper'], rings[side, 'lower']]].mean(0)
        t = line[k+1]-line[k]; t /= np.linalg.norm(t, axis=1, keepdims=True)
        away = at-centre; away -= (away*t).sum(1, keepdims=True)*t; away /= np.linalg.norm(away, axis=1, keepdims=True)         # from the opening, within the lid
        # outer lashes swing towards the temple; lashes stand in uneven clumps whose tips meet
        many = max(n//6, 1); clump = np.clip((original*many+rng.uniform(-.7, .7, n)).astype(int), 0, many-1); lean = np.radians(np.interp(s, [0, .5, 1], [-8, 4, 34])+rng.normal(0, 8, many)[clump])
        # ahead, up and out are the head's, level, not the lid's: taken from the sloping edge, lashes tip down and cross the eye towards the corners
        def local(key, default):
            centres = np.linspace(.17, .89, len(segments))
            return np.interp(s, centres, [(v or {}).get(key, default) for v in segments])
        if any(segments):
            lean += np.radians(measured_lean)
            widths.append(local('width', 1.))
        else:
            widths.append(np.ones(n))
        forward = np.column_stack([side*np.sin(lean), np.zeros(n), np.cos(lean)]); upward = np.array([0, 1., 0])
        long = np.interp(s, [0, .66, 1], lengths)*1e-3*length*np.exp(rng.normal(0, .22, n))*rng.uniform(.8, 1.2, many)[clump]
        root = at+[0, 0, 1.5e-4]+away*rng.uniform(0, 6e-4, (n, 1))                                                              # in a band, not one row
        f = np.linspace(0, 1, POINTS-1); angle = np.radians(a0+(a1-a0)*f+rng.normal(0, 7, (n, 1))+rng.normal(0, 5, (many, 1))[clump])
        if any(segments):
            reach = local('length', 1.)
            long *= reach
            angle += np.radians(35*(reach-1))[:, None]*f*(1 if lid == 'upper' else -1)
        if lid == 'lower':
            angle = np.clip(angle, np.radians(-40.), np.radians(-2.))   # lower lashes stay down, never back up or into the face
        d = forward[:, None]*np.cos(angle)[..., None]+upward*np.sin(angle)[..., None]
        q = np.concatenate([root[:, None], root[:, None]+np.cumsum(d*(long/(POINTS-1))[:, None, None], axis=1)], axis=1)
        tip = np.stack([q[clump == c, -1].mean(0) if (clump == c).any() else np.zeros(3) for c in range(many)])
        pull = rng.uniform(.2, .55, many)[clump, None]*np.linspace(0, 1, POINTS)**2
        q += (tip[clump]-q[:, -1])[:, None]*pull[..., None]
        for c, r in eyes:       # further from the eyeball the further along the hair, so none lies on it; the sphere also falls short of the cornea
            d = q[:, 1:]-c; far = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9); least = r+2e-4+8e-4*np.linspace(0, 1, POINTS)[1:, None]
            q[:, 1:] = np.where(far < least, c+d*least/far, q[:, 1:])
        roots.append(q)
        for edge, share in zip(k, u):
            a, b = int(path[edge]), int(path[edge+1]); corners.append((a, b, third[min(a, b), max(a, b)])); weights.append((1-share, share, 0.))
    q = in_front(np.concatenate(roots), v, triangles); taper = np.linspace(1, .15, POINTS)**.7
    return strands.attach(q, v, np.array(corners), np.array(weights), width=WIDTH*taper[None]*np.concatenate(widths)[:, None], colour=colour, observed=False, kind='lash')
