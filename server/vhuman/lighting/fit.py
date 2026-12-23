"""Light around the head from the shading of the skin, with lamps the eyes have shown. Nothing negative, relative to the given skin colour."""
import numpy as np
from scipy.optimize import nnls


def sphere(n):
    """n unit directions spread evenly over the sphere."""
    i = np.arange(n)+.5; z = 1-2*i/n; a = np.pi*(1+5**.5)*i; r = np.sqrt(1-z*z)
    return np.stack([r*np.cos(a), z, r*np.sin(a)], -1)


def samples(photo, albedo, normal, weight, *, count=1500, bins=600):
    """(shading (N, 3), normal (N, 3), weight): photo / albedo as medians over cells of alike normals, so that shine and moles drop out."""
    ok = (weight > .5) & (albedo.min(-1) > .004) & np.isfinite(normal).all(-1) & (abs(normal).sum(-1) > .1) & np.isfinite(photo).all(-1); n = normal[ok]; n = n/np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    s = photo[ok]/albedo[ok]; cell = np.empty(len(n), int); d = sphere(bins)
    for k in range(0, len(n), 65536):
        cell[k:k+65536] = (n[k:k+65536]@d.T).argmax(1)
    order = np.argsort(cell); cell = cell[order]; cut = np.flatnonzero(np.diff(cell))+1; out = []
    for idx in np.split(order, cut):
        if len(idx) >= 30:
            m = n[idx].mean(0); out.append((np.median(s[idx], 0), m/np.linalg.norm(m), np.sqrt(len(idx))))
    return tuple(np.array(v) for v in zip(*out)) if out else (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))


SOFT = 14.              # degrees a direction of the even light is spread over (gaussian), here and in the map
WIDTHS = (1.5, 4., 8., 14.)          # the same for a lamp the skin finds


def around(p, width, count=32):
    """count directions that stand for a gaussian light of `width` degrees around p."""
    i = np.arange(count)+.5; a = np.radians(width)*np.sqrt(-2*np.log(1-i/count)); f = np.pi*(1+5**.5)*i; u = np.cross(p, [0, 1, 0] if abs(p[1]) < .9 else [1, 0, 0]); u = u/np.linalg.norm(u); v = np.cross(p, u)
    return p*np.cos(a)[:, None]+(u*np.cos(f)[:, None]+v*np.sin(f)[:, None])*np.sin(a)[:, None]


def spread(d, width=SOFT):
    """(M, M) share of the light of direction j that arrives from direction i."""
    k = np.exp((np.clip(d@d.T, -1, 1)-1)/np.radians(width)**2); return k/k.sum(0)


def place(shading, normals, weight, seen):
    """(direction, width, cost): the lamp that explains the shading best together with soft light, by the edges of the shadows."""
    d = sphere(400); y = shading.mean(1); y = y/np.median(y); k = weight/weight.max(); A = np.clip(normals@d.T, 0, None)*seen(d); wide = np.exp((d@sphere(12).T-1)/np.radians(40)**2); soft = A@(wide/wide.sum(0))
    def cost(column):
        X = np.c_[column, soft]; r = np.ones(len(y))
        for _ in range(3):
            x = nnls(X*(k*r)[:, None], y*k*r)[0]; m = abs(X@x-y); r = 1/(1+(m/(2*(1.48*np.median(m)+.02)))**2)
        return float((k*np.minimum(m, .5)).sum()/k.sum())
    light_of = lambda p, width, count=32: (lambda q: (np.clip(normals@q.T, 0, None)*seen(q)).mean(1))(around(p, width, count))
    point = lambda q: [cost(c) for c in (np.clip(normals@q.T, 0, None)*seen(q)).T]; pick = np.flatnonzero(d[:, 2] > -.35); c = [cost(A[:, i]) for i in pick]; tries = []
    for p in [main_light(shading, normals, weight)[0], *d[pick[np.argsort(c)[:3]]]]:                       # the grid is 10 degrees wide: walk on from its best places
        for step in (6., 3., 1.5):
            q = np.concatenate([[p], around(p, step, 12)]); v = point(q); p = q[int(np.argmin(v))]
        tries.append((min(v), p))
    best = min(tries, key=lambda t: t[0])[1]
    c = [cost(light_of(best, v)) for v in WIDTHS]; i = int(np.argmin(c))
    if WIDTHS[i] >= 8:                                         # the best point lamp may sit at the rim of a wide one
        for step in (6., 3.):
            q = np.concatenate([[best], around(best, step, 8)]); best = q[int(np.argmin([cost(light_of(p, WIDTHS[i], 12)) for p in q]))]
        c = [cost(light_of(best, v)) for v in WIDTHS]; i = int(np.argmin(c))
    return best, WIDTHS[i], c[i]


def solve(shading, normals, weight, lamps=(), floor=None, *, seen=None, widths=None, tint=.3, directions=400, smooth=.02, rounds=6):
    """Radiant energy (N+len(lamps), 3) arriving from each direction and the directions, from shading = sum energy * cos / pi.
    lamps: directions the eyes have shown; they are not held down by `smooth`, so light goes there when the skin allows it.
    floor: energy (lamps, 3) that each lamp has at least. seen: function of directions that gives how much of their light reaches each sample (N, M);
    with it lights are as wide as in the map (`widths` for the lamps, SOFT for the rest) and shadows count.
    Robust: cells in cast shadow or shine lose their say."""
    d = sphere(directions) if not len(lamps) else np.concatenate([sphere(directions), np.asarray(lamps)]); A = np.clip(normals@d.T, 0, None)/np.pi
    if seen is not None:
        A[:, :directions] = (A[:, :directions]*seen(d[:directions]))@spread(d[:directions])
        for i, p in enumerate(lamps):
            q = around(np.asarray(p), widths[i]); A[:, directions+i] = (np.clip(normals@q.T, 0, None)*seen(q)).mean(1)/np.pi
    scale = max(float(np.median(shading.mean(1))), 1e-9); grey = shading.mean(1)/scale; w = weight/weight.max(); robust = np.ones(len(w))
    hold = np.full(len(d), np.sqrt(smooth)*np.linalg.norm(A)/np.sqrt(len(d))); hold[directions:] = 0
    base = np.zeros((len(d), 3))
    if floor is not None and len(lamps):
        base[directions:] = floor
    low = base.mean(1)/scale
    for _ in range(rounds):
        k = w*robust; x = nnls(np.concatenate([A*k[:, None], np.diag(hold)[:, :]]), np.concatenate([(grey-A@low)*k, np.zeros(len(d))]), maxiter=20*len(d))[0]+low
        miss = grey-A@x; s = 1.48*np.median(abs(miss))+.02; robust = 1/(1+(miss/(2*s))**2)
    # Colour. Single channels fitted on their own turn small errors of the skin colour into coloured light, which skin squares left out of the fit do not
    # confirm (11 portraits, 2026-12-24). So every lamp has its own colour, but lamps within 30 degrees (one window) share it, and so does all other light,
    # which may stray by `tint`. The weaker a light, the closer it stays to the colour of all.
    k = w*robust; rest = x[:directions]; lamp = x[directions:]; own = A[:, directions:]; low = base[directions:]/scale; energy = np.zeros((len(d), 3)); on = np.flatnonzero(rest > 1e-4*x.sum())
    kin = np.arange(len(lamp)); heads = []
    for i in np.argsort(-lamp):
        kin[i] = next((j for j in heads if d[directions+i]@d[directions+j] > np.cos(np.radians(30))), i)
        if kin[i] == i:
            heads.append(i)
    parts = np.stack([own[:, kin == j]@lamp[kin == j] for j in heads]+[A[:, :directions]@rest], 1)*k[:, None]; whole = k*(A@x); full = max(np.linalg.norm(whole), 1e-12); hold = .1*full*np.sqrt(np.linalg.norm(parts, axis=0)/full)
    B = A[:, on]*rest[on]*k[:, None]; pull = tint*full*np.sqrt(rest[on]/max(x.sum(), 1e-12))
    for c in range(3):
        y = shading[:, c]/scale*k; common = y@whole/full**2; q = nnls(np.r_[parts, np.diag(hold)], np.r_[y, hold*common])[0]
        for j, v in zip(heads, q):
            energy[directions:, c][kin == j] = lamp[kin == j]*v
        energy[on, c] = rest[on]*nnls(np.r_[B, np.diag(pull)], np.r_[y-parts[:, :-1]@q[:-1], pull*q[-1]])[0] if len(on) else 0
    energy[directions:] *= np.maximum(1, low.mean(1)/np.maximum(energy[directions:].mean(1), 1e-12))[:, None]            # the floor holds for the brightness
    return d, energy*scale, robust


def main_light(shading, normals, weight):
    """(direction, share): the one lamp that with an even light explains the shading best, and how much of the light on a surface that faces it
    is its own. Skin darker than that counts less: it lies in a cast shadow."""
    from scipy.optimize import least_squares
    grey = shading.mean(1); grey = grey/max(np.percentile(grey, 90), 1e-9); k = weight/weight.max(); mean = (normals*grey[:, None]).sum(0)
    def miss(q):
        d = np.maximum(normals@q[:3], 0)+abs(q[3])-grey
        return k*np.where(d > 0, .4, 1.)*d
    best = min((least_squares(miss, [*z, .05], loss='soft_l1', f_scale=.05) for z in (normals[grey.argmax()], mean/np.linalg.norm(mean))), key=lambda o: o.cost).x
    size = np.linalg.norm(best[:3]); return best[:3]/max(size, 1e-9), float(size/max(size+abs(best[3]), 1e-9))


def light(shading, normals, weight, lamps=(), *, near=20., rounds=4, sure_of=.5, seen=None):
    """dict(directions, energy, lamps): the light that shades the skin, from its `samples`, or shadows.patches and `seen` (see solve). lamps: those of eyes.merge; only the ones both eyes show, or that lie within
    35 degrees (10 when cast shadows fix its place) of the light the skin finds itself, are believed. The strongest light of the skin joins them unless one of them is it."""
    # The mirror image of a lamp tells how bright it is: .8-.95 of the truth on linear renders, .1-2 after a photo's tone curve (2026-12-23). The
    # share `sure_of` of it is the least a lamp gets that both eyes show; the skin alone gives a small second lamp nothing.
    s, n, w = shading, normals, weight; turn = lambda a, b: np.degrees(np.arccos(np.clip(a@b, -1, 1)))
    if len(s) < 40:
        raise ValueError('too little bare skin to read the light from')
    main, share = main_light(s, n, w); width = None
    if seen is not None:
        main, width, _ = place(s, n, w, seen)
    sure = [v for v in lamps if v['eyes'] == 2 or turn(v['direction'], main) < (35 if seen is None else 10)][:4]; places = [v['direction'] for v in sure]
    if not any(turn(p, main) < near for p in places):
        places.append(main)
    floor = np.zeros((len(places), 3))
    for i, v in enumerate(sure):
        if v['eyes'] == 2 and 'flux' in v:
            floor[i] = sure_of*v['radiance']*v['flux']/max(float(np.dot(v['radiance'], (.2126, .7152, .0722))), 1e-9)
    widths = [max(v['spread'], WIDTHS[0]) if 'spread' in v else 8. for v in sure]+[width or SOFT*.6]*(len(places)-len(sure))
    d, energy, robust = solve(s, n, w, places, floor, rounds=rounds, seen=seen, widths=widths); total = max(float(energy.sum()), 1e-12)
    named = [dict(direction=p, energy=energy[len(d)-len(places)+i], share=float(energy[len(d)-len(places)+i].sum()/total), width=widths[i], source='eyes' if i < len(sure) else 'skin') for i, p in enumerate(places)]
    return dict(directions=d, energy=energy, lamps=sorted(named, key=lambda v: -v['share']), main=main, main_share=share, trusted=robust)


def peaks(d, energy, *, width=25., share=.12, most=3):
    """[(direction, share of the energy)] of the lights in a solution: energy within `width` degrees of each strongest place."""
    e = energy.sum(-1) if energy.ndim > 1 else energy.copy(); e = e.astype(float).copy(); total = e.sum(); out = []; near = np.cos(np.radians(width))
    while total > 0 and len(out) < most:
        lobe = (d@d.T > near).astype(float)@e; i = int(lobe.argmax())
        if lobe[i] < share*total:
            break
        m = d@d[i] > near; v = (d[m]*e[m, None]).sum(0); out.append((v/np.linalg.norm(v), float(e[m].sum()/total))); e[m] = 0
    return out
