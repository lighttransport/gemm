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


def solve(shading, normals, weight, lamps=(), floor=None, *, directions=400, smooth=.02, rounds=6):
    """Radiant energy (N+len(lamps), 3) arriving from each direction and the directions, from shading = sum energy * cos / pi.
    lamps: directions the eyes have shown; they are not held down by `smooth`, so light goes there when the skin allows it.
    floor: energy (lamps, 3) that each lamp has at least.
    Robust: cells in cast shadow or shine lose their say."""
    d = sphere(directions) if not len(lamps) else np.concatenate([sphere(directions), np.asarray(lamps)]); A = np.clip(normals@d.T, 0, None)/np.pi
    scale = max(float(np.median(shading.mean(1))), 1e-9); grey = shading.mean(1)/scale; w = weight/weight.max(); robust = np.ones(len(w))
    hold = np.full(len(d), np.sqrt(smooth)*np.linalg.norm(A)/np.sqrt(len(d))); hold[directions:] = 0
    base = np.zeros((len(d), 3))
    if floor is not None and len(lamps):
        base[directions:] = floor
    low = base.mean(1)/scale
    for _ in range(rounds):
        k = w*robust; x = nnls(np.concatenate([A*k[:, None], np.diag(hold)[:, :]]), np.concatenate([(grey-A@low)*k, np.zeros(len(d))]), maxiter=20*len(d))[0]+low
        miss = grey-A@x; s = 1.48*np.median(abs(miss))+.02; robust = 1/(1+(miss/(2*s))**2)
    energy = np.zeros((len(d), 3)); keep = x > 1e-4*x.sum(); k = (w*robust)[:, None]
    for c in range(3):                                          # colour: same places, own strength
        energy[keep, c] = nnls(np.concatenate([A[:, keep]*k, np.diag(hold[keep])]), np.concatenate([(shading[:, c]-A@base[:, c])/scale*k[:, 0], hold[keep]*(x-low)[keep]]))[0]
    return d, energy*scale+base, robust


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


def light(shading, normals, weight, lamps=(), *, near=20., rounds=4, sure_of=.5):
    """dict(directions, energy, lamps): the light that shades the skin, from its `samples`. lamps: those of eyes.merge; only the ones both eyes show, or that lie within
    35 degrees of the light the skin finds itself, are believed. The strongest light of the skin joins them unless one of them is it."""
    # The mirror image of a lamp tells how bright it is: .8-.95 of the truth on linear renders, .1-2 after a photo's tone curve (2026-12-23). The
    # share `sure_of` of it is the least a lamp gets that both eyes show; the skin alone gives a small second lamp nothing.
    s, n, w = shading, normals, weight; turn = lambda a, b: np.degrees(np.arccos(np.clip(a@b, -1, 1)))
    if len(s) < 40:
        raise ValueError('too little bare skin to read the light from')
    main, share = main_light(s, n, w); sure = [v for v in lamps if v['eyes'] == 2 or turn(v['direction'], main) < 35][:4]; places = [v['direction'] for v in sure]
    if not any(turn(p, main) < near for p in places):
        places.append(main)
    floor = np.zeros((len(places), 3))
    for i, v in enumerate(sure):
        if v['eyes'] == 2 and 'flux' in v:
            floor[i] = sure_of*v['radiance']*v['flux']/max(float(np.dot(v['radiance'], (.2126, .7152, .0722))), 1e-9)
    d, energy, robust = solve(s, n, w, places, floor, rounds=rounds); total = max(float(energy.sum()), 1e-12)
    named = [dict(direction=p, energy=energy[len(d)-len(places)+i], share=float(energy[len(d)-len(places)+i].sum()/total), source='eyes' if i < len(sure) else 'skin') for i, p in enumerate(places)]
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
