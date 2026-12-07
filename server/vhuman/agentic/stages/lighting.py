"""Stage 1: shared SH-9 lighting per view, jointly with a low-frequency albedo in UV (closed-form, no autodiff).

Model (per RGB channel, log domain so it is linear):
    log I[v, n] = a[cell(n)] + sh9(normal[n]) . L[v]
a is a coarse UV-grid albedo (bilinear cells), shared by every view; L[v] is that view's 9 SH coefficients.
Coarse cells cannot represent shading that changes with the normal inside a cell, and every texel seen by two
views ties their lightings together, so the joint fit separates lighting from albedo better than delighting each
view alone, which bakes a different shading residue into each view and shows up as seams.
Gauge: the mean of L[:, 0] is 0 (the overall brightness goes to the albedo).
Solved with sparse least squares + Huber IRLS + a Laplacian smoothness on the albedo grid.

Hyperparameters (grid size, smoothness, Huber scale) are chosen by the Stage 0 loop with a gradient-free search
on leave-one-view-out prediction error (see choose()).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

from ...reconstruction.mv_delight import sh9


def _cell_weights(uv, g):
    """Bilinear weights of uv in [0,1]^2 onto a g x g node grid -> sparse (N, g*g)."""
    x = np.clip(uv[:, 0], 0, 1) * (g - 1)
    y = np.clip(uv[:, 1], 0, 1) * (g - 1)
    x0 = np.minimum(np.floor(x).astype(int), g - 2)
    y0 = np.minimum(np.floor(y).astype(int), g - 2)
    fx, fy = x - x0, y - y0
    rows = np.repeat(np.arange(len(uv)), 4)
    cols = np.stack([y0 * g + x0, y0 * g + x0 + 1, (y0 + 1) * g + x0, (y0 + 1) * g + x0 + 1], 1).ravel()
    w = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1).ravel()
    return sp.csr_matrix((w, (rows, cols)), shape=(len(uv), g * g))


def _laplacian(g):
    idx = np.arange(g * g).reshape(g, g)
    pairs = np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
                            np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1)])
    m = len(pairs)
    return sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], pairs.T.ravel())),
                         shape=(m, g * g))


def joint_fit(colors, weights, normals, uv, *, grid=16, smooth=1.0, huber=1.5, iters=4, min_weight=.01, ridge=.1,
              mono=True):
    """colors [V,N,3] linear RGB, weights [V,N] (visibility*facing^2), normals [N,3], uv [N,2] in [0,1].
    mono: one SH lighting on luminance per view plus a per-view RGB gain (default; per-channel SH lets a weakly
    overlapping view, e.g. the back, trade albedo hue for lighting colour). ridge damps non-constant SH terms.
    Returns dict: L [V,3,9], albedo_grid [3,g,g], albedo_low [N,3] (linear), fit stats."""
    V, N = weights.shape
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    Y = sh9(n)                                                   # [N,9]
    B = _cell_weights(uv, grid)                                  # [N,G]
    G = grid * grid
    lap = _laplacian(grid) * np.sqrt(smooth)
    vs, ns = np.nonzero(weights > min_weight)
    if len(vs) == 0:
        raise ValueError('no observed texels')
    m = len(vs)
    # Columns: [albedo G | L view0 (9) | ... | L view V-1] ; gauge row: sum_v L[v,0] = 0
    A_alb = B[ns]
    A_sh = sp.csr_matrix((Y[ns].ravel(), (np.repeat(np.arange(m), 9), (vs[:, None] * 9 + np.arange(9)).ravel())),
                         shape=(m, 9 * V))
    A_data = sp.hstack([A_alb, A_sh]).tocsr()
    reg = sp.hstack([lap, sp.csr_matrix((lap.shape[0], 9 * V))])
    nondc = np.array([G + v * 9 + k for v in range(V) for k in range(1, 9)])
    reg = sp.vstack([reg, sp.csr_matrix((np.full(len(nondc), np.sqrt(ridge)), (np.arange(len(nondc)), nondc)),
                                        shape=(len(nondc), G + 9 * V))])
    gauge = sp.csr_matrix((np.ones(V) * 10, (np.zeros(V, int), np.arange(V) * 9 + G)), shape=(1, G + 9 * V))
    base_w = np.sqrt(weights[vs, ns])
    L = np.zeros((V, 3, 9))
    alb = np.zeros((3, G))
    rms = []
    logc = np.log(np.maximum(colors[vs, ns], 1e-4))
    lum = np.log(np.maximum(colors[vs, ns] @ np.array([.2126, .7152, .0722]), 1e-4))
    targets = [lum] if mono else [logc[:, c] for c in range(3)]
    sol = []
    for b in targets:
        w = np.ones(m)
        for _ in range(iters):
            ww = base_w * w
            A = sp.vstack([sp.diags(ww) @ A_data, reg, gauge]).tocsr()
            rhs = np.r_[b * ww, np.zeros(reg.shape[0] + 1)]
            x = lsqr(A, rhs, atol=1e-10, btol=1e-10, iter_lim=5000)[0]
            r = b - A_data @ x
            s = 1.4826 * np.median(np.abs(r)) + 1e-6
            w = np.minimum(1, huber * s / np.maximum(np.abs(r), 1e-9))   # Huber IRLS: shadows/brows/stubble
        sol.append((x, w))
        rms.append(float(np.sqrt(np.average(r ** 2, weights=base_w ** 2))))
    if mono:
        x, w = sol[0]
        Ll = x[G:].reshape(V, 9)
        L[:] = Ll[:, None, :]
        # Per channel, with the luminance lighting fixed: refit albedo grid + per-view DC (closed form).
        shade = (A_sh @ x[G:])
        A_c = sp.hstack([A_alb, sp.csr_matrix((np.ones(m), (np.arange(m), vs)), shape=(m, V))]).tocsr()
        reg_c = sp.vstack([sp.hstack([lap, sp.csr_matrix((lap.shape[0], V))]),
                           sp.csr_matrix((np.ones(V) * 10, (np.zeros(V, int), G + np.arange(V))), shape=(1, G + V))])
        for c in range(3):
            ww = base_w * w
            A = sp.vstack([sp.diags(ww) @ A_c, reg_c]).tocsr()
            xc = lsqr(A, np.r_[(logc[:, c] - shade) * ww, np.zeros(reg_c.shape[0])], atol=1e-10, btol=1e-10,
                      iter_lim=5000)[0]
            alb[c] = xc[:G]
            L[:, c, 0] += xc[G:]
    else:
        for c, (x, _) in enumerate(sol):
            alb[c] = x[:G]
            L[:, c] = x[G:].reshape(V, 9)
    albedo_low = np.exp((B @ alb.T))
    return {'L': L, 'albedo_grid': alb.reshape(3, grid, grid), 'albedo_low': albedo_low, 'grid': grid,
            'smooth': smooth, 'huber': huber, 'log_rms': rms}


def shading(L_view, normals):
    """Multiplicative shading [N,3] (linear) of one view's SH lighting at the given normals."""
    n = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    return np.exp(sh9(n) @ L_view.T)


def view_shading(L_view, normals, fitted_normals, mask=None):
    """Shading for writing delit images: normalized to median 1 per channel over the view's skin (the absolute SH
    level and colour are confounded with albedo, so the view keeps its own level/hue), and clamped to the log range
    the fit saw on fitted_normals (no extrapolation onto normals no view constrains, e.g. under the chin)."""
    ref = np.log(shading(L_view, fitted_normals))
    lo, hi = np.percentile(ref, 2, 0), np.percentile(ref, 98, 0)
    ls = np.clip(np.log(shading(L_view, normals)), lo, hi)
    med = np.median(ls[mask] if mask is not None else ls, 0)
    return np.exp(ls - med)


def delight_colors(colors, fit, normals):
    """Divide each view's shading out of its colors -> per-view albedo estimates [V,N,3]."""
    return np.stack([colors[v] / shading(fit['L'][v], normals) for v in range(colors.shape[0])])


def cross_view_spread(albedos, weights, min_weight=.01):
    """Weighted mean (over texels seen by >= 2 views) of the per-texel std of log luminance across views.
    This is the seam driver: 0 means every view agrees on the albedo."""
    lum = np.log(np.maximum(albedos @ np.array([.2126, .7152, .0722]), 1e-4))
    seen = weights > min_weight
    multi = seen.sum(0) >= 2
    if not multi.any():
        return float('nan')
    w = np.where(seen, weights, 0)[:, multi]
    x = lum[:, multi]
    mu = (w * x).sum(0) / w.sum(0)
    sd = np.sqrt((w * (x - mu) ** 2).sum(0) / w.sum(0))
    return float(np.average(sd, weights=w.sum(0)))


def heldout_error(colors, weights, normals, uv, **kw):
    """Leave-one-view-out: fit without view k (its lighting then refit alone on the frozen albedo),
    predict view k's log colors. Returns the mean weighted RMS over views (lower is better)."""
    V = weights.shape[0]
    if V < 2:
        return float('nan')
    errs = []
    for k in range(V):
        keep = [v for v in range(V) if v != k]
        fit = joint_fit(colors[keep], weights[keep], normals, uv, **kw)
        # Only texels the other views also see: elsewhere the albedo is extrapolated, not predicted.
        sel = (weights[k] > .01) & ((weights[keep] > .01).sum(0) >= 1)
        if sel.sum() < 50:
            continue
        Y = sh9(normals[sel] / np.linalg.norm(normals[sel], axis=1, keepdims=True))
        w = weights[k, sel]
        e = []
        for c in range(3):
            # Only the held-out view's 9 lighting numbers are refit (closed form); the albedo is predicted.
            t = np.log(np.maximum(colors[k, sel, c], 1e-4)) - np.log(fit['albedo_low'][sel, c])
            sw = np.sqrt(w)
            l = np.linalg.lstsq(Y * sw[:, None], t * sw, rcond=None)[0]
            e.append(np.average((t - Y @ l) ** 2, weights=w))
        errs.append(np.sqrt(np.mean(e)))
    return float(np.mean(errs)) if errs else float('nan')


SPEC = {'stage': 'lighting', 'params': [
    {'name': 'grid', 'type': 'int', 'lo': 6, 'hi': 40, 'default': 16, 'region': 'albedo_low'},
    {'name': 'log_smooth', 'lo': -3, 'hi': 2, 'default': 0, 'region': 'albedo_low'},
    {'name': 'huber', 'lo': .8, 'hi': 4, 'default': 1.5, 'region': 'all'},
    {'name': 'log_ridge', 'lo': -3, 'hi': 1, 'default': -1, 'region': 'lighting'}]}


def choose(colors, weights, normals, uv, out_dir, *, iters=4, popsize=6, seed=0, subsample=12000):
    """Gradient-free hyperparameter choice with the Stage 0 loop (CMA-ES on held-out view error)."""
    from ..loop import run_stage
    from ..spec import StageSpec
    spec = StageSpec.from_json(SPEC)
    # Search on a fixed texel subsample (the final fit uses all texels): 4 leave-one-out fits per candidate.
    seen = np.nonzero((weights > .01).any(0))[0]
    if len(seen) > subsample:
        idx = np.sort(np.random.default_rng(seed).choice(seen, subsample, replace=False))
        colors, weights, normals, uv = colors[:, idx], weights[:, idx], normals[idx], uv[idx]
    kw = lambda v: dict(grid=int(v['grid']), smooth=10 ** v['log_smooth'], huber=v['huber'], ridge=10 ** v['log_ridge'])
    res = run_stage(spec, out_dir, render=lambda v: heldout_error(colors, weights, normals, uv, **kw(v)),
                    metric=lambda e: e if np.isfinite(e) else 1e9, iters=iters, popsize=popsize, seed=seed)
    return kw(res['values']), res
