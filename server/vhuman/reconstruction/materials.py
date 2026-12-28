import os
import os as _os
"""Conservative diffuse estimator and camera-visible UV transfer.

Exposure gauge: median diffuse illumination equals one. Roughness/F0 are
artist priors; one portrait cannot identify them. Unobserved texels are labelled.
"""
import json
import numpy as np
from PIL import Image
from ..rig import bake
from ..rig.common import vertex_normals, normalize
from .reference import srgb_to_linear, linear_to_srgb, rasterize


def sample_portrait(image, pixels, exclusion=None):
    """Bilinear linear-light sampling, normalized over allowed source pixels.

    Return RGB in the estimator's 0..255 sRGB convention and fractional source
    support. Excluded colors never enter the interpolation footprint.
    """
    image=np.asarray(image);pixels=np.asarray(pixels,float)
    h,w=image.shape[:2]
    if image.shape!=(h,w,4) or pixels.ndim!=2 or pixels.shape[1]!=2 or not np.isfinite(pixels).all():
        raise ValueError('RGBA image and finite Nx2 pixel coordinates required')
    support=image[...,3].astype(float)/255
    if exclusion is not None:
        exclusion=np.asarray(exclusion,float)
        if exclusion.shape!=(h,w):raise ValueError('exclusion mask dimensions mismatch')
        support*=1-np.clip(exclusion/255,0,1)
    linear=srgb_to_linear(image[...,:3]/255)
    p=np.clip(pixels-.5,[0,0],[w-1,h-1]);low=np.floor(p).astype(int)
    high=np.minimum(low+1,[w-1,h-1]);fraction=p-low
    color=np.zeros((len(p),3));coverage=np.zeros(len(p))
    for x,y,weight in ((low[:,0],low[:,1],(1-fraction[:,0])*(1-fraction[:,1])),
                       (high[:,0],low[:,1],fraction[:,0]*(1-fraction[:,1])),
                       (low[:,0],high[:,1],(1-fraction[:,0])*fraction[:,1]),
                       (high[:,0],high[:,1],fraction[:,0]*fraction[:,1])):
        weight=weight*support[y,x]
        color+=linear[y,x]*weight[:,None];coverage+=weight
    color/=np.maximum(coverage[:,None],1e-12)
    inside=(pixels[:,0]>=0)&(pixels[:,0]<w)&(pixels[:,1]>=0)&(pixels[:,1]<h)
    return linear_to_srgb(color)*255,coverage*inside


def sh9_basis(n):
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.column_stack((np.ones_like(x), x, y, z, x*y, x*z, y*z, x*x-y*y, 3*z*z-1))


def flat_residual_lift(albedo, flat_rgb, conf, points, yy, xx, res, *, sigma_m=.004, max_gain=2.5, min_conf=.3):
    """Lift the cast shadow the delighting left in a view's albedo, using a shadow-free relight of the same photo.

    albedo: (N,3) linear albedo after SH delighting; flat_rgb: (N,3) uint8-range relight sampled at the same pixels.
    The relight's luminance stands for albedo x const, so d = log Y(albedo) - log Y(relight), smoothed in UV
    (sigma_m), gauged to its median over confident texels, is the shading SH missed. Only its negative part (residual
    shadow) is divided out, capped at max_gain. Working after SH (not on the photo) keeps the grazing-angle falloff,
    which SH already removes, from being removed twice (bright silhouette streak of the image-space guide)."""
    from scipy.ndimage import gaussian_filter
    luma = np.array([.2126, .7152, .0722])
    yf = srgb_to_linear(np.asarray(flat_rgb, float)/255.)@luma
    ya = np.asarray(albedo)@luma
    ok = (conf > min_conf) & (yf > 1e-3) & (ya > 1e-3)
    if ok.sum() < 64:
        return albedo, dict(status='skipped', reason='too few texels')
    d = np.zeros(len(ya)); d[ok] = np.log(ya[ok])-np.log(yf[ok])
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
    texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
    sig = max(sigma_m/max(texel_m, 1e-6), 1.)
    num = np.zeros((res, res)); den = np.zeros((res, res))
    num[yy[ok], xx[ok]] = d[ok]; den[yy[ok], xx[ok]] = 1.
    sm = (gaussian_filter(num, sig)/np.maximum(gaussian_filter(den, sig), 1e-6))[yy, xx]
    sm -= np.median(sm[ok])
    lift = np.clip(-sm, 0, np.log(max_gain))*(conf > 0)
    out = np.clip(np.asarray(albedo)*np.exp(lift)[:, None], 0, 1)
    return out, dict(status='applied', sigma_texels=float(sig), max_gain=max_gain, lifted_texels=int((lift > .05).sum()),
                     lift_p99=float(np.exp(np.percentile(lift[ok], 99))))


def estimate_sh9(rgb, normals, confidence, *, highlight_reject=True, fit_mask=None, density=1.):
    """Second-order, per-channel log-irradiance fit (9 SH terms per channel, ridge on the non-constant
    terms) with optional specular-highlight rejection. Same gauge as ``estimate``: the median visible
    irradiance of each channel is 1, so only spatial shading is removed, not the overall colour.
    fit_mask: optional bool (N,) restricting the texels the SH fit and gauge use (e.g. not lifted by the relight guide);
    ignored when it leaves fewer than 512 texels.
    density: texels per texel of the 1024 atlas. The ridge was tuned there; without scaling it a finer atlas (more equations,
    same ridge) lets the light directions a front view hardly constrains run away."""
    lin = srgb_to_linear(np.asarray(rgb)/255.)
    n = np.asarray(normals, float)
    keep = (confidence > .5) & (lin.mean(-1) > .025) & (lin.max(-1) < .9)
    if fit_mask is not None and (keep & fit_mask).sum() >= 512:
        keep &= fit_mask
    if highlight_reject and keep.sum() >= 64:
        lum = lin.mean(-1); sat = (lin.max(-1)-lin.min(-1))/np.maximum(lin.max(-1), 1e-4)
        highlight = (lum > np.percentile(lum[keep], 97)) & (sat < np.median(sat[keep])*.7)
        keep &= ~highlight
    else:
        highlight = np.zeros(len(lin), bool)
    basis = sh9_basis(n)
    coef = np.zeros((9, 3)); coef[0] = 0.
    if keep.sum() >= 128:
        a = basis[keep]
        ridge = np.diag([1e-6, 20, 20, 20, 60, 60, 60, 60, 60])*max(density, 1.)
        for c in range(3):
            y = np.log(np.maximum(lin[keep, c], 1e-4)); l = np.zeros(9)
            for _ in range(4):
                err = y-a@l
                w = np.minimum(1., .15/np.maximum(abs(err), 1e-6))
                l = np.linalg.solve(a.T@(w[:, None]*a)+ridge, a.T@(w*y))
            coef[:, c] = l
    log_illum = np.clip(basis[:, 1:]@coef[1:], -.6, .6)
    illum = np.exp(log_illum)
    med = np.array([np.median(illum[keep, c]) if keep.any() else 1. for c in range(3)])
    illum = np.clip(illum/med, .4, 2.5)
    albedo = np.clip(lin/illum, 0, 1)
    return albedo, dict(model='sh9 per channel, log space', coefficients=coef[1:].tolist(),
                        log_direction=coef[1:4].mean(1).tolist(),   # first-order part, for ear_texture consumers
                        gauge='per-channel median visible irradiance = 1', fitted_pixels=int(keep.sum()),
                        highlights_rejected=int(highlight.sum()), max_gain=float((1/illum).max()),
                        irradiance_median=med.tolist()), highlight


def estimate_sh9_prior(rgb, normals, confidence, prior, yy, xx, res, *, iterations=3, ridge=16., highlight_reject=True):
    """SH9 delighting with the skin prior as the albedo model (plan-tex.md step 3).

    Alternates: (1) SH9 log-irradiance fitted to log(observed) - log(prior albedo), so albedo structure the prior
    explains (lips, brows, flushed cheeks, darker neck) is not taken for lighting; (2) the prior's LF modes refitted
    to the delit texels. Same per-channel median gauge as estimate_sh9; prior LF only (no HF, no hf_mean)."""
    lin = srgb_to_linear(np.asarray(rgb)/255.)
    n = np.asarray(normals, float)
    keep = (confidence > .5) & (lin.mean(-1) > .025) & (lin.max(-1) < .9)
    if highlight_reject and keep.sum() >= 64:
        lum = lin.mean(-1); sat = (lin.max(-1)-lin.min(-1))/np.maximum(lin.max(-1), 1e-4)
        highlight = (lum > np.percentile(lum[keep], 97)) & (sat < np.median(sat[keep])*.7)
        keep &= ~highlight
    else:
        highlight = np.zeros(len(lin), bool)
    mask = prior.resampled(res)[0][yy, xx] if res % prior.lf_res == 0 else np.zeros(len(lin), bool)
    fit = keep & mask
    if fit.sum() < 512:
        a, rep, h = estimate_sh9(rgb, normals, confidence, highlight_reject=highlight_reject, density=(res/1024)**2)
        return a, dict(rep, model='sh9 (prior fallback: too few prior texels)'), h

    def prior_log(coeffs):
        lf = (prior.lf_mean.reshape(-1, 3)+(coeffs @ prior.lf_basis).reshape(-1, 3)).reshape(prior.lf_res, prior.lf_res, 3)
        return prior.upsample(lf, res)[yy, xx]
    coeffs = np.zeros(prior.lf_basis.shape[0], np.float32)
    plog = prior_log(coeffs)
    basis = sh9_basis(n); a = basis[fit]
    reg = np.diag([1e-6, 20, 20, 20, 60, 60, 60, 60, 60])*max((res/1024)**2, 1.)
    y_obs = np.log(np.maximum(lin, 1e-4))
    coef = np.zeros((9, 3)); history = []
    for it in range(iterations):
        for c in range(3):
            y = (y_obs[:, c]-plog[:, c])[fit]; l = coef[:, c].copy()
            for _ in range(4):
                err = y-a@l
                w = np.minimum(1., .15/np.maximum(abs(err), 1e-6))
                l = np.linalg.solve(a.T@(w[:, None]*a)+reg, a.T@(w*y))
            coef[:, c] = l
        shading = np.clip(basis[:, 1:]@coef[1:], -.6, .6)
        log_img = np.zeros((res, res, 3), np.float32); w_img = np.zeros((res, res), np.float32)
        log_img[yy, xx] = y_obs-shading; w_img[yy, xx] = fit
        coeffs = prior.fit_coefficients(log_img, w_img, ridge=ridge, hf=False)['lf']
        plog = prior_log(coeffs)
        history.append(float(np.median(np.abs((y_obs-shading-plog)[fit]))))
    illum = np.exp(np.clip(basis[:, 1:]@coef[1:], -.6, .6))
    med = np.array([np.median(illum[keep, c]) for c in range(3)])
    illum = np.clip(illum/med, .4, 2.5)
    albedo = np.clip(lin/illum, 0, 1)
    return albedo, dict(model='sh9 per channel, log space, prior albedo model', coefficients=coef[1:].tolist(),
                        log_direction=coef[1:4].mean(1).tolist(), gauge='per-channel median visible irradiance = 1',
                        fitted_pixels=int(fit.sum()), highlights_rejected=int(highlight.sum()), max_gain=float((1/illum).max()),
                        irradiance_median=med.tolist(), prior_residual_history=history, prior_ridge=ridge), highlight


def sphere_directions(k=128):
    i = np.arange(k)+.5
    z = 1-2*i/k; r = np.sqrt(1-z*z); phi = np.pi*(1+5**.5)*i
    return np.column_stack((r*np.cos(phi), r*np.sin(phi), z))


def transfer_vectors(vertices, triangles, k=128, grid=192):
    """Per-vertex shadowed-diffuse transfer T (V,9): sum_d vis(v,d) max(n.d,0) Y(d) * 4pi/k, with Y the sh9_basis.
    Visibility comes from point-splatted shadow maps (vertices + triangle centroids, max-filtered), so occlusion
    under the jaw, in the ear and around the nose is part of the shading model."""
    from scipy.ndimage import maximum_filter
    v = np.asarray(vertices, float); tri = np.asarray(triangles)
    n = vertex_normals(v, tri)
    occ = np.concatenate([v, v[tri].mean(1)])
    extent = float(np.ptp(v, 0).max()); px = extent/grid*1.15; centre = (v.max(0)+v.min(0))/2
    dirs = sphere_directions(k); basis = sh9_basis(dirs)
    T = np.zeros((len(v), 9))
    for d, y in zip(dirs, basis):
        u = np.cross(d, [0., 1., 0.] if abs(d[1]) < .9 else [1., 0., 0.]); u /= np.linalg.norm(u); w = np.cross(d, u)
        def cell(q):
            q = q-centre
            return (np.clip((q@u/px+grid/2).astype(int), 0, grid-1), np.clip((q@w/px+grid/2).astype(int), 0, grid-1))
        top = np.full((grid, grid), -np.inf)
        i, j = cell(occ); np.maximum.at(top, (i, j), (occ-centre)@d)
        top = maximum_filter(top, 3)
        i, j = cell(v)
        cos = np.clip(n@d, 1e-3, 1)
        bias = px*(2+3*np.sqrt(1-cos*cos)/np.maximum(cos, .1))      # slope-scaled: the max filter spans 1.5 px
        vis = ((v-centre)@d >= top[i, j]-bias)
        T += (vis*np.maximum(n@d, 0))[:, None]*y
    T *= 4*np.pi/k
    # Smooth over the mesh (umbrella iterations): point-splat visibility is noisy per vertex.
    iters = int(os.environ.get('VHUMAN_PRT_SMOOTH', '0'))
    if iters:
        from scipy.sparse import coo_matrix, diags
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
        a = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr(); a.data[:] = 1.
        a = diags(1/np.maximum(np.asarray(a.sum(1)).ravel(), 1))@a
        for _ in range(iters):
            T = .5*T+.5*(a@T)
    return T


def estimate_prt(rgb, transfer, confidence, *, highlight_reject=True, min_illum=None):
    """Shadowed SH9 delighting: linear rgb ~ T c per channel (robust, ridge), shading = T c normalised to the
    per-channel median over fitted texels. Same gauge as estimate_sh9."""
    lin = srgb_to_linear(np.asarray(rgb)/255.)
    T = np.asarray(transfer, float)
    keep = (confidence > .5) & (lin.mean(-1) > .025) & (lin.max(-1) < .9) & (T[:, 0] > 1e-3)
    highlight = np.zeros(len(lin), bool)
    if highlight_reject and keep.sum() >= 64:
        lum = lin.mean(-1); sat = (lin.max(-1)-lin.min(-1))/np.maximum(lin.max(-1), 1e-4)
        highlight = (lum > np.percentile(lum[keep], 97)) & (sat < np.median(sat[keep])*.7)
        keep &= ~highlight
    coef = np.zeros((9, 3))
    if keep.sum() >= 128:
        a = T[keep]
        scale = np.sqrt((a**2).mean(0))+1e-9
        ridge = np.diag([1e-6, .5, .5, .5, 2, 2, 2, 2, 2])
        for c in range(3):
            y = lin[keep, c]; l = np.zeros(9); l[0] = y.mean()/max(a[:, 0].mean(), 1e-9)
            for _ in range(5):
                pred = np.maximum(a@l, 1e-4)
                err = np.log(np.maximum(y, 1e-4))-np.log(pred)
                wt = np.minimum(1., .15/np.maximum(abs(err), 1e-6))/np.maximum(y, 1e-3)**2
                an = a/scale
                sol = np.linalg.solve(an.T@(wt[:, None]*an)+ridge*float((wt*(an[:, 0]**2)).mean()), an.T@(wt*y))
                l = sol/scale
            coef[:, c] = l
        shade = np.maximum(T@coef, 1e-4)
        med = np.array([np.median(shade[keep, c]) for c in range(3)])
        lo = float(os.environ.get('VHUMAN_PRT_MIN_ILLUM', '.3')) if min_illum is None else min_illum
        illum = np.clip(shade/med, lo, 2.5)
    else:
        med = np.ones(3); illum = np.ones_like(lin)
    albedo = np.clip(lin/illum, 0, 1)
    return albedo, dict(model='shadowed sh9 transfer (PRT), linear per channel', coefficients=coef.tolist(),
                        log_direction=(coef[1:4]/np.maximum(coef[0], 1e-6)).mean(1).tolist(),
                        gauge='per-channel median visible irradiance = 1', fitted_pixels=int(keep.sum()),
                        highlights_rejected=int(highlight.sum()), max_gain=float((1/illum).max())), highlight


def _lab(linear):
    import cv2
    srgb = np.clip(linear_to_srgb(np.clip(np.asarray(linear, float), 0, 1)), 0, 1).astype(np.float32)
    return cv2.cvtColor(srgb[None], cv2.COLOR_RGB2LAB)[0]


LIP_UPPER, LIP_LOWER = 128, 255      # values of the lip mask (pipeline.background_exclusions)


def other_lip(seen, upper, lower):
    """Texels of one lip (upper, lower: per-texel weight 0..1) that land on the other lip in the photo (seen: lip mask value).
    The fitted mouth line is often 1-3 mm too low; then the underside of the upper lip samples the lower lip, and the light step
    brightens it up to 2.6x as if it lay in shadow: a light line between the lips on 8 of 12 portraits (2026-12-23)."""
    return ((upper > .5) & (seen == LIP_LOWER)) | ((lower > .5) & (seen == LIP_UPPER))


def gate_skin(fused, weight, measured, points, *, sat_ratio=.45, min_weight=.35, dilate_m=.002, dark_ratio=.25,
              edge_m=.004, edge=None, uv=None, foreign=None, guide=None, guide_cap_frac=.9, guide_lifted_ratio=.5, masks=None,
              protect=None, protect_m=.0005):
    """Whole-surface counterpart of gate_ear_band's saturation test: drop photographed texels much less saturated
    than the face (clothing straps, backdrop or grey hair remnants at outlines). Lips, brows and ears keep their own
    rules (lips are more saturated; brows are excluded by the parser). A texel is dropped when its saturation is
    < sat_ratio x the face median and its weight < min_weight, or < .7 x sat_ratio x face median at any weight; the
    dropped set grows by dilate_m so the blended rim of a strap goes too. Texels darker than dark_ratio x the face's
    median luminance are dropped too (black clothing or hair at the neck/hairline; 2026-12-20 in-the-wild test): the
    saturation test exempts near-black texels. edge_m > 0 then applies gate_edge (rim darker/tinted than inner skin;
    VHUMAN_EDGE_GATE=0 off; foreign: per-texel bool restricting it to rims next to hair/clothing, see gate_edge).
    guide: dict(gain=(N,) texel gain of the relight shadow guide, cap=its max_gain) when the photo was lifted by
    flat_guide. The dark rule is then also evaluated on the unguided value (fused/gain): a texel dark before the lift is
    dropped (prior refill, as without the guide) when the guide's gain hit guide_cap_frac x cap (the shadow needed more
    than the cap) or its lifted luminance is still < guide_lifted_ratio x the face median (the blurred gain under-lifts
    a hard shadow edge: dark rim). Texels the guide lifted fully are kept. 2026-12-20, mh-texsource.md "Guide vs gate"
    (VHUMAN_GUIDE_GATE=0 off).
    protect: per-texel bool, the photo shows the lips there. They are never hair or cloth, so shine on them is kept, and only the
    shadow line between them goes, protect_m wide: with dilate_m around it, most of a closed mouth was dropped (2026-12-23)."""
    import os
    from scipy.spatial import cKDTree
    if os.environ.get('VHUMAN_EDGE_GATE', '1') == '0':
        edge_m = 0
    edge = dict(edge or {})
    for key, name in (('dark_ratio', 'VHUMAN_EDGE_DARK'), ('chroma', 'VHUMAN_EDGE_CHROMA')):
        if os.environ.get(name):
            edge[key] = float(os.environ[name])
    lin = np.clip(fused, 0, None)
    sat = (lin.max(1)-lin.min(1))/np.maximum(lin.max(1), 1e-4)
    if measured.sum() < 100:
        return measured, dict(rejected=0)
    face = float(np.median(sat[measured]))
    bad = measured & (((sat < sat_ratio*face) & (weight < min_weight)) | (sat < .7*sat_ratio*face)) & (lin.max(1) > .02)
    lum = lin@np.array([.2126, .7152, .0722])
    dark = measured & (lum < dark_ratio*float(np.median(lum[measured]))) if dark_ratio > 0 else np.zeros_like(measured)
    guide_dark = np.zeros_like(measured)
    if guide is not None and dark_ratio > 0 and os.environ.get('VHUMAN_GUIDE_GATE', '1') != '0':
        g = np.maximum(np.asarray(guide['gain'], float), 1.)
        lum_u = lum/g
        cap_frac = float(os.environ.get('VHUMAN_GUIDE_GATE_CAP', guide_cap_frac))
        lifted = float(os.environ.get('VHUMAN_GUIDE_GATE_LIFTED', guide_lifted_ratio))
        dark_u = measured & (lum_u < dark_ratio*float(np.median(lum_u[measured])))
        guide_dark = dark_u & ~dark & ((g >= cap_frac*float(guide['cap'])) | (lum < lifted*float(np.median(lum[measured]))))
        dark = dark | guide_dark
    if protect is not None:
        bad &= ~protect
    bad |= dark
    grown = bad.copy()
    if bad.any() and dilate_m > 0:
        tree = cKDTree(points[bad])
        d, _ = tree.query(points[measured], distance_upper_bound=dilate_m)
        near = np.isfinite(d) if protect is None else d < np.where(protect[measured], protect_m, dilate_m)
        grown[np.flatnonzero(measured)[near]] = True
    out = measured & ~grown
    if masks is not None:
        masks['skin'] = measured & grown    # dropped by the saturation/dark rules (not the edge gate): gate_beard's hair evidence
    report = dict(rule=f'sat < {sat_ratio} x face (weight < {min_weight}) or < {.7*sat_ratio:.3f} x face, or luminance < {dark_ratio} x face; grown {dilate_m*1e3:.0f} mm', dark_seeds=int(dark.sum()), guide_dark_seeds=int(guide_dark.sum()),
                  face_saturation=face, seeds=int(bad.sum()), rejected=int((measured & grown).sum()))
    if edge_m > 0:
        out, report['edge'] = gate_edge(fused, out, points, edge_m=edge_m, uv=uv, foreign=foreign, **(edge or {}))
    return out, report


def gate_edge(fused, measured, points, *, edge_m=.004, dark_ratio=.82, chroma=.12, k=48, ref_radius=.012, dilate_m=.001,
              uv=None, hole_frac=.01, foreign=None):
    """Drop texels on the rim of the observed region that are darker or differently tinted than the observed skin just
    inside it (2026-12-20 in-the-wild test, mh-texsource.md): along the hairline the skin is shaded by hair the mesh does
    not have (fine strands, the hair's own shadow) and next to collars/necklaces it carries their spill, so the rim baked
    as a dashed dark/coloured line against the brighter prior fill. A rim texel (within edge_m of an unobserved texel) is
    compared with the median of up to k observed texels between edge_m and 3 edge_m from the rim, within ref_radius: it is
    dropped when its luminance is < dark_ratio x that reference or its log-chromaticity differs by > chroma; the dropped
    set grows by dilate_m. The prior completion refills them. uv=(yy, xx, res): unobserved UV components smaller than
    hole_frac of the covered texels (eyes, mouth, nostrils, parser-excluded brows) are not a rim, so lids, lips and
    brows keep their photographed colour; texels within edge_m of the atlas island border (the mesh's open neck cut,
    UV seams) count as rim.
    foreign: optional per-texel bool (bake: texel projects, in a view that sees it, within pipeline.EDGE_FOREIGN_IPD of a
    hair/hat/clothes/necklace label). When given, only rim texels flagged foreign are tested, so the grazing rim of a
    bald head and a neck cut above bare skin keep their photographed colour (MH bench: the ungated rim cost ~1 % LPIPS);
    the neck cut is gated only where clothing/necklace is adjacent in the photo."""
    from scipy.spatial import cKDTree
    if measured.sum() < 100 or measured.all():
        return measured, dict(rejected=0)
    lin = np.clip(np.asarray(fused, float), 1e-4, None)
    lum = lin@np.array([.2126, .7152, .0722])
    chrom = np.log(lin/lum[:, None])
    ids = np.flatnonzero(measured)
    outside = ~measured
    if uv is not None:
        from scipy.ndimage import label as _label
        yy, xx, res = uv
        grid = np.zeros((res, res), bool); grid[yy[outside], xx[outside]] = True
        comp, _ = _label(grid, structure=np.ones((3, 3)))
        sizes = np.bincount(comp.ravel()); c = comp[yy, xx]
        outside &= sizes[c] >= hole_frac*len(measured)
    if not outside.any():
        return measured, dict(rejected=0)
    rim_d, _ = cKDTree(points[outside]).query(points[ids], distance_upper_bound=3*edge_m)
    if uv is not None:
        # the mesh's open boundary (neck cut) is a rim too: there the texels see the chest, collar or necklace
        from scipy.ndimage import distance_transform_edt as _edt
        cov = np.zeros((res, res), bool); cov[yy, xx] = True
        grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
        texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
        open_d = _edt(cov)[yy[ids], xx[ids]]*texel_m
        rim_d = np.minimum(rim_d, open_d)
    rim = ids[rim_d < edge_m]
    inner = ids[(rim_d >= edge_m) & (rim_d < 3*edge_m)]
    if uv is not None:
        from .ear_texture import thin
        inner = inner[thin(len(inner), (res/1024)**2)]
    rim_all = len(rim)
    if foreign is not None:
        rim = rim[np.asarray(foreign, bool)[rim]]
    if not len(rim) or len(inner) < k:
        return measured, dict(rejected=0, rim=int(len(rim)), rim_unrestricted=int(rim_all))
    d, j = cKDTree(points[inner]).query(points[rim], k=k, distance_upper_bound=ref_radius)
    ok = np.isfinite(d)
    jj = np.where(ok, j, 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # rim texels with no inner neighbour: has=False below
        ref_l = np.nanmedian(np.where(ok, lum[inner][jj], np.nan), 1)
        ref_c = np.stack([np.nanmedian(np.where(ok, chrom[inner][jj, c], np.nan), 1) for c in range(3)], 1)
    has = ok.sum(1) >= 8
    dark = has & (lum[rim] < dark_ratio*ref_l)
    tint = has & (np.linalg.norm(chrom[rim]-ref_c, axis=1) > chroma)
    bad = rim[dark | tint]
    out = measured.copy()
    if len(bad):
        out[bad] = False
        if dilate_m > 0:
            g, _ = cKDTree(points[bad]).query(points[ids], distance_upper_bound=dilate_m)
            out[ids[np.isfinite(g)]] = False
    return out, dict(rule=f'rim {edge_m*1e3:g} mm: luminance < {dark_ratio} x inner skin or |log chroma - inner| > {chroma}; grown {dilate_m*1e3:g} mm',
                     rim=int(len(rim)), rim_unrestricted=int(rim_all), foreign_restricted=foreign is not None, dark=int(dark.sum()), tint=int(tint.sum()), rejected=int((measured & ~out).sum()))


def _gate_fields(fused, measured, yy, xx, res, points, prior=None):
    """Shared by gate_beard/gate_neck: prior-relative log RGB per texel (log albedo - log skin-prior mean; plain log
    without a prior), the texel size in metres and a masked Gaussian over the measured texels in UV."""
    from scipy.ndimage import gaussian_filter
    rel = np.log(np.clip(np.asarray(fused, float), 1e-4, None))
    if prior is not None and res % prior.lf_res == 0:
        rel = rel-prior.upsample(np.asarray(prior.lf_mean, float).reshape(prior.lf_res, prior.lf_res, 3), res)[yy, xx]
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
    with np.errstate(invalid='ignore'):
        texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
    texel_m = max(texel_m, 1e-6)
    den_cache = {}

    def blur(values, sigma_m, mask=measured):
        s = max(sigma_m/texel_m, .5)
        key = (id(mask), s)
        if key not in den_cache:
            d = np.zeros((res, res)); d[yy[mask], xx[mask]] = 1.
            den_cache[key] = gaussian_filter(d, s)[yy, xx]
        n = np.zeros((res, res)); n[yy[mask], xx[mask]] = values[mask]
        return gaussian_filter(n, s)[yy, xx]/np.maximum(den_cache[key], 1e-6)
    return rel, texel_m, blur


def gate_beard(fused, weight, measured, region, yy, xx, res, points, *, prior=None, protect=None, dark=.15, hf_ratio=2.,
               max_sat=.12, loose_dark=.04, loose_hf=1.25, loose_sat=0., grow_m=.012, min_area_m2=100e-6, edge_k=1.5, hair=None, fringe_m=0.,
               hp_sigma_m=.0008, win_m=.003, dilate_m=.0015, min_ref=500):
    """Facial hair gate (2026-12-22, mh-texsource.md "Facial hair and neck gates"; opt-in VHUMAN_BEARD_GATE=1).

    Moustache/beard/stubble the face parser labels skin bakes as a dark patch or dark speckle. Inside region (per-texel
    0..1 weight of skin_prior.beard_vertices: lip/chin/cheek/parotid regions and the under-jaw strip) a photographed
    texel is dropped, so the prior completion refills it, when both hold in a win_m neighbourhood:
      dark: Gaussian(win_m) of the prior-relative log luminance is > dark below its median on the photographed face
            outside the region (upper face: forehead, nose, infraorbital, zygomatic);
      hairy: local RMS (win_m) of the high-passed (hp_sigma_m) log luminance is > hf_ratio x its median on that reference;
      grey:  Gaussian(win_m) log saturation is < max_sat above the reference median (None: no test). Dark hair over skin
             is no more saturated than the skin, while shade in smile folds and wrinkles is warmer and more saturated
             (lao: +.22 in the folds vs -.01 on varas' stubble), which is what separates the two.
    Strict patches smaller than min_area_m2 are ignored (creases, moles). Hysteresis: texels passing the looser
    loose_dark / loose_hf / max_sat + loose_sat tests are dropped too when connected (in UV) to a kept strict patch and
    within grow_m of it, so sparse stubble around the dense part goes with it instead of staying as speckled islands.
    hair: optional per-texel bool, texels an earlier gate dropped as non-skin (gate_skin's saturation/dark rules). Inside
    region, the photographed ring within fringe_m of such patches (>= min_area_m2) is dropped too and seeds the hysteresis
    (off by default, VHUMAN_BEARD_FRINGE_MM=3: fades hadfield's moustache ring but costs glover 3 % around shadow holes).
    Both are area tests, so a freckle, a pore field at the face's own HF level, a single crease (nasolabial fold: dark
    line, but the win_m mean stays near the face) and smooth clean-shaven shade (dark, not hairy) are kept. protect:
    per-texel 0..1 (lips) never dropped. The dropped set grows by dilate_m. Texels outside region are never touched."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import label as _label
    region = np.asarray(region, float)
    inside = measured & (region > .5)
    ref = measured & (region < .05)
    if protect is not None:
        inside &= np.asarray(protect, float) < .5; ref &= np.asarray(protect, float) < .05
    if inside.sum() < 50 or ref.sum() < min_ref:
        return measured, dict(status='skipped', region=int(inside.sum()), reference=int(ref.sum()), rejected=0)
    rel, texel_m, blur = _gate_fields(fused, measured, yy, xx, res, points, prior)
    L = rel@np.array([.2126, .7152, .0722])
    hp = L-blur(L, hp_sigma_m)
    energy = np.sqrt(np.maximum(blur(hp*hp, win_m), 0))
    low = blur(L, win_m)
    # a luminance step (hard shadow edge) leaks h x 2.5 sqrt(.093 hp/win) into the RMS at the edge, where the
    # smoothed gradient is h / (2.5 win): subtract that (x edge_k margin) so shadow terminators do not read as hair
    g = np.full((res, res), np.nan); g[yy[measured], xx[measured]] = low[measured]
    gy, gx = np.gradient(g)
    grad = np.nan_to_num(np.hypot(gy, gx)[yy, xx])/texel_m
    ref_l, ref_e = float(np.median(low[ref])), float(np.median(energy[ref]))      # face HF level: before the edge term
    energy = np.maximum(energy-edge_k*2.507*np.sqrt(.0933*hp_sigma_m/win_m)*grad*win_m, 0)
    strict = inside & (low < ref_l-dark) & (energy > hf_ratio*max(ref_e, 1e-4))
    loose = inside & (low < ref_l-loose_dark) & (energy > loose_hf*max(ref_e, 1e-4))
    if max_sat is not None:
        lin = np.clip(np.asarray(fused, float), 1e-4, None)
        sat = blur(np.log((lin.max(1)-lin.min(1))/lin.max(1)+1e-3), win_m)
        ref_s = float(np.median(sat[ref]))
        strict &= sat < ref_s+max_sat; loose &= sat < ref_s+max_sat+loose_sat
    # strict patches smaller than min_area_m2 are creases/moles, not hair
    grid = np.zeros((res, res), bool); grid[yy[strict], xx[strict]] = True
    comp, _ = _label(grid, structure=np.ones((3, 3)))
    sizes = np.bincount(comp.ravel())*texel_m**2; sizes[0] = 0
    seeds = strict & (sizes[comp[yy, xx]] >= min_area_m2)
    fringe = np.zeros(len(measured), bool)
    if hair is not None and fringe_m > 0:
        # an earlier gate already removed a moustache/beard core (grey or near-black hair): its photographed fringe is
        # still hair and tints the fill of the hole (hadfield), so drop the ring around patches >= min_area_m2
        hm = np.asarray(hair, bool) & (region > .5)
        grid = np.zeros((res, res), bool); grid[yy[hm], xx[hm]] = True
        comp, _ = _label(grid, structure=np.ones((3, 3)))
        sizes = np.bincount(comp.ravel())*texel_m**2; sizes[0] = 0
        hm &= sizes[comp[yy, xx]] >= min_area_m2
        if hm.any():
            ids = np.flatnonzero(inside)
            d, _ = cKDTree(points[hm]).query(points[ids], distance_upper_bound=fringe_m)
            fringe[ids[np.isfinite(d)]] = True
            seeds = seeds | fringe
    out = measured.copy()
    if seeds.any():
        # hysteresis: the loose set connected to a kept patch, within grow_m of it (sparse stubble around the dense part)
        grid = np.zeros((res, res), bool); grid[yy[loose | seeds], xx[loose | seeds]] = True
        comp, n = _label(grid, structure=np.ones((3, 3)))
        hit = np.zeros(n+1, bool); hit[comp[yy[seeds], xx[seeds]]] = True; hit[0] = False
        tree = cKDTree(points[seeds])
        cand = np.flatnonzero((loose | seeds) & hit[comp[yy, xx]])
        d, _ = tree.query(points[cand], distance_upper_bound=grow_m)
        drop = np.zeros(len(measured), bool); drop[cand[np.isfinite(d)]] = True; drop |= seeds
        out[drop] = False
        if dilate_m > 0:
            ids = np.flatnonzero(inside)
            d, _ = cKDTree(points[drop]).query(points[ids], distance_upper_bound=dilate_m)
            out[ids[np.isfinite(d)]] = False
    return out, dict(rule=f'beard region: Gaussian({win_m*1e3:g} mm) prior-relative log lum < face - {dark:g} and local HF RMS > {hf_ratio:g} x face and log sat < face + {max_sat}, patches >= {min_area_m2*1e6:g} mm2; hysteresis {loose_dark:g}/{loose_hf:g}/+{loose_sat:g} within {grow_m*1e3:g} mm; grown {dilate_m*1e3:g} mm',
                     region=int(inside.sum()), reference=int(ref.sum()), face_hf=ref_e, strict=int(strict.sum()), seeds=int(seeds.sum()), fringe=int(fringe.sum()),
                     region_dark_median=float(np.median(low[inside])-ref_l), region_hf_ratio_median=float(np.median(energy[inside])/max(ref_e, 1e-4)),
                     rejected=int((measured & ~out).sum()), texel_mm=texel_m*1e3)


def gate_neck(fused, weight, measured, region, yy, xx, res, points, *, prior=None, chroma=.35, chroma_k=0., chroma_sigma_m=.002,
              line=.07, line_k=4., line_sigma_m=.0015, min_len_m=.008, min_elong=4., dilate_m=.0015, min_area_m2=20e-6,
              foreign=None, min_ref=500):
    """Neck object gate (2026-12-22, mh-texsource.md "Facial hair and neck gates"; opt-in VHUMAN_NECK_GATE=1).

    Below the jaw (region: per-texel 0..1 weight of skin_prior.neck_vertices) a thin necklace the parser labels only in
    beads, and the coloured spill/edge of a scarf or collar, bake onto the neck as coloured streaks. Two tests on the
    prior-relative log chromaticity (log RGB - log luminance, minus the skin prior mean's):
      tint: its Gaussian(chroma_sigma_m) differs from the photographed neck's own median by > max(chroma, chroma_k x
            MAD), in patches >= min_area_m2 (broad scarf/collar spill; only where foreign is set when a
            per-texel foreign mask is given: texel projects near a clothing/necklace/hair label);
      line: thin structure: the chroma high-pass (line_sigma_m) exceeds max(line, line_k x its MAD on the neck) and the
            connected component is >= min_len_m long and >= min_elong elongated (chain between the parser's beads).
            Neck creases are dark, not tinted, so the luminance is not tested.
    The dropped set grows by dilate_m; the prior completion refills it. Texels outside region are never touched."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import label as _label
    region = np.asarray(region, float)
    inside = measured & (region > .5)
    ref = measured & (region < .05)
    if inside.sum() < 50 or ref.sum() < min_ref:
        return measured, dict(status='skipped', region=int(inside.sum()), reference=int(ref.sum()), rejected=0)
    rel, texel_m, blur = _gate_fields(fused, measured, yy, xx, res, points, prior)
    chrom = rel-rel.mean(1, keepdims=True)
    smooth = np.stack([blur(chrom[:, c], chroma_sigma_m) for c in range(3)], 1)
    # reference: the neck's own median, offset-checked against the face (the neck is redder/yellower than the face by
    # .1-.2 in prior-relative log chroma on clean portraits, so the face median alone flags whole necks)
    dist = np.linalg.norm(smooth-np.median(smooth[inside], 0), axis=1)
    tint_mad = 1.4826*float(np.median(dist[inside]))
    tint = inside & (dist > max(chroma, chroma_k*tint_mad))
    if foreign is not None:
        tint &= np.asarray(foreign, bool)
    hp = chrom-np.stack([blur(chrom[:, c], line_sigma_m) for c in range(3)], 1)
    mag = np.linalg.norm(hp, axis=1)
    mad = 1.4826*float(np.median(mag[inside]))
    cand = inside & (mag > max(line, line_k*mad))

    def components(mask, keep):
        grid = np.zeros((res, res), bool); grid[yy[mask], xx[mask]] = True
        comp, n = _label(grid, structure=np.ones((3, 3)))
        c = comp[yy, xx]; ok = np.zeros(n+1, bool)
        for i in range(1, n+1):
            ok[i] = keep(points[mask & (c == i)])
        return mask & ok[c]

    def elongated(pts):
        if len(pts) < 8:
            return False
        ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(pts.T)), 0))
        return np.sqrt(12)*ev[-1] >= min_len_m and ev[-1] >= min_elong*max(ev[-2], .3*texel_m)
    lines = components(cand, elongated) if cand.any() else cand
    tint = components(tint, lambda pts: len(pts)*texel_m**2 >= min_area_m2) if tint.any() else tint
    bad = tint | lines
    out = measured.copy()
    if bad.any():
        out[bad] = False
        if dilate_m > 0:
            ids = np.flatnonzero(inside)
            d, _ = cKDTree(points[bad]).query(points[ids], distance_upper_bound=dilate_m)
            out[ids[np.isfinite(d)]] = False
    return out, dict(rule=f'neck region: |Gaussian({chroma_sigma_m*1e3:g} mm) prior-relative log chroma - neck median| > max({chroma:g}, {chroma_k:g} MAD) (patches >= {min_area_m2*1e6:g} mm2), or chroma high-pass({line_sigma_m*1e3:g} mm) > max({line:g}, {line_k:g} MAD) in components >= {min_len_m*1e3:g} mm long, elongation >= {min_elong:g}; grown {dilate_m*1e3:g} mm',
                     region=int(inside.sum()), reference=int(ref.sum()), tint=int(tint.sum()), line=int(lines.sum()), line_candidates=int(cand.sum()),
                     chroma_p50=float(np.median(dist[inside])), chroma_p95=float(np.percentile(dist[inside], 95)), line_mad=mad,
                     foreign_restricted=foreign is not None, rejected=int((measured & ~out).sum()))


def lift_shadows(fused, weight, measured, prior, yy, xx, res, points, *, sigma_m=.004, threshold=.08, max_lift=.9, ridge=16., apply=None,
                 robust=0, robust_scale=.1):
    """Remove residual cast shadow (jaw onto neck, nose/cheek) that the SH9 fit cannot represent.

    The skin prior's LF albedo, fitted to the measured texels, is the shadow-free reference. r = Gaussian-smoothed
    (sigma_m, in UV, texel size from the surface) log-luminance ratio measured / prior, gauged to its median on the
    measured face. Where r < -threshold the luminance is lifted by exp(-(r + threshold)), capped at exp(max_lift);
    chroma and high-frequency detail are kept. Only measured texels change; the completion then sees shadow-free values.
    apply: optional bool mask (e.g. all covered texels after completion) where the ratio is smoothed (weight 1) and the
    lift applied instead; the prior is still fitted to the measured texels.
    robust: reweighting passes of the prior fit. The LF basis can follow a broad shadow (the jaw underside: the fit to the
    bake sits ~10 % under the fit to the MetaHuman albedo there), so the reference absorbs what should be lifted. Each
    pass refits with texels whose smoothed ratio is negative down-weighted by clip(1 + r/robust_scale, .05, 1)
    (one-sided: shadows are only ever darker than the albedo)."""
    from scipy.ndimage import gaussian_filter
    if res % prior.lf_res:
        return fused, dict(status='skipped: atlas not a multiple of the prior LF resolution')
    w = (np.clip(weight, 0, 1)*measured).astype(np.float32)
    lin = np.clip(fused, 1e-4, None)
    log_img = np.zeros((res, res, 3), np.float32); w_img = np.zeros((res, res), np.float32)
    log_img[yy, xx] = np.log(lin); w_img[yy, xx] = w
    mask = prior.resampled(res)[0][yy, xx]
    use = (apply if apply is not None else measured) & mask
    w_fit = w_img.copy(); w_meas = w.copy()
    if apply is not None:
        w = np.where(use, np.maximum(w, .5), 0.).astype(np.float32)
    lum = lambda x: x.mean(1)
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
    texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
    sig = max(sigma_m/max(texel_m, 1e-6), 1.)
    for it in range(int(robust)+1):
        coeffs = prior.fit_coefficients(log_img, w_fit, ridge=ridge, hf=False)['lf']
        lf = (prior.lf_mean.reshape(-1, 3)+(coeffs @ prior.lf_basis).reshape(-1, 3)).reshape(prior.lf_res, prior.lf_res, 3)
        plog = prior.upsample(lf, res)[yy, xx]
        ratio = lum(np.log(lin))-lum(plog)
        num = np.zeros((res, res)); den = np.zeros((res, res))
        num[yy[use], xx[use]] = ratio[use]*w[use]; den[yy[use], xx[use]] = w[use]
        r = (gaussian_filter(num, sig)/np.maximum(gaussian_filter(den, sig), 1e-6))[yy, xx]
        r = r-np.median(r[measured & mask])
        if it < int(robust):
            rm = (ratio-np.median(ratio[measured & mask]))  # per-texel for the fit weights, smoothed below
            n2 = np.zeros((res, res)); d2 = np.zeros((res, res))
            n2[yy, xx] = rm*w_meas; d2[yy, xx] = w_meas
            rs = (gaussian_filter(n2, sig)/np.maximum(gaussian_filter(d2, sig), 1e-6))[yy, xx]
            w_fit = np.zeros((res, res), np.float32)
            w_fit[yy, xx] = w_meas*np.clip(1+np.minimum(rs, 0)/robust_scale, .05, 1)
    lift = np.clip(-(r+threshold), 0, max_lift)*use
    out = fused.copy()
    out[use] = fused[use]*np.exp(lift[use])[:, None]
    return np.clip(out, 0, 1), dict(method='prior-LF reference, smoothed log-luminance ratio, negative part lifted',
                                    sigma_m=sigma_m, sigma_texels=sig, threshold=threshold, max_lift=max_lift, robust=int(robust),
                                    lifted_texels=int((lift > .02).sum()), mean_lift=float(lift[lift > .02].mean()) if (lift > .02).any() else 0.,
                                    max_applied=float(lift.max()))


def shade_chroma(fused, weight, measured, prior, yy, xx, res, points, raw_log_lum, *, sigma_m=.002, chroma_sigma_m=.001,
                 start=.05, full=.25, strength=1., max_chroma=.4, deadband=.06, ridge=16., exclude=None, cool=False):
    """Chroma of photographed shade (2026-12-21, mh-texsource.md "Orange shade blotches").

    In a shaded or penumbral region of the photo (sun terminator, brow/nose shadow) the skin is warmer than in direct
    light (subsurface scattering, warm bounce): log R/G +.19 over the face on s6_blond. The guide, the SH delight and the
    shadow lifts restore its luminance but keep its chroma, so it bakes as an orange blotch. raw_log_lum: per-texel log
    luminance of the photo before any lift (guide gain divided out). s = smoothed (sigma_m) total lift
    log Y(fused) - raw_log_lum, gauged to its median on the measured face. Where s > start, the LF log-chromaticity
    residual to the prior LF (fitted to the measured texels) is moved toward its median over texels with s < start,
    by strength x smoothstep((s - start)/(full - start)) after a soft threshold of deadband on |difference|, |shift| <= max_chroma; the chroma is smoothed by
    chroma_sigma_m only, as the warmest band is the thin penumbra. Luminance and the luminance detail are kept.
    One-sided (only removes red); cool=True also removes blue excess (sky-lit / cool shade, log B/G above the lit median).
    The report's '_shade' (per-texel s, NaN where not usable) is for mirror_shade_fix; the caller pops it."""
    from scipy.ndimage import gaussian_filter
    if res % prior.lf_res or measured.sum() < 1000:
        return fused, dict(status='skipped')
    lin = np.clip(fused, 1e-4, None)
    w = (np.clip(weight, 0, 1)*measured).astype(np.float32)
    log_img = np.zeros((res, res, 3), np.float32); w_img = np.zeros((res, res), np.float32)
    log_img[yy, xx] = np.log(lin); w_img[yy, xx] = w
    coeffs = prior.fit_coefficients(log_img, w_img, ridge=ridge, hf=False)['lf']
    lf = (prior.lf_mean.reshape(-1, 3)+(coeffs @ prior.lf_basis).reshape(-1, 3)).reshape(prior.lf_res, prior.lf_res, 3)
    res3 = np.log(lin) - prior.upsample(lf, res)[yy, xx]
    chrom = res3 - res3.mean(1, keepdims=True)
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
    texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
    sig = max(sigma_m/max(texel_m, 1e-6), 1.)
    ok = measured & np.isfinite(raw_log_lum) & (w > 0)
    wo = np.where(ok, w, 0.)
    den = np.zeros((res, res)); den[yy, xx] = wo; den = np.maximum(gaussian_filter(den, sig), 1e-6)
    smooth = lambda v: (gaussian_filter(_scatter(v*wo, yy, xx, res), sig)/den)[yy, xx]
    s = smooth(np.where(ok, np.log(lin).mean(1) - raw_log_lum, 0.))
    s = s - np.median(s[ok])
    sig = max(chroma_sigma_m/max(texel_m, 1e-6), .5)
    den = np.zeros((res, res)); den[yy, xx] = wo; den = np.maximum(gaussian_filter(den, sig), 1e-6)
    c = np.stack([smooth(np.where(ok, chrom[:, k], 0.)) for k in range(3)], 1)
    lit = ok & (s < start)
    if lit.sum() < 500:
        return fused, dict(status='skipped: no lit reference')
    ref = np.median(c[lit], 0)
    x = np.clip((s - start)/max(full - start, 1e-6), 0, 1); fade = x*x*(3-2*x)*strength*ok
    if exclude is not None:
        fade = fade*~np.asarray(exclude, bool)
    d = ref - c
    if deadband > 0:                                             # MetaHuman shade drifts < deadband; real warm shade ~.2
        dn = np.linalg.norm(d - d.mean(1, keepdims=True), axis=1, keepdims=True)
        d = d*np.maximum(dn - deadband, 0)/np.maximum(dn, 1e-9)
    shift = np.clip(d*fade[:, None], -max_chroma, max_chroma)
    shift -= shift.mean(1, keepdims=True)
    keep = shift[:, 0] - shift[:, 1] < 0                       # one-sided: shade is only ever warmer (never adds red)
    if cool:
        keep |= shift[:, 2] - shift[:, 1] < 0                  # ... or bluer (opt-in)
    shift *= keep[:, None]
    out = fused.copy()
    out[ok] = fused[ok]*np.exp(shift[ok])
    sel = fade > .05
    return np.clip(out, 0, 1), dict(method='shade-depth-weighted LF chroma toward lit skin (prior-LF residual)', sigma_m=sigma_m,
                                    start=start, full=full, strength=strength, max_chroma=max_chroma, texels=int(sel.sum()),
                                    mean_abs_shift=float(np.abs(shift[sel]).mean()) if sel.any() else 0.,
                                    p95_shade=float(np.percentile(s[ok], 95)), cool=bool(cool), _shade=np.where(ok, s, np.nan))


def median_chroma(colors, measured):
    """Median log-chromaticity (log RGB minus its channel mean, zero sum) of the measured texels."""
    lg = np.log(np.clip(np.asarray(colors, float)[measured], 1e-4, None))
    m = np.median(lg - lg.mean(1, keepdims=True), 0)
    return m - m.mean()


def anchor_tone(colors, measured, reference, *, strength=1., deadband=.02):
    """Undo a global blue/pink drift of the measured texels against `reference` (median_chroma before the local fixes).

    If the median log B/G rose by more than `deadband`, one uniform gain takes the excess back (soft threshold). Red is
    not anchored: removing orange shade lowers the median R/G on purpose. Local corrections and photographed detail are
    kept, R/G and the geometric-mean brightness are unchanged; without such a drift the colours are returned as is."""
    now = median_chroma(colors, measured); reference = np.asarray(reference, float)
    drift = float((now[2] - now[1]) - (reference[2] - reference[1]))
    pull = strength*max(drift - deadband, 0.)
    report = dict(status='applied' if pull > 0 else 'no drift', strength=float(strength), deadband=float(deadband),
                  blue_drift=drift, blue_shift=-pull)
    if pull <= 0:
        return colors, report
    out = np.array(colors, float)
    out[measured] = np.clip(out[measured]*np.exp(pull*np.array([1/3, 1/3, -2/3])), 0, 1)
    return out, report


def fine_contrast(colors, weight, measured, yy, xx, res, points, raw_log_lum, *, sigma_m=.0015):
    """Fine-detail contrast of the photographed skin (2026-12-22, mh-texsource.md "Rough shaded skin").

    Returns (hf, e, ref): the log-RGB high-pass (surface scale sigma_m), its local luminance std e (window 2 sigma_m), and
    ref, the median e over the face's own smooth lit skin (brighter part of the photo, away from shadow borders)."""
    from scipy.ndimage import gaussian_filter
    ok = np.asarray(measured, bool) & (np.asarray(weight) > 0)
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
    texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
    lg = np.log(np.clip(colors, 1e-4, None))
    def smooth(v, sel, sig):
        den = gaussian_filter(_scatter(sel.astype(float), yy, xx, res), sig)
        return (gaussian_filter(_scatter(np.where(sel, v, 0.), yy, xx, res), sig)/np.maximum(den, 1e-6))[yy, xx]*sel
    sig = max(sigma_m/max(texel_m, 1e-6), .7)
    hf = np.stack([(lg[:, k] - smooth(lg[:, k], ok, sig))*ok for k in range(3)], 1)
    e = np.sqrt(smooth((hf @ np.array([.2126, .7152, .0722]))**2, ok, 2*sig))
    lit = ok & np.isfinite(raw_log_lum)
    lf = smooth(np.where(lit, raw_log_lum, 0.), lit, max(.004/max(texel_m, 1e-6), 1.))
    grad = np.hypot(*np.gradient(_scatter(lf, yy, xx, res)))[yy, xx]
    if lit.sum() < 1000:
        return hf, e, None
    sel = lit & (lf > np.percentile(lf[lit], 60)) & (grad < np.percentile(grad[lit], 60))
    return hf, e, (float(np.median(e[sel])) if sel.sum() >= 300 else None)


def cap_fine_contrast(colors, hf, e, ref, measured, *, ratio=1.3, floor=.06, protect=None):
    """Shaded skin under a skimming key carries relief shadows and lit stubble hairs as albedo grain (s6_blond 2.3x its lit
    skin). Scale the high-pass by limit/e where e > limit = max(ratio*ref, floor); low frequencies are unchanged and
    texels under the limit or protected (0..1) stay as they are."""
    limit = max(ratio*ref, floor)
    drop = np.where(np.asarray(measured, bool), 1 - np.minimum(1., limit/np.maximum(e, 1e-9)), 0.)
    if protect is not None:
        drop = drop*(1 - np.clip(protect, 0, 1))
    out = np.array(colors, float); sel = drop > 0
    out[sel] = np.clip(out[sel]*np.exp(-drop[sel, None]*hf[sel]), 0, 1)
    return out, dict(status='applied', ratio=ratio, floor=floor, ref=ref, limit=float(limit), texels=int((drop > .05).sum()),
                     fraction=float((drop > .05).sum()/max(np.count_nonzero(measured), 1)))


def _scatter(v, yy, xx, res):
    img = np.zeros((res, res)); img[yy, xx] = v
    return img


def mirror_shade_fix(fused, weight, measured, yy, xx, res, points, shade, *, sigma_m=.004, start=.05, full=.25,
                     max_shift=.5, strength=1., min_support=.5, protect=None, exclude=None):
    """Half-shaded faces: use the lit side as the reference for the shaded side (2026-12-22).

    The GNM atlas mirrors exactly (texel (r, c) <-> (r, res-1-c)), so the mirrored texel is the same place on the other
    half of the face. shade = per-texel total luminance lift from shade_chroma (NaN = unknown). Where this side is
    lifted shade (shade > start, full weight at `full`), the mirrored side is photographed and lit (its shade < start,
    fading out by `full`) and this side is the more lifted one, the sigma_m-smoothed log RGB is moved toward the mirror's
    smoothed log RGB: one smooth gain per texel (|shift| <= max_shift), so the photographed detail is kept. Texels whose
    mirror is not photographed, protected features (protect 0..1) and `exclude` are unchanged; a symmetric-lit face
    gets no correction."""
    from scipy.ndimage import gaussian_filter
    ok = measured & (weight > 0) & np.isfinite(shade)
    if ok.sum() < 1000:
        return fused, dict(status='skipped')
    idx = -np.ones((res, res), np.int64); idx[yy, xx] = np.arange(len(yy))
    j = idx[yy, res - 1 - xx]
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
    texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
    sig = max(sigma_m/max(texel_m, 1e-6), 1.)
    wo = np.where(ok, np.clip(weight, 0, 1), 0.)
    den_img = gaussian_filter(_scatter(wo, yy, xx, res), sig)
    support = gaussian_filter(_scatter(ok.astype(float), yy, xx, res), sig)[yy, xx]
    smooth = lambda v: (gaussian_filter(_scatter(v*wo, yy, xx, res), sig)/np.maximum(den_img, 1e-6))[yy, xx]
    lg = np.log(np.clip(fused, 1e-4, None))
    a = np.stack([smooth(np.where(ok, lg[:, k], 0.)) for k in range(3)], 1)
    s = smooth(np.where(ok, shade, 0.))
    has = (j >= 0) & ok & (support > min_support)
    jm = np.where(j >= 0, j, 0)
    has &= ok[jm] & (support[jm] > min_support)
    ss = lambda x: np.clip(x, 0, 1)**2*(3 - 2*np.clip(x, 0, 1))
    span = max(full - start, 1e-6)
    wt = ss((s - start)/span)*(1 - ss((s[jm] - start)/span))*ss((s - s[jm] - start)/span)*has*strength
    if protect is not None:
        wt = wt*(1 - np.clip(protect, 0, 1))
    if exclude is not None:
        wt = wt*~np.asarray(exclude, bool)
    if not (wt > .05).any():
        return fused, dict(status='no correction', texels=0)
    shift = np.clip(a[jm] - a, -max_shift, max_shift)*wt[:, None]
    shift = np.stack([smooth(np.where(ok, shift[:, k], 0.)) for k in range(3)], 1)*ok[:, None]
    if protect is not None:                                     # the smoothing must not carry it into protected texels
        shift *= (1 - np.clip(protect, 0, 1))[:, None]
    if exclude is not None:
        shift *= ~np.asarray(exclude, bool)[:, None]
    shift[np.abs(shift).max(1) < 1e-4] = 0
    out = np.clip(fused*np.exp(shift), 0, 1)
    sel = np.abs(shift).max(1) > .02
    return out, dict(status='applied', method='mirrored lit-side LF as reference for lifted shade', sigma_m=sigma_m, start=start, full=full,
                     max_shift=max_shift, texels=int(sel.sum()), fraction=float(sel.sum()/max(ok.sum(), 1)),
                     mean_lum_shift=float(shift[sel].mean()) if sel.any() else 0.,
                     mean_abs_chroma_shift=float(np.abs(shift[sel] - shift[sel].mean(1, keepdims=True)).mean()) if sel.any() else 0.)


def lift_rim(fused, weight, measured, prior, yy, xx, res, points, *, band=.015, sigma_m=.003, ref_width=.010, ref_radius=.025,
             k=96, threshold=.02, max_lift=.7, ridge=16., hole_frac=.01, exclude=None, chroma=1., max_chroma=.15):
    """Border-local shadow lift of the photographed rim (2026-12-21, mh-texsource.md "Photographed rim darkening").

    Next to the observed -> fill border the photo is darker than the skin further in: on s1_longhair the cheek rim
    sits at n.v ~.6 (grazing falloff SH9 leaves) next to long hair (its occlusion/shadow), and the Qwen relight keeps
    most of both, so the fill (fitted to the interior) meets a rim ~15-20 % darker. lift_shadows gauges its ratio to the
    whole face's median and cannot see a rim-local deficit.
    r = smoothed (sigma_m) log-luminance ratio measured / prior LF (fitted to the measured texels, as lift_shadows); luminance = mean of the per-channel log ratios.
    For measured texels within `band` of a large unobserved region (components >= hole_frac of the covered texels:
    eyes/mouth/nostrils excluded), the reference is the median r of up to k measured texels between band and
    band + ref_width from the border within ref_radius; the luminance is lifted by clip(ref - r - threshold, 0,
    max_lift), faded to 0 by smoothstep over [.6 band, band] so the interior is untouched. Texel detail is kept (one
    gain per texel, from LF quantities); chroma too unless chroma > 0: then the rim's LF log-chromaticity (vs the prior)
    is moved by chroma x (reference - rim), |shift| <= max_chroma (shaded skin turns orange). exclude: texels never
    lifted (ear band)."""
    from scipy.ndimage import gaussian_filter, label as _label
    from scipy.spatial import cKDTree
    if res % prior.lf_res or measured.sum() < 1000:
        return fused, dict(status='skipped')
    lin = np.clip(fused, 1e-4, None)
    w = (np.clip(weight, 0, 1)*measured).astype(np.float32)
    log_img = np.zeros((res, res, 3), np.float32); w_img = np.zeros((res, res), np.float32)
    log_img[yy, xx] = np.log(lin); w_img[yy, xx] = w
    coeffs = prior.fit_coefficients(log_img, w_img, ridge=ridge, hf=False)['lf']
    lf = (prior.lf_mean.reshape(-1, 3)+(coeffs @ prior.lf_basis).reshape(-1, 3)).reshape(prior.lf_res, prior.lf_res, 3)
    ratio3 = np.log(lin) - prior.upsample(lf, res)[yy, xx]
    grid = np.full((res, res, 3), np.nan); grid[yy, xx] = points
    texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
    sig = max(sigma_m/max(texel_m, 1e-6), 1.)
    den = np.zeros((res, res)); den[yy, xx] = w; den = np.maximum(gaussian_filter(den, sig), 1e-6)
    r3 = np.zeros_like(ratio3)
    for c in range(3):
        num = np.zeros((res, res)); num[yy, xx] = ratio3[:, c]*w
        r3[:, c] = (gaussian_filter(num, sig)/den)[yy, xx]
    outside = ~measured
    g = np.zeros((res, res), bool); g[yy[outside], xx[outside]] = True
    comp, _ = _label(g, structure=np.ones((3, 3)))
    sizes = np.bincount(comp.ravel()); outside &= sizes[comp[yy, xx]] >= hole_frac*len(measured)
    if not outside.any():
        return fused, dict(status='skipped: no border')
    ids = np.flatnonzero(measured & (w > 0))
    d, _ = cKDTree(points[outside]).query(points[ids], distance_upper_bound=band+ref_width)
    from .ear_texture import thin
    rim = ids[d < band]; inner = ids[(d >= band) & np.isfinite(d)]; inner = inner[thin(len(inner), (res/1024)**2)]
    if exclude is not None:
        rim = rim[~np.asarray(exclude, bool)[rim]]
    if len(rim) == 0 or len(inner) < k:
        return fused, dict(status='skipped: no interior reference', rim=int(len(rim)))
    dd, j = cKDTree(points[inner]).query(points[rim], k=k, distance_upper_bound=ref_radius)
    ok = np.isfinite(dd)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = np.stack([np.nanmedian(np.where(ok, r3[inner, c][np.where(ok, j, 0)], np.nan), 1) for c in range(3)], 1)
    has = ok.sum(1) >= 16
    drim = cKDTree(points[outside]).query(points[rim])[0]
    x = np.clip((drim/band - .6)/.4, 0, 1); fade = 1 - x*x*(3-2*x)
    delta = np.where(has[:, None], ref - r3[rim], 0.)
    dl = delta.mean(1)
    lift = np.clip(dl - threshold, 0, max_lift)*fade
    shift = np.clip(chroma*(delta - dl[:, None]), -max_chroma, max_chroma)*fade[:, None]
    out = fused.copy()
    out[rim] = fused[rim]*np.exp(lift[:, None] + shift)
    return np.clip(out, 0, 1), dict(method='rim-local prior-referenced luminance lift', band_m=band, sigma_m=sigma_m, ref_width_m=ref_width,
                                    threshold=threshold, max_lift=max_lift, chroma=chroma, mean_abs_chroma_shift=float(np.abs(shift).mean()), rim=int(len(rim)), lifted=int((lift > .02).sum()),
                                    mean_lift=float(lift[lift > .02].mean()) if (lift > .02).any() else 0., p90_lift=float(np.percentile(lift, 90)),
                                    lift=lift, rim_ids=rim)


def write_preview(out, names=('basecolor', 'normal', 'orm', 'cavity', 'coverage'), tile=512):
    """skin_preview.png: the baked UV maps side by side for a person to look at (ORM shows roughness as grey)."""
    from PIL import ImageDraw
    tiles = []
    for n in names:
        path = out/f'skin_{n}.png'
        if not path.is_file():
            continue
        img = Image.open(path)
        if n == 'orm':
            img = img.convert('RGB').getchannel(1).convert('RGB')
        img = img.convert('RGB').resize((tile, tile), Image.LANCZOS)
        ImageDraw.Draw(img).text((6, 6), {'orm': 'roughness'}.get(n, n), fill=(255, 255, 0))
        tiles.append(np.asarray(img))
    if tiles:
        Image.fromarray(np.concatenate(tiles, 1)).save(out/'skin_preview.png')


def ear_distance(points, ear_points):
    from scipy.spatial import cKDTree
    return cKDTree(np.asarray(ear_points, float)).query(np.asarray(points, float))[0]


def gate_ear_band(distance, fused, weight, measured, *, band=None, ring=.04, min_weight=.35, sat_ratio=.6, max_de=15.,
                  points=None, island_radius=.015, island_k=None, island_frac=.6, res=256):
    """Reject photographed texels in the ear band (ear + ``band`` m) that look like backdrop, highlight or rim
    mixing: low confidence (grazing rim), low saturation relative to the face, or far from the surrounding
    skin tone (median of measured texels ``band``..``ring`` m from the ear). Returns the new measured mask."""
    band = float(os.environ.get('VHUMAN_EAR_BAND', '.010')) if band is None else band
    in_band = distance < band
    cand = in_band & measured
    ref = measured & (distance >= band) & (distance < ring)
    if ref.sum() < 256:                                  # front photos see little skin right next to the ear
        ref = measured & ~in_band
    if ref.sum() < 32 or not cand.any():
        return measured, dict(band_texels=int(in_band.sum()), rejected=0, reason='no reference ring')
    lin = np.clip(fused, 0, 1)
    sat = (lin.max(1)-lin.min(1))/np.maximum(lin.max(1), 1e-4)
    sat_face = float(np.median(sat[measured & ~in_band]))
    lab = _lab(lin[cand]); tone = np.median(_lab(lin[ref]), 0)
    de = np.linalg.norm(lab-tone, axis=1)
    # On the ear itself (within 2 mm of ear vertices) the photo only ever sees the rim edge-on: use a tighter
    # colour limit there; the band around it keeps max_de.
    on_ear = distance[cand] < .002
    limit = np.where(on_ear, float(os.environ.get('VHUMAN_EAR_MAX_DE_ON', 5.)), max_de)
    bad = (weight[cand] < min_weight) | (sat[cand] < sat_ratio*sat_face) | (de > limit)
    out = measured.copy(); out[np.flatnonzero(cand)[bad]] = False
    islands = 0
    if points is not None:
        # Specks and slivers: photographed texels near the ear whose neighbourhood is mostly unphotographed.
        from scipy.spatial import cKDTree
        near = np.flatnonzero(out & (distance < max(island_radius, band)))
        if len(near):
            # 32 neighbours at 256 px; keep the same surface area at other atlas sizes (texel count ~ res^2)
            from .ear_texture import thin
            k = island_k or min(int(round(32*(min(res, 1024)/256)**2)), 1024)
            pool = thin(len(points), (res/1024)**2)
            _, j = cKDTree(points[pool]).query(points[near], k=k); j = pool[j]
            frac = out[j].mean(1)
            drop = near[frac < island_frac]; out[drop] = False; islands = len(drop)
    return out, dict(band_m=band, band_texels=int(in_band.sum()), band_measured=int(cand.sum()), rejected=int(bad.sum()), islands_removed=islands,
                     face_saturation=sat_face, ring_tone_lab=tone.tolist())


def fill_ear_band(distance, points, normals, completed, measured, source_log=None, source_points=None, *,
                  band=None, fade=.003, source_max=.02, k=48, detail=.5, structure=None, ao=None, ao_gamma=None,
                  lum_clip=.25, chroma_clip=.05, density=1., keep=None):
    """Replace unmeasured ear-band texels by a smooth tone from reliable skin around the ear (texels
    ``band``..``source_max`` m away, measured or prior-filled), plus bounded high-pass detail from photographed
    face skin; cross-fade over ``fade`` m. Measured texels are unchanged.

    keep: share of the completion's own colour that is kept instead, 0..1 (VHUMAN_EAR_KEEP; bake_portrait: 1, i.e. no fill). The
    texture prior knows real ears (lighter folds, pinker rim): given the true face colours its ears are 3 dE from the truth, this
    fill 7, with dark blobs in the bowl and a ring behind the ear."""
    from scipy.spatial import cKDTree
    from .ear_texture import exemplar_residual, thin
    band = float(os.environ.get('VHUMAN_EAR_BAND', '.010')) if band is None else band
    source_max = max(source_max, band+.014)
    target = (distance < band+fade) & ~measured
    source = (distance >= band) & (distance < source_max)
    keep = 0. if keep is None else keep
    if not target.any() or source.sum() < 64 or keep >= 1:
        return completed, dict(filled=0, keep=keep)
    log = np.log(np.maximum(completed, 1e-4))
    pool = np.flatnonzero(source); pool = pool[thin(len(pool), density)]                # density: texels per texel of the 1024 atlas
    d, j = cKDTree(points[pool]).query(points[target], k=min(k, len(pool)))
    w = 1/np.maximum(d, 1e-3)**2
    tone = (log[pool][j]*w[..., None]).sum(1)/w.sum(1, keepdims=True)
    structure = float(os.environ.get('VHUMAN_EAR_STRUCTURE', '1')) if structure is None else structure
    ao_gamma = float(os.environ.get('VHUMAN_EAR_AO', '.35')) if ao_gamma is None else ao_gamma
    if structure:
        # Keep the completion's own relative pattern (lighter concha, darker rim) but clamp it: luminance to
        # +-lum_clip, chroma to +-chroma_clip in log space, so grey/backdrop chroma cannot come back.
        own = np.flatnonzero(target); own = own[thin(len(own), density)]
        dt, jt = cKDTree(points[own]).query(points[target], k=min(32, len(own)))
        wt = np.exp(-(dt/.004)**2)
        local = (log[own][jt]*wt[..., None]).sum(1)/wt.sum(1, keepdims=True)
        rel = log[target]-local
        lum = np.clip(rel.mean(1, keepdims=True), -lum_clip, lum_clip)
        chroma = np.clip(rel-rel.mean(1, keepdims=True), -chroma_clip, chroma_clip)
        tone = tone + structure*(lum+chroma)
    if ao is not None and ao_gamma:
        tone = tone + ao_gamma*np.log(np.clip(ao[target], .2, 1.))[:, None]
    detail = float(os.environ.get('VHUMAN_EAR_DETAIL', detail))
    if detail and source_log is not None and len(source_points) >= 256:
        tone = tone + detail*exemplar_residual(points[target], normals[target], source_points, source_log, density=density)
    t = np.clip((band+fade-distance[target])/fade, 0, 1); t = t*t*(3-2*t)*(1-keep)
    out = completed.copy()
    out[target] = np.exp(t[:, None]*tone+(1-t[:, None])*log[target])
    out[measured] = completed[measured]
    return np.clip(out, 0, 1), dict(filled=int(target.sum()), source_texels=int(source.sum()), detail=detail,
                                    structure=structure, ao_gamma=ao_gamma if ao is not None else 0., keep=keep)


def estimate(rgb, normals, confidence):
    rgb = srgb_to_linear(np.asarray(rgb)/255.)
    n = np.asarray(normals, float)
    keep = (confidence > .5) & (rgb.mean(-1) > .025) & (rgb.max(-1) < .9)
    light = np.array([1., 0., 0., 0.])
    if keep.sum() >= 64:
        a = np.column_stack((np.ones(keep.sum()), n[keep]))
        y = np.log(np.maximum(rgb[keep].mean(-1), 1e-4))
        # Low-order achromatic lighting in log space, ridge regularized.
        for _ in range(4):
            err = y-a@light
            w = np.minimum(1., .15/np.maximum(abs(err), 1e-6))
            light = np.linalg.solve(a.T@(w[:, None]*a)+np.diag([1e-6, 20, 20, 20]), a.T@(w*y))
    illum = np.exp(np.clip(n @ light[1:], -.5, .5))
    irradiance_median = float(np.median(illum[keep])) if keep.any() else 1.
    illum /= irradiance_median
    illum = np.clip(illum,.5,2.)
    albedo = np.clip(rgb / illum[..., None], 0, 1)
    return albedo, dict(log_direction=light[1:].tolist(), gauge='median visible diffuse irradiance = 1',
                         fitted_pixels=int(keep.sum()), max_gain=float((1/illum).max()),
                         irradiance_median=irradiance_median, log_irradiance_clip=[-.5,.5],
                         normalized_irradiance_clip=[.5,2.])


def complete_surface(points, normals, colors, measured, max_distance=.02):
    """Bounded geometric completion; far/normal-incompatible skin gets a median.

    Never copies nearest UV-island colors into ears/neck. Completion is low-detail
    and remains unobserved; no hidden texture is claimed to have been recovered.
    """
    from scipy.spatial import cKDTree
    visible = np.flatnonzero(measured)
    if not len(visible):
        raise ValueError('surface completion needs visible samples')
    out = colors.copy()
    missing = np.flatnonzero(~measured)
    fallback = np.median(colors[visible],axis=0)
    if not len(missing):
        return out
    tree = cKDTree(points[visible])
    distance,local = tree.query(points[missing],k=min(8,len(visible)),distance_upper_bound=max_distance)     # nothing farther is used
    distance,local = distance.reshape(len(missing),-1),local.reshape(len(missing),-1)
    ids = visible[np.minimum(local,len(visible)-1)]
    agreement = (normals[missing,None]*normals[ids]).sum(-1)
    good = (distance<max_distance)&(agreement>.5)
    weights = good*np.maximum(agreement,0)**4/np.maximum(distance,.001)**2
    total = weights.sum(1)
    near = (colors[ids]*weights[...,None]).sum(1)/np.maximum(total[:,None],1e-12)
    nearest = np.min(np.where(good,distance,np.inf),axis=1)
    blend = np.clip(1-nearest/max_distance,0,1)
    out[missing] = near*blend[:,None]+fallback*(1-blend[:,None])
    return out


def fuse_samples(colors,confidence):
    """Robust linear-color fusion; suppress conflicting views without inventing data."""
    colors,confidence=np.asarray(colors,float),np.asarray(confidence,float)
    if colors.ndim!=3 or colors.shape[-1]!=3 or confidence.shape!=colors.shape[:2]:
        raise ValueError('expected colors[views,samples,3] and confidence[views,samples]')
    if not np.isfinite(colors).all() or not np.isfinite(confidence).all() or (confidence<0).any():
        raise ValueError('invalid color/confidence samples')
    order=np.argsort(colors,axis=0)
    sorted_color=np.take_along_axis(colors,order,axis=0)
    sorted_weight=np.take_along_axis(np.repeat(confidence[...,None],3,axis=2),order,axis=0)
    cumulative=np.cumsum(sorted_weight,axis=0);half=sorted_weight.sum(0)*.5
    index=(cumulative>=half[None]).argmax(0)
    median=np.take_along_axis(sorted_color,index[None],axis=0)[0]
    error=np.linalg.norm(colors-median[None],axis=2)
    robust=confidence*np.minimum(1,.08/np.maximum(error,1e-9))
    weight=robust.sum(0)
    color=(colors*robust[...,None]).sum(0)/np.maximum(weight[:,None],1e-9)
    return color,weight,dict(method='weighted median/Huber linear-color fusion',
        conflicting_samples=int(((error>.12)&(confidence>.1)).any(0).sum()),
        downweighted_observations=int(((robust<confidence*.8)&(confidence>.1)).sum()))


CAVITY_DIV_GAIN = -1.107     # MetaHuman: bandpass(cavity) ~ k bandpass(div tangent xy), sigma 0-4 texels @1024, r=-.59 (24 train)


def predict_cavity(prior, normal_u8, covered, res, *, sigma=4., prior_xy=None):
    """Cavity (res,res) in [0,1]: the prior's cavity_mean plus the fine part predicted from the divergence of the baked
    normal's deviation from the normal prior's detail (prior_xy; pits/creases converge the tangent xy), calibrated on
    MetaHuman maps (CAVITY_DIV_GAIN). Without photographed normal detail this is cavity_mean (the divergence of the
    prior detail itself scored worse than cavity_mean on held-out MetaHumans: r .45 vs .50)."""
    from scipy.ndimage import gaussian_filter
    cm = prior.cavity_mean if prior.cavity_mean.ndim == 2 else prior.cavity_mean[..., 0]
    f = prior.res//res
    if f > 1:
        cm = cm.reshape(res, f, res, f).mean((1, 3))
    elif res > prior.res:
        from .normal_prior import enlarge
        cm = enlarge(cm, res//prior.res)
    s = sigma*res/1024.
    xy = normal_u8[..., :2].astype(np.float32)/255.*2-1
    if prior_xy is not None:
        xy = xy-prior_xy
    div = np.gradient(xy[..., 0], axis=1)-np.gradient(xy[..., 1], axis=0)       # green = +V up = -row
    m = covered.astype(np.float32)

    def blur(x, sg):
        return gaussian_filter(x*m, sg)/np.maximum(gaussian_filter(m, sg), 1e-6) if sg > 0 else x
    fine = CAVITY_DIV_GAIN*(blur(div, 0)-blur(div, s))*(res/1024.)       # per-texel divergence; calibrated at 1024
    cav = np.clip(cm+fine, 0, 1)
    return cav, dict(method='prior cavity_mean + k * bandpass(div(normal - prior detail))', k=CAVITY_DIV_GAIN, sigma_texels=float(s),
                     status='predicted from normal detail; not measured')


def magnification_weight(pixels, yy, xx, res, cap):
    """Per-texel weight 1 -> 0 as one source pixel spans more texels: 1 up to ``cap`` texels per pixel, 0 at 2*cap.

    The texel->pixel Jacobian comes from neighbouring texels' projections (forward, else backward difference); its smallest singular
    value is the pixel spacing along the most stretched direction, so texels per pixel = 1/sigma_min. Unknown (isolated) texels get 1."""
    P = np.full((res, res, 2), np.nan)
    P[yy, xx] = pixels
    def diff(axis):
        d = np.full_like(P, np.nan)
        a = np.diff(P, axis=axis)
        fwd = [slice(None)]*3; bwd = [slice(None)]*3
        fwd[axis] = slice(0, -1); bwd[axis] = slice(1, None)
        d[tuple(bwd)] = a
        d[tuple(fwd)] = np.where(np.isnan(a), d[tuple(fwd)], a)
        return d
    dx, dy = diff(1), diff(0)
    S = (dx**2).sum(-1) + (dy**2).sum(-1)
    det = dx[..., 0]*dy[..., 1] - dx[..., 1]*dy[..., 0]
    smin2 = (S - np.sqrt(np.maximum(S**2 - 4*det**2, 0)))/2
    mag = 1/np.sqrt(np.maximum(smin2, 1e-12))
    mag = np.where(np.isfinite(mag), mag, 1.)[yy, xx]
    return np.clip((2*cap - mag)/cap, 0, 1)


def outline_guard(depth, px, py, width, *, excluded=None, step=.006):
    """Weight 0..1 of texels seen at raster pixels (px, py): 0 at the outline of the head and behind the edge of a nearer surface
    (the cheek beside the nose), 1 from ``width`` pixels on.

    depth: (H,W) metres, inf outside the mesh; excluded: optional (H,W) bool, background and hair in the photo. Only what is connected
    to the outside of the head counts, not the eyes and the mouth. At an outline a photo pixel, and more so a pixel of the skin
    estimator, mixes both sides, and the fitted head is off by 1.5-4 mm. In a photo gate_skin finds such texels by their colour; the
    estimator turns hair and background beside the skin almost into skin colour, so only the outline itself tells."""
    from scipy.ndimage import binary_propagation, distance_transform_edt, minimum_filter
    inside = np.isfinite(depth) & (depth > 0)
    d = np.where(inside, depth, np.inf); behind = inside & (d - minimum_filter(d, 3) > step)
    outside = ~inside if excluded is None else binary_propagation(~inside, mask=~inside | excluded)
    away = distance_transform_edt(~outside) if outside.any() else np.full(depth.shape, np.inf)
    if behind.any():
        far, at = distance_transform_edt(~behind, return_indices=True)
        away = np.minimum(away, np.where(d > d[tuple(at)] - step/2, far, np.inf))            # the nearer surface itself is not affected
    return np.clip(2*away[py, px]/max(width, 1e-6) - 1, 0, 1)


def bake_portrait(vertices, triangles, triangle_uvs, views, cameras, out, res=512, roughness=.55, f0=.028, spatial_materials=False,
                  protect_front=False, silhouette_guard_px=0., feather_px=0., gain_match=False, front_blend=False, background_reject=False,
                  min_facing=0., magnification_cap=0., skin_prior=None, delight='sh1', ear_points=None,
                  normal_prior=None, normal_prior_map='detail_xy', normal_prior_gain=None, normal_pores=None, normal_pores_gain=.5, detail_normal_gain=1., detail_sigma_mm=4., region_materials=False,
                  detail_mode=None, skin_gate=False, shadow_lift=False, skin_tone=None):
    """Bake the skin basecolor/ORM/specular atlas from the portrait (+ generated) views, fusing per-view delit albedo.

    Opt-in multiview cleanup (all off by default; 2026-11-01 Cycles study):
      silhouette_guard_px: zero a view's weight for texels projecting within this many source pixels of the mesh
        silhouette, ramping to full weight over the next as many (background bled in as white blotches there);
      feather_px: smooth each view's weight in texture space (Gaussian sigma, texels) so view contributions fade out
        instead of ending along the aliased visibility edge (hatched boundaries);
      gain_match: scale every other view's albedo per channel to view 0 on texels both see well before fusion (removes
        the exposure step at the protected-front boundary and between views);
      front_blend: with protect_front, keep front texels exact only where the front's confidence is high and
        cross-fade to the fused colour over front confidence 0.2-0.5, instead of a hard switch (the seam ring).
      background_reject: drop texels whose source pixel matches the view's border colour (backdrop seen past a misfit ear).
      min_facing: ramp a view's weight from 0 at this facing (n.v) to full at min_facing+.2 (grazing pixels mix hair/skin edges);
      magnification_cap: weight 1 up to this many texels per source pixel, 0 at twice that (a few pixels smeared over many texels).
      normal_prior: NormalPrior or path (normal_prior_v1.npz); skin_normal.png gets its normal_prior_map (default detail_xy,
        the part that transfers to a GNM head) scaled by normal_prior_gain instead of the flat map (None: normal_prior.DETAIL_GAIN
        1.1 for detail_xy, calibrated on held-out MetaHumans; 1 for other maps).
      normal_pores: PoreLayer or path (normal_pores_v1.npz), opt-in: adds normal_pores_gain x a synthetic MetaHuman pore
        layer (spectrum-matched, not the subject's) on every texel, for highlight break-up in renders. It raises the
        angular error to ground truth, so it is off by default; the cavity prediction treats it as part of the prior.
      region_materials: ORM roughness and specular from the GNM region templates (skin_templates.REGION_TEMPLATE),
        modulated by the predicted cavity as the Cycles quality graph does (rough x (1 + .6 cav), level x (1 - .7 cav));
        F0 = f0 x level/.5. Artist priors, labelled so.
      delight='learned': the view images already are estimated skin colour (server/vhuman/skin_estimator): they are sampled as
        they are, and every rule that repairs photographed shading is skipped (SH light, shadow and rim lift, shade chroma, mirror,
        blotch, tone anchor, fine contrast cap). Masks, gates and the completion of unseen skin stay. The front view fades out over
        the 4 mm beside the head's outline and behind the edge of the nose (outline_guard; $VHUMAN_OUTLINE_GUARD in mm, 0 = off).
      skin_tone: overall brightness of the finished atlas (reconstruction/skin_tone.py): 'auto', 'none', a linear luminance or
        '#rrggbb'. None: $VHUMAN_SKIN_TONE, else 'auto' with a skin prior and 'none' without.
      views[i]['normals_path']: Sapiens portrait normals npz (agentic/sapiens_normals.py --portrait) for that view; its
        tangent-space detail (high-passed at detail_sigma_mm, times detail_normal_gain) replaces the prior on the texels
        the view measured, with the albedo's confidence, masks and ear gate (reconstruction/detail_normal.py).
        detail_mode: 'add' it to the prior's detail or 'replace' that; 'swap' (default with delight='learned') takes the relief
        finer than 8 mm from the view instead of the prior, for normals good enough to stand alone.
      The guard and feathering also apply to the front-only bake that protect_front restores; min_facing and the magnification cap do not
      (the protected front texels are the photograph itself)."""
    if not .08<=roughness<=1. or not .005<=f0<=.04:
        raise ValueError("roughness must be .08..1; F0 .005...04")
    from scipy.ndimage import distance_transform_edt
    out.mkdir(parents=True, exist_ok=True)
    learned = delight == 'learned'
    detail_mode = detail_mode or ('swap' if learned else 'add')
    shadow_lift = shadow_lift and not learned
    # Split UV corners, preserving geometric correspondence.
    uv = triangle_uvs.reshape(-1, 2)
    tt = np.arange(len(uv)).reshape(-1, 3)
    ids, bary = bake.rasterize_uv(uv, tt, res)
    covered = ids >= 0
    yy, xx = np.nonzero(covered)
    t = ids[yy, xx]
    b = bary[yy, xx]
    neutral = vertices[0] if vertices.ndim == 3 else vertices
    p = (neutral[triangles[t]]*b[..., None]).sum(1)
    neutral_points = p.copy()
    neutral_normals = normalize((vertex_normals(neutral,triangles)[triangles[t]]*b[...,None]).sum(1))
    accum = np.zeros((len(p), 3))
    weight = np.zeros(len(p))
    lighting = []
    observations, normals, directions, confidences, albedos = [], [], [], [], []
    guide_gains, guide_cap = [], None   # per-view texel gain of the relight shadow guide (flat_guide), 1 = unguided
    relight_ref = None                  # (delit relight albedo, valid) of the first relit view, for fix_observed_lf
    detail_views = []
    fold_report = None
    hair_texels = None                  # facial hair of the first view that brings a mask (facial_hair.py)
    near_foreign = np.zeros(len(p), bool); have_foreign = False
    lips = np.zeros(len(p), bool)       # texels where a view shows the lips (pipeline.background_exclusions)
    lip_parts = None; other_lip_texels = 0
    if any(v.get('lip_mask_path') for v in views) and _os.environ.get('VHUMAN_LIP_SIDE', '1') != '0':
        from .skin_prior import feature_protect_vertices, LIP_GROUPS
        parts = [feature_protect_vertices((g,)) for g in LIP_GROUPS]
        if len(parts[0]) == len(neutral):
            lip_parts = [(q[triangles[t]]*b).sum(1) for q in parts]
    for vi, (view, cam) in enumerate(zip(views, cameras)):
        surface = vertices[vi] if vertices.ndim == 3 else vertices
        p = (surface[triangles[t]]*b[..., None]).sum(1)
        vn = vertex_normals(surface, triangles)
        n = normalize((vn[triangles[t]]*b[..., None]).sum(1))
        image = np.asarray(Image.open(view['image_path']).convert('RGBA'))
        h, w = image.shape[:2]
        # Bounded reference raster resolution; depth agrees in metric frame.
        size = (min(w, 512), min(h, 512))
        from .reference import Camera
        sx, sy = size[0]/w, size[1]/h
        if abs(sx-sy) > .01:
            size = (max(1, round(w*min(sx,sy))), max(1, round(h*min(sx,sy))))
        s = size[0]/w
        smallcam = cam.scaled(s)
        _, _, depth = rasterize(surface, triangles, smallcam, size)
        pixels, z = cam.project(p)
        ix, iy = np.floor(pixels[:,0]).astype(int), np.floor(pixels[:,1]).astype(int)
        valid = (ix>=0)&(ix<w)&(iy>=0)&(iy<h)&(z>0)
        dx = np.clip((pixels[:,0]*s).astype(int),0,size[0]-1)
        dy = np.clip((pixels[:,1]*s).astype(int),0,size[1]-1)
        viewdir = normalize(cam.origin-p)
        agree = np.maximum((n*viewdir).sum(1), 0)
        mask=None
        if view.get('exclusion_mask_path'):
            mask = np.asarray(Image.open(view['exclusion_mask_path']).convert('L'))
            if mask.shape != (h,w):
                raise ValueError('exclusion mask dimensions mismatch')
        sampled,support=sample_portrait(image,pixels,mask)
        conf = valid*(abs(depth[dy,dx]-z)<.002)*agree*support
        if view.get('foreign_mask_path'):
            # gate_edge: texels seen next to hair/clothing in this view (pipeline.foreign_proximity_mask)
            fm = np.asarray(Image.open(view['foreign_mask_path']).convert('L')) > 0
            if fm.shape == (h, w):
                have_foreign = True
                near_foreign |= valid & (abs(depth[dy,dx]-z) < .002) & (agree > 0) & fm[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)]
        if view.get('lip_mask_path'):
            lm = np.asarray(Image.open(view['lip_mask_path']).convert('L'))
            if lm.shape == (h, w):
                seen = np.where(valid & (abs(depth[dy,dx]-z) < .002) & (agree > 0), lm[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)], 0)
                if lip_parts is not None and (lm == LIP_UPPER).any() and (lm == LIP_LOWER).any():
                    wrong = other_lip(seen, *lip_parts); conf = conf*~wrong; seen[wrong] = 0; other_lip_texels += int(wrong.sum())
                lips |= seen > 0
        if background_reject:
            # generated views are opaque: where the model's ear/jaw silhouette misses the generated one, the texel samples the
            # backdrop. Estimate the backdrop from the image border and drop texels whose (slightly dilated) pixel matches it.
            rgb = image[..., :3].astype(float)
            border = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3), rgb[:, :8].reshape(-1, 3), rgb[:, -8:].reshape(-1, 3)])
            bgc = np.median(border, 0)
            near = np.abs(rgb - bgc).max(2) < 18
            if near.mean() > .02:
                from scipy.ndimage import binary_dilation as _dil
                near = _dil(near, iterations=3)
                conf = conf*~near[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)]
        if min_facing > 0:
            conf = conf*np.clip((agree-min_facing)/.2, 0, 1)
        guard_mm = float(_os.environ.get('VHUMAN_OUTLINE_GUARD', '4') or 0) if learned and vi == 0 else 0.
        if guard_mm > 0 and np.isfinite(depth).any():
            near = float(np.median(depth[np.isfinite(depth)]))
            hidden = None if mask is None else np.asarray(Image.fromarray(np.uint8(mask > 127)*255).resize(size, Image.Resampling.BOX)) > 0
            conf = conf*outline_guard(depth, dx, dy, guard_mm*1e-3*smallcam.focal/near, excluded=hidden)
        if magnification_cap > 0:
            conf = conf*magnification_weight(pixels, yy, xx, res, magnification_cap)
        if silhouette_guard_px > 0:
            # distance (source px) from the projected texel to the mesh silhouette in this view
            inside = np.isfinite(depth) & (depth > 0)
            dist = distance_transform_edt(inside) / s
            g = float(silhouette_guard_px)
            conf = conf*np.clip((dist[dy,dx]-g)/g,0,1)
        if feather_px > 0:
            from scipy.ndimage import gaussian_filter
            grid = np.zeros((res,res)); grid[yy,xx] = conf
            cover = np.zeros((res,res)); cover[yy,xx] = 1.
            smooth = gaussian_filter(grid, feather_px)/np.maximum(gaussian_filter(cover, feather_px),1e-6)
            conf = np.minimum(conf, smooth[yy,xx])*(conf > 0)
        if delight == 'prt':
            tv = transfer_vectors(surface, triangles)
            tt_ = (tv[triangles[t]]*b[..., None]).sum(1)
            rgb, light, highlight = estimate_prt(sampled, tt_, conf)
            conf = conf*~highlight
        elif delight == 'sh9prt':
            # SH9 everywhere; the shadow-aware PRT fit only where the surface is occluded (jaw underside, neck, creases),
            # by transfer-vector AO < .7, feathered ~3 mm in UV (PRT used everywhere made blotches: 2026-12 round 2).
            rgb, light, highlight = estimate_sh9(sampled, n, conf, density=(res/1024)**2)
            tv = transfer_vectors(surface, triangles)
            tt_ = (tv[triangles[t]]*b[..., None]).sum(1)
            rgb_p, light_p, _ = estimate_prt(sampled, tt_, conf)
            ao = np.clip(tt_[:, 0]/np.pi, 0, 1)
            if ear_points is not None and len(ear_points):
                ao = np.where(ear_distance(neutral_points, ear_points) < .02, 1., ao)
            wp = np.clip((.7-ao)/.25, 0, 1)
            from scipy.ndimage import gaussian_filter
            grid = np.full((res, res, 3), np.nan); grid[yy, xx] = p
            texel_m = float(np.nanmedian(np.linalg.norm(grid[:, 1:]-grid[:, :-1], axis=-1)))
            sig = max(.003/max(texel_m, 1e-6), 1.)
            img = np.zeros((res, res)); img[yy, xx] = wp; cov_ = np.zeros((res, res)); cov_[yy, xx] = 1
            wp = (gaussian_filter(img, sig)/np.maximum(gaussian_filter(cov_, sig), 1e-6))[yy, xx][:, None]
            rgb = rgb*(1-wp)+rgb_p*wp
            light = dict(light, prt_region=dict(model=light_p.get('model'), texels=int((wp > .5).sum()), feather_texels=sig,
                                                rule='AO < .7 (full at .45), ears excluded'))
            conf = conf*~highlight
        elif delight == 'sh9prior':
            if skin_prior is None:
                raise ValueError("delight='sh9prior' needs skin_prior")
            from .skin_prior import SkinPrior
            if not isinstance(skin_prior, SkinPrior):
                skin_prior = SkinPrior(skin_prior)
            rgb, light, highlight = estimate_sh9_prior(sampled, n, conf, skin_prior, yy, xx, res)
            conf = conf*~highlight
        elif learned:
            rgb = srgb_to_linear(sampled/255.)
            light = dict(model='none', status='view image is estimated skin colour (skin_estimator)', outline_guard_mm=guard_mm)
        elif delight == 'sh9':
            guide_fit = None
            if view.get('flat_gain_path') and _os.environ.get('VHUMAN_GUIDE_SH', 'all') == 'exclude':
                # opt-in: fit the light only on texels the relight guide left (nearly) unlifted
                gmap = np.load(view['flat_gain_path'])
                guide_fit = gmap[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)] < float(_os.environ.get('VHUMAN_GUIDE_SH_GAIN', '1.1'))
            rgb, light, highlight = estimate_sh9(sampled, n, conf, fit_mask=guide_fit, density=(res/1024)**2)
            if guide_fit is not None:
                light = dict(light, guide_fit='SH fitted on texels with guide gain < threshold')
            conf = conf*~highlight          # highlight texels are refilled by completion, not baked
        else:
            rgb, light = estimate(sampled, n, conf)
        if view.get('flat_path'):
            fimg = Image.open(view['flat_path']).convert('RGBA')
            if fimg.size != (w, h):
                fimg = fimg.resize((w, h), Image.LANCZOS)
            fsampled, _ = sample_portrait(np.asarray(fimg), pixels, mask)
            rgb, finfo = flat_residual_lift(rgb, fsampled[:, :3], conf, p, yy, xx, res,
                                            max_gain=float(view.get('flat_max_gain', 2.5)))
            light = dict(light, flat_guide=finfo)
        if hair_texels is None and view.get('hair_masks_path') and view.get('photo_path'):
            from . import facial_hair
            hair_texels = (*facial_hair.from_view(view, pixels), valid*(abs(depth[dy,dx]-z)<.002)*agree)
        calibration=view.get("lighting")
        if view.get('normals_path'):
            from . import detail_normal
            with np.load(view['normals_path']) as zn:
                net_n = zn['normals'].astype(np.float32)
            if net_n.shape[:2] != (h, w):
                raise ValueError('normals dimensions mismatch')
            if detail_mode == 'swap':
                def fold_texels():
                    folds = detail_normal.fold_vertices()
                    return (folds[triangles[t]]*b).sum(1) > .5 if len(folds) == len(neutral) else None
                xy, w, rrep = detail_normal.relief(surface, triangles, triangle_uvs, t, b, yy, xx, res, cam, net_n, conf, keep=lips,
                                                   folds=fold_texels(),
                                                   hidden=(agree < .25) | (valid & (abs(depth[dy,dx]-z) >= .002)))
                detail_views.append((xy, w, rrep))
                # Opt-in: integrate broad photographed slopes into a metric fold height for the shader displacement.
                if _os.environ.get('VHUMAN_FOLD_HEIGHT', '0') == '1' and vi == 0:
                    from ..rig.gnm_model import GNMModel
                    model = GNMModel(); ext = model.group('skin_exterior')
                    if len(vertices) == int(ext.sum()):
                        vtx = lambda name: np.asarray(model.group(name)[ext], bool)
                        at = lambda mask: (mask[triangles[t]]*b).sum(1) > .5
                        protect = detail_normal._on_grid(at(vtx('upper_lip') | vtx('lower_lip') | vtx('nose_region')), yy, xx, res)
                        _, ok = detail_normal.sample(net_n, pixels)
                        conf_g = detail_normal._on_grid(np.where(ok & (z > 0), conf, 0.).astype(np.float32), yy, xx, res)
                        obs_path = _os.path.join(out, 'observations.json')
                        anchors = {}
                        if _os.path.isfile(obs_path):
                            with open(obs_path) as f:
                                anchors = json.load(f)['views'][0].get('anchors', {})
                        chin = float(vertices[np.flatnonzero(vtx('chin_region')), 1].min())
                        fold_h, fold_report = detail_normal.fold_height(xy, conf_g, pixels, p, yy, xx, res, rrep['texel_mm'],
                                                                       anchors=anchors, chin_y=chin, protect=protect)
                        if fold_report['status'] == 'applied':
                            np.save(_os.path.join(out, 'skin_fold_height.npy'), fold_h)
            else:
                detail_views.append(detail_normal.detail(surface, triangles, triangle_uvs, t, b, yy, xx, res, cam, net_n, conf,
                                                         sigma_mm=detail_sigma_mm))
        observations.append(srgb_to_linear(sampled/255.) / (calibration.get("exposure",1) if calibration else 1))
        normals.append(n);directions.append(viewdir);confidences.append(conf)
        albedos.append(rgb)
        if (relight_ref is None and skin_prior is not None and _os.environ.get('VHUMAN_OBS_LF_FIX', '1') == '1'
                and _os.environ.get('VHUMAN_OBS_LF_REF', 'prior') != 'prior'):
            rpath = view.get('relight_path')
            if not rpath and view.get('flat_gain_path'):
                cand = _os.path.join(_os.path.dirname(view['flat_gain_path']), f'relight_{vi}.png')
                rpath = cand if _os.path.isfile(cand) else None
            if rpath and _os.path.isfile(rpath):
                rimg = Image.open(rpath).convert('RGBA')
                if rimg.size != (w, h):
                    rimg = rimg.resize((w, h), Image.LANCZOS)
                rs, rsup = sample_portrait(np.asarray(rimg), pixels, mask)
                rvalid = (conf > .2) & (rsup > .9)
                # same SH delight as the bake, so only albedo differences remain (the relight keeps soft form shading)
                relight_ref = (estimate_sh9(rs, n, conf*(rsup > .9), density=(res/1024)**2)[0], rvalid, _os.path.basename(rpath))
        if view.get('flat_gain_path'):
            _gm = np.load(view['flat_gain_path'])
            guide_gains.append(_gm[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)].astype(float))
            guide_cap = max(guide_cap or 0., float(view.get('flat_max_gain') or _gm.max()))
        else:
            guide_gains.append(np.ones(len(rgb)))
        accum += rgb*conf[:,None]
        weight += conf
        lighting.append(light)
        if _os.environ.get('VHUMAN_BAKE_DEBUG'):
            np.savez(_os.path.join(_os.environ['VHUMAN_BAKE_DEBUG'], f'view{vi}.npz'), yy=yy, xx=xx, sampled=sampled, albedo=rgb,
                     conf=conf, agree=agree, normals=n, points=p, neutral_points=neutral_points, res=res, pixels=pixels)
    gains = None
    if gain_match and len(albedos) > 1:
        gains = [[1., 1., 1.]]
        for vi in range(1, len(albedos)):
            both = (confidences[0] > .3) & (confidences[vi] > .3)
            if both.sum() < 200:
                gains.append([1., 1., 1.]); continue
            g = np.median(albedos[0][both], 0) / np.maximum(np.median(albedos[vi][both], 0), 1e-6)
            g = np.clip(g, .7, 1.4); albedos[vi] = albedos[vi]*g; gains.append(g.tolist())
    fused,weight,fusion=fuse_samples(np.asarray(albedos),np.asarray(confidences))
    if gains is not None or silhouette_guard_px > 0 or feather_px > 0 or min_facing > 0 or magnification_cap > 0:
        fusion = dict(fusion, multiview_cleanup=dict(silhouette_guard_px=float(silhouette_guard_px), feather_px=float(feather_px),
                                                     min_facing=float(min_facing), magnification_cap=float(magnification_cap),
                                                     gain_match=bool(gain_match), view_gains=gains))
    accum=fused*weight[:,None]
    reflectance = dict(status='artist prior',reason='calibrated multi-light observations absent')
    spatial=None
    if len(views)>=3 and all(v.get('lighting') for v in views):
        from .reflectance import fit
        try:
            fitted,roughness,f0,reflectance=fit(np.array(observations),np.array(normals),np.array(directions),
                np.array(confidences),[v['lighting'] for v in views],roughness,f0)
            accum=fitted*weight[:,None]
        except ValueError as exc:
            reflectance=dict(status='artist prior',reason=str(exc))
        if spatial_materials:
            from .emily import fit_regions
            # Fixed atlas quadrants; region fits inherit the held-out light gate.
            regions=(xx>=res//2).astype(int)+2*(yy>=res//2).astype(int)
            local_albedo,local_material,reports=fit_regions(np.asarray(observations),np.asarray(normals),
                np.asarray(directions),np.asarray(confidences),[v['lighting'] for v in views],regions,roughness,f0)
            accepted=np.array([reports[str(int(r))]['status']=='fitted global scalar' for r in regions])
            fused=accum/np.maximum(weight[:,None],1e-9)
            fused[accepted]=local_albedo[accepted];accum=fused*weight[:,None]
            spatial=dict(regions=reports,accepted_samples=int(accepted.sum()),
                         method='four UV regions; supplied calibration, held-out light improvement gate')
    measured = weight > .1
    measured_raw = measured.copy()                                     # before the ear/skin gates (debug dump only)
    ear_report = None
    if skin_prior is not None and ear_points is not None and len(ear_points):
        # Ear band: grazing rim texels carry backdrop/highlight; reject them so the ear fill replaces them.
        ear_dist = ear_distance(neutral_points, ear_points)
        fused_now = accum/np.maximum(weight[:,None],1e-9)
        measured, ear_report = gate_ear_band(ear_dist, fused_now, weight, measured, points=neutral_points, res=res)
        dropped = (weight > .1) & ~measured
        weight = np.where(dropped, 0., weight); accum[dropped] = 0.
    skin_gate_report = shadow_report = None
    if skin_prior is not None and skin_gate:
        before = measured.copy()
        guide = None; skin_gate_masks = {}
        if guide_cap is not None:
            # texel gain of the shadow guide, confidence-weighted over the views (the gate also judges the unguided value)
            cw = np.asarray(confidences)
            guide = dict(gain=(np.asarray(guide_gains)*cw).sum(0)/np.maximum(cw.sum(0), 1e-9), cap=guide_cap)
        # gate_edge looks for the shade of hair and collars on the skin beside them; an estimated skin colour has none (2026-12-23: varas's eye corner)
        measured, skin_gate_report = gate_skin(accum/np.maximum(weight[:,None],1e-9), weight, measured, neutral_points, uv=(yy, xx, res),
                                               foreign=near_foreign if have_foreign else None, guide=guide, masks=skin_gate_masks,
                                               **(dict(edge_m=0.) if learned and 'VHUMAN_EDGE_GATE' not in _os.environ else {}),
                                               protect=lips if lips.any() and _os.environ.get('VHUMAN_LIP_GATE', '1') != '0' else None,
                                               protect_m=float(_os.environ.get('VHUMAN_LIP_GATE_MM', '.5'))*1e-3)
        skin_gate_report = dict(skin_gate_report, other_lip=other_lip_texels)
        dropped = before & ~measured
        weight = np.where(dropped, 0., weight); accum[dropped] = 0.
    if skin_prior is not None and (_os.environ.get('VHUMAN_BEARD_GATE', '0') == '1' or _os.environ.get('VHUMAN_NECK_GATE', '0') == '1'):
        # Facial hair / neck object gates (mh-texsource.md "Facial hair and neck gates", 2026-12-22). Opt-in.
        from .skin_prior import SkinPrior, beard_vertices, neck_vertices, feature_protect_vertices, LIP_GROUPS
        _sp = skin_prior if isinstance(skin_prior, SkinPrior) else SkinPrior(skin_prior)
        _tex = lambda pv: (pv[triangles[t]]*b).sum(1) if len(pv) == len(neutral) else None
        _env = lambda name, default: float(_os.environ.get(name, default))
        before = measured.copy()
        fused_now = accum/np.maximum(weight[:,None],1e-9)
        region = _tex(beard_vertices()) if _os.environ.get('VHUMAN_BEARD_GATE', '0') == '1' else None
        if region is not None:
            measured, beard_report = gate_beard(fused_now, weight, measured, region, yy, xx, res, neutral_points, prior=_sp,
                                                protect=_tex(feature_protect_vertices(LIP_GROUPS)),
                                                hair=skin_gate_masks.get('skin') if skin_gate else None,
                                                fringe_m=_env('VHUMAN_BEARD_FRINGE_MM', 0.)*1e-3,
                                                dark=_env('VHUMAN_BEARD_DARK', .15), hf_ratio=_env('VHUMAN_BEARD_HF', 2.),
                                                max_sat=_env('VHUMAN_BEARD_SAT', .12), grow_m=_env('VHUMAN_BEARD_GROW_MM', 12.)*1e-3,
                                                min_area_m2=_env('VHUMAN_BEARD_MIN_MM2', 100.)*1e-6)
            skin_gate_report = dict(skin_gate_report or {}, beard=beard_report)
        region = _tex(neck_vertices()) if _os.environ.get('VHUMAN_NECK_GATE', '0') == '1' else None
        if region is not None:
            measured, neck_report = gate_neck(fused_now, weight, measured, region, yy, xx, res, neutral_points, prior=_sp,
                                              chroma=_env('VHUMAN_NECK_CHROMA', .35), line=_env('VHUMAN_NECK_LINE', .07),
                                              foreign=near_foreign if have_foreign else None)
            skin_gate_report = dict(skin_gate_report or {}, neck=neck_report)
        dropped = before & ~measured
        weight = np.where(dropped, 0., weight); accum[dropped] = 0.
    if skin_prior is not None and shadow_lift:
        from .skin_prior import SkinPrior
        _sp = skin_prior if isinstance(skin_prior, SkinPrior) else SkinPrior(skin_prior)
        import os
        lifted, shadow_report = lift_shadows(accum/np.maximum(weight[:,None],1e-9), weight, measured, _sp, yy, xx, res, neutral_points,
                                             sigma_m=float(os.environ.get('VHUMAN_SHADOW_SIGMA', '.004')),
                                             threshold=float(os.environ.get('VHUMAN_SHADOW_THRESHOLD', '0')),
                                             max_lift=float(os.environ.get('VHUMAN_SHADOW_MAX_LIFT', '.9')),
                                             robust=int(os.environ.get('VHUMAN_SHADOW_ROBUST', '0')),
                                             robust_scale=float(os.environ.get('VHUMAN_SHADOW_ROBUST_SCALE', '.1')))
        accum = lifted*weight[:,None]
        if _os.environ.get('VHUMAN_BAKE_DEBUG'):
            np.savez(_os.path.join(_os.environ['VHUMAN_BAKE_DEBUG'], 'lift.npz'), lifted=lifted, weight=weight, measured=measured)
    closed = np.zeros(len(measured), bool); mask_clean_report = None
    if skin_prior is not None and _os.environ.get('VHUMAN_FILL_CLEAN', '1') != '0':
        # Observed-mask clean-up (mh-texsource.md "Observed -> fill compositing", 2026-12-21): drop observed islands
        # < 2 mm^2, mark unobserved holes < 3 mm^2 as interior (still filled, but no border transition around them).
        from .skin_prior import clean_observed_mask
        before = measured.copy()
        measured, closed, mask_clean_report = clean_observed_mask(
            neutral_points, measured, normals=neutral_normals, uv=(yy, xx, res),
            majority_sigma=float(_os.environ.get('VHUMAN_FILL_MAJORITY_MM', '1.5'))*1e-3, hole_m2=float(_os.environ.get('VHUMAN_FILL_HOLE_MM2', '3'))*1e-6,
            island_m2=float(_os.environ.get('VHUMAN_FILL_ISLAND_MM2', '2'))*1e-6)
        dropped = before & ~measured
        weight = np.where(dropped, 0., weight); accum[dropped] = 0.
    rim_report = None
    if skin_prior is not None and shadow_lift and float(_os.environ.get('VHUMAN_RIM_LIFT', '.7')) > 0:
        # Rim-local lift (mh-texsource.md "Photographed rim darkening", 2026-12-21, tE0-tE7): after the final observed mask
        # so the rim is the one the completion meets. Default on (VHUMAN_RIM_LIFT=0 off; _BAND, _CHROMA, _THRESHOLD tune).
        from .skin_prior import SkinPrior
        _sp = skin_prior if isinstance(skin_prior, SkinPrior) else SkinPrior(skin_prior)
        fused_now = accum/np.maximum(weight[:,None],1e-9)
        lifted_rim, rim_report = lift_rim(fused_now, weight, measured, _sp, yy, xx, res, neutral_points,
                                          band=float(_os.environ.get('VHUMAN_RIM_BAND', '.015')),
                                          threshold=float(_os.environ.get('VHUMAN_RIM_THRESHOLD', '.02')),
                                          max_lift=float(_os.environ.get('VHUMAN_RIM_LIFT', '.7')),
                                          chroma=float(_os.environ.get('VHUMAN_RIM_CHROMA', '1')),
                                          exclude=(ear_dist < .02) if ear_report is not None else None)
        if _os.environ.get('VHUMAN_BAKE_DEBUG') and 'lift' in rim_report:
            np.savez(_os.path.join(_os.environ['VHUMAN_BAKE_DEBUG'], 'rim.npz'), lift=rim_report['lift'], ids=rim_report['rim_ids'])
        rim_report.pop('lift', None); rim_report.pop('rim_ids', None)
        accum = lifted_rim*weight[:,None]
        shadow_report = dict(shadow_report or {}, rim=rim_report)
    shade_report = tone_before = raw_log_lum = None
    if skin_prior is not None and not learned and _os.environ.get('VHUMAN_SHADE_CHROMA', '1') not in ('', '0') and measured.any():
        # Orange shade blotches (mh-texsource.md "Orange shade blotches", 2026-12-21): photographed shade keeps its warm
        # chroma after the luminance lifts. Default on, VHUMAN_SHADE_CHROMA=0 off (value = strength); deadband .1 keeps the bench level (front/40/90 .0271/.0303/.0301);
        # _START, _FULL, _MAX, _DEADBAND tune).
        from .skin_prior import SkinPrior
        _sp = skin_prior if isinstance(skin_prior, SkinPrior) else SkinPrior(skin_prior)
        cw = np.asarray(confidences); obs_y = np.asarray(observations).mean(-1)/np.maximum(np.asarray(guide_gains), 1e-6)
        raw_log_lum = (np.log(np.maximum(obs_y, 1e-5))*cw).sum(0)/np.maximum(cw.sum(0), 1e-9)
        raw_log_lum = np.where(cw.sum(0) > 1e-6, raw_log_lum, np.nan)
        fused_now = accum/np.maximum(weight[:,None],1e-9)
        tone_before = median_chroma(fused_now, measured)
        shaded, shade_report = shade_chroma(fused_now, weight, measured, _sp, yy, xx, res, neutral_points, raw_log_lum,
                                            start=float(_os.environ.get('VHUMAN_SHADE_CHROMA_START', '.05')),
                                            full=float(_os.environ.get('VHUMAN_SHADE_CHROMA_FULL', '.25')),
                                            strength=float(_os.environ.get('VHUMAN_SHADE_CHROMA', '1')),
                                            max_chroma=float(_os.environ.get('VHUMAN_SHADE_CHROMA_MAX', '.4')),
                                            deadband=float(_os.environ.get('VHUMAN_SHADE_CHROMA_DEADBAND', '.1')),
                                            cool=_os.environ.get('VHUMAN_SHADE_CHROMA_COOL', '0') == '1')
        shade_depth = shade_report.pop('_shade', None)
        accum = shaded*weight[:,None]
        shadow_report = dict(shadow_report or {}, shade_chroma=shade_report)
        if shade_depth is not None and _os.environ.get('VHUMAN_MIRROR_FIX', '1') not in ('', '0'):
            # Half-shaded faces: the mirrored lit side is the reference for the lifted shade (default on, VHUMAN_MIRROR_FIX=0 off, value = strength;
            # _SIGMA, _MAX tune). Lips, brows and eyelids are protected.
            from .skin_prior import feature_protect_vertices, _coarse_blur
            prot = None
            try:
                pv = feature_protect_vertices()
                if len(pv) == len(neutral):
                    prot = (pv[triangles[t]]*b).sum(1)
                    prot = np.clip(2*_coarse_blur(neutral_points, neutral_normals, prot[:, None], np.ones(len(prot)), .004)[0][:, 0], 0, 1)
            except Exception:
                prot = None
            mirrored, mirror_report = mirror_shade_fix(shaded, weight, measured, yy, xx, res, neutral_points, shade_depth,
                                                       sigma_m=float(_os.environ.get('VHUMAN_MIRROR_FIX_SIGMA', '.004')),
                                                       max_shift=float(_os.environ.get('VHUMAN_MIRROR_FIX_MAX', '.5')),
                                                       strength=float(_os.environ.get('VHUMAN_MIRROR_FIX', '1')), protect=prot,
                                                       exclude=(ear_dist < .02) if ear_report is not None else None)
            accum = mirrored*weight[:,None]
            shadow_report = dict(shadow_report, mirror=mirror_report)
    obs_lf_report = None
    if (relight_ref is None and skin_prior is not None and not learned and measured.any() and _os.environ.get('VHUMAN_OBS_LF_FIX', '1') == '1'
            and _os.environ.get('VHUMAN_OBS_LF_REF', 'prior') == 'prior' and res % 8 == 0):
        # Reference = the skin prior's LF fitted to this subject (robust: two passes, texels far from the first fit
        # down-weighted). The PCA LF can follow the subject's hue/brightness layout but not a local blotch, so the
        # blotch is the residual. Default since 2026-12-22 (VHUMAN_OBS_LF_FIX=0 off, VHUMAN_OBS_LF_REF=relight for the old reference).
        from .skin_prior import SkinPrior
        _sp = skin_prior if isinstance(skin_prior, SkinPrior) else SkinPrior(skin_prior)
        if res % _sp.lf_res == 0:
            fused_now = accum/np.maximum(weight[:,None],1e-9)
            li = np.zeros((res, res, 3), np.float32); wi = np.zeros((res, res), np.float32)
            li[yy, xx] = np.log(np.maximum(fused_now, 1e-3)); wi[yy, xx] = np.clip(weight, 0, 1)*measured
            ridge = float(_os.environ.get('VHUMAN_OBS_LF_RIDGE', '4'))
            for _ in range(2):
                co = _sp.fit_coefficients(li, wi, ridge=ridge, hf=False)
                lf = _sp.reconstruct(dict(co, hf=None), res) - _sp.resampled(res)[1]   # LF only (drop the mean HF)
                r = np.abs(li[yy, xx] - lf[yy, xx]).max(1)
                wi[yy, xx] = np.clip(weight, 0, 1)*measured*np.clip(1.5 - r/.15, 0, 1)
            pmask = _sp.resampled(res)[0][yy, xx]
            relight_ref = (np.exp(lf[yy, xx]), pmask & measured, 'skin prior LF fit')
    if relight_ref is not None and measured.any():
        # Photographed LF blotch fix (mh-texsource.md "Photographed LF blotch fix", 2026-12-21): band-pass log ratio of the
        # observed albedo to the delit Qwen relight, soft-thresholded, outside lips/brows/eyelids. Before the completion
        # so the prior fit and the border stages see the corrected skin. Default reference = skin prior LF (the relight reference regressed front albedo).
        from .skin_prior import fix_observed_lf, feature_protect_vertices, _coarse_blur
        prot = None
        try:
            pv = feature_protect_vertices()
            if len(pv) == len(neutral):
                prot = (pv[triangles[t]]*b).sum(1)
                prot = np.clip(2*_coarse_blur(neutral_points, neutral_normals, prot[:, None], np.ones(len(prot)), .004)[0][:, 0], 0, 1)
        except Exception:
            prot = None
        fixed, obs_lf_report = fix_observed_lf(neutral_points, neutral_normals, accum/np.maximum(weight[:,None],1e-9), measured,
                                               relight_ref[0], relight_ref[1], protect=prot,
                                               sigma=float(_os.environ.get('VHUMAN_OBS_LF_SIGMA', '.006')),
                                               trend=float(_os.environ.get('VHUMAN_OBS_LF_TREND', '0')),
                                               tau=float(_os.environ.get('VHUMAN_OBS_LF_TAU', '.03')),
                                               max_corr=float(_os.environ.get('VHUMAN_OBS_LF_MAX', '.3')),
                                               chroma_only=_os.environ.get('VHUMAN_OBS_LF_CHROMA', '0') == '1')
        obs_lf_report = dict(obs_lf_report, reference=relight_ref[2], protect='lips/brows/eyelids' if prot is not None else 'none')
        if obs_lf_report.get('status') == 'applied':
            accum = np.where(measured[:, None], fixed*weight[:, None], accum)
    tone_strength = float(_os.environ.get('VHUMAN_TONE_ANCHOR', '1') or 0)
    if tone_before is not None and tone_strength > 0 and measured.any():
        # The shade-chroma, mirror and LF-blotch fixes all pull toward lit skin, which sheen and a cool key desaturate
        # (s5_south_asian: brown -> mauve). Take the global blue drift back; only local
        # differences stay corrected. Default since 2026-12-22 (value = strength, VHUMAN_TONE_ANCHOR=0 off); no effect on the MH bench.
        toned, tone_report = anchor_tone(accum/np.maximum(weight[:,None],1e-9), measured, tone_before, strength=tone_strength)
        accum = np.where(measured[:, None], toned*weight[:, None], accum)
        shadow_report = dict(shadow_report or {}, tone_anchor=tone_report)
    fine_source = None
    fine_cap, fine_src = (float(_os.environ.get(k, '1.3') or 0) for k in ('VHUMAN_FINE_CAP', 'VHUMAN_FINE_SRC'))
    if raw_log_lum is not None and (fine_cap > 0 or fine_src > 0):
        # Rough shaded skin (mh-texsource.md, 2026-12-22; default on, 0 = off). Values are ratios to the face's smooth lit skin,
        # VHUMAN_FINE_FLOOR an absolute log std floor. VHUMAN_FINE_CAP limits photographed fine contrast; VHUMAN_FINE_SRC keeps
        # rougher skin (stubble) out of the fill detail.
        fused_now = accum/np.maximum(weight[:,None],1e-9)
        hf_, e_, ref_ = fine_contrast(fused_now, weight, measured, yy, xx, res, neutral_points, raw_log_lum)
        floor_ = float(_os.environ.get('VHUMAN_FINE_FLOOR', '.06'))
        if ref_ is not None and fine_src > 0:
            fine_source = e_ <= max(fine_src*ref_, floor_)
        if ref_ is not None and fine_cap > 0:
            from .skin_prior import feature_protect_vertices, _coarse_blur
            pv = feature_protect_vertices(); prot = None
            if len(pv) == len(neutral):
                prot = (pv[triangles[t]]*b).sum(1)
                prot = np.clip(2*_coarse_blur(neutral_points, neutral_normals, prot[:, None], np.ones(len(prot)), .004)[0][:, 0], 0, 1)
            capped, cap_report = cap_fine_contrast(fused_now, hf_, e_, ref_, measured, ratio=fine_cap, floor=floor_, protect=prot)
            accum = np.where(measured[:, None], capped*weight[:, None], accum)
            shadow_report = dict(shadow_report or {}, fine_cap=cap_report)
    if not measured.any():
        raise ValueError('no visible skin texels; check camera and winding')
    color = np.zeros((res,res,3), float)
    from .texture_completion import harmonic_atlas
    if skin_prior is not None:
        # opt-in learned prior (server/vhuman/reconstruction/skin_prior.py): unobserved texels get the prior's prediction
        # fitted to the observed ones, plus the harmonically completed residual; observed texels are unchanged.
        from .skin_prior import SkinPrior, complete_with_prior
        prior = skin_prior if isinstance(skin_prior, SkinPrior) else SkinPrior(skin_prior)
        import os
        rim_kw = {}
        if _os.environ.get('VHUMAN_FILL_RIM_ROBUST', '0') == '1':
            # Gated-hole fill (mh-texsource.md "Gated-hole fill: robust rim", 2026-12-22). Opt-in: the fill of a hole the
            # gates made (moustache, hair strand) takes its boundary from a rim whose LF agrees with the skin 3-9 mm away.
            # _MM (rim width), _NEAR_MM, _FAR_MM, _SIGMA_MM, _TOL (log), _MAD tune. Lips, brows and eyelids keep their rim.
            from .skin_prior import feature_protect_vertices, _coarse_blur
            _env = lambda name, default: float(_os.environ.get(name, default))
            prot = None
            try:
                pv = feature_protect_vertices()
                if len(pv) == len(neutral):
                    prot = (pv[triangles[t]]*b).sum(1)
                    prot = np.clip(2*_coarse_blur(neutral_points, neutral_normals, prot[:, None], np.ones(len(prot)), .004)[0][:, 0], 0, 1)
            except Exception:
                prot = None
            rim_kw = dict(gated=measured_raw & ~measured & ~closed, gated_protect=prot,
                          rim_robust=dict(rim=_env('VHUMAN_FILL_RIM_MM', 3.)*1e-3, near=_env('VHUMAN_FILL_RIM_NEAR_MM', 3.)*1e-3,
                                          far=_env('VHUMAN_FILL_RIM_FAR_MM', 9.)*1e-3, tol=_env('VHUMAN_FILL_RIM_TOL', .05),
                                          n_mad=_env('VHUMAN_FILL_RIM_MAD', 0.), sigma=_env('VHUMAN_FILL_RIM_SIGMA_MM', 1.5)*1e-3))
        completed,completion_confidence,completion_report=complete_with_prior(prior,res,yy,xx,
                                  accum/np.maximum(weight[:,None],1e-9),np.clip(weight,0,1),measured,neutral_points,neutral_normals,
                                  ridge=float(os.environ.get('VHUMAN_SKIN_PRIOR_RIDGE','16')),
                                  hf_detail=float(os.environ.get('VHUMAN_SKIN_PRIOR_HF','1')),
                                  hf_mean_sigma=float(os.environ.get('VHUMAN_SKIN_PRIOR_HF_MEAN_SIGMA','0')),
                                  global_match=float(os.environ.get('VHUMAN_FILL_GLOBAL','1')), **rim_kw)
        rim_gain = completion_report.pop('_rim_gain', None)
        if mask_clean_report is not None:
            completion_report = dict(completion_report, mask_clean=mask_clean_report)
    else:
        completed,completion_confidence,completion_report=harmonic_atlas(neutral_points,neutral_normals,
                                  accum/np.maximum(weight[:,None],1e-9),measured,yy,xx,res)
    stage_prior = completed.copy()                                      # debug dump: completion before ear/shadow fill
    rim_gain = rim_gain if skin_prior is not None else None             # robust_rim gain on the photographed rim (opt-in)
    ear_keep = float(_os.environ.get('VHUMAN_EAR_KEEP', '1'))
    # fill_ear_band brings its own tone and detail, so the later fill steps skip its band; the prior's own ears are fill like any other
    fillable = ~measured if ear_report is None or ear_keep >= 1 else ~measured & (ear_dist > .013)
    if ear_report is not None:
        face = measured & (ear_dist > .02)
        tv = transfer_vectors(neutral, triangles)
        texel_ao = np.clip((tv[triangles[t]]*b[..., None]).sum(1)[:, 0]/np.pi, 0, 1)
        completed, fill_report = fill_ear_band(ear_dist, neutral_points, neutral_normals, completed, measured,
                                               np.log(np.maximum(completed[face], 1e-4)), neutral_points[face], ao=texel_ao, density=(res/1024)**2, keep=ear_keep)
        ear_report = dict(ear_report, fill=fill_report)
        completion_report = dict(completion_report, ear_band=ear_report)
    if shadow_report is not None and os.environ.get('VHUMAN_SHADOW_FILL', '1') != '0':
        completed, fill_lift = lift_shadows(completed, np.clip(weight,0,1), measured, _sp, yy, xx, res, neutral_points,
                                            sigma_m=float(os.environ.get('VHUMAN_SHADOW_SIGMA', '.004')),
                                            threshold=float(os.environ.get('VHUMAN_SHADOW_THRESHOLD', '0')),
                                            max_lift=float(os.environ.get('VHUMAN_SHADOW_MAX_LIFT', '.9')), apply=~measured,
                                            robust=int(os.environ.get('VHUMAN_SHADOW_ROBUST_FILL', '0')),
                                            robust_scale=float(os.environ.get('VHUMAN_SHADOW_ROBUST_SCALE', '.1')))
        shadow_report = dict(shadow_report, fill_pass=fill_lift)
    if skin_prior is not None and float(_os.environ.get('VHUMAN_FILL_MOTTLE', '1')) > 0:
        # The prior's most likely skin varies half as much as real skin does at 1-18 mm; what is missing comes from a real one.
        from .skin_mottle import SkinMottle
        bank = SkinMottle.beside(prior.path)
        if bank is not None:
            completed, mottle_report = bank.add(neutral_points, completed, measured, np.clip(weight, 0, 1), yy, xx, res, target=fillable,
                                                gain=float(_os.environ.get('VHUMAN_FILL_MOTTLE', '1')))
            completion_report = dict(completion_report, mottle=mottle_report)
    from .texture_completion import feather
    stage_prefeather = completed.copy()
    completed,seam_report=feather(neutral_points,neutral_normals,completed,np.clip(weight,0,1))
    stage_feather = completed.copy()
    fill_blend = skin_prior is not None and _os.environ.get('VHUMAN_FILL_BLEND', '1') != '0'
    if skin_prior is not None and _os.environ.get('VHUMAN_FILL_LF', '1') != '0':
        # Border LF match (mh-texsource.md, 2026-12-20): fade the fill's low frequencies to the observed side over 6 mm.
        from .skin_prior import match_border_lf
        completed, lf_report = match_border_lf(neutral_points, neutral_normals, completed, measured, fillable,
                                               band=float(_os.environ.get('VHUMAN_FILL_LF_BAND', '.006')), density=(res/1024)**2,
                                               obs_ref=None if rim_gain is None else completed*rim_gain)
        completion_report = dict(completion_report, border_lf=lf_report)
    stage_lf = completed.copy()
    detail_report = None
    if skin_prior is not None and float(_os.environ.get('VHUMAN_FILL_DETAIL', '1')) > 0:
        # Border detail (mh-texsource.md, 2026-12-20): per-region photographed high-pass on prior-filled texels, after
        # feather (which would blur it).
        from .skin_prior import synthesize_detail
        completed, detail_report = synthesize_detail(neutral_points, neutral_normals, completed, measured, np.clip(weight, 0, 1), fillable,
                                                     gain=float(_os.environ.get('VHUMAN_FILL_DETAIL', '1')), source=fine_source, density=(res/1024)**2)
        completion_report = dict(completion_report, fill_detail=detail_report)
    if skin_prior is not None:
        from . import qwen_complete
        if qwen_complete.enabled():
            # Opt-in render / Qwen inpaint / project-back completion of the fill and a 10 mm photographed border band
            # (mh-texsource.md "Qwen border completion", 2026-12-21); skipped when the torch-free runner is missing.
            excl = (ear_dist < .02) if ear_report is not None else np.zeros(len(completed), bool)
            completed, qc_report = qwen_complete.complete(vertices[0] if vertices.ndim == 3 else vertices, triangles, triangle_uvs,
                                                          t, b, yy, xx, res, completed, measured, closed, excl, cameras[0],
                                                          out/'qwen_complete', **qwen_complete.env_kwargs())
            completion_report = dict(completion_report, qwen_complete=qc_report)
    if fill_blend:
        # Two-sided two-band observed/fill composite (mh-texsource.md "Observed -> fill compositing", 2026-12-21);
        # on top of the fill-side match_border_lf (VHUMAN_FILL_BLEND=0: that alone). After detail so the fill carries HF.
        from .skin_prior import blend_observed_fill
        completed, blend_report = blend_observed_fill(neutral_points, neutral_normals, completed, measured, closed & fillable, fillable,
                                                      lf_sigma=float(_os.environ.get('VHUMAN_FILL_BLEND_SIGMA', '.003')),
                                                      lf_width=float(_os.environ.get('VHUMAN_FILL_BLEND_WIDTH', '.006')),
                                                      obs_ref=None if rim_gain is None else completed*rim_gain)
        completion_report = dict(completion_report, fill_blend=blend_report)
    if skin_tone is None:
        skin_tone = _os.environ.get('VHUMAN_SKIN_TONE', 'auto' if skin_prior is not None else 'none')
    from .skin_tone import apply as apply_tone
    completed, tone_limit = apply_tone(completed, measured, skin_tone)
    if tone_limit is not None:
        completion_report = dict(completion_report, skin_tone=tone_limit)
    color[yy,xx] = completed
    if _os.environ.get('VHUMAN_BAKE_DEBUG'):
        np.savez_compressed(_os.path.join(_os.environ['VHUMAN_BAKE_DEBUG'], 'complete.npz'), yy=yy, xx=xx, res=res,
                            measured=measured, measured_raw=measured_raw, weight=np.clip(weight, 0, 1), completed=completed, closed=closed,
                            stage_prior=stage_prior, stage_prefeather=stage_prefeather, stage_feather=stage_feather, stage_lf=stage_lf,
                            points=neutral_points)
    observed = np.zeros((res,res), bool)
    observed[yy[measured],xx[measured]] = True
    # UV gutter padding only. Covered hidden skin was completed in metric space.
    _, nearest = distance_transform_edt(~covered, return_indices=True)
    color[~covered] = color[nearest[0][~covered],nearest[1][~covered]]
    base = np.uint8(np.clip(linear_to_srgb(color)*255+.5,0,255))
    orm = np.tile(np.array([255,round(roughness*255),0],np.uint8),(res,res,1))
    normal = np.tile(np.array([128,128,255],np.uint8),(res,res,1))
    normal_report = dict(status='flat')
    ref_xy = None             # prior detail (+ pores): the normal written when nothing photographed adds detail
    if normal_prior is not None:
        from .normal_prior import NormalPrior, DETAIL_GAIN
        np_ = normal_prior if isinstance(normal_prior, NormalPrior) else NormalPrior(normal_prior)
        if normal_prior_gain is None:
            normal_prior_gain = DETAIL_GAIN if normal_prior_map == 'detail_xy' else 1.
        ref_xy = np_.xy(res, normal_prior_map, normal_prior_gain)
        normal_report = dict(status='prior', path=str(np_.path), map=normal_prior_map, gain=float(normal_prior_gain),
                             convention=np_.convention)
    if normal_pores is not None and normal_pores_gain:
        from .normal_prior import PoreLayer
        pl = normal_pores if isinstance(normal_pores, PoreLayer) else PoreLayer(normal_pores)
        ref_xy = (ref_xy if ref_xy is not None else 0.)+pl.xy(res, normal_pores_gain)
        normal_report = dict(normal_report, pores=dict(path=str(pl.path), gain=float(normal_pores_gain), band_texels=pl.band,
                                                       exemplars=pl.n, status='synthetic MetaHuman pores, not measured'))
    if ref_xy is not None:
        from .normal_prior import to_normal, encode as encode_normal
        normal = encode_normal(to_normal(ref_xy))
    if detail_views:
        from . import detail_normal
        prior_xy = ref_xy if ref_xy is not None else np.zeros((res, res, 2))
        gate = np.zeros((res, res), np.float32); gate[yy, xx] = measured | closed | lips if detail_mode == 'swap' else measured
        num = sum(d[0]*d[1][..., None] for d in detail_views); den = sum(d[1] for d in detail_views)
        dxy = num/np.maximum(den, 1e-6)[..., None]; dw = np.clip(den, 0, 1)*gate
        if detail_mode == 'swap':
            n3 = detail_normal.swap(prior_xy, dxy, dw, detail_views[0][2]['texel_mm'], gain=detail_normal_gain, band_mm=float(_os.environ.get('VHUMAN_RELIEF_BAND', '8')))
        else:
            n3 = detail_normal.combine(prior_xy, dxy, dw, gain=detail_normal_gain, mode=detail_mode)
        n3[~covered] = n3[nearest[0][~covered], nearest[1][~covered]]
        normal = np.uint8(np.clip(np.rint((n3*.5+.5)*255), 0, 255))
        normal_report = dict(normal_report, detail=dict(source=('skin_estimator' if learned else 'Sapiens normal 1B (CC BY-NC 4.0)')+' portrait normals'+('' if detail_mode == 'swap' else ', high-passed'),
                             gain=float(detail_normal_gain), mode=detail_mode, **({} if detail_mode == 'swap' else dict(sigma_mm=float(detail_sigma_mm))), views=[d[2] for d in detail_views],
                             texels=int((dw > .5).sum()), **({'fold_height': fold_report} if fold_report else {})))
    spec = np.full((res,res),round(f0/.04*255),np.uint8)
    cavity_report = None
    if skin_prior is not None:
        from .skin_prior import SkinPrior
        sp = skin_prior if isinstance(skin_prior, SkinPrior) else SkinPrior(skin_prior)
        if sp.cavity_mean is not None and (sp.res % res == 0 or res % sp.res == 0):
            cav_img, cavity_report = predict_cavity(sp, normal, covered, res,
                                                   prior_xy=ref_xy)
    if spatial is not None:
        orm[yy,xx,1]=np.uint8(np.clip(local_material[:,0],0,1)*255+.5)
        spec[yy,xx]=np.uint8(np.clip(local_material[:,1]/.04,0,1)*255+.5)
        orm[~covered]=orm[nearest[0][~covered],nearest[1][~covered]]
        spec[~covered]=spec[nearest[0][~covered],nearest[1][~covered]]
    confidence = np.zeros((res,res),np.uint8)
    confidence[yy,xx] = np.uint8(np.clip(weight,0,1)*255)
    front_report = None
    if protect_front:
        # Bake the same final geometry from the anchor alone. Restore its source
        # texels AFTER fusion, completion and seam cleanup, byte for byte.
        import shutil
        front_dir = out/'.front-material'
        try:
            front_report = bake_portrait(vertices[:1] if vertices.ndim == 3 else vertices,
                triangles, triangle_uvs, views[:1], cameras[:1], front_dir, res=res,
                roughness=roughness, f0=f0, silhouette_guard_px=silhouette_guard_px, feather_px=feather_px, background_reject=background_reject)
            with Image.open(front_dir/'skin_coverage.png') as image:
                front_mask = np.asarray(image)>0
            with Image.open(front_dir/'skin_basecolor.png') as image:
                front_color = np.asarray(image)
            with Image.open(front_dir/'skin_confidence.png') as image:
                front_confidence = np.asarray(image)
            generated = observed & ~front_mask
            if front_blend:
                a = np.clip((front_confidence.astype(float)/255-.2)/.3, 0, 1)[..., None]*front_mask[..., None]
                base = np.uint8(np.clip(front_color*a + base*(1-a) + .5, 0, 255))
            else:
                base[front_mask] = front_color[front_mask]
            observed = front_mask
            confidence[:] = front_confidence
            Image.fromarray(np.uint8(generated)*255).save(out/'skin_generated_support.png')
            Image.fromarray(np.uint8(front_mask)*255).save(out/'skin_front_protected.png')
            front_report = dict(policy='front protected; side views fill unseen skin only' + ('; cross-fade over front confidence .2-.5' if front_blend else ''),
                                protected_texels=int(front_mask.sum()), generated_texels=int(generated.sum()),
                                front_preserved=True, evidence='synthetic generated images, not captured scan data')
        finally:
            shutil.rmtree(front_dir, ignore_errors=True)
    completion_map=np.zeros((res,res),np.uint8)
    completion_map[yy,xx]=np.uint8(completion_confidence*255+.5)
    region_report = None
    if region_materials and spatial is None:
        from .skin_templates import vertex_templates
        vr, vs = vertex_templates()
        if len(vr) != len(neutral):
            raise ValueError('region_materials needs the GNM skin_exterior topology')
        r_t = (vr[triangles[t]]*b).sum(1); s_t = (vs[triangles[t]]*b).sum(1)
        cav_t = cav_img[yy, xx] if cavity_report is not None else np.zeros(len(yy))
        r_t = np.clip(r_t*(1+.6*cav_t), .08, 1.); f0_t = np.clip(f0*s_t*(1-.7*cav_t)/.5, .005, .04)
        orm[yy, xx, 1] = np.uint8(r_t*255+.5); spec[yy, xx] = np.uint8(f0_t/.04*255+.5)
        orm[~covered] = orm[nearest[0][~covered], nearest[1][~covered]]
        spec[~covered] = spec[nearest[0][~covered], nearest[1][~covered]]
        region_report = dict(status='artist prior', source='skin_templates.REGION_TEMPLATE per GNM region',
                             modulation='cavity' if cavity_report is not None else 'none',
                             roughness_range=[float(r_t.min()), float(r_t.max())], f0_range=[float(f0_t.min()), float(f0_t.max())])
    extra_maps = [('cavity', np.uint8(np.clip(cav_img, 0, 1)*255+.5))] if cavity_report is not None else []
    for name, data in [*extra_maps, ('completion_confidence',completion_map),('basecolor',base),('orm',orm),('normal',normal),('specular',spec),
                       ('coverage',observed.astype(np.uint8)*255),('confidence',confidence)]:
        Image.fromarray(data).save(out/f'skin_{name}.png')
    manifest = dict(format='vhuman.skin_material.v1', units='metres',
                    maps={k:f'skin_{k}.png' for k in ['basecolor','orm','normal','specular','coverage','confidence','completion_confidence']},
                    semantics=dict(basecolor='sRGB albedo estimate',orm='linear R=AO G=roughness B=metallic',
                                   normal='linear tangent-space +Y',specular='linear scalar intensity; exporter packs glTF alpha, F0=.04*A',
                                   coverage='observed only, not completed',confidence='visible fit confidence',
                                   completion_confidence='bounded completion proximity heuristic; not measured certainty'),
                    lighting=lighting, fusion=fusion, reflectance=reflectance,spatial_reflectance=spatial,roughness=dict(value=roughness,status=reflectance['status']),
                    f0=dict(value=f0,status=reflectance['status']), sss=dict(enabled=False,radii_m=[.0012,.0006,.0003],
                    status='authored profile, not measured anatomy'),
                    normal=normal_report, cavity=cavity_report, region_materials=region_report,
                    skin_gate=skin_gate_report, shadow_lift=shadow_report, observed_lf_fix=obs_lf_report,
                    observed_texels=int(observed.sum()),covered_texels=int(covered.sum()),
                    completion=completion_report,seam_cleanup=seam_report,
                    synthetic_inputs=front_report,
                    limitations=['single-view lighting/albedo ambiguity','bounded low-detail completion; no hidden detail recovery',
                                 'pores/wrinkles are separate authored detail; no material predictor'])
    if hair_texels is not None:
        from . import facial_hair
        lids = facial_hair.off_lids(); at = lambda v: (v[triangles[t]]*b).sum(1); gnm = len(lids) == len(neutral)
        layer, hair_report = facial_hair.bake_layer(hair_texels, yy, xx, res, covered, at(lids) if gnm else None, *(tuple(at(v) for v in part()) if gnm else None for part in (facial_hair.jaw_line, facial_hair.brow_area)))
        Image.fromarray(layer).save(out/facial_hair.NAME); manifest['maps']['facial_hair'] = facial_hair.NAME; manifest['facial_hair'] = hair_report
        manifest['semantics']['facial_hair'] = 'sRGB hair colour, straight alpha, over basecolor (which is hair-free)'
    if protect_front:
        manifest['maps'].update(generated_support='skin_generated_support.png', front_protected='skin_front_protected.png')
        manifest['semantics']['coverage'] = 'anchor image support only; generated side support has its own map'
    (out/'skin_material.json').write_text(json.dumps(manifest,indent=2))
    write_preview(out)
    return manifest
