import os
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


def estimate_sh9(rgb, normals, confidence, *, highlight_reject=True):
    """Second-order, per-channel log-irradiance fit (9 SH terms per channel, ridge on the non-constant
    terms) with optional specular-highlight rejection. Same gauge as ``estimate``: the median visible
    irradiance of each channel is 1, so only spatial shading is removed, not the overall colour."""
    lin = srgb_to_linear(np.asarray(rgb)/255.)
    n = np.asarray(normals, float)
    keep = (confidence > .5) & (lin.mean(-1) > .025) & (lin.max(-1) < .9)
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
        ridge = np.diag([1e-6, 20, 20, 20, 60, 60, 60, 60, 60])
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


def ear_distance(points, ear_points):
    from scipy.spatial import cKDTree
    return cKDTree(np.asarray(ear_points, float)).query(np.asarray(points, float))[0]


def gate_ear_band(distance, fused, weight, measured, *, band=None, ring=.04, min_weight=.35, sat_ratio=.6, max_de=15.,
                  points=None, island_radius=.015, island_k=32, island_frac=.6):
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
            _, j = cKDTree(points).query(points[near], k=island_k)
            frac = out[j].mean(1)
            drop = near[frac < island_frac]; out[drop] = False; islands = len(drop)
    return out, dict(band_m=band, band_texels=int(in_band.sum()), band_measured=int(cand.sum()), rejected=int(bad.sum()), islands_removed=islands,
                     face_saturation=sat_face, ring_tone_lab=tone.tolist())


def fill_ear_band(distance, points, normals, completed, measured, source_log=None, source_points=None, *,
                  band=None, fade=.003, source_max=.02, k=48, detail=.5, structure=None, ao=None, ao_gamma=None,
                  lum_clip=.25, chroma_clip=.05):
    """Replace unmeasured ear-band texels by a smooth tone from reliable skin around the ear (texels
    ``band``..``source_max`` m away, measured or prior-filled), plus bounded high-pass detail from photographed
    face skin; cross-fade over ``fade`` m. Measured texels are unchanged."""
    from scipy.spatial import cKDTree
    from .ear_texture import exemplar_residual
    band = float(os.environ.get('VHUMAN_EAR_BAND', '.010')) if band is None else band
    source_max = max(source_max, band+.014)
    target = (distance < band+fade) & ~measured
    source = (distance >= band) & (distance < source_max)
    if not target.any() or source.sum() < 64:
        return completed, dict(filled=0)
    log = np.log(np.maximum(completed, 1e-4))
    d, j = cKDTree(points[source]).query(points[target], k=min(k, int(source.sum())))
    w = 1/np.maximum(d, 1e-3)**2
    tone = (log[source][j]*w[..., None]).sum(1)/w.sum(1, keepdims=True)
    structure = float(os.environ.get('VHUMAN_EAR_STRUCTURE', '1')) if structure is None else structure
    ao_gamma = float(os.environ.get('VHUMAN_EAR_AO', '.35')) if ao_gamma is None else ao_gamma
    if structure:
        # Keep the completion's own relative pattern (lighter concha, darker rim) but clamp it: luminance to
        # +-lum_clip, chroma to +-chroma_clip in log space, so grey/backdrop chroma cannot come back.
        dt, jt = cKDTree(points[target]).query(points[target], k=min(32, int(target.sum())))
        wt = np.exp(-(dt/.004)**2)
        local = (log[target][jt]*wt[..., None]).sum(1)/wt.sum(1, keepdims=True)
        rel = log[target]-local
        lum = np.clip(rel.mean(1, keepdims=True), -lum_clip, lum_clip)
        chroma = np.clip(rel-rel.mean(1, keepdims=True), -chroma_clip, chroma_clip)
        tone = tone + structure*(lum+chroma)
    if ao is not None and ao_gamma:
        tone = tone + ao_gamma*np.log(np.clip(ao[target], .2, 1.))[:, None]
    detail = float(os.environ.get('VHUMAN_EAR_DETAIL', detail))
    if detail and source_log is not None and len(source_points) >= 256:
        tone = tone + detail*exemplar_residual(points[target], normals[target], source_points, source_log)
    t = np.clip((band+fade-distance[target])/fade, 0, 1); t = t*t*(3-2*t)
    out = completed.copy()
    out[target] = np.exp(t[:, None]*tone+(1-t[:, None])*log[target])
    out[measured] = completed[measured]
    return np.clip(out, 0, 1), dict(filled=int(target.sum()), source_texels=int(source.sum()), detail=detail,
                                    structure=structure, ao_gamma=ao_gamma if ao is not None else 0.)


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
    distance,local = tree.query(points[missing],k=min(8,len(visible)))
    distance,local = distance.reshape(len(missing),-1),local.reshape(len(missing),-1)
    ids = visible[local]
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


def bake_portrait(vertices, triangles, triangle_uvs, views, cameras, out, res=512, roughness=.55, f0=.028, spatial_materials=False,
                  protect_front=False, silhouette_guard_px=0., feather_px=0., gain_match=False, front_blend=False, background_reject=False,
                  min_facing=0., magnification_cap=0., skin_prior=None, delight='sh1', ear_points=None):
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
      The guard and feathering also apply to the front-only bake that protect_front restores; min_facing and the magnification cap do not
      (the protected front texels are the photograph itself)."""
    if not .08<=roughness<=1. or not .005<=f0<=.04:
        raise ValueError("roughness must be .08..1; F0 .005...04")
    from scipy.ndimage import distance_transform_edt
    out.mkdir(parents=True, exist_ok=True)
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
        elif delight == 'sh9':
            rgb, light, highlight = estimate_sh9(sampled, n, conf)
            conf = conf*~highlight          # highlight texels are refilled by completion, not baked
        else:
            rgb, light = estimate(sampled, n, conf)
        calibration=view.get("lighting")
        observations.append(srgb_to_linear(sampled/255.) / (calibration.get("exposure",1) if calibration else 1))
        normals.append(n);directions.append(viewdir);confidences.append(conf)
        albedos.append(rgb)
        accum += rgb*conf[:,None]
        weight += conf
        lighting.append(light)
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
    ear_report = None
    if skin_prior is not None and ear_points is not None and len(ear_points):
        # Ear band: grazing rim texels carry backdrop/highlight; reject them so the ear fill replaces them.
        ear_dist = ear_distance(neutral_points, ear_points)
        fused_now = accum/np.maximum(weight[:,None],1e-9)
        measured, ear_report = gate_ear_band(ear_dist, fused_now, weight, measured, points=neutral_points)
        dropped = (weight > .1) & ~measured
        weight = np.where(dropped, 0., weight); accum[dropped] = 0.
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
        completed,completion_confidence,completion_report=complete_with_prior(prior,res,yy,xx,
                                  accum/np.maximum(weight[:,None],1e-9),np.clip(weight,0,1),measured,neutral_points,neutral_normals,
                                  ridge=float(os.environ.get('VHUMAN_SKIN_PRIOR_RIDGE','16')),
                                  hf_detail=float(os.environ.get('VHUMAN_SKIN_PRIOR_HF','1')),
                                  hf_mean_sigma=float(os.environ.get('VHUMAN_SKIN_PRIOR_HF_MEAN_SIGMA','0')))
    else:
        completed,completion_confidence,completion_report=harmonic_atlas(neutral_points,neutral_normals,
                                  accum/np.maximum(weight[:,None],1e-9),measured,yy,xx,res)
    if ear_report is not None:
        face = measured & (ear_dist > .02)
        tv = transfer_vectors(neutral, triangles)
        texel_ao = np.clip((tv[triangles[t]]*b[..., None]).sum(1)[:, 0]/np.pi, 0, 1)
        completed, fill_report = fill_ear_band(ear_dist, neutral_points, neutral_normals, completed, measured,
                                               np.log(np.maximum(completed[face], 1e-4)), neutral_points[face], ao=texel_ao)
        ear_report = dict(ear_report, fill=fill_report)
        completion_report = dict(completion_report, ear_band=ear_report)
    from .texture_completion import feather
    completed,seam_report=feather(neutral_points,neutral_normals,completed,np.clip(weight,0,1))
    color[yy,xx] = completed
    observed = np.zeros((res,res), bool)
    observed[yy[measured],xx[measured]] = True
    # UV gutter padding only. Covered hidden skin was completed in metric space.
    _, nearest = distance_transform_edt(~covered, return_indices=True)
    color[~covered] = color[nearest[0][~covered],nearest[1][~covered]]
    base = np.uint8(np.clip(linear_to_srgb(color)*255+.5,0,255))
    orm = np.tile(np.array([255,round(roughness*255),0],np.uint8),(res,res,1))
    normal = np.tile(np.array([128,128,255],np.uint8),(res,res,1))
    spec = np.full((res,res),round(f0/.04*255),np.uint8)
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
    for name, data in [('completion_confidence',completion_map),('basecolor',base),('orm',orm),('normal',normal),('specular',spec),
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
                    observed_texels=int(observed.sum()),covered_texels=int(covered.sum()),
                    completion=completion_report,seam_cleanup=seam_report,
                    synthetic_inputs=front_report,
                    limitations=['single-view lighting/albedo ambiguity','bounded low-detail completion; no hidden detail recovery',
                                 'pores/wrinkles are separate authored detail; no material predictor'])
    if protect_front:
        manifest['maps'].update(generated_support='skin_generated_support.png', front_protected='skin_front_protected.png')
        manifest['semantics']['coverage'] = 'anchor image support only; generated side support has its own map'
    (out/'skin_material.json').write_text(json.dumps(manifest,indent=2))
    return manifest
