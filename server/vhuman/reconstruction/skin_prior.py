"""Statistical skin-texture prior in GNM UV space (mean + PCA), learned outside the repository, loaded on demand.

File format (`skin_prior_v1.npz`, written by server/vhuman/metahuman/skin_prior_fit.py):
  res            int: atlas resolution the prior was fitted at
  mask           (res,res) bool: texels covered by the prior (skin exterior with MetaHuman support)
  lf_res         int: low-frequency grid (e.g. 256)
  lf_mean        (lf_res,lf_res,3) float32 log-linear-RGB mean
  lf_basis       (K_lf, lf_res*lf_res*3) float16 orthonormal rows
  lf_sigma       (K_lf,) float32 per-mode std of the training coefficients
  hf_mean        (res,res,3) float16 log residual mean (albedo - up(LF))
  hf_basis       (K_hf, res*res*3) float16
  hf_sigma       (K_hf,)
  hf_std         (res,res) float16 per-texel std of the HF residual (for confidence)
  normal_mean    (res,res,2) float16 tangent-space xy of the mean normal
  cavity_mean    (res,res) float16
  sha256 of the file is checked against the value given by the caller (candidate manifests pin it).

The prior is never enabled by default; callers pass an explicit path (`--skin-prior`).
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class SkinPrior:
    def __init__(self, path, expected_sha256=None):
        self.path = Path(path)
        self.sha256 = file_sha256(self.path)
        if expected_sha256 and expected_sha256 != self.sha256:
            raise ValueError('skin prior hash mismatch')
        self._gaps = {}
        z = np.load(self.path)
        self.res = int(z['res']); self.lf_res = int(z['lf_res'])
        self.mask = z['mask'].astype(bool)
        self.lf_mean = z['lf_mean'].astype(np.float32)
        self.lf_basis = z['lf_basis'].astype(np.float32)
        self.lf_sigma = z['lf_sigma'].astype(np.float32)
        self.hf_mean = z['hf_mean'].astype(np.float32)
        self.hf_basis = z['hf_basis'].astype(np.float32) if 'hf_basis' in z.files and z['hf_basis'].size else None
        self.hf_sigma = z['hf_sigma'].astype(np.float32) if self.hf_basis is not None else None
        self.hf_std = z['hf_std'].astype(np.float32) if 'hf_std' in z.files else None
        self.normal_mean = z['normal_mean'].astype(np.float32) if 'normal_mean' in z.files else None
        self.cavity_mean = z['cavity_mean'].astype(np.float32) if 'cavity_mean' in z.files else None
        if self.cavity_mean is not None:
            self.cavity_mean = self.close_gaps(self.cavity_mean, self.res)
        self.mask &= self.follows_tone(); self._gaps = {}
        report = self.path.with_name(self.path.stem + '.report.json')
        self.report = json.loads(report.read_text()) if report.is_file() else {}

    # ---- resampling helpers -------------------------------------------------------------------------------------
    @staticmethod
    def downsample(img, res):
        """Box-average (H,W,C) or (H,W) to res x res (H, W divisible by res)."""
        h = img.shape[0]; f = h // res
        if f * res != h:
            raise ValueError('resolution must divide')
        if img.ndim == 2:
            return img.reshape(res, f, res, f).mean((1, 3))
        return img.reshape(res, f, res, f, img.shape[-1]).mean((1, 3))

    @staticmethod
    def upsample(img, res):
        """Bilinear-free nearest+smooth upsample: repeat then box blur of the factor (cheap, separable)."""
        f = res // img.shape[0]
        if f == 1:
            return img
        up = np.repeat(np.repeat(img, f, 0), f, 1)
        k = np.ones(f, np.float32) / f
        for axis in (0, 1):
            up = np.apply_along_axis(lambda m: np.convolve(m, k, mode='same'), axis, up)
        return up.astype(np.float32)

    def resampled(self, res):
        """Mask, HF mean, normal and cavity means at another atlas resolution (nearest/box)."""
        if res == self.res:
            return self.mask, self.hf_mean, self.normal_mean, self.cavity_mean
        from PIL import Image
        def rs(a, mode):
            if a is None:
                return None
            if a.ndim == 2:
                return np.asarray(Image.fromarray(a.astype(np.float32), 'F').resize((res, res), mode), np.float32)
            return np.stack([rs(a[..., c], mode) for c in range(a.shape[-1])], -1)
        mask = rs(self.mask.astype(np.float32), Image.BILINEAR) > .5
        return mask, rs(self.hf_mean, Image.BILINEAR), rs(self.normal_mean, Image.BILINEAR), rs(self.cavity_mean, Image.BILINEAR)

    def follows_tone(self):
        """Texels whose low-frequency tone comes only from grid cells with data. A cell without data stores a constant, and
        upsampling mixes it into the texels beside it: those keep the average person's tone, dark dots in the ear folds of
        light skin and light ones on dark skin (2026-12-23; 5 dE from the truth, 2 once they count as gaps)."""
        n, f = self.lf_res, self.res//self.lf_res
        cell = self.mask.reshape(n, f, n, f).any((1, 3)).astype(np.float32)[..., None]
        return (self.upsample(cell, self.res)/np.maximum(self.upsample(np.ones_like(cell), self.res), 1e-6))[..., 0] > .999

    # ---- fitting --------------------------------------------------------------------------------------------------
    def fit_coefficients(self, log_rgb, weight, *, ridge=1.0, hf=True):
        """Weighted least squares of the prior to observed texels.

        log_rgb: (res,res,3) log linear RGB (any res divisible by lf_res; HF fitted only when res == self.res)
        weight:  (res,res) in [0,1] observation confidence (0 = unobserved)
        Returns dict(lf=(K_lf,), hf=(K_hf,) or None, res).
        """
        res = log_rgb.shape[0]
        mask, hf_mean, _, _ = self.resampled(res)
        w = np.asarray(weight, np.float32) * mask
        # LF: box-downsample the weighted observation
        f = res // self.lf_res
        wl = w.reshape(self.lf_res, f, self.lf_res, f).mean((1, 3))
        xl = (log_rgb * w[..., None]).reshape(self.lf_res, f, self.lf_res, f, 3).sum((1, 3)) / np.maximum(wl[..., None] * f * f, 1e-6)
        wl = wl.reshape(-1)
        d = (xl - self.lf_mean).reshape(-1, 3)
        lf = self._wls(self.lf_basis, self.lf_sigma, d, wl, ridge)
        out = dict(lf=lf, hf=None, res=res)
        if hf and self.hf_basis is not None and res == self.res:
            recon_lf = (self.lf_mean.reshape(-1, 3) + (lf @ self.lf_basis).reshape(-1, 3)).reshape(self.lf_res, self.lf_res, 3)
            resid = log_rgb - self.upsample(recon_lf, res) - hf_mean
            out['hf'] = self._wls(self.hf_basis, self.hf_sigma, resid.reshape(-1, 3), w.reshape(-1), ridge)
        return out

    @staticmethod
    def _wls(basis, sigma, d, w, ridge):
        """min_c sum_i w_i |d_i - (c B)_i|^2 + ridge * sum_k (c_k/sigma_k)^2 ; basis rows are flattened (texel*3)."""
        K = basis.shape[0]
        w3 = np.repeat(w, 3).astype(np.float32)
        bw = basis * w3[None]                               # (K, D)
        a = bw @ basis.T + np.diag(ridge / np.maximum(sigma, 1e-6) ** 2)
        b = bw @ d.reshape(-1)
        return np.linalg.solve(a, b).astype(np.float32)

    def reconstruct(self, coeffs, res=None, hf_mean_sigma=0.):
        """Log linear RGB (res,res,3) of the prior at the given coefficients (LF everywhere, HF where available)."""
        res = res or coeffs['res']
        lf = (self.lf_mean.reshape(-1, 3) + (coeffs['lf'] @ self.lf_basis).reshape(-1, 3)).reshape(self.lf_res, self.lf_res, 3)
        img = self.upsample(lf, res)
        _, hf_mean, _, _ = self.resampled(res)
        if hf_mean_sigma:                                               # blur the mean residual: keeps pore-scale tone, drops fixed moles
            from scipy.ndimage import gaussian_filter
            hf_mean = np.stack([gaussian_filter(hf_mean[..., c], hf_mean_sigma) for c in range(3)], -1)
        img = img + hf_mean
        if coeffs.get('hf') is not None and res == self.res:
            img = img + (coeffs['hf'] @ self.hf_basis).reshape(res, res, 3)
        return self.close_gaps(img.astype(np.float32), res)

    def close_gaps(self, img, res):
        """Texels without prior data (the line between the lips, parts of the ears) take the nearest texel that has some.
        Their stored log value is 0, which is white: it was painted as a bright bar into every mouth (2026-12-22). The cavity
        map had the same hole."""
        if res not in self._gaps:
            from scipy.ndimage import distance_transform_edt
            mask = self.resampled(res)[0]
            gap = np.nonzero(~mask)
            near = distance_transform_edt(~mask, return_distances=False, return_indices=True) if mask.any() else None
            self._gaps[res] = (gap, tuple(n[gap] for n in near) if near is not None else gap)
        gap, near = self._gaps[res]
        img[gap] = img[near]
        return img

    def coefficient_norms(self, coeffs):
        out = dict(lf=float(np.sqrt(np.mean((coeffs['lf'] / np.maximum(self.lf_sigma, 1e-6)) ** 2))))
        if coeffs.get('hf') is not None:
            out['hf'] = float(np.sqrt(np.mean((coeffs['hf'] / np.maximum(self.hf_sigma, 1e-6)) ** 2)))
        return out


def gram(xc, device=None, chunk=1 << 20):
    """X X^T in float64. ``device`` ('cuda' under ROCm) streams column chunks through the GPU;
    peak device memory is about N*chunk*4*2 bytes plus the N x N result."""
    if not device or device == 'cpu':
        return xc @ xc.T
    import torch
    n, d = xc.shape
    g = torch.zeros((n, n), dtype=torch.float64, device=device)
    for lo in range(0, d, chunk):
        block = torch.as_tensor(np.ascontiguousarray(xc[:, lo:lo+chunk]), device=device)
        g += (block @ block.T).double()
    return g.cpu().numpy()


def pca_small_n(matrix, rank, device=None):
    """Centred PCA for N << D via the N x N Gram matrix (no D x D covariance, no native GEMM needed).

    Returns mean (D,), basis (rank, D) orthonormal rows, sigma (rank,) std of the training coefficients, explained (rank,).
    """
    x = np.asarray(matrix, np.float32)
    mean = x.mean(0)
    xc = x - mean
    g = gram(xc, device)                                     # (N,N)
    evals, evecs = np.linalg.eigh(g.astype(np.float64))
    order = np.argsort(evals)[::-1][:rank]
    evals, evecs = np.maximum(evals[order], 1e-12), evecs[:, order]
    basis = (xc.T @ evecs) / np.sqrt(evals)[None]            # (D, rank), unit columns
    coeffs = xc @ basis                                      # (N, rank)
    sigma = coeffs.std(0) + 1e-6
    explained = evals / max(float(np.trace(g)), 1e-12)
    return mean, np.ascontiguousarray(basis.T, np.float32), sigma.astype(np.float32), explained.astype(np.float32)


def robust_rim(points, values, measured, hole, *, weight=None, protect=None, normals=None, rim=.003, near=.003, far=.009,
               sigma=.0015, tol=.05, n_mad=0., min_weight=.5, min_ref=16, k=128, voxel=.0015, seed=0):
    """Trusted boundary values for the fill of a gated hole (2026-12-22, mh-texsource.md "Gated-hole fill: robust rim").

    A gate (gate_skin, gate_beard, ...) drops the core of a moustache / hair strand / shadow; the photographed texels
    left around the hole still carry its fringe, and the fill (harmonic residual, match_border_lf,
    blend_observed_fill) extends that fringe colour over the whole hole. `values` (N,C) is a log-space signal that is
    flat on clean skin (log photo - log fitted prior); lf = its surface Gaussian (`sigma`) over the measured texels
    (sigma 0: the texel values). For every measured texel within `rim` of a `hole` texel:
      ref, mad = per-channel median / MAD of lf over the reliable measured texels (weight >= min_weight) that are at
                 least `near` from any hole texel and within `far` of this texel (k nearest of a `voxel`-thinned set);
      u = max_c |lf - ref| / max(tol, n_mad*1.4826*mad);   value' = value - clip(u - 1, 0, 1)*(lf - ref)
    i.e. a rim whose low frequencies agree with the surrounding skin within the tolerance is returned unchanged (a
    clean rim is a no-op), a rim further than twice the tolerance gets the surrounding skin's LF and keeps its own
    detail. `protect` (N,) in [0,1] (lips, brows, eyelids) scales the correction down: a hole inside a feature keeps
    the feature's colour. The result is only meant as the fill's boundary condition: the photographed texels
    themselves are not to be replaced by it.
    Returns (values', report)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, float); values = np.asarray(values, float)
    measured = np.asarray(measured, bool); hole = np.asarray(hole, bool) & ~measured
    out = values.copy()
    if not hole.any() or measured.sum() < min_ref:
        return out, dict(status='skipped', reason='no hole', hole_texels=int(hole.sum()))
    mid = np.flatnonzero(measured)
    dist, _ = cKDTree(points[hole]).query(points[mid], distance_upper_bound=near)
    rim_ids = mid[dist < rim]
    clean = mid[~(dist < near)]
    if weight is not None:
        clean = clean[np.asarray(weight, float)[clean] >= min_weight]
    if not len(rim_ids) or len(clean) < min_ref:
        return out, dict(status='skipped', reason='no rim or no clean skin', hole_texels=int(hole.sum()), rim_texels=int(len(rim_ids)))
    lf = values
    if sigma > 0:
        nrm = np.zeros_like(points) + [0, 0, 1.] if normals is None else np.asarray(normals, float)
        lf = np.zeros_like(values)
        lf[mid] = _coarse_blur(points[mid], nrm[mid], values[mid], np.ones(len(mid)), sigma, normal_dot=-2 if normals is None else .5)[0]
    # thin the clean set to one random texel per voxel so the k nearest span the near..far annulus, not its inner edge
    perm = np.random.default_rng(seed).permutation(len(clean))
    _, first = np.unique(np.floor(points[clean[perm]]/voxel).astype(np.int64), axis=0, return_index=True)
    ref_ids = clean[perm[first]]
    kk = min(k, len(ref_ids))
    d, j = cKDTree(points[ref_ids]).query(points[rim_ids], k=kk, distance_upper_bound=far)
    d = d.reshape(len(rim_ids), kk); j = j.reshape(len(rim_ids), kk)
    valid = np.isfinite(d)
    ok = valid.sum(1) >= min_ref
    if not ok.any():
        return out, dict(status='skipped', reason='no clean skin near the rim', hole_texels=int(hole.sum()), rim_texels=int(len(rim_ids)))
    rim_ids = rim_ids[ok]; valid = valid[ok]; j = j[ok]
    v = np.where(valid[..., None], lf[ref_ids][np.minimum(j, len(ref_ids)-1)], np.nan)
    ref = np.nanmedian(v, 1); mad = 1.4826*np.nanmedian(np.abs(v - ref[:, None]), 1)
    dev = lf[rim_ids] - ref
    u = (np.abs(dev)/np.maximum(tol, n_mad*mad)).max(1)
    drop = np.clip(u - 1, 0, 1)                                       # 0 = keep the rim's own LF, 1 = use ref
    if protect is not None:
        drop = drop*(1 - np.clip(np.asarray(protect, float)[rim_ids], 0, 1))
    ch = drop > 0
    out[rim_ids[ch]] = values[rim_ids[ch]] - drop[ch, None]*dev[ch]
    return out, dict(status='applied', method='rim LF vs median/MAD of the clean skin LF near..far from the hole',
                     rim_m=rim, near_m=near, far_m=far, sigma_m=sigma, tol=tol, n_mad=n_mad, hole_texels=int(hole.sum()),
                     rim_texels=int(len(rim_ids)), changed_texels=int(ch.sum()), replaced_texels=int((drop >= 1).sum()),
                     changed_fraction=float(ch.mean()), rim_dev_median=[float(x) for x in np.median(dev, 0)],
                     correction_median=[float(x) for x in np.median(-drop[ch, None]*dev[ch], 0)] if ch.any() else [0.]*values.shape[1])


def complete_with_prior(prior, res, yy, xx, fused, weight, measured, points, normals, *, ridge=1.0, blend_sigma=6.,
                        hf_detail=1.0, hf_mean_sigma=0., global_match=0., global_min_weight=.5, global_max=.5, gated=None,
                        gated_protect=None, rim_robust=None):
    """Prior-residual completion for materials.bake_portrait.

    fused (N,3) linear albedo at covered texels (yy,xx) of a res x res atlas, weight (N,) confidence, measured (N,) bool.
    1. Fit the prior to the observed texels (downsampled to the prior's resolution, confidence-weighted, log space).
    2. Complete the residual (fused - prior) harmonically on the surface graph (texture_completion.harmonic).
    3. completed = prior + residual: measured texels keep their value exactly; unobserved texels get the prior's
       prediction corrected by the nearby observed residual.
    Texels outside the prior's mask keep the ordinary completion, cross-faded over `blend_sigma` texels.
    global_match (0..1, 2026-12-21): the ridge-regularized LF fit stays near the MetaHuman mean hue; multiply the prior
    by exp(global_match * o), o = per-channel median of log(fused) - log(prior) over reliable observed texels (measured,
    weight >= global_min_weight; median: robust to texels the gates left in), |o| <= global_max, so the whole fill takes
    this subject's hue/brightness before the harmonic residual corrects the rest.
    gated (N,) bool (2026-12-22, opt-in): texels the gates dropped. The residual of the photographed rim around them is
    passed through robust_rim (kwargs `rim_robust`, `gated_protect` = its protect) before the harmonic extension, so a
    gated hole is not filled with its fringe colour; report['_rim_gain'] (N,3) is the linear gain trusted/photo (1 off
    the corrected rim) for match_border_lf / blend_observed_fill (obs_ref = colors*gain). Measured texels are unchanged.
    Returns completed (N,3), confidence (N,), report dict.
    """
    from scipy.ndimage import gaussian_filter
    from PIL import Image
    from .texture_completion import harmonic_atlas
    if res % prior.lf_res:
        raise ValueError('atlas resolution must be a multiple of the prior LF resolution')
    log_img = np.zeros((res, res, 3), np.float32); w_img = np.zeros((res, res), np.float32)
    log_img[yy, xx] = np.log(np.maximum(fused, 1e-3)); w_img[yy, xx] = np.clip(weight, 0, 1) * measured
    low = res < prior.res
    if low and (prior.res % res or res % prior.lf_res):
        raise ValueError('a low-resolution atlas must divide the prior resolution and be a multiple of its LF resolution')
    if res != prior.res and not low:
        f = res // prior.res if res > prior.res else None
        if f is None or f * prior.res != res:
            raise ValueError('atlas resolution must be a multiple of the prior resolution')
        w_low = w_img.reshape(prior.res, f, prior.res, f).sum((1, 3))
        l_low = (log_img * w_img[..., None]).reshape(prior.res, f, prior.res, f, 3).sum((1, 3)) / np.maximum(w_low[..., None], 1e-6)
        w_low = w_low / (f * f)
    else:
        l_low, w_low = log_img, w_img
    coeffs = prior.fit_coefficients(l_low, w_low, ridge=ridge, hf=hf_detail > 0)
    if coeffs.get('hf') is not None:
        coeffs['hf'] = coeffs['hf']*hf_detail                           # <1 damps subject-fitted freckle modes on fill
    recon = prior.reconstruct(coeffs, hf_mean_sigma=hf_mean_sigma)      # (prior.res,prior.res,3) log
    mask = prior.mask.astype(np.float32)
    if low:                                                             # LF only, already at the atlas resolution
        mask = prior.resampled(res)[0].astype(np.float32)
    elif res != prior.res:
        recon = np.stack([np.asarray(Image.fromarray(recon[..., c], 'F').resize((res, res), Image.BILINEAR)) for c in range(3)], -1)
        mask = np.asarray(Image.fromarray(mask, 'F').resize((res, res), Image.BILINEAR))
    prior_rgb = np.exp(recon[yy, xx]).astype(np.float64)
    offset = np.zeros(3)
    rel = np.asarray(measured, bool) & (np.asarray(weight) >= global_min_weight)
    if global_match > 0 and rel.sum() >= 256:
        offset = np.clip(np.median(np.log(np.maximum(fused[rel], 1e-3)) - np.log(np.maximum(prior_rgb[rel], 1e-3)), 0),
                         -global_max, global_max)*global_match
        prior_rgb = prior_rgb*np.exp(offset)
    trusted = fused; rim_report = rim_gain = None
    if gated is not None and np.any(gated):
        lr = np.log(np.maximum(fused, 1e-3)) - np.log(np.maximum(prior_rgb, 1e-3))
        lr2, rim_report = robust_rim(points, lr, measured, gated, weight=weight, protect=gated_protect, normals=normals,
                                     **(rim_robust or {}))
        rim_gain = np.exp(lr2 - lr)
        ch = (lr2 != lr).any(1)
        trusted = np.asarray(fused, float).copy(); trusted[ch] = np.maximum(fused[ch], 1e-3)*rim_gain[ch]
    residual = np.clip(trusted - prior_rgb + .5, 0, 1)                   # harmonic() clips to [0,1]: offset the signed residual
    res_completed, confidence, rep = harmonic_atlas(points, normals, residual, measured, yy, xx, res)
    with_prior = np.clip(prior_rgb + (res_completed - .5), 0, 1)
    with_prior[measured] = fused[measured]
    plain, _, _ = harmonic_atlas(points, normals, trusted, measured, yy, xx, res)
    soft = gaussian_filter((mask > .5).astype(np.float32), blend_sigma)[yy, xx][:, None]
    completed = soft * with_prior + (1 - soft) * plain
    completed[measured] = fused[measured]
    report = dict(method='metahuman_prior_residual', prior_sha256=prior.sha256, prior_res=prior.res, ridge=ridge,
                  hf_detail=hf_detail, hf_mean_sigma=hf_mean_sigma, global_match=global_match,
                  global_log_offset=[float(v) for v in offset], global_fit_texels=int(rel.sum()),
                  lf_modes=int(prior.lf_basis.shape[0]), hf_modes=int(0 if prior.hf_basis is None else prior.hf_basis.shape[0]),
                  coefficient_norms=prior.coefficient_norms(coeffs), prior_mask_fraction=float((soft > .5).mean()),
                  harmonic=rep, completion_is_observation=False, new_view_evidence=False,
                  limitations=['prior is the MetaHuman synthesized-albedo distribution, not this subject',
                               'residual completion only corrects low-frequency offsets near observed skin'])
    if rim_report is not None:
        report['rim_robust'] = rim_report; report['_rim_gain'] = rim_gain
    return completed, confidence, report


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rotation_between(a, b):
    """(n,3,3) smallest rotations that take the unit vectors a to b; identity for opposite ones, whose surfaces are parallel."""
    v = np.cross(a, b); c = (a*b).sum(-1); z = np.zeros(len(v))
    k = np.stack([np.stack([z, -v[:, 2], v[:, 1]], -1), np.stack([v[:, 2], z, -v[:, 0]], -1), np.stack([-v[:, 1], v[:, 0], z], -1)], 1)
    r = np.eye(3) + k + k@k/np.maximum(1 + c, 1e-3)[:, None, None]
    r[c < -.99] = np.eye(3)
    return r


def synthesize_detail(points, normals, colors, measured, weight, target, *, min_weight=.5, lowpass=.0012, patch=.006,
                      region_k=2048, gain=1., clip=2.5, seed=0, source=None, density=1.):
    """Per-region high-frequency detail for prior-filled texels (2026-12-20, mh-texsource.md "Border detail").

    The completion (prior LF + harmonic residual, then texture_completion.feather) is smooth: next to pore-detailed
    photographed skin it reads as a blurred patch (HF std of filled texels ~.1-.3x the observed side, s1..s6 and
    wild photos). One seed for every ~`patch` surface cell of `target` texels, front and back of an ear apart:
      1. region statistics: the `region_k` nearest well-observed texels (measured, weight >= min_weight) give the
         per-channel robust std s_obs of the log high-pass (log - Gaussian surface low-pass of radius `lowpass`);
      2. exemplar: the high-pass around a random texel of that region set, well inside it, is copied, turned from the seed's surface
         direction to the source's (a plain shift smears the pores into streaks where the two are far apart, e.g. ears);
      3. every texel blends the copies of its three nearest seeds with weights whose squares add up to one: no patch edges, and
         unlike an average the blend keeps the contrast. Copies that reach past the photographed skin are left out;
      4. the field is scaled to sqrt(max(s_obs^2 - s_fill^2, 0)) per channel, s_fill the detail the fill already has (prior HF
         modes), all robust, and clipped to +-clip x s_obs, so filled texels never exceed observed detail.
    source: optional bool mask of measured texels allowed as statistics/exemplar (keeps stubble out); ignored if it leaves < 256.
    density: texels per texel of the 1024 atlas (ear_texture.thin).
    Returns (colors with detail on target texels, report). Non-target texels are unchanged byte for byte."""
    from scipy.spatial import cKDTree
    from .ear_texture import surface_lowpass, thin
    points = np.asarray(points, float); colors = np.asarray(colors, float)
    src = np.asarray(measured, bool) & (np.asarray(weight, float) >= min_weight)
    if source is not None and (src & source).sum() >= 256:
        src &= np.asarray(source, bool)
    target = np.asarray(target, bool) & ~np.asarray(measured, bool)
    if src.sum() < 256 or not target.any():
        return colors, dict(status='skipped', source_texels=int(src.sum()), target_texels=int(target.sum()))
    rng = np.random.default_rng(seed)
    log = np.log(np.maximum(colors, 1e-4))
    sp = points[src]
    hp_src = log[src] - surface_lowpass(sp, log[src], lowpass, k=32, density=density)
    hp_src -= np.median(hp_src, 0)
    tp = points[target]
    hp_tgt = log[target] - surface_lowpass(tp, log[target], lowpass, k=32, density=density)
    tn = unit(np.asarray(normals, float)[target])
    axis = np.abs(tn).argmax(1)                                                      # front and back of an ear are separate cells
    cells = np.c_[np.floor(tp/patch).astype(np.int64), 2*axis + (tn[np.arange(len(tn)), axis] < 0)]
    _, cell_id = np.unique(cells, axis=0, return_inverse=True); cell_id = cell_id.ravel()
    nc = cell_id.max()+1; cnt = np.bincount(cell_id, minlength=nc)
    centres = np.stack([np.bincount(cell_id, tp[:, c], nc) for c in range(3)], 1)/np.maximum(cnt[:, None], 1)
    tree = cKDTree(sp)
    pool = thin(len(sp), density); k = min(region_k, len(pool))
    _, near = (tree if len(pool) == len(sp) else cKDTree(sp[pool])).query(centres, k=k)
    near = pool[near.reshape(nc, -1)]
    s_obs = 1.4826*np.median(np.abs(hp_src[near]), 1)                               # (nc,3) robust region std
    # copy from places well inside the photographed skin: past its border the nearest texel repeats as a flat facet
    rest = points[~src]; depth = cKDTree(rest[thin(len(rest), density)]).query(sp)[0] if len(rest) else np.full(len(sp), np.inf)
    inside = depth[near]; inside = np.minimum(inside, patch) + 1e-6*rng.random(inside.shape)
    order = np.argsort(-inside, 1); ok = np.maximum((inside >= patch).sum(1), min(64, near.shape[1]))
    pick = near[np.arange(nc), order[np.arange(nc), (rng.random(nc)*ok).astype(int)]]
    facing = unit(np.stack([np.bincount(cell_id, tn[:, c], nc) for c in range(3)], 1))
    turn = rotation_between(facing, unit(np.asarray(normals, float)[src][pick]))
    some = thin(len(tp), density); cs = cell_id[some]; ns = np.bincount(cs, minlength=nc); mid = np.cumsum(ns) - ns + ns//2
    big = ns >= 24                                                                    # smaller cells: too few texels for a median

    def cell_std(x):
        std = np.sqrt(np.stack([np.bincount(cell_id, x[:, c]**2, nc) for c in range(3)], 1)/np.maximum(cnt[:, None], 1))
        for c in range(3 if big.any() else 0):
            v = x[some, c]; at = np.minimum(mid, len(v)-1)
            dev = np.abs(v - v[np.lexsort((v, cs))][at][cs])
            std[big, c] = 1.4826*dev[np.lexsort((dev, cs))][at][big]
        return std
    near_seeds = min(4, nc)
    ds, js = cKDTree(np.c_[centres, facing*patch]).query(np.c_[tp, tn*patch], k=near_seeds)
    ds, js = ds.reshape(len(tp), -1), js.reshape(len(tp), -1)
    w = np.maximum(1 - ds[:, :3]/np.maximum(ds[:, -1:], 1e-9), 0) if near_seeds == 4 else np.ones((len(tp), 1))
    js = js[:, :w.shape[1]]
    hp_clip = np.clip(hp_src, -clip*s_obs.max(0), clip*s_obs.max(0)); copies = np.empty((w.shape[1], len(tp), 3))
    for i in range(w.shape[1]):
        c = js[:, i]
        d, j = tree.query(sp[pick][c] + np.einsum('nij,nj->ni', turn[c], tp - centres[c]))
        copies[i] = hp_clip[j]*(d < patch)[:, None]
        w[:, i] = w[:, i]*np.clip((.0013 - d)/.0006, 1e-3, 1) + 1e-9
    w /= np.sqrt((w**2).sum(1, keepdims=True))
    field = np.einsum('ni,inc->nc', w, copies); del copies
    s_fill = cell_std(hp_tgt); s_field = cell_std(field)
    want = np.sqrt(np.maximum(s_obs**2 - s_fill**2, 0))
    scale = gain*want/np.maximum(s_field, 1e-6)
    scale[~big] = np.median(scale[big], 0) if big.any() else scale[~big]
    mix = lambda x: np.einsum('ni,nic->nc', w**2, x[js])                               # of the seeds' values, without steps
    limit = clip*mix(s_obs)
    add = np.clip(field*mix(scale), -limit, limit)
    out = colors.copy()
    out[target] = np.clip(np.exp(log[target] + add), 0, 1)
    return out, dict(status='applied', method='per-region exemplar high-pass (region = nearest observed skin)',
                     source_texels=int(src.sum()), target_texels=int(target.sum()), cells=int(nc), patch_m=patch,
                     lowpass_m=lowpass, region_k=k, gain=gain, obs_hf_std=float(np.median(s_obs)),
                     fill_hf_std_before=float(np.median(s_fill)), added_hf_std=float(np.median(cell_std(add))),
                     evidence='photographed skin statistics, not observed detail at these texels')


def match_border_lf(points, normals, colors, measured, target, *, radius=.003, band=.006, k=256, min_side=.15, max_step=.5,
                    obs_ref=None, density=1.):
    """Low-frequency match of filled texels to the observed side of the observed->filled border (2026-12-20,
    mh-texsource.md "Border detail"). A gradient-domain blend in metric surface space (crosses UV seams/islands):
    every target texel within `band` of observed skin gets the log-RGB offset o = LF_obs - LF_fill, both Gaussian
    (sigma `radius`) means over normal-compatible neighbours of that side, faded to 0 over `band` (smoothstep of the
    distance to the nearest observed texel). The offset field is itself surface-smoothed so it carries no texel
    noise. Measured texels are unchanged; |o| <= max_step (log). obs_ref (N,3, optional): colours the observed-side mean
    is read from instead of `colors` (robust_rim-corrected rim, so the fill is not pulled to a contaminated fringe).
    density: texels per texel of the 1024 atlas (ear_texture.thin). Returns (colors, report)."""
    from scipy.spatial import cKDTree
    from .ear_texture import surface_lowpass, thin
    points = np.asarray(points, float); normals = np.asarray(normals, float); colors = np.asarray(colors, float)
    measured = np.asarray(measured, bool)
    target = np.asarray(target, bool) & ~measured
    if measured.sum() < 64 or not target.any():
        return colors, dict(status='skipped')
    dist, _ = cKDTree(points[measured]).query(points[target], distance_upper_bound=band)      # unbounded: minutes for the back of the head
    near = np.flatnonzero(target)[dist < band]
    if not len(near):
        return colors, dict(status='skipped', reason='no target texel near observed skin')
    log = np.log(np.maximum(colors, 1e-4))
    log_o = log if obs_ref is None else np.log(np.maximum(np.asarray(obs_ref, float), 1e-4))
    pool = thin(len(points), density); tree = cKDTree(points[pool]); wo = np.empty(len(near)); wf = np.empty(len(near)); lo = np.empty((len(near), 3)); lf = np.empty((len(near), 3))
    for s in range(0, len(near), 2048):                                 # small chunks: the k = 256 window of all texels is gigabytes
        q = slice(s, s+2048)
        d, j = tree.query(points[near[q]], k=min(k, len(pool)), workers=search_threads()); j = pool[j]
        g = np.exp(-.5*(d/radius)**2)*((normals[near[q], None]*normals[j]).sum(-1) > .7)
        side = measured[j]; go = g*side; gf = g*~side
        wo[q] = go.sum(1); wf[q] = gf.sum(1)
        lo[q] = (go[..., None]*log_o[j]).sum(1)/np.maximum(wo[q], 1e-9)[:, None]
        lf[q] = (gf[..., None]*log[j]).sum(1)/np.maximum(wf[q], 1e-9)[:, None]
    tot = wo + wf
    ok = (wo > min_side*tot) & (wf > min_side*tot)
    off = np.where(ok[:, None], np.clip(lo - lf, -max_step, max_step), 0.)
    wgt = ok.astype(float)
    # spread the offset to band texels whose own window saw only one side, and remove texel noise
    num = surface_lowpass(points[near], off*wgt[:, None], radius, normals=normals[near], k=64, density=density)
    den = surface_lowpass(points[near], wgt[:, None], radius, normals=normals[near], k=64, density=density)
    off = num/np.maximum(den, 1e-3)*(den > 1e-3)
    t = np.clip(dist[dist < band]/band, 0, 1); fade = 1 - t*t*(3 - 2*t)
    out = colors.copy()
    out[near] = np.clip(np.exp(log[near] + fade[:, None]*off), 0, 1)
    lum = off @ np.array([.2126, .7152, .0722])
    return out, dict(status='applied', method='surface gradient-domain LF match of fill to observed border', radius_m=radius,
                     band_m=band, texels=int(len(near)), offset_lum_median=float(np.median(lum[ok])) if ok.any() else 0.,
                     offset_lum_p90_abs=float(np.percentile(np.abs(lum[ok]), 90)) if ok.any() else 0.)


def _texel_spacing(points, n=4096, seed=0):
    from scipy.spatial import cKDTree
    pts = np.asarray(points, float)
    idx = np.random.default_rng(seed).choice(len(pts), min(n, len(pts)), replace=False)
    d, _ = cKDTree(pts).query(pts[idx], k=2)
    return float(np.median(d[:, 1]))


def _components(points, mask, radius, links=None):
    """Connected components of the masked texels on the surface (radius graph in metric space: crosses UV seams).
    links (M,2): further pairs of texels that belong together at any distance, see _atlas_cells."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ids = np.flatnonzero(mask)
    if not len(ids):
        return ids, np.zeros(0, int), 0
    pairs = cKDTree(np.asarray(points, float)[ids]).query_pairs(radius, output_type='ndarray')
    if links is not None:
        links = links[mask[links].all(1)]
        pairs = np.concatenate([pairs, np.searchsorted(ids, links)])
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(ids), len(ids)))
    n, lab = connected_components(g, directed=False)
    return ids, lab, n


def _atlas_cells(points, uv, max_link=.004):
    """Neighbouring texels of the atlas (M,2) and the relative size of every texel (N,), 1 = typical.
    The atlas is stretched on the nose, the lips and the chin: at 1K their texels are .8-.9 mm apart, cheek texels .5 mm.
    max_link (m): texels of different charts may touch in the atlas but are far apart on the head."""
    yy, xx, res = uv
    points = np.asarray(points, float)
    grid = np.full((res, res), -1, np.int64); grid[yy, xx] = np.arange(len(points))
    links = []; step = []
    for right in (grid[np.clip(yy+1, 0, res-1), xx], grid[yy, np.clip(xx+1, 0, res-1)]):
        i = np.arange(len(points)); ok = (right >= 0) & (right != i)
        d = np.full((len(points), 3), np.nan); d[ok] = points[right[ok]]-points[ok]
        ok[ok] = np.linalg.norm(d[ok], axis=1) < max_link
        links.append(np.stack([i[ok], right[ok]], 1)); step.append(np.where(ok[:, None], d, np.nan))
    area = np.linalg.norm(np.cross(step[0], step[1]), axis=1)
    typical = np.nanmedian(area) if np.isfinite(area).any() else 1.
    return np.concatenate(links), np.where(np.isfinite(area), area/max(typical, 1e-12), 1.)


def clean_observed_mask(points, measured, *, normals=None, majority_sigma=.0015, hole_m2=3e-6, island_m2=2e-6, eligible=None, uv=None):
    """Morphological clean-up of the observed mask on the surface (2026-12-21, mh-texsource.md "Observed -> fill
    compositing"). The gates drop scattered texels inside photographed skin; the fill then shows through many tiny
    holes (mottling). All operations are in metric surface space (voxel-splat Gaussian / radius graph), so UV seams are
    handled:
      1. majority: f = observed fraction (normalized surface Gaussian, sigma `majority_sigma`); observed texels with
         f < .5 (minority speckle in dropped areas) are dropped, unobserved texels with f >= .5 become interior holes;
      2. islands: observed components smaller than `island_m2` (default 2 mm^2) are dropped;
      3. holes: unobserved components smaller than `hole_m2` (3 mm^2) are interior holes.
    Interior holes (`closed`) are still completed by the fill (no photo value exists for them); the compositing treats
    them as part of the observed region, so no per-hole border transition is carved around them. Regions much larger
    than sigma are never changed. `eligible` (bool) restricts which unobserved texels may be closed.
    uv=(yy, xx, res): atlas neighbours always belong together and every texel counts with its own area. Without it, texels
    farther apart than 1.5 x the median spacing have no neighbour: every texel of the lips and the nose tip was dropped
    as an island (2026-12-22).
    Returns (measured, closed, report); closed is disjoint from measured."""
    points = np.asarray(points, float); measured = np.asarray(measured, bool)
    elig = np.ones(len(points), bool) if eligible is None else np.asarray(eligible, bool)
    h = _texel_spacing(points); r = 1.5*h
    links, area = _atlas_cells(points, uv) if uv is not None else (None, np.ones(len(points)))
    area = area*h*h
    closed = np.zeros(len(points), bool); maj_drop = maj_close = 0
    if majority_sigma > 0:
        nrm = np.zeros_like(points) + [0, 0, 1.] if normals is None else np.asarray(normals, float)
        frac, _ = _coarse_blur(points, nrm, measured[:, None].astype(float), np.ones(len(points)), majority_sigma,
                               normal_dot=-2 if normals is None else .5)
        frac = frac[:, 0]
        drop = measured & (frac < .5); maj_drop = int(drop.sum())
        measured = measured & ~drop
        c = ~measured & elig & (frac >= .5); maj_close = int(c.sum()); closed |= c
    ids, lab, n = _components(points, measured, r, links)
    small = np.bincount(lab, area[ids], n) < island_m2 if n else np.zeros(0, bool)
    drop = np.zeros(len(points), bool); drop[ids[small[lab]]] = True
    out = measured & ~drop
    closed &= ~out
    ids, lab, n = _components(points, ~out & ~closed & elig, r, links)
    hole = np.bincount(lab, area[ids], n) < hole_m2 if n else np.zeros(0, bool)
    closed[ids[hole[lab]]] = True
    return out, closed, dict(method='surface majority filter + radius-graph components (1.5 texel spacings)', texel_m=h,
                             majority_sigma_m=majority_sigma, majority_dropped=maj_drop, majority_closed=maj_close,
                             hole_m2=hole_m2, island_m2=island_m2, islands_dropped=int(small.sum()),
                             island_texels=int(drop.sum()), holes_closed=int(hole.sum()), closed_texels=int(closed.sum()))


def search_threads():
    """Threads of one nearest-neighbour search: OMP_NUM_THREADS when set, else 4. Results do not depend on it."""
    import os
    try:
        return max(int(os.environ.get('OMP_NUM_THREADS', '4').split(',')[0]), 1)
    except ValueError:
        return 4


def _coarse_blur(points, normals, values, weights, sigma, *, k=48, normal_dot=.5):
    """Normalized Gaussian surface blur of `values` (N,C) with `weights` (N,), at metric scale `sigma`.
    Values are splatted to a voxel grid of sigma/2 (weighted sums, mean normal), then gathered back with a Gaussian over
    the k nearest voxels (normal-compatible: opposite sheets such as lips/eyelids do not mix).
    Returns (blurred (N,C), weight density (N,) in [0,1]: the blurred weight relative to a fully weighted neighbourhood)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, float); normals = np.asarray(normals, float)
    values = np.asarray(values, float); weights = np.asarray(weights, float)
    cell = sigma/2
    key = np.floor(points/cell).astype(np.int64); key -= key.min(0); span = key.max(0)+1
    _, vid = np.unique((key[:, 0]*span[1]+key[:, 1])*span[2]+key[:, 2], return_inverse=True); vid = vid.ravel(); nv = vid.max()+1
    acc = lambda x: np.stack([np.bincount(vid, x[:, c], nv) for c in range(x.shape[1])], 1)
    cnt = np.bincount(vid, minlength=nv).astype(float)
    cen = acc(points)/cnt[:, None]
    nrm = acc(normals); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    ws = np.bincount(vid, weights, nv); vs = acc(values*weights[:, None])
    tree = cKDTree(cen); out = np.empty((len(points), values.shape[1])); density = np.empty(len(points))
    for s in range(0, len(points), 4096):                               # small chunks keep the k-neighbour arrays in the cache
        q = slice(s, s+4096)
        d, j = tree.query(points[q], k=min(k, nv), workers=search_threads())
        d = d.reshape(len(d), -1); j = j.reshape(len(j), -1)
        g = np.exp(-.5*(d/sigma)**2)*((normals[q][:, None]*nrm[j]).sum(-1) > normal_dot)
        num = np.einsum('nk,nkc->nc', g, vs[j]); den = (g*ws[j]).sum(1); full = (g*cnt[j]).sum(1)
        out[q] = num/np.maximum(den, 1e-12)[:, None]; density[q] = den/np.maximum(full, 1e-12)
    return out, density


def blend_observed_fill(points, normals, colors, measured, closed, target, *, lf_sigma=.003, lf_width=.006, min_density=.05,
                        obs_ref=None):
    """Two-band, two-sided composite of photographed skin and the prior fill (2026-12-21, mh-texsource.md
    "Observed -> fill compositing"). Runs after match_border_lf (fill-side LF offset over 6 mm) and
    synthesize_detail: it adds the observed-side half of the transition and treats closed holes as interior.

    Sides: observed = measured | closed (closed = small holes from clean_observed_mask, valued by the fill), fill =
    target texels outside it. s = signed metric distance to the border (+ inside observed, - inside fill), from KD-trees
    over both sides (crosses UV seams). In log RGB each side is split into LF (normalized surface Gaussian, sigma
    `lf_sigma`, over that side only, so it extrapolates a few mm across the border) and HF (log - own LF):
        out = w_lf LF_obs + (1-w_lf) LF_fill + HF_own
    w_lf = smoothstep over s in [-lf_width, +lf_width] (wide: colour/LF). HF switches at the border (narrowest band):
    each side keeps its own pores; synthesize_detail has already matched the fill's HF amplitude. Texels with
    s > lf_width (observed, away from fill) and texels outside observed|target are unchanged byte for byte.
    obs_ref (N,3, optional): colours LF_obs is read from for the fill-side texels (robust_rim-corrected rim); the
    observed side keeps its own LF_obs, so photographed texels only change through LF_fill as before.
    Returns (colors, report)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, float); normals = np.asarray(normals, float); colors = np.asarray(colors, float)
    obs = np.asarray(measured, bool) | np.asarray(closed, bool)
    fill = np.asarray(target, bool) & ~obs
    if obs.sum() < 64 or fill.sum() < 64:
        return colors, dict(status='skipped')
    h = _texel_spacing(points)
    d_to_fill, _ = cKDTree(points[fill]).query(points[obs], distance_upper_bound=lf_width + 2*h)
    d_to_obs, _ = cKDTree(points[obs]).query(points[fill], distance_upper_bound=lf_width + 2*h)
    s = np.full(len(points), np.inf)
    s[obs] = np.minimum(d_to_fill, 1e9) - h/2; s[fill] = -(np.minimum(d_to_obs, 1e9) - h/2)
    band = np.flatnonzero((obs | fill) & (np.abs(s) < lf_width))
    if not len(band):
        return colors, dict(status='skipped', reason='no border')
    # LF of both sides, evaluated on the band only (blur sources: texels within lf_width + 3 sigma of the border)
    src = np.flatnonzero((obs | fill) & (np.abs(s) < lf_width + 3*lf_sigma))
    log = np.log(np.maximum(colors, 1e-4))
    sub = np.zeros(len(points), int) - 1; sub[src] = np.arange(len(src))
    lo, do = _coarse_blur(points[src], normals[src], log[src], obs[src].astype(float), lf_sigma)
    lfil, dfl = _coarse_blur(points[src], normals[src], log[src], fill[src].astype(float), lf_sigma)
    b = sub[band]
    lo, do, lfil, dfl = lo[b], do[b], lfil[b], dfl[b]
    sb = s[band]; ob = obs[band]
    lo_mix = lo
    if obs_ref is not None:
        lo_r, _ = _coarse_blur(points[src], normals[src], np.log(np.maximum(np.asarray(obs_ref, float)[src], 1e-4)), obs[src].astype(float), lf_sigma)
        lo_mix = np.where(ob[:, None], lo, lo_r[b])
    sm = lambda t: (lambda u: u*u*(3 - 2*u))(np.clip(t, 0, 1))
    w_lf = sm((sb + lf_width)/(2*lf_width))
    # one side not present (density too low): fall back to the texel's own side
    w_lf = np.where(do < min_density, 0., np.where(dfl < min_density, 1., w_lf))
    own_lf = np.where(ob[:, None], lo, lfil)
    hf = log[band] - own_lf                                              # HF: each side keeps its own (hard switch)
    new = w_lf[:, None]*lo_mix + (1 - w_lf[:, None])*lfil + hf
    out = colors.copy()
    out[band] = np.clip(np.exp(new), 0, 1)
    step = (lo - lfil) @ np.array([.2126, .7152, .0722])
    ok = (do >= min_density) & (dfl >= min_density)
    return out, dict(status='applied', method='two-sided two-band surface composite (LF wide, HF own side)',
                     lf_sigma_m=lf_sigma, lf_width_m=lf_width, hf='own side', band_texels=int(len(band)),
                     observed_changed=int((ob & (w_lf < 1)).sum()), fill_changed=int((~ob & (w_lf > 0)).sum()),
                     lf_step_lum_median=float(np.median(step[ok])) if ok.any() else 0.,
                     lf_step_lum_p90_abs=float(np.percentile(np.abs(step[ok]), 90)) if ok.any() else 0.)


def fix_observed_lf(points, normals, colors, measured, ref, ref_valid, *, protect=None, sigma=.006, trend=0., tau=.03,
                    max_corr=.3, feather=.003, min_density=.3, chroma_only=False):
    """Remove low-frequency blotches (residual shading/tint) from photographed texels using a shadow-free reference
    (2026-12-21, mh-texsource.md "Photographed LF blotch fix"): the flat guide's Qwen relight sampled per texel.

    d = log(colors) - log(ref) per channel over texels both observed and valid in the reference. The relight's own
    colour/brightness/soft-shading differences are smooth, so they live in the wide trend D_L (surface Gaussian sigma
    `trend`); a blotch is the band-pass dev = D_s - D_L (D_s: sigma `sigma`, several mm). The correction is the
    soft-thresholded dev (|dev| - tau, clipped to max_corr in log), negated, surface-smoothed again (sigma `feather`),
    weighted by the reference density and 1 - protect (feathered region mask for brows/lips/eyes, where feature
    misalignment between photo and relight would read as a blotch). It is a smooth multiplicative field, so the photo's
    high-frequency detail is kept; texels with |dev| < tau (no defect) are unchanged byte for byte.
    chroma_only: drop the luminance part of the log difference (the per-texel channel mean) before thresholding, so
    only hue/tint blotches are corrected and brightness (shading, which the relight models only approximately) is kept.
    Returns (colors, report)."""
    points = np.asarray(points, float); normals = np.asarray(normals, float); colors = np.asarray(colors, float)
    measured = np.asarray(measured, bool); ref_valid = np.asarray(ref_valid, bool) & measured
    if ref_valid.sum() < 256:
        return colors, dict(status='skipped', reason='no reference texels')
    sub = np.flatnonzero(measured)
    lc = np.log(np.maximum(colors[sub], 1e-4)); lr = np.log(np.maximum(np.asarray(ref, float)[sub], 1e-4))
    w = ref_valid[sub].astype(float)
    if protect is not None:                 # features do not enter the ratio statistics either
        w = w*(np.asarray(protect, float)[sub] < .5)
    d = (lc - lr)*w[:, None]
    if chroma_only:
        d = d - d.mean(1, keepdims=True)
    ps, ns = points[sub], normals[sub]
    ds, dens = _coarse_blur(ps, ns, d, w, sigma)
    if trend > 0:
        dl, _ = _coarse_blur(ps, ns, d, w, trend)
    else:                                   # global gauge: one robust offset (relight exposure / colour)
        # (mode-seeking: re-take the median over texels whose LF ratio is near it, so a large blotch does not bias it)
        ok = (w > 0) & (dens > min_density)
        dl = np.median(ds[ok], 0)
        for _ in range(4):
            inl = ok & (np.abs(ds - dl).max(1) < 2*tau)
            if inl.sum() < 64:
                break
            dl = np.median(ds[inl], 0)
        dl = dl[None]
    dev = ds - dl
    mag = np.abs(dev)
    corr = -np.sign(dev)*np.clip(mag - tau, 0, max_corr)
    gate = np.clip((dens - min_density)/(1 - min_density), 0, 1)
    if protect is not None:
        gate = gate*(1 - np.clip(np.asarray(protect, float)[sub], 0, 1))
    corr = corr*gate[:, None]
    if feather > 0 and np.abs(corr).max() > 0:
        corr, _ = _coarse_blur(ps, ns, corr, np.ones(len(sub)), feather)
        if protect is not None:
            corr = corr*(1 - np.clip(np.asarray(protect, float)[sub], 0, 1))[:, None]
    if chroma_only:                         # feathering keeps zero channel mean, but re-centre against rounding
        corr = corr - corr.mean(1, keepdims=True)
    corr = np.where(np.abs(corr) < 1e-3, 0., corr)
    out = colors.copy()
    changed = np.abs(corr).max(1) > 0
    idx = sub[changed]
    out[idx] = np.clip(np.exp(lc[changed] + corr[changed]), 0, 1)
    lum = corr @ np.array([.2126, .7152, .0722])
    return out, dict(status='applied', method='band-pass log(bake/relight) soft-threshold LF correction'
                     + (' (chroma only)' if chroma_only else ''), sigma_m=sigma,
                     trend_m=trend, tau=tau, max_corr=max_corr, texels=int(changed.sum()), observed=int(len(sub)),
                     corr_lum_p99_abs=float(np.percentile(np.abs(lum), 99)), corr_max_abs=float(np.abs(corr).max()))


PROTECT_GROUPS = ('upper_lip', 'lower_lip', 'left_brow_region', 'right_brow_region', 'left_orbital_region', 'right_orbital_region')


def feature_protect_vertices(groups=PROTECT_GROUPS):
    """Per GNM skin_exterior vertex 0/1: identity features (lips, brows, eyelids) that fix_observed_lf must not touch."""
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); exterior = model.group('skin_exterior')
    m = np.zeros(int(exterior.sum()), bool)
    for g in groups:
        m |= model.group(g)[exterior] > .5
    return m.astype(float)


BEARD_GROUPS = ('upper_lip_region', 'lower_lip_region', 'chin_region', 'left_cheek_region', 'right_cheek_region',
                'left_parotid_region', 'right_parotid_region')
UNDER_JAW_M = .03    # under-jaw strip: non-face skin within this of the BEARD_GROUPS vertices, below the mouth (template metres)
LIP_GROUPS = ('upper_lip', 'lower_lip')


def beard_vertices(groups=BEARD_GROUPS, under_jaw=UNDER_JAW_M):
    """Per GNM skin_exterior vertex 0/1: where facial hair grows (materials.gate_beard): the lip, chin, cheek and parotid
    regions plus the strip under the jaw (skin outside hockey_mask/ears within under_jaw of them, below the mouth)."""
    from scipy.spatial import cKDTree
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); exterior = model.group('skin_exterior')
    m = np.zeros(int(exterior.sum()), bool)
    for g in groups:
        m |= model.group(g)[exterior] > .5
    if under_jaw > 0:
        t = model.data['template_vertex_positions'][exterior]
        d, _ = cKDTree(t[m]).query(t)
        mouth_y = float(t[model.group('upper_lip')[exterior]][:, 1].mean())
        m |= ~model.group('hockey_mask')[exterior] & ~model.group('ears')[exterior] & (d < under_jaw) & (t[:, 1] < mouth_y)
    return m.astype(float)


def neck_vertices():
    """Per GNM skin_exterior vertex 0/1: neck and under-jaw skin (materials.gate_neck): outside hockey_mask and the ears,
    below the mouth (the scalp and nape above it are excluded)."""
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); exterior = model.group('skin_exterior')
    t = model.data['template_vertex_positions'][exterior]
    mouth_y = float(t[model.group('upper_lip')[exterior]][:, 1].mean())
    return (~model.group('hockey_mask')[exterior] & ~model.group('ears')[exterior] & (t[:, 1] < mouth_y)).astype(float)
