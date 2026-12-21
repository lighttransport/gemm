"""Shadow removal guided by a generated shadow-free relight of the same photo.

A Qwen-Image-Edit relight ("even, shadowless lighting") of a portrait carries a plausible shading-free
luminance, but not trustworthy colour or detail.  Only its low-frequency luminance ratio to the photo is
used: gain = blur(Y_flat) / blur(Y_photo), normalised to its median over skin, clipped to [1, max_gain]
(lift only), and multiplied into the linear photo.  Photographed fine detail is kept.

Colour (white_balance): the relight is also lit by neutral light, so the ratio of its skin chroma to the photo's gives
the light's colour cast.  The bake's SH delighting cannot remove a global cast (its gauge is per-channel median
irradiance = 1, i.e. the mean light colour stays in the albedo by construction), so the cast is removed here, as one
global per-channel gain fitted on skin: luminance-preserving (no lightening/wash-out), with a dead band that ignores the
relight's own small chroma drift on neutrally lit photos and a hard bound.
"""
import numpy as np

from .detail_normal import masked_blur
from .reference import linear_to_srgb, srgb_to_linear

LUMA = np.array([.2126, .7152, .0722], np.float32)


def guided_log_ratio(guide, r, mask, sigma, eps, *, guide_sigma=None):
    """Edge-aware version of the smooth log-ratio r: a guided filter (He et al.) with the photo's log luminance as guide,
    Gaussian windows (sigma, px) restricted to mask. Where a hard cast-shadow edge dominates the window variance (>> eps,
    log units^2) the output follows the photo's step instead of the blurred ramp of r; in flat or finely textured
    windows a -> 0 and r is kept. guide_sigma pre-blurs the guide to keep pores/stubble out of the gain."""
    from scipy.ndimage import gaussian_filter
    g = guide if not guide_sigma else masked_blur(guide[..., None], mask, guide_sigma)[..., 0]
    mean = lambda x: masked_blur(x[..., None], mask, sigma)[..., 0]
    mg, mr = mean(g), mean(r)
    a = (mean(g*r) - mg*mr)/(mean(g*g) - mg*mg + eps)
    b = mr - a*mg
    return mean(a)*g + mean(b)


def flat_gain(photo, flat, mask, *, sigma_frac=.012, max_gain=2.5, floor=1., edge_frac=None, neck_only=True, neck_width=.7,
              guided_eps=None):
    """Per-pixel luminance gain (H,W) from photo/flat uint8 RGB, restricted to mask (H,W bool).

    edge_frac: the log-gain ramps from 0 at the mask's outer boundary (holes filled, so eyes/mouth do not count) to
    full strength edge_frac*max(H,W) inside.  At the silhouette the photo darkens by the grazing-angle cosine, which the
    evenly lit relight lacks, so the raw ratio there also removes the geometric falloff that the bake's SH delight
    divides out again; without the ramp the outermost neck texels are over-lifted into a bright streak."""
    import os
    if edge_frac is None:
        edge_frac = float(os.environ.get('VHUMAN_FLAT_EDGE', '0'))
    if flat.shape != photo.shape:
        from PIL import Image
        flat = np.asarray(Image.fromarray(flat).resize(photo.shape[1::-1], Image.LANCZOS))
    sigma = sigma_frac*max(photo.shape[:2])
    yo = srgb_to_linear(photo.astype(np.float32)/255) @ LUMA
    yf = srgb_to_linear(flat.astype(np.float32)/255) @ LUMA
    lo = masked_blur(np.log(np.maximum(yo, 1e-4))[..., None], mask, sigma)[..., 0]
    lf = masked_blur(np.log(np.maximum(yf, 1e-4))[..., None], mask, sigma)[..., 0]
    r = lf - lo
    if guided_eps is None:
        guided_eps = float(os.environ.get('VHUMAN_FLAT_GUIDED_EPS', '0'))
    if guided_eps > 0:
        # opt-in: hard cast-shadow edges (the blurred ratio leaves a dark rim inside and a bright halo outside them)
        r = guided_log_ratio(np.log(np.maximum(yo, 1e-4)), r, mask, sigma, guided_eps, guide_sigma=.25*sigma)
    r -= np.median(r[mask]) if mask.any() else 0.
    g = np.log(np.clip(np.exp(r), floor, max_gain))
    if edge_frac > 0:
        from scipy.ndimage import binary_fill_holes, distance_transform_edt
        d = distance_transform_edt(np.pad(binary_fill_holes(mask), 1))[1:-1, 1:-1]
        ramp = np.clip(d/(edge_frac*max(photo.shape[:2])), 0, 1)
        if neck_only:
            # neck rows: below the mask centroid and narrower than neck_width x the widest row (head)
            filled = binary_fill_holes(mask); width = filled.sum(1)
            rows = np.arange(mask.shape[0]); cy = (rows*width).sum()/max(width.sum(), 1)
            neck = (rows > cy) & (width < neck_width*width.max())
            from scipy.ndimage import gaussian_filter1d
            neck = gaussian_filter1d(neck.astype(np.float32), edge_frac*max(photo.shape[:2]))
            ramp = 1 - neck[:, None]*(1 - ramp)
        g = g*ramp
    return np.exp(g)*mask + (~mask)


def white_balance(photo, flat, mask, *, deadband=None, max_log=None, strength=None):
    """Global per-channel gain (3,) that moves the photo's skin chroma to the relight's, skin luminance unchanged.

    Per-channel medians of linear skin (mask, mid-tones only) -> k_c = flat_c/photo_c, normalised so the luma of the
    median skin colour is unchanged.  The log chroma vector is shrunk by deadband (soft threshold: the relight drifts
    R/G -4% / B/G +5..12% on neutrally lit MetaHuman renders), scaled by strength and scaled down to |log gain| <= max_log."""
    import os
    deadband = float(os.environ.get('VHUMAN_FLAT_WB_DEADBAND', '.08')) if deadband is None else deadband
    max_log = float(os.environ.get('VHUMAN_FLAT_WB_MAX', '.5')) if max_log is None else max_log
    strength = float(os.environ.get('VHUMAN_FLAT_WB_STRENGTH', '1')) if strength is None else strength
    if flat.shape != photo.shape:
        from PIL import Image
        flat = np.asarray(Image.fromarray(flat).resize(photo.shape[1::-1], Image.LANCZOS))
    p = srgb_to_linear(photo.astype(np.float32)/255); f = srgb_to_linear(flat.astype(np.float32)/255)
    keep = mask & (p.mean(-1) > .02) & (p.max(-1) < .95) & (f.mean(-1) > .02) & (f.max(-1) < .95)
    if keep.sum() < 256:
        return np.ones(3, np.float32)
    mp = np.median(p[keep], 0); mf = np.median(f[keep], 0)
    l = np.log(np.maximum(mf, 1e-4)/np.maximum(mp, 1e-4))
    l -= np.log((LUMA*mp*np.exp(l)).sum()/(LUMA*mp).sum())       # luminance-neutral
    ln = np.linalg.norm(l)
    l = l*max(ln-deadband, 0)/max(ln, 1e-9)*strength
    l = l*min(1., max_log/max(np.abs(l).max(), 1e-9))              # bound, hue direction kept
    l -= np.log((LUMA*mp*np.exp(l)).sum()/(LUMA*mp).sum())
    return np.exp(l).astype(np.float32)


def apply_flat_guide(photo, flat, mask, *, wb=None, **kw):
    """Photo uint8 RGB with the shadows lifted by the flat relight; returns (uint8 RGB, gain).
    wb: optional (3,) linear per-channel gain (white_balance) applied to the whole image."""
    gain = flat_gain(photo, flat, mask, **kw)
    lin = srgb_to_linear(photo.astype(np.float32)/255)*gain[..., None]
    if wb is not None:
        lin = lin*np.asarray(wb, np.float32)
    return (np.clip(linear_to_srgb(np.clip(lin, 0, 1)), 0, 1)*255 + .5).astype(np.uint8), gain


def apply_wb(photo, wb):
    """uint8 RGB times a linear per-channel gain."""
    lin = srgb_to_linear(photo.astype(np.float32)/255)*np.asarray(wb, np.float32)
    return (np.clip(linear_to_srgb(np.clip(lin, 0, 1)), 0, 1)*255 + .5).astype(np.uint8)


def wb_enabled():
    import os
    return os.environ.get('VHUMAN_FLAT_WB', '1') != '0'


# --- pipeline hook: torch-free Qwen-Image-Edit-2511 relight (rdna4/qimg/TORCHFREE.md) ---------------------------
REPO = __import__('pathlib').Path(__file__).resolve().parents[3]
RELIGHT_SCRIPT = REPO/'rdna4/qimg/qimg_edit_torchfree.py'
RELIGHT_PYTHON = REPO/'tmp/longcat-native-venv/bin/python'
STUDIO_LORA = '/mnt/nvme02/models/loras-extra/studio-delight/QIE-2511-Studio-DeLight-5000.safetensors'
# 2026-12-19 (mh-texsource.md, t25): albedo LPIPS front/40/90 .045/.047/.041 -> .034/.040/.039 on 5 held-out subjects
# 2026-12-20 (mh-texsource.md, "Where the guide's gain went"): 2.5 -> 4. The cap, not SH, was the loss: a hard shadow plus the
# capture's own side falloff needs 3-4x; bench synthetic shadow albedo LPIPS front .0392 -> .0332, clean .0301 -> .0302
MAX_GAIN = 4.


def available():
    from pathlib import Path
    return RELIGHT_SCRIPT.is_file() and RELIGHT_PYTHON.is_file() and Path(STUDIO_LORA).is_file()


def relight(images, outs, *, steps=20, timeout=3600):
    """Shadow-free relights of images (paths) into outs, in one subprocess (torch-free; one model load)."""
    import os, subprocess
    env = dict(os.environ)
    try:
        from ..rocm_runtime import library_path   # optional helper
        env['LD_LIBRARY_PATH'] = library_path()
    except Exception:
        lib = subprocess.run([str(REPO/'tmp/vhuman-rocm-venv/bin/python'), '-m', 'server.vhuman.rocm_runtime'],
                             capture_output=True, text=True, cwd=REPO).stdout.strip()
        if lib: env['LD_LIBRARY_PATH'] = lib
    cmd = [str(RELIGHT_PYTHON), str(RELIGHT_SCRIPT), '--image', *map(str, images), '--out', *map(str, outs),
           '--lora', STUDIO_LORA, '--steps', str(steps)]
    subprocess.run(cmd, check=True, env=env, cwd=REPO, timeout=timeout)


def guide_views(views, out, *, indices=(0,), max_gain=None):
    """Lift cast shadows in the bake views (front by default) with the relight guide. Returns (views, report).
    Falls back to the unchanged views when the torch-free runner is missing or fails.
    max_gain: lift cap (default MAX_GAIN, env VHUMAN_FLAT_MAX_GAIN)."""
    import os
    from pathlib import Path
    from PIL import Image
    if max_gain is None:
        max_gain = float(os.environ.get('VHUMAN_FLAT_MAX_GAIN', MAX_GAIN))
    out = Path(out); report = dict(status='skipped', engine='qwen-image-edit-2511 gguf-q4 torch-free + studio delight lora',
                                   max_gain=max_gain, use='low-frequency luminance ratio, lift only')
    idx = [i for i in indices if i < len(views)]
    if not idx or not available():
        report['reason'] = 'torch-free relight runner unavailable'; return views, report
    flats = [out/f'relight_{i}.png' for i in idx]
    try:
        relight([views[i]['image_path'] for i in idx], flats)
    except Exception as e:   # the guide is an improvement, not a requirement
        report.update(reason=f'relight failed: {e}'); return views, report
    views = [dict(v) for v in views]
    import os
    if os.environ.get('VHUMAN_FLAT_MODE', 'image') == 'uv':
        # opt-in: residual lift in UV after SH delighting (materials.flat_residual_lift); no silhouette streak, but
        # albedo LPIPS front .034 -> .042 on the 5 held-out subjects (t26, mh-texsource.md)
        for i, flat in zip(idx, flats):
            views[i]['flat_path'] = str(flat); views[i]['flat_max_gain'] = max_gain
        report.update(status='applied', use='uv residual after SH delight, lift only'); return views, report
    wb = None
    for i, flat in zip(idx, flats):
        v = views[i]
        photo = np.asarray(Image.open(v['image_path']).convert('RGB'))
        keep = ~(np.asarray(Image.open(v['exclusion_mask_path']).convert('L')) > 0) if v.get('exclusion_mask_path') \
            else np.ones(photo.shape[:2], bool)
        fimg = np.asarray(Image.open(flat).convert('RGB'))
        if wb_enabled() and wb is None:
            wb = white_balance(photo, fimg, keep)    # one light colour for the capture: fitted on the first guided view
        guided, gain = apply_flat_guide(photo, fimg, keep, max_gain=max_gain, wb=wb)
        path = out/f'flat_guided_{i}.png'; Image.fromarray(guided).save(path)
        v['image_path'] = str(path)
        gpath = out/f'flat_gain_{i}.npy'; np.save(gpath, gain.astype(np.float32)); v['flat_gain_path'] = str(gpath)
        v['relight_path'] = str(flat)   # materials.fix_observed_lf reference (delit relight albedo)
        v['flat_max_gain'] = max_gain   # materials.gate_skin judges texels whose gain hit the cap as unguided
        # names relative to the reconstruction folder (out is a staging folder renamed on success)
        report.setdefault('views', []).append(dict(view=i, relight=flat.name, guided=path.name,
                                                   gain_p50=float(np.median(gain[keep])), gain_p99=float(np.percentile(gain[keep], 99))))
    if wb is not None:
        for i, v in enumerate(views):          # same light colour on the unguided views
            if i in idx:
                continue
            path = out/f'flat_wb_{i}.png'
            Image.fromarray(apply_wb(np.asarray(Image.open(v['image_path']).convert('RGB')), wb)).save(path)
            v['image_path'] = str(path)
        report['white_balance'] = dict(gain=wb.tolist(), use='global per-channel skin chroma relight/photo, luminance-neutral')
    report['status'] = 'applied'
    return views, report
