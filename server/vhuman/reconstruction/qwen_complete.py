"""Opt-in skin completion at the observed -> fill border by render, inpaint, project back (2026-12-21).

mh-texsource.md "Qwen border completion". The baked albedo atlas is rendered unlit (colour only) from a few views
(front, yaw +-40) with the fitted geometry; the render-space mask covers the prior-filled texels plus a band of
photographed texels next to them. torch-free Qwen-Image-Edit-2511 (rdna4/qimg/qimg_edit_torchfree.py, no mask input)
re-generates the render; only masked pixels are kept, their global colour drift vs the unmasked render is removed, and
they are projected back onto the masked texels (weighted by facing, render-mask feather and, on the photographed side,
a ramp that fades to 0 at the band's inner edge, so photographed texels outside the band never change). Views run in
sequence; each renders the atlas the previous one updated. The bake's blend_observed_fill then handles the transition.

Switch: VHUMAN_QWEN_COMPLETE=1 (materials.bake_portrait, after synthesize_detail, before blend_observed_fill).
Tuning: VHUMAN_QWEN_COMPLETE_YAWS (default "0,40,-40"), _BAND (m, .010), _STRENGTH (partial denoise, .8),
_STEPS (20), _SIZE (1024), _PROMPT, _DETAIL (keep = Qwen colour layout + the bake's own high-pass; qwen = Qwen pixels). Skipped (bake unchanged) when the runner or its weights are missing or it fails.
"""
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .reference import Camera, linear_to_srgb, rasterize, srgb_to_linear

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO/'rdna4/qimg/qimg_edit_torchfree.py'
PYTHON = REPO/'tmp/longcat-native-venv/bin/python'
GGUF = Path('/mnt/nvme01/models/qwen-image-edit-2511/qwen-image-edit-2511-Q4_K_M.gguf')
PROMPT = ('Make the skin seamless and natural: continue the surrounding skin texture and colour across the face, '
          'remove the visible seam and patches. Keep identity, eyes, lips, lighting and everything else identical.')
NEGATIVE = 'seam, patch, blotch, makeup, retouching, plastic skin, shadows, highlights, different person, blur, text'
BG = np.array([.35, .35, .35])          # linear background of the renders (neutral grey)
HOLE = np.array([.03, .02, .02])        # eye/mouth holes of the skin mesh


def available():
    return SCRIPT.is_file() and PYTHON.is_file() and GGUF.is_file()


def run_edit(images, outs, *, prompt=PROMPT, negative=NEGATIVE, steps=20, strength=.5, size=1024, seed=4242, cfg=4.0,
             timeout=3600):
    """One subprocess (one model load) over all images. Returns per-image info dicts (timing / VRAM) from the runner."""
    import json
    env = dict(os.environ)
    try:
        from ..rocm_runtime import library_path
        env['LD_LIBRARY_PATH'] = library_path()
    except Exception:
        pass
    cmd = [str(PYTHON), str(SCRIPT), '--image', *map(str, images), '--out', *map(str, outs), '--prompt', prompt,
           '--negative', negative, '--steps', str(steps), '--cfg', str(cfg), '--seed', str(seed), '--size', str(size),
           '--strength', str(strength)]
    for attempt in range(int(os.environ.get('VHUMAN_QWEN_COMPLETE_RETRIES', '6'))):
        rc = subprocess.run(cmd, env=env, cwd=REPO, timeout=timeout).returncode
        if rc != 75:              # 75 = runner found the GPU busy / short of VRAM (TORCHFREE.md "GPU safety"): wait, retry
            break
        time.sleep(120)
    if rc:
        raise RuntimeError(f'Qwen runner exit {rc}')
    return [json.loads(Path(o).with_suffix('.json').read_text()) for o in outs]


def yaw_camera(cam, pivot, yaw_deg):
    """Orbit the camera about the H-frame vertical (Y) axis through pivot."""
    a = np.deg2rad(yaw_deg)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    origin = pivot + ry @ (cam.origin - pivot)
    return Camera(cam.focal, cam.cx, cam.cy, origin, cam.rotation @ ry.T, cam.focal_y, cam.skew)


def framed_camera(cam, points, size, margin=.06):
    """Same pose/focal ratio, principal point and scale chosen so points' projection fills a size x size square."""
    xy, _ = cam.project(points)
    lo, hi = xy.min(0), xy.max(0)
    s = (1 - 2*margin)*size/max((hi-lo).max(), 1e-6)
    c = cam.scaled(s)
    ctr = (lo + hi)/2*s
    return Camera(c.focal, c.cx - ctr[0] + size/2, c.cy - ctr[1] + size/2, c.origin, c.rotation, c.focal_y, c.skew)


def sample_grid(grid, x, y):
    """Bilinear sample of grid (H,W,C) at float pixel coordinates (centre of pixel i = i)."""
    H, W = grid.shape[:2]
    x = np.clip(x, 0, W-1.001); y = np.clip(y, 0, H-1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x-x0)[..., None], (y-y0)[..., None]
    g = grid if grid.ndim == 3 else grid[..., None]
    out = (g[y0, x0]*(1-fx)*(1-fy) + g[y0, x0+1]*fx*(1-fy) + g[y0+1, x0]*(1-fx)*fy + g[y0+1, x0+1]*fx*fy)
    return out if grid.ndim == 3 else out[..., 0]


def render(vertices, triangles, triangle_uvs, cam, size, atlas, labels):
    """Unlit render of atlas (res,res,3 linear) and per-pixel atlas labels (res,res float) -> dict."""
    tid, bary, depth = rasterize(vertices, triangles, cam, (size, size))
    hit = tid >= 0
    uv = (triangle_uvs[tid[hit]]*bary[hit][..., None]).sum(1)
    res = atlas.shape[0]
    tx, ty = uv[:, 0]*res - .5, uv[:, 1]*res - .5
    rgb = np.tile(BG, (size, size, 1)).astype(np.float64)
    rgb[hit] = sample_grid(atlas, tx, ty)
    lab = np.zeros((size, size)); lab[hit] = sample_grid(labels, tx, ty)
    return dict(rgb=rgb, label=lab, hit=hit, depth=depth, tx=tx, ty=ty)


def fill_holes(rgb, hit):
    """Eye/mouth holes of the skin mesh (background enclosed by the head) -> dark; returns rgb and hole mask."""
    from scipy.ndimage import binary_fill_holes
    holes = binary_fill_holes(hit) & ~hit
    out = rgb.copy(); out[holes] = HOLE
    return out, holes


def target_texels(points, measured, closed, exclude, band):
    """fill = unmeasured texels (not closed holes, not excluded); ramp in [0,1]: 1 on fill and on the outer half of the
    photographed band, smoothstep to 0 over its inner half (0 at `band` metres inside), 0 elsewhere."""
    from scipy.spatial import cKDTree
    obs = np.asarray(measured, bool) | np.asarray(closed, bool)
    fill = ~obs & ~exclude
    ramp = np.zeros(len(points))
    ramp[fill] = 1.
    if fill.sum() and obs.sum():
        d, _ = cKDTree(points[fill]).query(points[obs], distance_upper_bound=band*1.5)
        u = np.clip((band - np.minimum(d, 1e9))/(band/2), 0, 1)
        ramp[obs] = np.where(exclude[obs], 0, u*u*(3-2*u))
    return fill, ramp


def complete(vertices, triangles, triangle_uvs, t, b, yy, xx, res, colors, measured, closed, exclude, camera, workdir, *,
             yaws=(0, 40, -40), band=.010, strength=.8, steps=20, size=1024, prompt=PROMPT, seed=4242, editor=None,
             log=print, reuse=False, detail='keep', detail_sigma=2.5):
    """colors (N,3) linear per covered texel -> (colors, report). vertices: the view-0 (captured) surface.
    editor(images, outs) -> infos overrides the Qwen subprocess (tests); reuse: keep an existing workdir/qwen_k.png."""
    from scipy.ndimage import gaussian_filter, binary_erosion
    from PIL import Image
    from ..rig.common import vertex_normals, normalize
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    report = dict(status='skipped', engine='qwen-image-edit-2511 gguf-q4 torch-free', yaws=list(yaws), band_m=band,
                  strength=strength, steps=steps, size=size)
    if editor is None and not available():
        report['reason'] = 'torch-free Qwen runner unavailable'; return colors, report
    p = (vertices[triangles[t]]*b[..., None]).sum(1)
    n = normalize((vertex_normals(vertices, triangles)[triangles[t]]*b[..., None]).sum(1))
    fill, ramp = target_texels(p, measured, closed, exclude, band)
    if fill.sum() < 64:
        report['reason'] = 'no fill texels'; return colors, report
    colors = np.asarray(colors, float).copy()
    lab_grid = np.zeros((res, res)); lab_grid[yy, xx] = ramp
    pivot = vertices.mean(0)
    # framing: photographed + masked texels within 11 cm of the nose tip (point nearest the camera), not neck/shoulders
    pc = (p - camera.origin) @ camera.rotation.T
    nose = p[np.argmax(pc[:, 2])]
    frame = (np.asarray(measured, bool) | (ramp > 0)) & (np.linalg.norm(p - nose, axis=1) < .11)
    old_colors = colors.copy()
    views = []
    for k, yaw in enumerate(yaws):
        t0 = time.time()
        cam = framed_camera(yaw_camera(camera, pivot, yaw), p[frame], size, margin=.06)
        atlas = np.zeros((res, res, 3)); atlas[yy, xx] = colors
        from scipy.ndimage import distance_transform_edt
        cov = np.zeros((res, res), bool); cov[yy, xx] = True
        _, nn = distance_transform_edt(~cov, return_indices=True)
        atlas = atlas[nn[0], nn[1]]                                 # gutter padding for bilinear lookups
        r = render(vertices, triangles, triangle_uvs, cam, size, atlas, lab_grid)
        rgb, holes = fill_holes(r['rgb'], r['hit'])
        mask = (r['label'] > .02) & r['hit']
        mask = binary_erosion(mask, iterations=1) | (mask & (r['label'] > .5))
        src = workdir/f'render_{k}.png'; dst = workdir/f'qwen_{k}.png'
        Image.fromarray(np.uint8(np.clip(linear_to_srgb(rgb), 0, 1)*255+.5)).save(src)
        Image.fromarray(np.uint8(mask)*255).save(workdir/f'mask_{k}.png')
        t_render = time.time() - t0
        t1 = time.time()
        try:
            if reuse and dst.is_file():
                import json
                infos = [json.loads(dst.with_suffix('.json').read_text())] if dst.with_suffix('.json').is_file() else [{}]
            else:
                infos = (editor or (lambda i, o: run_edit(i, o, prompt=prompt, steps=steps, strength=strength, size=size, seed=seed)))([src], [dst])
        except Exception as e:     # the stage is an improvement, not a requirement
            report.update(reason=f'Qwen edit failed: {e}', views=views); return colors, dict(report, status='partial' if views else 'skipped')
        t_edit = time.time() - t1
        q = np.asarray(Image.open(dst).convert('RGB').resize((size, size), Image.LANCZOS))/255.
        ql = srgb_to_linear(q)
        # global drift: per-channel log offset over unmasked skin pixels within 60 px of the mask
        from scipy.ndimage import binary_dilation
        ring = binary_dilation(mask, iterations=60) & ~binary_dilation(mask, iterations=4) & r['hit'] & ~holes
        off = np.zeros(3)
        if ring.sum() > 200:
            off = np.median(np.log(np.maximum(rgb[ring], 1e-4)) - np.log(np.maximum(ql[ring], 1e-4)), 0)
        off = np.clip(off, -.3, .3)
        ql = ql*np.exp(off)
        # project back onto ramp > 0 texels visible in this view
        xy, z = cam.project(p)
        ix = np.clip(np.floor(xy[:, 0]).astype(int), 0, size-1); iy = np.clip(np.floor(xy[:, 1]).astype(int), 0, size-1)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < size) & (xy[:, 1] >= 0) & (xy[:, 1] < size)
        vis = inside & (np.abs(r['depth'][iy, ix] - z) < .002)
        facing = (n*normalize(cam.origin - p)).sum(1)
        fw = np.clip((facing - .2)/.3, 0, 1); fw = fw*fw*(3-2*fw)
        mfeather = gaussian_filter(binary_erosion(mask, iterations=3).astype(float), 2.)
        mw = sample_grid(mfeather, xy[:, 0]-.5, xy[:, 1]-.5)
        w = np.where(vis & (ramp > 0), fw*mw*ramp, 0.)
        qs = sample_grid(ql, xy[:, 0]-.5, xy[:, 1]-.5)
        sel = w > 0
        colors[sel] = colors[sel]*(1-w[sel, None]) + qs[sel]*w[sel, None]
        out = np.zeros((size, size, 3)); out[:] = rgb; out[mask] = ql[mask]
        Image.fromarray(np.uint8(np.clip(linear_to_srgb(out), 0, 1)*255+.5)).save(workdir/f'composite_{k}.png')
        atlas = np.zeros((res, res, 3)); atlas[yy, xx] = colors; atlas = atlas[nn[0], nn[1]]
        after = rgb.copy(); after[r['hit']] = sample_grid(atlas, r['tx'], r['ty'])
        Image.fromarray(np.uint8(np.clip(linear_to_srgb(after), 0, 1)*255+.5)).save(workdir/f'after_{k}.png')
        info = (infos or [{}])[0]
        views.append(dict(yaw=yaw, texels=int(sel.sum()), mean_weight=float(w[sel].mean()) if sel.any() else 0.,
                          drift_log=np.round(off, 4).tolist(), render_s=round(t_render, 1), edit_s=round(t_edit, 1),
                          runner_timing=info.get('timing'), vram_peak_mb=info.get('vram_peak_mb'),
                          device_vram_peak_mb=info.get('device_vram_peak_mb')))
        log(f'qwen_complete yaw {yaw}: {sel.sum()} texels, render {t_render:.1f}s, edit {t_edit:.1f}s')
    if detail == 'keep':
        # keep the bake's own high-pass (photo / synthesized pores): take only Qwen's colour layout (UV Gaussian sigma
        # `detail_sigma` texels, normalized over covered texels) on the updated texels
        changed = np.any(colors != old_colors, 1)
        cov = np.zeros((res, res)); cov[yy, xx] = 1
        def lf(c):
            g = np.zeros((res, res, 3)); g[yy, xx] = np.log(np.maximum(c, 1e-4))
            return (gaussian_filter(g, (detail_sigma, detail_sigma, 0))/np.maximum(gaussian_filter(cov, detail_sigma), 1e-6)[..., None])[yy, xx]
        lo, ln = lf(old_colors), lf(colors)
        keep = np.exp(ln + np.log(np.maximum(old_colors, 1e-4)) - lo)
        colors = np.where(changed[:, None], keep, colors)
    report.update(status='applied', views=views, detail=detail, fill_texels=int(fill.sum()), band_texels=int(((ramp > 0) & ~fill).sum()))
    return colors, report


def enabled():
    return os.environ.get('VHUMAN_QWEN_COMPLETE', '0') not in ('', '0')


def env_kwargs():
    e = os.environ.get
    return dict(yaws=tuple(float(y) for y in e('VHUMAN_QWEN_COMPLETE_YAWS', '0,40,-40').split(',')),
                band=float(e('VHUMAN_QWEN_COMPLETE_BAND', '.010')), strength=float(e('VHUMAN_QWEN_COMPLETE_STRENGTH', '.8')),
                steps=int(e('VHUMAN_QWEN_COMPLETE_STEPS', '20')), size=int(e('VHUMAN_QWEN_COMPLETE_SIZE', '1024')),
                prompt=e('VHUMAN_QWEN_COMPLETE_PROMPT', PROMPT), detail=e('VHUMAN_QWEN_COMPLETE_DETAIL', 'keep'))
