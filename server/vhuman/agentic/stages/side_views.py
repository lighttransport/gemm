"""Stage 3 inputs: gate generated profile views and register them into the candidate's orthographic side cameras.

python -m server.vhuman.agentic.stages.side_views --candidate C --raw ANGLES_DIR --out OUT [--res 768]
Reads ANGLES_DIR/raw/<yaw>_s<k>.png (gen_angles.py). For each +-90 view:
- gate (deterministic, CPU): head found, contamination (hat/glasses/earring/clothes inside the head box), skin dE vs
  the front portrait, visible ear area, and a single dominant nose direction. The local VLM questionnaire runs
  on top when VHUMAN_VLM_MODEL weights are present (--vlm); it is not required.
- registration: a similarity transform (scale, rotation, translation) that maps the generated face profile (most
  anterior BiSeNet face pixel per row: forehead, nose, lips, chin; hair, neck and clothes excluded) onto the
  rendered candidate's anterior silhouette in the orthographic camera whose nose points the same way. Fit by a
  scale grid with nose-tip anchoring, then Nelder-Mead on a trimmed chamfer distance. The ear is not used, so
  the ear target is independent of the current ear geometry.
Accepted views are written to OUT/src_s<k>/view_<right|left>.png (ready for run_ear_shape --source DIR:gen),
with OUT/side_views.json (gate rows, registration residuals in pixels) and OUT/reg_<file> overlays.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

FACE = ('skin', 'left_brow', 'right_brow', 'left_eye', 'right_eye', 'nose', 'mouth', 'upper_lip', 'lower_lip')
GATE = dict(contamination_max=.005, skin_delta_e_max=8., ear_min_frac=.0015, nose_side_min=.08, residual_max_px=6.)


def profile(mask, direction):
    """Most anterior pixel per row (direction +1 = nose toward image right). Returns (N,2) xy."""
    rows = np.nonzero(mask.any(1))[0]
    pts = []
    for y in rows:
        xs = np.nonzero(mask[y])[0]
        pts.append((xs.max() if direction > 0 else xs.min(), y))
    return np.asarray(pts, float)


def similarity(params):
    s, th, tx, ty = params
    c, n = np.cos(th), np.sin(th)
    return np.array([[s * c, -s * n, tx], [s * n, s * c, ty]])


def apply(A, p):
    return p @ A[:, :2].T + A[:, 2]


def chamfer(src, dst_tree, trim=.8):
    d, _ = dst_tree.query(src)
    d = np.sort(d)[:max(1, int(len(d) * trim))]
    return float(d.mean())


def register(gen_prof, gen_tip, ren_prof, ren_tip, ren_height):
    """Fit a similarity from generated to rendered profile points; returns (A, residual_px, params).

    Symmetric trimmed chamfer: generated->rendered plus rendered->generated over the rendered rows that the
    transformed generated profile spans, so the fit cannot collapse to a point."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    tree = cKDTree(ren_prof)

    def cost(x):
        g = apply(similarity(x), gen_prof)
        lo, hi = g[:, 1].min(), g[:, 1].max()
        r = ren_prof[(ren_prof[:, 1] >= lo) & (ren_prof[:, 1] <= hi)]
        if len(r) < 10 or x[0] <= 0:
            return 1e6
        return .5 * (chamfer(g, tree) + chamfer(r, cKDTree(g)))

    gh = np.ptp(gen_prof[:, 1])
    best = None
    for s in np.geomspace(.1, 3., 81):
        if not .25 * ren_height < s * gh < 1.2 * ren_height:
            continue
        x = np.array([s, 0., *(ren_tip - s * gen_tip)])
        r = cost(x)
        if best is None or r < best[0]:
            best = (r, x)
    if best is None:
        raise ValueError('no feasible scale')
    res = minimize(cost, best[1], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-3, maxiter=3000))
    x = res.x if res.fun <= best[0] and abs(res.x[1]) < np.deg2rad(15) else best[1]
    return similarity(x), cost(x), x


def rendered_views(candidate, res):
    """Candidate silhouettes in the 'right'/'left' orthographic cameras: name -> (mask, nose direction, tip xy)."""
    from ...reconstruction.mv_conditioning import Frame, ortho_camera, VIEWS
    from ...reconstruction.reference import rasterize
    with np.load(Path(candidate) / 'geometry.npz', allow_pickle=False) as z:
        P = z['captured'][0].astype(float)
        T = z['triangles']
    frame = Frame.fit(P)
    tip = P[np.argmax(P[:, 2])]          # head frame: +z anterior -> nose tip
    out = {}
    for name, e, a in VIEWS:
        if name not in ('right', 'left'):
            continue
        cam = ortho_camera(e, a, res)
        ids, _, _ = rasterize(frame(P), T, cam, (res, res))
        mask = ids >= 0
        txy, _ = cam.project(frame(tip[None]))
        cx = np.nonzero(mask.any(0))[0].mean()
        out[name] = (mask, 1 if txy[0, 0] > cx else -1, txy[0])
    return out


def gate_view(parser, rgb, front_lab):
    from ...face_parsing import LABELS
    from ...reconstruction.view_acceptance import parse_view, delta_e
    lab, conf = parser.predict(rgb)
    parsed = parse_view(parser, rgb)
    idx = {n: i for i, n in enumerate(LABELS)}
    face = np.isin(lab, [idx[n] for n in FACE]) & (conf >= .5)
    ear = np.isin(lab, [idx['left_ear'], idx['right_ear']]) & (conf >= .5)
    nose = (lab == idx['nose']) & (conf >= .5)
    row = dict(contamination=parsed['contamination'],
               skin_delta_e=None if parsed['skin_lab'] is None or front_lab is None
               else delta_e(parsed['skin_lab'], front_lab),
               ear_frac=float(ear.mean()), face_px=int(face.sum()))
    fail = []
    if parsed['status'] != 'ok' or face.sum() < 2000:
        fail.append('no head/face found')
    if row['contamination'] > GATE['contamination_max']:
        fail.append(f"contamination {row['contamination']:.4f}")
    if row['skin_delta_e'] is not None and row['skin_delta_e'] > GATE['skin_delta_e_max']:
        fail.append(f"skin dE {row['skin_delta_e']:.1f}")
    if row['ear_frac'] < GATE['ear_min_frac']:
        fail.append(f"ear area {row['ear_frac']:.4f}")
    direction = 0
    if nose.sum() > 50 and face.sum():
        ys, xs = np.nonzero(face)
        w = max(np.ptp(xs), 1)
        off = (np.nonzero(nose)[1].mean() - xs.mean()) / w
        row['nose_offset'] = float(off)
        direction = 0 if abs(off) < GATE['nose_side_min'] else int(np.sign(off))
    if direction == 0:
        fail.append('nose direction ambiguous (not a profile)')
    row.update(direction=direction, failures=fail, accepted=not fail)
    return row, face, ear


def warp(rgb, A, res):
    """Resample a generated image into the rendered frame (A maps generated px -> rendered px)."""
    M = np.vstack([A, [0, 0, 1]])
    inv = np.linalg.inv(M)
    im = Image.fromarray(rgb)
    return np.asarray(im.transform((res, res), Image.AFFINE, tuple(inv[:2].ravel()), resample=Image.BICUBIC,
                                   fillcolor=(200, 200, 200)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--portrait', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--res', type=int, default=768)
    a = ap.parse_args(argv)
    from ...face_parsing import FaceParser
    from ...reconstruction.view_acceptance import parse_view
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parser = FaceParser()
    front_lab = parse_view(parser, np.asarray(Image.open(a.portrait).convert('RGB')))['skin_lab']
    ren = rendered_views(a.candidate, a.res)
    rows = []
    for f in sorted((Path(a.raw) / 'raw').glob('*.png')):
        yaw, sample = f.stem.split('_s')
        if abs(int(yaw)) != 90:
            continue
        rgb = np.asarray(Image.open(f).convert('RGB'))
        row, face, ear = gate_view(parser, rgb, front_lab)
        row.update(file=f.name, yaw_deg=int(yaw), sample=int(sample))
        if row['direction']:
            name = next(n for n, v in ren.items() if v[1] == row['direction'])
            mask, d, tip = ren[name]
            gp = profile(face, d)
            gtip = gp[np.argmax(gp[:, 0] * d)]
            # rendered anterior silhouette restricted to the face rows (forehead..chin) of the generated face after
            # coarse fit: use the whole anterior silhouette; the trimmed chamfer ignores the neck tail.
            rp = profile(mask, d)
            A, r, x = register(gp, gtip, rp, tip, np.ptp(rp[:, 1]))
            row.update(view=name, residual_px=round(r, 2), scale=round(float(x[0]), 4),
                       rot_deg=round(float(np.rad2deg(x[1])), 2))
            if r > GATE['residual_max_px']:
                row['failures'].append(f'registration residual {r:.1f}px')
                row['accepted'] = False
            w = warp(rgb, A, a.res)
            ov = (w * .6).astype(np.uint8)
            ov[mask & ~(np.roll(mask, 1, 1) & np.roll(mask, -1, 1) & np.roll(mask, 1, 0) & np.roll(mask, -1, 0))] = [255, 60, 30]
            Image.fromarray(np.concatenate([w, ov], 1)).save(out / f'reg_{f.name}')
            if row['accepted']:
                d_ = out / f'src_s{sample}'
                d_.mkdir(exist_ok=True)
                tgt = d_ / f'view_{name}.png'
                if tgt.exists():
                    raise FileExistsError(f'{tgt} exists; never overwrite accepted views')
                Image.fromarray(w).save(tgt)
        rows.append(row)
        print(f.name, 'ACCEPT' if row['accepted'] else 'REJECT', row.get('view'), row.get('residual_px'), row['failures'])
    (out / 'side_views.json').write_text(json.dumps(dict(gate=GATE, views=rows), indent=1))


if __name__ == '__main__':
    main()
