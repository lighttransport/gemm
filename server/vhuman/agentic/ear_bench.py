"""3D ground-truth ear benchmark on held-out MetaHuman subjects (plan Stage A).

Per subject (from sampling.json held_out_ids, never used by the ear prior):
  fixture: studio renders front/+-40/ear close-ups for fitting, +-90 held out (EXR -> sRGB PNG, cameras.json 'vhuman');
  run: SAM 3 ear masks, reconstruct.py --ear-calibrated (also gives the GNM ear and the registration), prior_only;
  truth: the MetaHuman head mesh, ear region = MH triangles within 3 mm of the dense-ear binding samples.
Metrics per ear (fixture = MH frame, metres -> mm): accuracy ours->truth and completeness truth->ours (mean, p95),
normal angle at the closest truth point, the same after a per-ear rigid ICP (shape only, placement removed), held-out
silhouette IoU / centre offset and flipped triangles. Renders are synthetic MetaHuman images, not real photos.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

V1 = Path(os.environ.get('VHUMAN_MH_DATA', '/mnt/nvme01/data/vhuman-mh/v1'))
REPO = Path(__file__).resolve().parents[3]
FIT_VIEWS = dict(front='train', yaw_p40='train', yaw_m40='train', ear_left='train', ear_right='train',
                 yaw_p90='holdout', yaw_m90='holdout')


def held_out_ids():
    """Held-out subjects that have studio renders (some samples were generated without them)."""
    ids = json.loads((V1/'sampling.json').read_text())['held_out_ids']
    return [i for i in ids if all((V1/'samples'/i/'renders'/f'{n}__studio.exr').exists() for n in FIT_VIEWS)]


def make_fixture(sample_id, out):
    """Fixture JSON + sRGB PNGs from a MetaHuman sample's studio renders (exposure fixed by the front view)."""
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
    import cv2
    from ..reconstruction.reference import Camera
    S = V1/'samples'/sample_id; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    c = json.loads((S/'cameras.json').read_text()); head = np.array(c['targets']['head'])
    views, ref = [], None
    for name, role in FIT_VIEWS.items():
        im = cv2.imread(str(S/'renders'/f'{name}__studio.exr'), cv2.IMREAD_UNCHANGED)[..., :3].astype(np.float32)
        ref = ref or float(np.percentile(im, 99.5))
        x = np.clip(im/ref, 0, 1)
        srgb = np.where(x <= .0031308, x*12.92, 1.055*x**(1/2.4)-.055)
        p = out/f'{name}.png'; cv2.imwrite(str(p), np.rint(srgb*255).astype(np.uint8))
        v = c['cameras'][name]['vhuman']; W, H = v['size']
        cam = Camera(v['focal_px'], W/2, H/2, np.array(v['origin']), np.array(v['rotation']))
        d = cam.origin-head
        views.append(dict(camera_id=name, image=str(p.resolve()), camera=cam.as_dict(), role=role,
                          yaw=float(np.degrees(np.arctan2(d[0], d[2]))),
                          pitch=float(np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2]))))))
    fx = dict(views=views, subject=sample_id, landmark_max_yaw=45., source='MetaHuman held-out studio renders (synthetic)')
    (out/'fixture.json').write_text(json.dumps(fx, indent=1))
    return out/'fixture.json'


def _surface_points(v, f, n_points, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b-a, c-a); area = np.linalg.norm(fn, axis=1)
    pick = rng.choice(len(f), n_points, p=area/area.sum())
    r1, r2 = rng.random(n_points), rng.random(n_points)
    s = np.sqrt(r1)
    pts = a[pick]*(1-s)[:, None]+b[pick]*(s*(1-r2))[:, None]+c[pick]*(s*r2)[:, None]
    return pts, fn[pick]/np.maximum(area[pick], 1e-18)[:, None]


def truth_ears(sample_id, *, radius=.003, n_points=40000, seed=0):
    """Ground-truth ear surface samples per side ('left' = +x = subject-left): points + outward normals."""
    from scipy.spatial import cKDTree
    from ..metahuman import samples as S, ear_prior_fit as EPF
    s = S.load_sample(V1/'samples'/sample_id)
    v, f = s['face']['head']
    v = S.to_vhuman(v).astype(np.float64)
    key = EPF.sample_ear(EPF.dense_binding(), v)
    tree = cKDTree(key); rng = np.random.default_rng(seed)
    out = {}
    for side, sign in (('left', 1), ('right', -1)):
        keep = (tree.query(v[f].mean(1))[0] < radius) & (sign*v[f][:, :, 0].mean(1) > 0)
        pts, nrm = _surface_points(v, f[keep], n_points, rng)
        out[side] = dict(points=pts, normals=nrm, triangles=int(keep.sum()))
    return out


def our_ears(h, positions):
    """Our dense ear per side (non-band vertices): points, vertex normals, and surface samples for completeness."""
    from . import ear_mvs as M
    out = {}
    band = h['topo']['vertex_in_band']
    for name in ('left', 'right'):
        k, tri, _ = M.side_data(h, positions, name)
        p = positions[k]; n = M.normals(p, tri)
        ear = ~band[k]
        side = 'left' if p[ear, 0].mean() > 0 else 'right'
        et = tri[ear[tri].all(1)]
        remap = -np.ones(len(k), int); remap[np.flatnonzero(ear)] = np.arange(ear.sum())
        sp, _ = _surface_points(p, tri[ear[tri].all(1)], 20000, np.random.default_rng(1))
        out[side] = dict(points=p[ear], normals=n[ear], samples=sp, triangles=len(et))
    return out


def icp(src, dst_tree, dst, iters=30):
    """Rigid ICP (no scale) of src onto dst; returns moved src."""
    cur = src.copy()
    for _ in range(iters):
        _, j = dst_tree.query(cur)
        a, b = cur-cur.mean(0), dst[j]-dst[j].mean(0)
        U, _, Vt = np.linalg.svd(a.T@b)
        R = (U@np.diag([1, 1, np.sign(np.linalg.det(U@Vt))])@Vt).T
        cur = (cur-cur.mean(0))@R.T+dst[j].mean(0)
    return cur


def compare(ours, truth):
    from scipy.spatial import cKDTree
    t = cKDTree(truth['points'])
    out = {}
    for tag, p in (('raw', ours['points']), ('shape', None)):
        if p is None:
            p = icp(ours['points'], t, truth['points'])
            shift = p-ours['points']
            samples = ours['samples']+shift.mean(0)   # completeness after ICP: translate samples approximately
        else:
            samples = ours['samples']
        d, j = t.query(p)
        dc = cKDTree(p if tag == 'shape' else ours['points']).query(truth['points'])[0]
        dc = np.minimum(dc, cKDTree(samples).query(truth['points'])[0])
        cos = np.abs((ours['normals']*truth['normals'][j]).sum(1)) if tag == 'raw' else None
        out[tag] = dict(acc_mm=float(1e3*d.mean()), acc_p95_mm=float(1e3*np.percentile(d, 95)),
                        comp_mm=float(1e3*dc.mean()), comp_p95_mm=float(1e3*np.percentile(dc, 95)))
        if cos is not None:
            out[tag]['normal_deg_median'] = float(np.degrees(np.arccos(np.clip(np.median(cos), -1, 1))))
    return out


def _run(cmd, log):
    with open(log, 'a') as fh:
        subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO,
                       env=dict(os.environ, PYTHONPATH=str(REPO), TMPDIR=str(REPO/'tmp')))


def run_subject(sample_id, root, *, cpu_python, sam3_python, render=False, log=print, head_init='surface', portrait_only=False):
    from . import ear_eval as E, ear_place as EP
    from ..face_parsing import FaceParser
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    fx_path = make_fixture(sample_id, root/'fixture')
    logf = root/'run.log'
    if not (root/'sam3').exists():
        _run([sam3_python, 'server/vhuman/agentic/sam3_ears.py', '--fixture', str(fx_path), '--out', str(root/'sam3')], logf)
    recon = root/'recon'
    cmd = [cpu_python, '-m', 'server.vhuman.agentic.reconstruct', '--front', str(root/'fixture/front.png'),
           '--out', str(recon), '--quality', 'preview', '--resume', '--head-init', head_init]
    if portrait_only:
        cmd += ['--stage', 'geometry', '--no-ear-prior']
    else:
        cmd += ['--ear-calibrated', str(fx_path), '--ear-masks', str(root/'sam3')]
    if render:
        cmd += ['--render', 'ear_left', '--render', 'ear_right']
    _run(cmd, logf)
    geometry = recon/'geometry/reconstruction/front/geometry.npz'
    if portrait_only:
        reg = E.register(json.loads(fx_path.read_text()), geometry)
        (root/'registration.json').write_text(json.dumps(reg, indent=1))
        h = EP.build_head(geometry, reg, EP.BV2['band'])
    else:
        cal = sorted(recon.glob('ear_calibrated_v*'))[-1]
        reg = json.loads((cal/'registration.json').read_text())
        z = np.load(cal/'ear_place.npz')
        h = EP.build_head(geometry, reg, float(z['band_m']))
    prior_dir = root/'prior'
    if portrait_only or not (prior_dir/'ear_place.npz').exists():
        prior_dir.mkdir(parents=True, exist_ok=True)
        EP.prior_only(recon, prior_dir, log=lambda *a: None, export_scene=not portrait_only)
    zp = np.load(prior_dir/'ear_place.npz')
    # prior_only works in the reconstruction frame, where the metric band gives a different dense topology than the
    # registered (rescaled) calibrated head: score it on its own head moved into the MetaHuman frame.
    hp = EP.build_head(geometry, EP.IDENTITY, float(zp['band_m']))
    if len(hp['topo']['base']) != len(zp['positions']):
        raise ValueError('prior output does not match its own head topology')
    hp = dict(hp, full=E.transform(hp['full'], reg), topo=dict(hp['topo'], base=E.transform(hp['topo']['base'], reg)))
    prior_pos = E.transform(zp['positions'], reg)
    methods = dict(gnm=(h, h['topo']['base']), prior=(hp, prior_pos))
    if not portrait_only:
        methods['gnm'] = (h, z['base'])
        methods['calibrated'] = (h, z['positions'])
    truth = truth_ears(sample_id)
    fx = json.loads(fx_path.read_text())
    masks = E.EarMasks(FaceParser(), root/'sam3')
    res = dict(subject=sample_id)
    for m, (hh, pos) in methods.items():
        ours = our_ears(hh, pos)
        nat = hh['topo']['native_count']; allb = np.r_[hh['full'], hh['topo']['base']]; allp = allb.copy(); allp[nat:] = pos
        from ..reconstruction import ear_mesh as em
        res[m] = dict({s: compare(ours[s], truth[s]) for s in ('left', 'right')},
                      silhouette=EP.score(fx, hh, pos, masks),
                      flipped=int((em.oriented_area_ratio(allb, allp, hh['topo']['triangles']) < 0).sum()))
    (root/'bench.json').write_text(json.dumps(res, indent=1))
    log(sample_id, {m: {s: round(res[m][s]['raw']['acc_mm'], 2) for s in ('left', 'right')} for m in methods})
    return res


def table(results):
    rows = []
    methods = [m for m in ('gnm', 'prior', 'calibrated') if all(m in r for r in results)]
    for m in methods:
        vals = {}
        for key, f in (('acc', lambda c: c['raw']['acc_mm']), ('acc95', lambda c: c['raw']['acc_p95_mm']),
                       ('comp', lambda c: c['raw']['comp_mm']), ('normal', lambda c: c['raw']['normal_deg_median']),
                       ('shape_acc', lambda c: c['shape']['acc_mm']), ('shape_comp', lambda c: c['shape']['comp_mm'])):
            vals[key] = float(np.mean([f(r[m][s]) for r in results for s in ('left', 'right')]))
        vals['iou'] = float(np.mean([x['ear_iou'] for r in results for x in r[m]['silhouette']]))
        vals['flipped'] = float(np.mean([r[m]['flipped'] for r in results]))
        rows.append((m, vals))
    head = 'method      acc  acc95  comp  normal  shape_acc shape_comp  iou   flips'
    lines = [head]+[f'{m:<10} {v["acc"]:5.2f} {v["acc95"]:6.2f} {v["comp"]:5.2f} {v["normal"]:6.1f}  {v["shape_acc"]:8.2f} '
                    f'{v["shape_comp"]:9.2f}  {v["iou"]:.3f} {v["flipped"]:6.1f}' for m, v in rows]
    return '\n'.join(lines), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=REPO/'tmp/ear_bench')
    ap.add_argument('--subjects', type=int, default=5)
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--head-init', choices=['surface', 'gmr', 'uika', 'uika-flame', 'gmr-uika', 'uika-gnm'], default='surface')
    ap.add_argument('--cpu-python', default=str(REPO/'tmp/vhuman-cpu-venv/bin/python'))
    ap.add_argument('--sam3-python', default=str(REPO/'tmp/sam3-venv/bin/python'))
    ap.add_argument('--portrait-only', action='store_true', help='skip calibrated fitting and scene export')
    a = ap.parse_args()
    if a.portrait_only and a.render:
        ap.error('--portrait-only cannot render a scene')
    ids = a.ids or held_out_ids()[:a.subjects]
    results, failed = [], []
    for sid in ids:
        try:
            results.append(run_subject(sid, a.out/sid, cpu_python=a.cpu_python, sam3_python=a.sam3_python, render=a.render, head_init=a.head_init, portrait_only=a.portrait_only))
        except Exception as e:   # keep going; the table reports what finished
            import traceback
            traceback.print_exc()
            print(sid, 'FAILED', repr(e), flush=True)
            failed.append(dict(subject=sid, error=repr(e)[:300]))
    text, rows = table(results)
    print(text)
    (a.out/'table.txt').write_text(text+'\n')
    (a.out/'summary.json').write_text(json.dumps(dict(subjects=[r['subject'] for r in results], failed=failed, rows=rows), indent=1))


if __name__ == '__main__':
    main()
