"""Lay out MARCUS outputs as tmp/ear_bench_<mode>/<sid> runs that uika_appearance can score.

MARCUS geometry (HiFi3D++, posed in its own camera frame) is aligned to the gmr2 fitted head
(`captured` frame of reconstruction/front/geometry.npz) by a trimmed similarity ICP, then gmr2's
registration.json carries it into the MetaHuman ground-truth frame. Nothing in server/vhuman is
modified; this needs only numpy, scipy and pillow (any vhuman venv).

  python -m server.marcus.bench --marcus tmp/marcus_bench          # write ear_bench_marcus*
  python -m server.marcus.bench --score --device rocm              # + uika_appearance scores
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

IDS = ['mh_000000', 'mh_000001', 'mh_000002', 'mh_000031', 'mh_000258']
FIT = Path('recon/geometry/reconstruction/front')


def umeyama(src, dst, w=None):
    w = np.ones(len(src)) if w is None else w
    w = w/w.sum()
    ms, md = w@src, w@dst
    a, b = src-ms, dst-md
    u, s, vt = np.linalg.svd((b*w[:, None]).T@a)
    d = np.diag([1, 1, np.sign(np.linalg.det(u@vt))])
    r = u@d@vt
    scale = (s*np.diag(d)).sum()/(w@(a*a).sum(1))
    return scale, r, md-scale*r@ms


def icp(src, dst, scale, rot, trans, iters=40, keep=.8, free_scale=False):
    """Trimmed ICP. With free_scale, correspondences run both ways (src->dst and the dst patch
    near src -> src) so the similarity cannot shrink onto a point."""
    tree = cKDTree(dst)
    for _ in range(iters):
        x = scale*src@rot.T+trans
        dist, idx = tree.query(x)
        sel = dist <= np.quantile(dist, keep)
        a, b = src[sel], dst[idx[sel]]
        if free_scale:
            near = np.unique(idx[sel])
            back_d, back_i = cKDTree(x).query(dst[near])
            ok = back_d <= np.quantile(back_d, keep)
            a, b = np.concatenate([a, src[back_i[ok]]]), np.concatenate([b, dst[near[ok]]])
            scale, rot, trans = umeyama(a, b)
        else:
            _, rot, _ = umeyama(a*scale, b)
            trans = b.mean(0)-scale*a.mean(0)@rot.T
    x = scale*src@rot.T+trans
    dist = tree.query(x)[0]
    return scale, rot, trans, float(np.sqrt(np.mean(np.sort(dist)[:int(keep*len(dist))]**2)))


def face_region(v, keypoints):
    """MARCUS vertices within the landmark hull's bounding sphere: face, not scalp/neck."""
    k = v[keypoints]
    c = k.mean(0)
    return v[np.linalg.norm(v-c, axis=1) < 1.1*np.linalg.norm(k-c, axis=1).max()]


def align(mesh, gmr):
    """Similarity mapping MARCUS posed vertices onto the gmr2 captured head.

    Scale starts from the head-width ratio, rotation from the best of four axis flips under rigid
    ICP; scale is then refined with bidirectional correspondences."""
    v = mesh['vertices'].astype(float)
    src = face_region(v, mesh['keypoints'])
    dst = gmr['captured'][0].astype(float)
    s0 = np.ptp(dst[:, 0])/np.ptp(v[:, 0])
    best = None
    for seed in (Rotation.identity(), Rotation.from_euler('y', 180, degrees=True),
                 Rotation.from_euler('x', 180, degrees=True), Rotation.from_euler('z', 180, degrees=True)):
        r = seed.as_matrix()
        # put the face patch at the front (max along the axis the gmr head faces is unknown: try centroid)
        t = dst.mean(0)-s0*r@v.mean(0)
        res = icp(src, dst, s0, r, t)
        if best is None or res[3] < best[3]:
            best = res
    return icp(src, dst, *best[:3], free_scale=True)


def write_run(root, mode, sid, mdir, texture, gmr_mode):
    gdir = root/f'ear_bench_{gmr_mode}'/sid
    out = root/f'ear_bench_{mode}'/sid
    (out/FIT).mkdir(parents=True, exist_ok=True)
    mesh = dict(np.load(mdir/'mesh.npz'))
    with np.load(gdir/FIT/'geometry.npz') as z:
        gmr = dict(captured=z['captured'], scale=z['scale'], rotation=z['rotation'])
    scale, rot, trans, rms = align(mesh, gmr)
    v = (scale*mesh['vertices']@rot.T+trans).astype(np.float32)
    faces = mesh['faces'].astype(np.int32)
    uv = mesh['uvs'][mesh['face_uvs']].astype(np.float32)  # (F, 3, 2), upstream convention: v up
    uv[..., 1] = 1-uv[..., 1]  # vhuman rasterizer samples images top-down (verified against the GLB export)
    np.savez_compressed(out/FIT/'geometry.npz', captured=v[None], neutral=v, triangles=faces, triangle_uvs=uv,
                        scale=gmr['scale'], rotation=gmr['rotation'])
    Image.open(mdir/texture).convert('RGB').save(out/FIT/'skin_basecolor.png')
    shutil.copy(gdir/'registration.json', out/'registration.json')
    (out/'marcus.json').write_text(json.dumps(dict(source=str(mdir), texture=texture, from_mode=gmr_mode,
                                                   icp_scale=scale, icp_rotation=rot.tolist(),
                                                   icp_translation=trans.tolist(), face_rms=rms,
                                                   scale_vs_width=scale*np.ptp(mesh['vertices'][:, 0])/np.ptp(gmr['captured'][0][:, 0])), indent=1))
    return rms


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('tmp'))
    p.add_argument('--marcus', type=Path, default=Path('tmp/marcus_bench'), help='run_marcus outputs, one dir per id')
    p.add_argument('--ids', nargs='+', default=IDS)
    p.add_argument('--gmr-mode', default='gmr2', help='registered run whose head anchors the alignment')
    p.add_argument('--score', action='store_true', help='then run uika_appearance on the runs')
    p.add_argument('--device', choices=['cpu', 'rocm'], default='cpu')
    p.add_argument('--prefix', default='marcus', help='mode name prefix (e.g. marcusn for the native RDNA4 port)')
    p.add_argument('--extra-modes', nargs='*', default=[], help='more existing ear_bench_* modes to score alongside')
    p.add_argument('--appearance-out', type=Path, help='scorer output dir (default <root>/marcus_appearance)')
    a = p.parse_args()
    variants = {a.prefix: 'albedo_align.png', f'{a.prefix}-albedo': 'albedo.png', f'{a.prefix}-delight': 'delight.png',
                f'{a.prefix}-unwrap': 'unwrap.png'}
    report = {}
    for sid in a.ids:
        mdir = a.marcus/sid
        for mode, tex in variants.items():
            if (mdir/tex).exists():
                rms = write_run(a.root, mode, sid, mdir, tex, a.gmr_mode)
        report[sid] = rms
        print(f'{sid}: face ICP trimmed RMS {rms*1e3:.2f} mm', '(FLAG > 5 mm)' if rms > .005 else '')
    (a.marcus/'align.json').write_text(json.dumps(report, indent=1))
    if a.score:
        modes = [a.gmr_mode, 'uika-flame', *a.extra_modes, *[m for m in variants if (a.root/f'ear_bench_{m}').exists()]]
        import subprocess, sys
        subprocess.run([sys.executable, '-m', 'server.vhuman.agentic.uika_appearance', '--root', str(a.root),
                        '--out', str(a.appearance_out or a.root/'marcus_appearance'), '--device', a.device, '--ids', *a.ids,
                        '--modes', *modes], check=True)


if __name__ == '__main__':
    main()
