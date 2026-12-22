"""Estimator training images from Cycles, for what the UE set (ue_scripts/render_lights.py) lacks: bounced light, real rooms
(CC0 HDRIs), expressions, moles and age spots.

  python -m server.vhuman.metahuman.estimator_cycles --count 250 [--jobs 3] [--eula-accepted]      resumable, CPU only

Look k is a pure function of (seed, k): one of the training heads that have a UE front render (never a held-out head or a
held-out face texture), a fitted real expression at random strength and painted marks, seen in four rooms from four cameras
(preparing a head takes longer than rendering it). Written like the UE looks, <root>/train/room_KKKKK/ with cameras c00..c03, each
with a single light of kind "room".
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import DATASET_ROOT
from .estimator_pack import ROOT, TRIAL_LOOKS, unpremultiply, write_half, write_json
from .samples import V1

REPO = Path(__file__).resolve().parents[3]
HDRIS = Path(os.environ.get('VHUMAN_HDRI', '/mnt/nvme01/data/hdri-1k'))
FITS = REPO/'tmp/full12'                 # reconstructed portraits: a source of real expressions
SEED, SIZE, SAMPLES, VIEWS = 20261223, 768, 64, 4


def heads():
    """Training heads with a UE front render whose face texture is not a held-out one."""
    plan = json.loads((V1/'sampling.json').read_text()); held, held_tex = set(plan['held_out_ids']), set(plan['held_out_texture_indices']); out = []
    for sid in plan['render_ids']:
        if sid in held or not (V1/'samples'/sid/'renders/front__studio.exr').is_file():
            continue
        if face_texture(sid) not in held_tex:
            out.append(sid)
    return out


def face_texture(sid):
    """Index of the face texture a v1 head wears."""
    return int(json.loads((V1/'samples'/sid/'params.json').read_text())['skin']['face_texture_index'])


def expressions(root=FITS):
    """Expression coefficients fitted to real portraits (12 people, mostly smiles)."""
    out = {}
    for f in sorted(Path(root).glob('out_*/geometry/reconstruction/front/geometry.npz')):
        with np.load(f) as z:
            out[f.parts[-5][4:]] = z['gnm_expressions'][0].astype(float)
    return out


def paint_marks(rgb, rng):
    """Moles, age spots and freckles on an sRGB atlas (H, W, 3 float 0..1). Returns the painted atlas and what was added."""
    h, w = rgb.shape[:2]; out = rgb.copy(); mm = w/1024/.54                        # texels per millimetre on the face
    yy, xx = np.mgrid[:h, :w].astype(np.float32); done = dict(moles=0, spots=0, freckles=0)
    def dab(cx, cy, r, colour, soft):
        k = int(np.ceil(r*(1+soft)*1.6))+1; ys, xs = slice(max(int(cy)-k, 0), int(cy)+k+1), slice(max(int(cx)-k, 0), int(cx)+k+1)
        dy, dx = yy[ys, xs]-cy, xx[ys, xs]-cx; e = rng.uniform(.75, 1.3); a = rng.uniform(0, np.pi)
        d = np.hypot((np.cos(a)*dx+np.sin(a)*dy)*e, (np.cos(a)*dy-np.sin(a)*dx)/e)/r
        m = np.clip((1+soft-d)/(2*soft), 0, 1)[..., None]; out[ys, xs] = out[ys, xs]*(1-m*(1-colour))
    face = lambda: (rng.uniform(.25, .75)*w, rng.uniform(.2, .82)*h)
    for _ in range(int(rng.poisson(3))):
        dab(*face(), rng.uniform(.5, 2.2)*mm, np.array([.45, .36, .33])*rng.uniform(.7, 1.6), .25); done['moles'] += 1
    if rng.random() < .3:
        for _ in range(int(rng.integers(4, 20))):
            dab(*face(), rng.uniform(1., 5.)*mm, np.array([.86, .78, .72])*rng.uniform(.9, 1.1), .5); done['spots'] += 1
    if rng.random() < .3:
        c = np.array([.86, .76, .68])**rng.uniform(.5, 1.6)
        for _ in range(int(rng.integers(150, 900))):
            x, y = rng.normal(.5, .1)*w, rng.normal(.47, .08)*h
            if 4*mm < x < w-4*mm and 4*mm < y < h-4*mm:
                dab(x, y, rng.uniform(.25, .9)*mm, c*rng.uniform(.9, 1.08), .5); done['freckles'] += 1
    return np.clip(out, 0, 1), done


def express(candidate, out, coefficients):
    """Copy of a built head (compare_render.build_candidate) with an expression added to its captured pose."""
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); shutil.copytree(candidate, out)
    with np.load(out/'geometry.npz') as z:
        g = {k: z[k] for k in z.files}
    move = np.asarray(model.evaluate(g['gnm_identity'], coefficients)[0], float)-np.asarray(model.evaluate(g['gnm_identity'])[0], float)
    full = g['full_neutral']+float(g['scale'])*move@np.asarray(g['rotation'], float).T; ext = model.group('skin_exterior')
    g['full_captured'] = np.repeat(full[None], len(g['full_captured']), 0).astype(np.float32); g['captured'] = g['full_captured'][:, ext]
    g['gnm_expressions'] = np.repeat(np.asarray(coefficients, np.float32)[None], len(g['gnm_expressions']), 0)
    np.savez_compressed(out/'geometry.npz', **g)


def rehash(candidate):
    from ..reconstruction.provenance import sha256, validate_candidate
    m = json.loads((candidate/'manifest.json').read_text()); c = json.loads((candidate/'generated_skin.json').read_text())
    m['geometry_sha256'] = sha256(candidate/'geometry.npz')
    c.update(basecolor_sha256=sha256(candidate/'skin_basecolor.png'), source_geometry_sha256=m['geometry_sha256']); m['material']['synthetic_completion'] = c
    for name, obj in (('manifest.json', m), ('generated_skin.json', c), ('skin_material.json', m['material'])):
        write_json(candidate/name, obj)
    validate_candidate(candidate)


def plan(k, ids, rooms, faces, seed=SEED):
    rng = np.random.default_rng((seed, k)); ex = list(faces)[int(rng.integers(len(faces)))] if faces and rng.random() < .65 else None
    order = rng.permutation(len(rooms))[:VIEWS]
    views = [dict(hdri=str(rooms[int(r)]), hdri_rotation=float(rng.uniform(0, 360)), yaw=float(np.clip(rng.normal(0, 28), -70, 70)),
                  pitch=float(np.clip(rng.normal(0, 9), -22, 22)), focal_scale=float(rng.uniform(1., 1.7)), distance_scale=float(rng.uniform(.75, 1.4))) for r in order]
    return dict(name=f'room_{k:05d}', head=ids[int(rng.integers(len(ids)))], expression=ex, strength=float(rng.uniform(.25, .8)) if ex else 0.,
                marks=int(rng.integers(1 << 30)), views=views)


def pack(render, out, cam):
    """truth.exr and beauty.exr of one view -> <out>/<cam>_{L00,albedo,normal}.exr and _masks.png, the layout of estimator_pack. Returns the camera."""
    import cv2
    import OpenEXR
    ch = lambda f: {k: c.pixels for p in OpenEXR.File(str(f), separate_channels=True).parts for k, c in p.channels.items()}
    take = lambda c, *names: np.stack([next(v for k, v in c.items() if k == n or k.endswith('.'+n)) for n in names], -1).astype(np.float32)
    beauty, truth = ch(render/'beauty.exr'), ch(render/'truth.exr'); lit = take(beauty, 'R', 'G', 'B'); alpha = np.clip(take(beauty, 'A')[..., 0], 0, 1)
    albedo = unpremultiply(take(truth, 'albedo.R', 'albedo.G', 'albedo.B'), alpha); skin = np.clip(take(truth, 'skin.V')[..., 0] if any(k.endswith('skin.V') for k in truth) else take(truth, 'skin.X')[..., 0], 0, 1)
    camera = json.loads((render/'render_result.json').read_text())['camera']; n = take(truth, 'normal.X', 'normal.Y', 'normal.Z') @ np.asarray(camera['rotation'], np.float32).T
    length = np.linalg.norm(n, axis=-1, keepdims=True); n = np.where((length > .05) & (alpha[..., None] > .02), n/np.maximum(length, 1e-6), 0)
    zero = np.zeros_like(alpha); m = (np.stack([skin, zero, zero, alpha], -1)*255+.5).astype(np.uint8)
    write_half(out/f'{cam}_L00.exr', lit.astype(np.float16), 45.); write_half(out/f'{cam}_albedo.exr', albedo.astype(np.float16)); write_half(out/f'{cam}_normal.exr', n.astype(np.float16))
    cv2.imwrite(str(out/f'{cam}_masks.png'), m[..., [2, 1, 0, 3]])
    return camera


def make(job):
    item, root, scratch, faces, threads = job; out = Path(root)/'train'/item['name']; t0 = time.time()
    if out.exists():
        return item['name'], 'exists', 0.
    from ..reconstruction import offline_render as cycles
    from ..reconstruction.observations import sha256
    from .compare_render import RENDER, build_candidate
    work = Path(scratch)/item['name']; shutil.rmtree(work, ignore_errors=True)
    try:
        head = build_candidate(item['head']); cand = work/'head/reconstruction/mh'; cand.parent.mkdir(parents=True)
        express(head, cand, faces[item['expression']]*item['strength'] if item['expression'] else np.zeros(len(next(iter(faces.values())))))
        base = np.asarray(Image.open(cand/'skin_basecolor.png').convert('RGB'), np.float32)/255; painted, item['painted'] = paint_marks(base, np.random.default_rng(item['marks']))
        Image.fromarray((painted*255+.5).astype(np.uint8)).save(cand/'skin_basecolor.png'); rehash(cand)
        os.environ['OMP_NUM_THREADS'] = str(threads); options = {k: v for k, v in RENDER.items() if k not in ('preset', 'samples')}
        folder = work/'render'; keys = ('yaw', 'pitch', 'focal_scale', 'distance_scale'); first = item['views'][0]
        cycles.render(cand, folder, **dict(options, device='cpu', preset='draft', samples=SAMPLES, resolution=SIZE, lighting='hdri', hdri=first['hdri'],
                      hdri_rotation=first['hdri_rotation'], exposure=0., camera='front', head_fit=head.parents[1]/'fit.json', include_hair=False,
                      save_blend=False, skin_normal_map=True, truth=True, stage_only=True, **{k: first[k] for k in keys}))
        request = json.loads((folder/'request.json').read_text()); (folder/'cache').mkdir(exist_ok=True)
        env = dict(os.environ, **{k: str(folder/'cache') for k in ('TMPDIR', 'TEMP', 'TMP')})
        tmp = out.parent.parent/'_tmp'/f'{out.name}.{os.getpid()}'; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        lights, cameras = {}, {}
        for i, view in enumerate(item['views']):
            for f in ('beauty.exr', 'truth.exr', 'render_result.json'):
                (folder/f).unlink(missing_ok=True)
            record = dict(request['hdri'], path=view['hdri'], sha256=sha256(view['hdri']), rotation_deg=view['hdri_rotation'])
            (folder/'request.json').write_text(json.dumps(dict(request, hdri=record, **{k: view[k] for k in keys}), indent=2))
            with (folder/f'cycles_{i}.log').open('w') as log:
                subprocess.run([str(cycles.DEFAULT_BLENDER), '-b', '--factory-startup', '-t', str(threads), '--python-exit-code', '1', '--python',
                                str(Path(cycles.__file__).with_name('cycles_scene.py')), '--', str(folder/'request.json')], stdout=log, stderr=log, env=env, check=True)
            cam = f'c{i:02d}'; cameras[cam] = dict(vhuman=pack(folder, tmp, cam)); lights[cam] = [dict(kind='room', hdri=Path(view['hdri']).name, rotation_deg=view['hdri_rotation'])]
        write_json(tmp/'lights.json', dict(cameras=lights)); write_json(tmp/'cameras.json', dict(cameras=cameras)); write_json(tmp/'look.json', dict(item, source='Cycles'))
        out.parent.mkdir(parents=True, exist_ok=True); tmp.rename(out)
    except Exception as e:      # noqa: BLE001
        return item['name'], f'{type(e).__name__}: {e}'[:300], time.time()-t0
    shutil.rmtree(work, ignore_errors=True)
    return item['name'], 'ok', time.time()-t0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--count', type=int, required=True); p.add_argument('--first', type=int, default=0); p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--hdris', type=Path, default=HDRIS); p.add_argument('--jobs', type=int, default=3); p.add_argument('--threads', type=int, default=8)
    p.add_argument('--scratch', type=Path, default=Path('/mnt/nvme01/tmp/estimator_cycles'))
    p.add_argument('--eula-accepted', action='store_true', help=f'needed for more than {TRIAL_LOOKS} looks: the current Epic EULA has been accepted')
    a = p.parse_args(argv)
    if a.count > TRIAL_LOOKS and not a.eula_accepted:
        p.error(f'more than {TRIAL_LOOKS} looks need --eula-accepted (see the plan: accept the current Epic EULA first)')
    ids, faces = heads(), expressions(); rooms = sorted(f for f in a.hdris.iterdir() if f.suffix in ('.hdr', '.exr'))
    print(f'{len(ids)} heads, {len(faces)} expressions, {len(rooms)} rooms', flush=True)
    jobs = [(plan(k, ids, rooms, faces), a.root, a.scratch, faces, a.threads) for k in range(a.first, a.first+a.count)]; bad = 0
    with ProcessPoolExecutor(a.jobs) as pool:
        for name, state, seconds in pool.map(make, jobs):
            bad += state not in ('ok', 'exists'); print(f'{name} {state} {seconds:.0f} s', flush=True)
    sys.exit(bad > 0)


if __name__ == '__main__':
    main()
