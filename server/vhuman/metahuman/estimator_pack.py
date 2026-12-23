"""Host side of the one-light-at-a-time MetaHuman renders: starts the UE sessions and turns their raw images into training folders.

usage (repository root, tmp/vhuman-cpu-venv/bin/python -m server.vhuman.metahuman.estimator_pack ...):
  render --ids a,b | --pilot | --all --eula-accepted   short UE sessions under the GPU locks, packing on the side; resumable
  pack                                                 convert finished raw looks that are still waiting
  verify [--ids a,b]                                   read every file of the finished looks again
  status                                               counts, sizes, seconds and what failed

<root>/<split>/<look_id>/            written to <root>/_tmp first and renamed, so a look folder is complete or absent
  look.json      every parameter of the look (head, coefficients, eyes, skin, make-up, grooms), render times, compression error
  cameras.json   {"cameras": {"c00": {"vhuman": {origin m, rotation rows right/up/back, focal_px, size}, "ue": {...}, ...}}}, like v1
  lights.json    {"cameras": {"c00": [14 lights in L00..L13 order]}}
  cNN_LMM.exr    scene-linear RGB with only light MM on, black background, half, DWAB
  cNN_albedo.exr linear base colour without any hair (also none painted into the skin), make-up and freckles kept, half, ZIP
  cNN_normal.exr unit normals with normal-map detail in camera space: x right, y up, z towards the camera; 0 off the head, half, ZIP
  cNN_masks.png  8-bit RGBA: R skin (face, ears, neck, scalp; hair does not cut into it), G facial hair, B scalp hair, A everything
                 that is not background, all as anti-aliased coverage 0..255
Radiance unit: a white matte card at the centre of the face, turned to the light, would have radiance 1 under every single light.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import PROJECT, UE_SCRIPTS
from .estimator_jobs import LIGHT_KINDS, OUT as JOBS, pilot
from .samples import V1

ROOT = JOBS.parent
GPU_LOCK = Path.home() / '.cache' / 'vhuman' / 'qwen-gpu.lock'
MAPS = ('albedo', 'normal', 'paint', 'skin', 'hair')      # columns of maps.exr (ue_scripts/render_lights.py)
GRID = 4
LIT_LEVEL = 45.                                           # OpenEXR DWA quality of the lit images; albedo and normals are lossless ZIP
MAX_CHANGE = dict(skin=.03, hair=.15)                     # allowed difference of the same view and light before and after all others
MAX_DARK = 3                                              # lights per camera that may miss everything in the picture
TRIAL_LOOKS = 10                                          # more than this needs --eula-accepted
CHUNK = 120                                               # looks are rendered in blocks that are each a fair mix of the whole list
MIN_FREE_GB = 25
# UE defaults that talk to the outside: usage statistics and crash reports to Epic, the connection check of the editor's home screen
OFFLINE = ('-ini:EditorSettings:[/Script/UnrealEd.AnalyticsPrivacySettings]:bSendUsageData=False',
           '-ini:EditorSettings:[/Script/UnrealEd.CrashReportsPrivacySettings]:bSendUnattendedBugReports=False',
           '-ini:Engine:[ConsoleVariables]:HomeScreen.EnableHomeScreen=0')


# --- images -------------------------------------------------------------------------------------------------------------------

def read_half(path):
    """Channels-last half array of an EXR, stored colour order R,G,B(,A)."""
    import OpenEXR
    ch = OpenEXR.File(str(path)).parts[0].channels
    key = next((k for k in ('RGBA', 'RGB') if k in ch), None)
    return ch[key].pixels if key else np.stack([ch[c].pixels for c in 'RGBA' if c in ch], -1)


def write_half(path, rgb, level=None):
    """R, G, B half EXR: DWAB of the given level, ZIP without one."""
    import OpenEXR
    header = dict(type=OpenEXR.scanlineimage, compression=OpenEXR.ZIP_COMPRESSION if level is None else OpenEXR.DWAB_COMPRESSION)
    if level is not None:
        header['dwaCompressionLevel'] = float(level)
    OpenEXR.File(header, {c: np.ascontiguousarray(rgb[..., i], np.float16) for i, c in enumerate('RGB')}).write(str(path))


def cut(atlas, col, row, size):
    return atlas[size*row:size*(row+1), size*col:size*(col+1), :3]


def unpremultiply(rgb, cover):
    """Mean over the covered part of each pixel; 0 where (almost) nothing is covered."""
    c = np.clip(cover, 0, 1)[..., None]
    return np.where(c > .02, rgb/np.maximum(c, .02), 0.).astype(np.float32)


def camera_normals(world, cover, rotation):
    """UE world normals averaged over a pixel -> camera space (right, up, back). UE writes (-1,-1,-1)/sqrt(3) where nothing is."""
    n = np.asarray(world, np.float32)+(1-np.clip(cover, 0, 1))[..., None]/np.sqrt(3, dtype=np.float32)
    n = n[..., [0, 2, 1]] @ np.asarray(rotation, np.float32).T                       # UE (left, facing, up) -> vhuman (left, up, facing) -> camera
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where((length > .05) & (cover[..., None] > .02), n/np.maximum(length, 1e-6), 0.).astype(np.float32)


def paint_cover(base, coded, cover):
    """Coverage of the hair painted into the skin colour: (facial, scalp). base and coded are the same view without the paint and
    with it in pure red and pure green: coded = (1-f-s) base + f (1,0,0) + s (0,1,0). Least squares over the three channels."""
    c = np.maximum(np.clip(cover, 0, 1), .02)[..., None]; b, d = base/c, (coded-base)/c
    a11 = (1-b[..., 0])**2+b[..., 1]**2+b[..., 2]**2; a22 = b[..., 0]**2+(1-b[..., 1])**2+b[..., 2]**2
    a12 = -(1-b[..., 0])*b[..., 0]-(1-b[..., 1])*b[..., 1]+b[..., 2]**2
    r1 = (1-b[..., 0])*d[..., 0]-b[..., 1]*d[..., 1]-b[..., 2]*d[..., 2]; r2 = -b[..., 0]*d[..., 0]+(1-b[..., 1])*d[..., 1]-b[..., 2]*d[..., 2]
    det = np.maximum(a11*a22-a12**2, 1e-4)
    f, s = (r1*a22-r2*a12)/det, (r2*a11-r1*a12)/det
    f, s = [np.where((cover > .5) & (x > .02), np.clip(x, 0, 1), 0.).astype(np.float32) for x in (f, s)]
    k = np.maximum(f+s, 1.)
    return f/k, s/k


def masks(skin, hair, paint):
    """8-bit R skin, G facial hair, B scalp hair, A alpha. skin, hair: matte images; paint: (facial, scalp) seen between strands."""
    f, s, rest = np.moveaxis(np.clip(hair, 0, 1), -1, 0)
    m = np.stack([skin[..., 0], f+rest*paint[0], s+rest*paint[1], f+s+rest], -1)
    return (np.clip(m, 0, 1)*255+.5).astype(np.uint8)


# --- one look -----------------------------------------------------------------------------------------------------------------

def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1)+'\n')


def head_params(look):
    read = lambda head: json.loads((V1/'samples'/head/'params.json').read_text())
    p = read(look['head_id']); eyes = p['eyes'] if look['eyes_from'] == look['head_id'] else read(look['eyes_from'])['eyes']
    if hashlib.sha256(json.dumps(p['coefficients']).encode()).hexdigest() != look['coefficients_sha256']:
        raise ValueError(f'{look["look_id"]}: head {look["head_id"]} changed since the job list was made')
    return dict(coefficients=p['coefficients'], eyes=eyes)


def error_on(a, b, where):
    """Relative error of the mean over the channels, only where the picture is not almost black."""
    a, b = a.astype(np.float32), b.astype(np.float32); lum = a.mean(-1); sel = where & (lum > .02)
    if sel.sum() < 100:
        return None
    e = np.abs(a-b).mean(-1)[sel]/lum[sel]
    return [float(np.median(e)), float(np.percentile(e, 99))]


def change(a, b, where):
    """Mean absolute difference relative to the mean brightness."""
    a, b = a.astype(np.float32)[where], b.astype(np.float32)[where]
    return float(np.abs(a-b).mean()/max(a.mean(), 1e-4)) if where.sum() > 100 else 0.


def convert(look, raw, out, size, params, source=None):
    """Raw folder of one look -> finished folder `out` (must be empty). Raises when something is wrong with the images."""
    import cv2
    raw, out = Path(raw), Path(out); rec = json.loads((raw/'record.json').read_text())
    if not rec.get('ok'):
        raise ValueError('raw look is not finished')
    maps, cams = read_half(raw/'maps.exr'), sorted(look['cameras']); stats = {}; lit_err = []; brows = scalp = 0.; first, repeat = None, {}
    for row, name in enumerate(cams):
        t = {m: cut(maps, col, row, size).astype(np.float32) for col, m in enumerate(MAPS)}
        cover = np.clip(t['skin'].sum(-1), 0, 1)
        base = np.clip(t['albedo'], 0, None); albedo = np.clip(unpremultiply(base, cover), 0, 1)
        normal = camera_normals(t['normal'], cover, look['cameras'][name]['vhuman']['rotation'])
        paint = paint_cover(base, t['paint'], cover); m = masks(t['skin'], t['hair'], paint)
        share = m.astype(np.float32).mean((0, 1))/255; brows += share[1]; scalp += share[2]
        if share[0] < .03:
            raise ValueError(f'{name}: skin covers only {100*share[0]:.2f} % of the image')
        if (m[..., 3].astype(int) < m[..., 0].astype(int)-3).mean() > 1e-4:
            raise ValueError(f'{name}: alpha does not cover the skin')
        write_half(out/f'{name}_albedo.exr', albedo); write_half(out/f'{name}_normal.exr', normal)
        cv2.imwrite(str(out/f'{name}_masks.png'), m[..., [2, 1, 0, 3]], [cv2.IMWRITE_PNG_COMPRESSION, 6])
        lit = read_half(raw/f'{name}.exr'); skin = (m[..., 0] > 250) & (m[..., 1:3].max(-1) == 0)
        if not np.isfinite(lit).all():
            raise ValueError(f'{name}: not finite')
        empty = cv2.erode((m[..., 3] == 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0     # not right at the outline: a hair tip on 1/500 of a pixel still shines in a rim light
        first = first or (np.clip(cut(lit, 0, 0, size), 0, None), skin, m[..., 2] > 128)
        if row == len(cams)-1:                                                   # L00 of the first camera, taken again at the end
            again = np.clip(cut(lit, len(LIGHT_KINDS) % GRID, len(LIGHT_KINDS)//GRID, size), 0, None)
            repeat = dict(skin=round(change(first[0], again, first[1]), 5), hair=round(change(first[0], again, first[2]), 5))
            if repeat['skin'] > MAX_CHANGE['skin'] or repeat['hair'] > MAX_CHANGE['hair']:
                raise ValueError(f'the look changed while it was rendered: {repeat}')
        dark = 0
        for i in range(len(LIGHT_KINDS)):
            x = np.clip(cut(lit, i % GRID, i//GRID, size), 0, None); dark += bool(x.max() < .005)
            if x.max() > 2000:
                raise ValueError(f'{name} light {i}: brightest value {x.max():.4g}')
            if dark > MAX_DARK:                                                      # a few: behind the head, or a close-up inside the blocker's shadow
                raise ValueError(f'{name}: {dark} of the first {i+1} lights reach nothing')
            if empty.any() and x[empty].max() > .02:                             # a visible blocker or a stray object
                raise ValueError(f'{name} light {i}: something is lit in the background ({x[empty].max():.3g})')
            write_half(out/f'{name}_L{i:02d}.exr', x, LIT_LEVEL)
            y = read_half(out/f'{name}_L{i:02d}.exr'); e = error_on(x, y, skin)
            if y.shape != x.shape or not np.isfinite(y).all():
                raise ValueError(f'{name} light {i}: written file is broken')
            if e:
                lit_err.append(e)
        stats[name] = dict(mean_coverage=dict(zip(('skin', 'facial_hair', 'scalp_hair', 'alpha'), [round(float(v), 5) for v in share])),
                           painted=dict(facial=round(float(paint[0].mean()), 5), scalp=round(float(paint[1].mean()), 5)))
    if brows == 0 or ('Hair' in look['grooms'] and scalp < .001):
        raise ValueError(f'hair is missing in the mattes: facial {brows:.5f}, scalp {scalp:.5f}')
    err = np.median(lit_err, 0) if lit_err else [0., 0.]
    write_json(out/'cameras.json', dict(id=look['look_id'], size=size, cameras=look['cameras']))
    write_json(out/'lights.json', dict(id=look['look_id'], units='vhuman metres: x subject left, y up, z facing; rect lights shine along direction', cameras=look['lights']))
    keep = {k: v for k, v in look.items() if k not in ('cameras', 'lights')}
    write_json(out/'look.json', dict(keep, face_texture_index=look['skin']['face_texture_index'], **params, source=source or {}, render_seconds=rec.get('seconds'), images=stats, repeat_error=repeat,
                                     lit_error=dict(median=round(float(err[0]), 5), p99=round(float(err[1]), 5), level=LIT_LEVEL, note='relative, skin pixels brighter than .02, median over the images')))


def pack_look(look, size, root=ROOT, raw_root=None, params=None, source=None):
    """Convert, verify, publish by rename, then remove the raw files that were used. Returns (look_id, 'ok'|error, bytes, seconds)."""
    lid, t0 = look['look_id'], time.time(); root = Path(root); raw = Path(raw_root or root/'_raw')/lid; final = root/look['split']/lid
    if final.exists():
        return lid, 'exists', 0, 0.
    tmp = root/'_tmp'/f'{lid}.{os.getpid()}'
    try:
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        convert(look, raw, tmp, size, params or head_params(look), source); verify_look(tmp, look, size)
        n = sum(f.stat().st_size for f in tmp.iterdir()); final.parent.mkdir(parents=True, exist_ok=True); tmp.rename(final)
    except Exception as e:      # noqa: BLE001
        shutil.rmtree(tmp, ignore_errors=True); why = f'{type(e).__name__}: {e}'
        old = json.loads((raw/'record.json').read_text()) if (raw/'record.json').is_file() else {}
        if raw.is_dir():                                                         # the next session renders it again
            write_json(raw/'record.json', dict(old, ok=False, error='pack: '+why))
        return lid, why, 0, time.time()-t0
    for f in [f'{c}.exr' for c in look['cameras']]+['maps.exr', 'record.json']:
        (raw/f).unlink(missing_ok=True)
    if not any(raw.iterdir()):
        raw.rmdir()
    return lid, 'ok', n, time.time()-t0


def verify_look(folder, look, size):
    """Every expected file is there, readable and of the right shape; raises otherwise."""
    import cv2
    folder = Path(folder); names = {'look.json', 'cameras.json', 'lights.json'}
    for c in look['cameras']:
        names |= {f'{c}_albedo.exr', f'{c}_normal.exr', f'{c}_masks.png'} | {f'{c}_L{i:02d}.exr' for i in range(len(LIGHT_KINDS))}
    have = {f.name for f in folder.iterdir()}
    if have != names:
        raise ValueError(f'missing {sorted(names-have)[:5]}, unexpected {sorted(have-names)[:5]}')
    lights = json.loads((folder/'lights.json').read_text())['cameras']
    for c in look['cameras']:
        if [l['kind'].split('+')[0] for l in lights[c]] != list(LIGHT_KINDS):
            raise ValueError(f'{c}: light kinds')
        m = cv2.imread(str(folder/f'{c}_masks.png'), cv2.IMREAD_UNCHANGED)
        if m is None or m.shape != (size, size, 4) or m.dtype != np.uint8:
            raise ValueError(f'{c}: masks')
        for f in [f'{c}_albedo.exr', f'{c}_normal.exr']+[f'{c}_L{i:02d}.exr' for i in range(len(LIGHT_KINDS))]:
            x = read_half(folder/f)
            if x.shape != (size, size, 3) or x.dtype != np.float16 or not np.isfinite(x).all():
                raise ValueError(f'{f}: shape {x.shape}, {x.dtype}')
        n = np.linalg.norm(read_half(folder/f'{c}_normal.exr').astype(np.float32), axis=-1)[m[..., 2] > 128]
        none = n == 0                       # at a crease two surfaces can face away from each other inside one pixel: no direction there
        if none.sum() > max(4, 1e-4*len(n)) or np.abs(n[~none]-1).max() > .01:
            raise ValueError(f'{c}: normals are not unit length')


# --- UE sessions --------------------------------------------------------------------------------------------------------------

def session(batch, folder, seconds):
    """One UE run under the machine-wide GPU lock and launch.py's own. Returns the script's result record (or {})."""
    folder.mkdir(parents=True, exist_ok=True); result = folder/'result.json'; result.unlink(missing_ok=True)
    write_json(folder/'batch.json', dict(batch, result=str(result), max_seconds=seconds))
    # UE on Linux reads UE-LocalDataCachePath with underscores: without this its cache fills the home disk. UE-CmdLineArgs is
    # appended to the command line, so launch.py stays as it is.
    env = dict(os.environ, UE_LocalDataCachePath=str(PROJECT.parent.parent/'DDC'), UE_CmdLineArgs=' '.join(OFFLINE))
    cmd = ['flock', '-w', '7200', str(GPU_LOCK), sys.executable, '-m', 'server.vhuman.metahuman.launch', str(UE_SCRIPTS/'render_lights.py'), str(folder/'batch.json'),
           '--result', str(result), '--timeout', str(seconds+600)]
    subprocess.run(cmd, env=env, cwd=Path(__file__).resolve().parents[3])
    return json.loads(result.read_text()) if result.is_file() else {}


def order(looks):
    """Render order: blocks of whole heads that are each a fair mix, sorted by hairstyle and head inside: loading a hairstyle
    and fitting it to a head both take seconds, and UE reuses the fit only within a session."""
    def key(l):
        hair = l['grooms'].get('Hair', {}).get('asset', '')
        return hair, l['head_id'] if hair else '', l['grooms'].get('Beard', {}).get('asset', ''), l['look_id']
    mixed = sorted(looks, key=lambda l: (hashlib.sha256(l['head_id'].encode()).hexdigest(), l['look_id']))
    return [l for i in range(0, len(mixed), CHUNK) for l in sorted(mixed[i:i+CHUNK], key=key)]


def raw_record(raw, lid):
    try:
        return json.loads((raw/lid/'record.json').read_text())
    except (OSError, ValueError):
        return {}


def render(jobs_path, ids, *, root=ROOT, session_s=780, workers=5, additivity=None, max_tries=3):
    jobs = json.loads(Path(jobs_path).read_text()); size = jobs['size']; looks = {l['look_id']: l for l in jobs['looks']}; raw = root/'_raw'
    source = dict(jobs=str(jobs_path), jobs_sha256=hashlib.sha256(Path(jobs_path).read_bytes()).hexdigest(), seed=jobs['seed'], renderer='Unreal Engine 5.8.4 MetaHuman Character plugin')
    done = lambda i: (root/looks[i]['split']/i).exists()
    todo = [l['look_id'] for l in order([looks[i] for i in ids]) if not done(l['look_id'])]
    tries, busy, idle, n, t0 = {}, {}, 0, 0, time.time()
    print(f'{len(todo)} of {len(ids)} looks to do')
    with ProcessPoolExecutor(workers) as pool:
        def collect(wait=False):
            for lid in [i for i in ids if i not in busy and raw_record(raw, i).get('ok') and not done(i)]:
                busy[lid] = pool.submit(pack_look, looks[lid], size, root, raw, None, source)
            for lid, f in list(busy.items()):
                if wait or f.done():
                    _, state, n_bytes, sec = f.result(); del busy[lid]
                    print(f'  {lid}: {state}, {n_bytes/1e6:.1f} MB, packed in {sec:.1f} s', flush=True)

        collect(True)
        while True:
            left = [i for i in todo if not done(i) and tries.get(i, 0) < max_tries]
            if not left:
                break
            if shutil.disk_usage(root).free < MIN_FREE_GB*1e9:
                raise SystemExit(f'less than {MIN_FREE_GB} GB free on {root}: stopped')
            batch = dict(jobs=str(jobs_path), ids=left[:CHUNK], raw=str(raw), additivity={k: v for k, v in (additivity or {}).items() if k in left})
            folder = root/'_sessions'/time.strftime('%Y%m%d-%H%M%S')
            with ThreadPoolExecutor(1) as ue:
                run = ue.submit(session, batch, folder, session_s)
                while not run.done():
                    collect(); time.sleep(1)
                res = run.result()
            collect(True); n += 1
            for lid in batch['ids']:
                if raw_record(raw, lid).get('ok') is False:                      # failed in UE or while packing
                    tries[lid] = tries.get(lid, 0)+1
            good = sum(done(i) for i in batch['ids']); idle = 0 if good else idle+1
            print(f'session {n}: {good} looks finished, {time.time()-t0:.0f} s so far, stopped: {res.get("stopped", res.get("error", "end of list"))!s:.300}', flush=True)
            if idle >= 2:
                raise SystemExit('two sessions without a finished look: stopped, see '+str(folder))
    missing = [i for i in ids if not done(i)]
    print(f'done: {len(ids)-len(missing)} looks, {len(missing)} missing {missing[:10]}, {time.time()-t0:.0f} s')
    return not missing


def finished_looks(jobs, root=ROOT):
    return [l for l in jobs['looks'] if (root/l['split']/l['look_id']/'look.json').is_file()]


def status(jobs, root=ROOT):
    done = finished_looks(jobs, root); raw = root/'_raw'; out = {}
    for split in ('train', 'test'):
        ls = [l for l in done if l['split'] == split]
        out[split] = f'{len(ls)} of {sum(l["split"] == split for l in jobs["looks"])}'
    recs = [json.loads((root/l['split']/l['look_id']/'look.json').read_text()) for l in done]
    if recs:
        size = [sum(f.stat().st_size for f in (root/l['split']/l['look_id']).iterdir()) for l in done]; cams = sum(len(l['cameras']) for l in done)
        out.update(gigabytes=round(sum(size)/1e9, 2), megabytes_per_camera=round(sum(size)/1e6/cams, 2), lit_error_median=float(np.median([r['lit_error']['median'] for r in recs])),
                   seconds_per_look={k: round(float(np.mean([r['render_seconds'][k] for r in recs])), 2) for k in ('dress', 'settle', 'lit', 'maps', 'total')})
    out['raw_waiting'] = sum(bool(raw_record(raw, d.name).get('ok')) for d in raw.iterdir()) if raw.is_dir() else 0
    out['failed'] = {d.name: raw_record(raw, d.name).get('error', '')[-200:] for d in raw.iterdir() if raw_record(raw, d.name).get('ok') is False} if raw.is_dir() else {}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('command', choices=('render', 'pack', 'verify', 'status')); ap.add_argument('--jobs', type=Path, default=JOBS); ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--ids', default=''); ap.add_argument('--pilot', action='store_true'); ap.add_argument('--all', action='store_true')
    ap.add_argument('--eula-accepted', action='store_true', help="the user has accepted Epic's current EULA (needed for more than %d looks)" % TRIAL_LOOKS)
    ap.add_argument('--session-s', type=int, default=780, help='a UE session starts no new look after this many seconds'); ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--additivity', default='', help='look:camera,... that also get the all-lights-on test images (raw folder only)')
    a = ap.parse_args(); jobs = json.loads(a.jobs.read_text()); known = {l['look_id'] for l in jobs['looks']}
    ids = a.ids.split(',') if a.ids else list(pilot(jobs).values()) if a.pilot else sorted(known) if a.all else []
    if set(ids)-known:
        ap.error(f'unknown looks {sorted(set(ids)-known)}')
    if a.command == 'status':
        print(json.dumps(status(jobs, a.root), indent=1)); return
    if a.command == 'verify':
        looks = [l for l in finished_looks(jobs, a.root) if not ids or l['look_id'] in ids]
        with ProcessPoolExecutor(a.workers) as pool:
            for l, f in [(l, pool.submit(verify_look, a.root/l['split']/l['look_id'], l, jobs['size'])) for l in looks]:
                f.result()
        print(f'{len(looks)} looks are complete and readable'); return
    if a.command == 'pack':
        ids = [l['look_id'] for l in jobs['looks'] if raw_record(a.root/'_raw', l['look_id']).get('ok') and (not ids or l['look_id'] in ids)]
        with ProcessPoolExecutor(a.workers) as pool:
            for f in [pool.submit(pack_look, l, jobs['size'], a.root) for l in jobs['looks'] if l['look_id'] in ids]:
                print(*f.result())
        return
    if not ids:
        ap.error('render needs --ids, --pilot or --all')
    if len(ids) > TRIAL_LOOKS and not a.eula_accepted:
        ap.error(f"{len(ids)} looks: the full render needs the user to accept Epic's current EULA first, then add --eula-accepted")
    extra = {}
    for item in filter(None, a.additivity.split(',')):
        lid, cam = item.split(':'); extra.setdefault(lid, []).append(cam)
    sys.exit(0 if render(a.jobs, ids, root=a.root, session_s=a.session_s, workers=a.workers, additivity=extra) else 1)


if __name__ == '__main__':
    main()
