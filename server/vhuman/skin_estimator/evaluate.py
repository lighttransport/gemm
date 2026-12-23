"""Image-space test of the estimated skin colour: no head fit, no texture atlas, every pixel has a known answer.

  python -m server.vhuman.skin_estimator.evaluate --out DIR [--sets v1 emily lights] [--weights RUN] [--atlas gmr2fab=DIR]

Sets
  v1      the 11 held-out MetaHuman heads of the texture data set, 3 views x 2 light rigs
  lights  held-out heads of estimator_v1/test under four light moods (soft, hard, key and fill, two colours)
  seen    the same with 49 of the training looks. Clearly better than `lights`: more looks would help; equal: more steps would
  emily   Digital Emily 2 (CC BY-NC-SA, test only, never for training): real photos of 7 calibrated cameras under soft light and a
          hard flash; the answer is her measured diffuse colour map rendered into each view. Its absolute scale is as published
Methods
  photo   the photo itself, i.e. nothing done
  NAME    --atlas NAME=DIR: a bake projected back into the v1 views by agentic/uika_appearance.py (bench heads only)
  model   --weights: the estimator (GPU); its answers are stored, so --score-only can repeat the scoring

Scores, on bare skin only
  lum    brightness factor (reported as a geometric mean error, 1 = right)
  R/G, B/G   |log| error of the median colour ratios
  dE     CIE76 against the true base colour
  soft   shading and shadow left over: spread of the 6 mm smoothed log-brightness error, x100
  tint   the same for the colour ratios, x100
  fine r, fine c   correlation and contrast ratio of the .35-1.5 mm detail
  shift  misalignment against the photo in pixels
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import DATA
from .data import LUM, LightMix, camera, linear, read_exr, srgb

EMILY = Path(os.environ.get('VHUMAN_EMILY', '/mnt/nvme02/data/vhuman/emily/extracted'))
V1 = Path(os.environ.get('VHUMAN_MH_V1', '/mnt/nvme01/data/vhuman-mh/v1'))
CACHE = Path(os.environ.get('VHUMAN_ESTIMATOR_TEST_CACHE', '/mnt/nvme01/data/vhuman-mh/estimator_test_cache'))
VIEWS = ('front', 'yaw_m40', 'yaw_p40')
MOODS = dict(soft=.1, hard=.35, fill=.7, two=.95)       # LightMix.recipe modes
GROUPS = (('dark', .08), ('medium', .20), ('light', 9.))
KEYS = ('lum', 'rg', 'bg', 'de', 'soft', 'tint', 'fine_r', 'fine_c', 'shift')
HEAD = ('lum x', 'R/G', 'B/G', 'dE', 'soft', 'tint', 'fine r', 'fine c', 'shift px')
GATES = (('lum', 'brightness factor', 1.35, 1), ('soft', 'shading left', 6.2, 1), ('fine_r', 'fine detail r', .5, -1))      # soft: 30 % below the bake of 2026-12 (8.9)


def tone_group(y):
    return next(n for n, top in GROUPS if y < top)


def smooth(x, m, s):
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)
    y = cv2.GaussianBlur(np.where(m if x.ndim == 2 else m[..., None], x, 0).astype(np.float32), (0, 0), s)
    return y/np.maximum(w if x.ndim == 2 else w[..., None], 1e-4)


def shift(a, b, m):
    """Sub-pixel offset between two linear images from their fine luminance detail inside the mask."""
    f = lambda x: np.log(np.maximum(x @ LUM, 1e-3)).astype(np.float32)
    hp = lambda y: ((y-smooth(y, m, 3.))*cv2.GaussianBlur(cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)).astype(np.float64)
    (dx, dy), _ = cv2.phaseCorrelate(hp(f(a)), hp(f(b)))
    return float(np.hypot(dx, dy))


def score(est, truth, skin, px_mm, photo=None):
    """est, truth: linear RGB; skin: bool mask of bare skin; px_mm: size of a pixel on the face."""
    from ..agentic.uika_appearance import fine_scores
    from ..reconstruction.view_acceptance import srgb_to_lab
    a, b = (np.maximum(np.median(x[skin], 0), 1e-4) for x in (est, truth))
    lab = [srgb_to_lab((np.clip(srgb(x[skin]), 0, 1)*255)[None])[0] for x in (est, truth)]
    out = dict(lum=float((a @ LUM)/(b @ LUM)), rg=float(abs(np.log(a[0]/a[1])-np.log(b[0]/b[1]))), bg=float(abs(np.log(a[2]/a[1])-np.log(b[2]/b[1]))),
               de=float(np.linalg.norm(lab[0]-lab[1], axis=-1).mean()))
    err = np.log(np.maximum(est, 2e-3))-np.log(np.maximum(truth, 2e-3))
    y = np.log(np.maximum(est @ LUM, 2e-3))-np.log(np.maximum(truth @ LUM, 2e-3)); s = 6/px_mm
    out['soft'] = float(np.std(smooth(y, skin, s)[skin]))*100
    out['tint'] = float(np.hypot(*(np.std(smooth(err[..., c]-err[..., 1], skin, s)[skin]) for c in (0, 2))))*100
    out.update(fine_scores(truth, est, skin, px_mm, search=1))
    out['shift'] = shift(est, photo, skin) if photo is not None else float('nan')
    return out


# --- test items ------------------------------------------------------------------------------------------------------------

def v1_item(job):
    """Photo-like sRGB image, true base colour and skin mask for one existing render (cached)."""
    sid, view, rig = job
    out = CACHE/f'v1_{sid}_{view}_{rig}.npz'
    if not out.is_file():
        from ..face_parsing import FaceParser
        from ..reconstruction import ab_metrics
        d = V1/'samples'/sid; lit = read_exr(d/'renders'/f'{view}__{rig}.exr'); truth = np.clip(read_exr(d/'renders'/f'{view}__basecolor.exr'), 0, 1)
        cover = truth.sum(-1) > 1e-5; tone = float(np.median((truth @ LUM)[cover]))
        level = .20*(max(tone, .01)/.15)**.4/max(float(np.median((lit @ LUM)[cover])), 1e-6)
        photo = np.clip(srgb(np.minimum(lit*level, 1)), 0, 1)
        with FaceParser(threads=2) as parser:
            skin = ab_metrics.drop_specks(ab_metrics.label_mask(parser, (photo*255+.5).astype(np.uint8), ['skin', 'nose', 'neck'])) & cover
        skin = cv2.erode(skin.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        c = json.loads((d/'cameras.json').read_text()); v = c['cameras'][view]['vhuman']
        dist = float(np.linalg.norm(np.array(v['origin'])-np.array(c['targets']['head'])))-.1
        CACHE.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(f'.{os.getpid()}.npz')
        np.savez_compressed(tmp, photo=(photo*65535+.5).astype(np.uint16), truth=truth.astype(np.float16), skin=skin, px_mm=1000*dist/v['focal_px'])
        tmp.replace(out)
    return dict(set='v1', name=f'{sid}_{view}_{rig}', path=str(out), subject=sid, view=view, light=rig)


def light_item(job):
    """One look, camera and light mood; exposure and colour drawn from a fixed seed (cached)."""
    root, look, cam, mood, *split = job; split = split[0] if split else 'test'; group = 'lights' if split == 'test' else 'seen'
    out = CACHE/f'{group}_{look}_{cam}_{mood}.npz'
    if not out.is_file():
        d = LightMix(root, split, 512); path = Path(root)/split/look
        rng = np.random.default_rng([ord(c) for c in f'{look}{cam}{mood}'])
        lin, truth, m = d.scene(path, cam, rng, MOODS[mood])
        photo = camera(np.maximum(lin, 0), rng, degrade=False)
        skin = (m['skin'] > .9) & (m['facial'] < .1) & (m['scalp'] < .1)
        skin = cv2.erode(skin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        c = json.loads((path/'cameras.json').read_text())['cameras'][cam]               # distance_m: to a point just inside the face
        n = read_exr(path/f'{cam}_normal.exr')
        CACHE.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(f'.{os.getpid()}.npz')
        np.savez_compressed(tmp, photo=(photo*65535+.5).astype(np.uint16), truth=truth.astype(np.float16), skin=skin, px_mm=1000*c['distance_m']/c['vhuman']['focal_px'],
                            normal=n.astype(np.float16), facial=(m['facial']*255).astype(np.uint8), bare=(m['skin']*255).astype(np.uint8))
        tmp.replace(out)
    return dict(set=group, name=f'{look}_{cam}_{mood}', path=str(out), subject=look, view=cam, light=mood)


def emily_item(cam_id):
    """The two photos of one Emily camera and her measured diffuse colour in the same view, 1024 px around the head (cached)."""
    outs = {k: CACHE/f'emily_cam{cam_id}_{k}.npz' for k in ('soft', 'flash')}
    if not all(f.is_file() for f in outs.values()):
        import OpenEXR
        from ..face_parsing import FaceParser
        from ..reconstruction import ab_metrics, emily
        from ..reconstruction.reference import Camera, rasterize
        def exr(path):
            with OpenEXR.File(str(path)) as f:
                c = f.channels(); return np.asarray(c['RGB' if 'RGB' in c else 'RGBA'].pixels[..., :3], np.float32)
        mesh, tri, uv = emily.skin_mesh(next((EMILY/'Emily_2_1_OBJ').rglob('*.obj')))
        cam, _, bend = emily.calibration(EMILY/'DigitalEmily2_Calibration'/f'camera{cam_id:02d}.txt')
        xy, _ = cam.project(mesh); lo, hi = xy.min(0), xy.max(0); side = float((hi-lo).max())*1.06; corner = (lo+hi)/2-side/2; r = side/1024
        view = Camera.from_dict(dict(focal=cam.focal/r, focal_y=cam.focal_y/r, cx=(cam.cx-corner[0])/r, cy=(cam.cy-corner[1])/r,
                                     origin=cam.origin.tolist(), rotation=cam.rotation.tolist()))
        tid, bary, _ = rasterize(mesh, tri, view, (1024, 1024)); seen = tid >= 0
        st = np.einsum('hwk,hwkc->hwc', bary, uv[np.maximum(tid, 0)]).astype(np.float32)
        colour = exr(EMILY/'Emily_2_1_Textures/Textures/Color_raw/00_diffuse_unlit_raw.exr')
        colour = cv2.resize(colour, (1500, 1500), interpolation=cv2.INTER_AREA)         # .26 mm per texel, a view pixel is about .3 mm
        truth = cv2.remap(colour, st[..., 0]*1500-.5, (1-st[..., 1])*1500-.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        truth = np.where(seen[..., None], np.clip(truth, 0, 1), 0)
        grid = np.stack(np.meshgrid(np.arange(1024), np.arange(1024)), -1)+.5
        raw = emily.distort(grid*r+corner, cam, bend).astype(np.float32)/4-.5            # the photos keep their lens distortion
        lit = {}
        for k, folder in (('soft', 'DigitalEmily2_Unpolarized'), ('flash', 'DigitalEmily2_FlashParallel')):
            x = np.maximum(exr(next((EMILY/folder).rglob(f'cam{cam_id}_*.exr'))), 0); h, w = x.shape[:2]
            x = cv2.resize(x[:h//4*4, :w//4*4], (w//4, h//4), interpolation=cv2.INTER_AREA)
            lit[k] = cv2.remap(x, raw[..., 0], raw[..., 1], cv2.INTER_LINEAR)
        expose = lambda x, m: np.clip(srgb(np.minimum(x*.25/max(float(np.median((x @ LUM)[m])), 1e-6), 1)), 0, 1)
        with FaceParser(threads=2) as parser:                                            # one mask for both lights
            skin = ab_metrics.drop_specks(ab_metrics.label_mask(parser, (expose(lit['soft'], seen)*255+.5).astype(np.uint8), ['skin', 'nose', 'neck'])) & seen
        tris = mesh[tri]; n = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]); c = tris.mean(1); v = cam.origin-c
        facing = np.abs((n*v).sum(1))/np.maximum(np.linalg.norm(n, axis=1)*np.linalg.norm(v, axis=1), 1e-12)
        skin &= facing[np.maximum(tid, 0)] > .3
        skin = cv2.erode(skin.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
        px_mm = 1000*float(np.median(np.linalg.norm(v, axis=1)))/view.focal
        CACHE.mkdir(parents=True, exist_ok=True)
        for k, out in outs.items():
            tmp = out.with_suffix(f'.{os.getpid()}.npz')
            np.savez_compressed(tmp, photo=(expose(lit[k], skin)*65535+.5).astype(np.uint16), truth=truth.astype(np.float16), skin=skin, px_mm=px_mm)
            tmp.replace(out)
    return [dict(set='emily', name=f'emily_cam{cam_id}_{k}', path=str(f), subject='emily', view=f'cam{cam_id}', light=k) for k, f in outs.items()]


def items(sets, data, workers):
    with ProcessPoolExecutor(workers) as pool:
        out = []
        if 'v1' in sets:
            s = json.loads((V1/'sampling.json').read_text()); ids = sorted(set(s['held_out_ids']) & set(s['render_ids']))
            out += list(pool.map(v1_item, [(i, v, r) for i in ids for v in VIEWS for r in ('studio', 'vhstudio')
                                       if (V1/'samples'/i/'renders'/f'{v}__{r}.exr').is_file()]))
        if 'emily' in sets and EMILY.is_dir():
            out += [i for pair in pool.map(emily_item, range(7)) for i in pair]
        if 'lights' in sets:
            looks = sorted(p.parent.name for p in (Path(data)/'test').glob('*/look.json'))
            cams = {k: sorted(json.loads((Path(data)/'test'/k/'lights.json').read_text())['cameras']) for k in looks}
            out += list(pool.map(light_item, [(str(data), k, c, m) for k in looks for c in cams[k] for m in MOODS]))
        if 'seen' in sets:
            looks = sorted(p.parent.name for p in (Path(data)/'train').glob('*/look.json') if not p.parent.name.startswith('room_'))
            looks = [looks[i] for i in np.unique(np.linspace(0, len(looks)-1, min(49, len(looks))).astype(int))]
            cams = [sorted(json.loads((Path(data)/'train'/k/'lights.json').read_text())['cameras']) for k in looks]
            out += list(pool.map(light_item, [(str(data), k, c[i % len(c)], m, 'train') for i, (k, c) in enumerate(zip(looks, cams)) for m in MOODS]))
    return out


def load(item):
    z = np.load(item['path']); d = {k: z[k] for k in z.files}
    d['photo'] = d['photo'].astype(np.float32)/65535; d['truth'] = d['truth'].astype(np.float32); d['px_mm'] = float(d['px_mm'])
    return d


def atlas_file(root, name, item):
    """Projection written by uika_appearance: <root>/[<subject>/]<subject>/<name>_<view>_fine.png, or None."""
    tail = f"{name}_{item['view']}_fine.png"
    return next((f for f in (Path(root)/item['subject']/tail, Path(root)/item['subject']/item['subject']/tail) if f.is_file()), None)


# --- methods ---------------------------------------------------------------------------------------------------------------

def predict_all(todo, weights, out, tasks, cap_mib, tile=None):
    """Run the estimator once per item and keep 16-bit PNGs under out/pred. tile: px it sees at once (infer.TILE)."""
    import torch
    from . import guard, infer
    pred = out/'pred'; pred.mkdir(parents=True, exist_ok=True)
    todo = [i for i in todo if not all((pred/f"{i['name']}_{t}.png").is_file() for t in tasks)]
    if not todo:
        return
    with guard.session(cap_mib):
        def save(k, maps):
            for t, y in maps.items():
                cv2.imwrite(str(pred/f"{todo[k]['name']}_{t}.png"), (y[..., ::-1]*65535+.5).astype(np.uint16))
        infer.Estimator(weights).large(len(todo), lambda k: load(todo[k])['photo'], save, tasks, tile or infer.TILE)
        print(f'estimator: {len(todo)} photos, peak {torch.cuda.max_memory_reserved()/2**20:.0f} MiB', flush=True)


def read_pred(path):
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)/65535


def rows_of(job):
    """Scores of every available method on one item."""
    item, out, atlases, model = job
    cv2.setNumThreads(1)
    d = load(item); truth, skin = d['truth'], d['skin']; photo = linear(d['photo'])
    if skin.sum() < 2000:
        return []
    y = float(np.median((truth @ LUM)[skin])); base = dict({k: item[k] for k in ('set', 'name', 'subject', 'view', 'light')}, true_lum=y, group=tone_group(y))
    rows = [dict(base, method='photo', **score(photo, truth, skin, d['px_mm'], photo))]
    if item['set'] == 'v1' and item['light'] == 'studio':
        for name, root in atlases.items():
            f = atlas_file(root, name, item)
            if f:
                a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED); m = skin & (a[..., 3] > 0)
                rows.append(dict(base, method=name, **score(linear(a[..., 2::-1].astype(np.float32)/255), truth, m, d['px_mm'])))
    if model:
        p = out/'pred'
        rows.append(dict(base, method='model', **score(linear(read_pred(p/f"{item['name']}_albedo.png")), truth, skin, d['px_mm'], photo)))
        if 'normal' in d and (p/f"{item['name']}_normal.png").is_file():
            n = read_pred(p/f"{item['name']}_normal.png")*2-1; n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
            t = d['normal'].astype(np.float32); t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-6)
            rows[-1]['normal_deg'] = float(np.degrees(np.arccos(np.clip((n*t).sum(-1)[skin], -1, 1))).mean())
        if 'facial' in d and (p/f"{item['name']}_masks.png").is_file():
            e, t = read_pred(p/f"{item['name']}_masks.png")[..., 0], d['facial']/255.
            rows[-1]['facial_iou'] = float(np.minimum(e, t).sum()/max(np.maximum(e, t).sum(), 1.))
    return rows


def summary(rows):
    """One line per set, method and skin tone group, then per light."""
    mean = lambda v: float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else float('nan')
    def line(sel, label):
        g = lambda k: np.array([r.get(k, np.nan) for r in sel], float)
        v = [np.exp(mean(np.abs(np.log(g('lum')))))]+[mean(g(k)) for k in KEYS[1:]]
        return '| '+' | '.join([*label, str(len(sel)), f'{v[0]:.2f}', *(f'{x:.3f}' for x in v[1:3]), *(f'{x:.1f}' for x in v[3:6]), *(f'{x:.2f}' for x in v[6:])])+' |'
    out = ['| set | method | skin | n | '+' | '.join(HEAD)+' |', '|'+'---|'*(4+len(HEAD))]
    keys = sorted({(r['set'], r['method']) for r in rows}, key=lambda k: (k[0] != 'v1', k[1] == 'model', k[1]))
    for s, m in keys:
        sel = [r for r in rows if (r['set'], r['method']) == (s, m)]
        for g in ('dark', 'medium', 'light'):
            part = [r for r in sel if r['group'] == g]
            if part:
                out.append(line(part, (s, m, g)))
        out.append(line(sel, (s, m, '**all**')))
    out += ['', '| set | method | light | n | '+' | '.join(HEAD)+' |', '|'+'---|'*(4+len(HEAD))]
    for s, m in keys:
        for light in dict.fromkeys(r['light'] for r in rows if r['set'] == s):
            part = [r for r in rows if (r['set'], r['method'], r['light']) == (s, m, light)]
            if part:
                out.append(line(part, (s, m, light)))
    extra = [r for r in rows if 'normal_deg' in r]
    if extra:
        out += ['', f"normals: {mean(np.array([r['normal_deg'] for r in extra])):.1f} deg mean error; facial hair mask overlap (IoU) "
                    f"{mean(np.array([r.get('facial_iou', np.nan) for r in extra])):.2f}"]
    return '\n'.join(out)+'\n'


def gate(rows, method='model'):
    """(passed, text): the pilot's limits (GATES) in every tone group of the MetaHuman sets."""
    lines = []; good = True
    for s in ('lights', 'v1'):
        for g, _ in GROUPS:
            part = [r for r in rows if (r['set'], r['method'], r['group']) == (s, method, g)]
            if not part:
                continue
            words = []
            for k, name, limit, sign in GATES:
                v = np.array([r[k] for r in part], float); v = float(np.exp(np.nanmean(np.abs(np.log(v)))) if k == 'lum' else np.nanmean(v))
                ok = np.isfinite(v) and sign*v <= sign*limit; good &= bool(ok); words.append(f"{name} {v:.2f} {'ok' if ok else f'MISSED ({limit:g})'}")
            lines.append(f'{s}, {g} skin ({len(part)}): '+', '.join(words))
    return good and bool(lines), '\n'.join(lines)


def error_map(est, truth, skin):
    """Log-brightness error after the median: red = too bright, blue = too dark, full colour at x1.5."""
    y = np.log(np.maximum(est @ LUM, 2e-3))-np.log(np.maximum(truth @ LUM, 2e-3)); y = np.clip((y-np.median(y[skin]))/np.log(1.5), -1, 1)
    out = np.ones((*y.shape, 3), np.float32); out[..., 1] -= np.abs(y); out[..., 2] -= np.maximum(y, 0); out[..., 0] -= np.maximum(-y, 0)
    return np.where(skin[..., None], out, .35)


def draw(path, chosen, out, atlases, model):
    from ..sheet import sheet
    rows = []
    for i in chosen:
        d = load(i); photo, truth, skin = linear(d['photo']), d['truth'], d['skin']; cells = [d['photo'], srgb(truth), error_map(photo, truth, skin)]
        for name, root in atlases.items():
            f = atlas_file(root, name, i) if i['set'] == 'v1' else None; a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED) if f else None
            cells += [None, None] if a is None else [a[..., 2::-1], error_map(linear(a[..., 2::-1].astype(np.float32)/255), truth, skin & (a[..., 3] > 0))]
        if model:
            e = read_pred(out/'pred'/f"{i['name']}_albedo.png"); cells += [e, error_map(linear(e), truth, skin)]
        rows.append((f"{i['subject'][:12]}\n{i['view']}\n{i['light']}", cells))
    cols = ['photo', 'true colour', 'photo: error', *(c for n in atlases for c in (n, f'{n}: error')), *(['model', 'model: error'] if model else [])]
    sheet(path, rows, cols, title='Skin colour against the known answer',
          legend=['error maps: brightness error after removing the overall gain; red = too bright, blue = too dark, full colour = a factor of 1.5; grey = not scored',
                  *(f'{n}: baked atlas projected back into the view' for n in atlases)], cell=(256, 256))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sets', nargs='+', default=['v1'], choices=('v1', 'lights', 'seen', 'emily'))
    p.add_argument('--data', default=str(DATA))
    p.add_argument('--weights', default=None)
    p.add_argument('--tasks', nargs='+', default=['albedo'])
    p.add_argument('--atlas', action='append', default=[], metavar='NAME=DIR')
    p.add_argument('--limit', type=int, default=0, help='use only every k-th item so that about this many remain')
    p.add_argument('--score-only', action='store_true')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--cap-mib', type=int, default=11264)
    p.add_argument('--tile', type=int, default=None, help='px the model sees at once (infer.TILE); smaller ones are read as a reduced photo plus tiles')
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True); atlases = dict(x.split('=', 1) for x in a.atlas)
    todo = items(a.sets, a.data, a.workers)
    if a.limit and len(todo) > a.limit:
        todo = todo[::int(np.ceil(len(todo)/a.limit))]
    if a.weights and not a.score_only:
        predict_all(todo, a.weights, a.out, a.tasks, a.cap_mib, a.tile)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for rs in pool.map(rows_of, [(i, a.out, atlases, bool(a.weights)) for i in todo]) for r in rs]
    (a.out/'scores.json').write_text(json.dumps(rows, indent=1)); text = summary(rows)
    if a.weights:
        passed, detail = gate(rows); text += f"\nPilot gate: {'PASSED' if passed else 'not passed'}\n\n{detail}\n"
    (a.out/'summary.md').write_text(text); print(text)
    bench = [i for i in todo if i['set'] == 'v1' and i['light'] == 'studio' and any(atlas_file(r, n, i) for n, r in atlases.items())] if atlases else []
    rest = [i for i in todo if i not in bench]; chosen = (bench[:8] or [])+rest[::max(len(rest)//8, 1)][:8 if not bench else 4]
    draw(a.out/'sheet.png', chosen, a.out, atlases, bool(a.weights))


if __name__ == '__main__':
    main()
