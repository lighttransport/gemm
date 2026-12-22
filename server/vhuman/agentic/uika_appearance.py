"""Compare registered base-color projections and canonical UIKA against reference skin."""
import argparse
import csv
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')   # before cv2: base-colour reference renders are EXR
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from . import ear_eval, uika_render
from .uika_compare import IDS
from .uika_predict import ROOT
from ..face_parsing import FaceParser
from ..reconstruction import ab_metrics as metrics
from ..reconstruction.reference import Camera, rasterize

VIEWS = ('yaw_m90', 'yaw_m40', 'front', 'yaw_p40', 'yaw_p90')
MODES = ('gmr', 'uika', 'uika-flame', 'gmr-uika')
FINE_VIEWS, FINE_SIZE = ('yaw_m40', 'front', 'yaw_p40'), 1024    # fine-detail score: views and projection size
LUM = np.array([.2126, .7152, .0722])


def register_avatar(gs, z, reg):
    """Apply fitted GNM root pose to the canonical FLAME eye frame for evaluation."""
    with (ROOT/'source/model_zoo/human_parametric_models/FLAME_masks.pkl').open('rb') as f:
        masks = pickle.load(f, encoding='latin1')
    template = gs['template']
    eyes = np.stack([template[masks[k]].mean(0) for k in ('left_eyeball', 'right_eyeball')])
    joints = z['gnm_joint_positions']
    basis = z['rotation']
    root = Rotation.from_rotvec(z['gnm_rotations'][0, 0]).as_matrix()
    anchor = joints[0]+z['scale']*(basis @ z['gnm_translations'][0])
    target = anchor + basis @ root @ basis.T @ (joints[2:4].mean(0)-joints[0])
    scale = np.linalg.norm(joints[2]-joints[3])/np.linalg.norm(eyes[0]-eyes[1])
    rot = basis @ root
    xyz = target+scale*(gs['xyz']-eyes.mean(0)) @ rot.T
    q = Rotation.from_quat(gs['rotation'][:, [1, 2, 3, 0]])
    q = Rotation.from_matrix(np.array(reg['rotation']) @ rot)*q
    return dict(xyz=ear_eval.transform(xyz, reg), rotation=q.as_quat()[:, [3, 0, 1, 2]],
                scaling=gs['scaling']*scale*reg['scale'], opacity=gs['opacity'], shs=gs['shs'])


def projections(root, sid, cameras, out, size, device):
    from ..reconstruction import inverse_texture
    inverse_texture.DEV = device
    for mode in MODES:
        folder = root/f'ear_bench_{mode}'/sid
        path = folder/'registration.json'
        if not path.exists():
            path = next((folder/'recon').glob('ear_calibrated_v*/registration.json'))
        reg = json.loads(path.read_text())
        fit = folder/'recon/geometry/reconstruction/front'
        texture = np.array(Image.open(fit/'skin_basecolor.png').convert('RGB'))
        with np.load(fit/'geometry.npz') as z:
            v = ear_eval.transform(z['captured'][0], reg)
            f, uv = z['triangles'], z['triangle_uvs']
            if mode == 'uika':
                with np.load(fit/'uika/avatar.npz') as gs:
                    avatar = register_avatar(gs, z, reg)
        for name, camera in cameras.items():
            field = inverse_texture.raster_view(v, f, uv, camera, (size, size))
            coords = field['uv'].cpu().numpy()*np.array(texture.shape[:2][::-1], np.float32)-.5
            rgb = cv2.remap(texture, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            inside = field['mask'].cpu().numpy()
            Image.fromarray(np.dstack([rgb, inside.astype(np.uint8)*255])).save(out/f'{mode}_{name}_rgba.png')
            rgb[~inside] = 128
            Image.fromarray(rgb).save(out/f'{mode}_{name}.png')
            if name in FINE_VIEWS:
                # per-triangle loop: seconds at 1024 px, where the PyTorch3D CPU rasteriser above takes ~2 minutes
                tid, bary, _ = rasterize(v, f, camera.scaled(FINE_SIZE/size), (FINE_SIZE, FINE_SIZE))
                coords = (uv[np.maximum(tid, 0)]*bary[..., None]).sum(-2)*np.array(texture.shape[:2][::-1])-.5
                rgb = cv2.remap(texture, coords.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                Image.fromarray(np.dstack([rgb, (tid >= 0).astype(np.uint8)*255])).save(out/f'{mode}_{name}_fine.png')
    if 'uika' not in MODES:
        return
    for name, camera in cameras.items():
        gs = uika_render.render(avatar, 0, size, 'cpu', camera=camera)
        a = gs[:, :, 4:]
        rgb = a*gs[:, :, :3]*255+(1-a)*128
        Image.fromarray(rgb.clip(0, 255).astype('uint8')).save(out/f'native_{name}.png')


def score(ref, images, mask, box, networks):
    x, y, right, bottom = box
    crop = np.s_[y:bottom, x:right]
    def tensor(image):
        masked = np.where(mask[:, :, None], image, 128)
        return metrics._to_tensor(masked[crop], 256, torch)
    prediction = torch.cat([tensor(image) for image in images])
    target = tensor(ref).expand_as(prediction)
    lpips, dists = networks
    with torch.no_grad():
        lp = lpips(target*2-1, prediction*2-1).flatten()
        ds = dists(target, prediction, batch_average=False).flatten()
    return [dict(lpips=float(lp[i]), dists=float(ds[i]),
                 delta_e=metrics.lab_delta(ref, image, mask)['mean'], grey=grey_fraction(image, mask))
            for i, image in enumerate(images)]


def grey_fraction(image, mask):
    """Share of masked pixels that look like backdrop/highlight, not skin: low saturation, or far (CIE76 > 15)
    from this projection's own median skin colour. Background-grey (unrendered) pixels count as defects too."""
    img = np.asarray(image, np.float32)[mask]
    if not len(img):
        return float('nan')
    sat = (img.max(1)-img.min(1))/np.maximum(img.max(1), 1)
    lab = cv2.cvtColor((img/255.)[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
    far = np.linalg.norm(lab-np.median(lab, 0), axis=1) > 15
    return float(((sat < .12) | far).mean())


def tone_scores(ref, image, mask):
    """Skin tone against the base colour without the front-view gain: what a viewer sees under a known light.
    lum: median luminance over the reference's (1 = right); rg, bg: |log| error of the median R/G and B/G; de_abs: CIE76."""
    m = mask & (np.abs(image.astype(int)-128).max(-1) > 0)
    if m.sum() < 64:
        return dict.fromkeys(('lum', 'rg', 'bg', 'de_abs'), float('nan'))
    a, b = (np.maximum(np.median(_lin(x)[m], 0), 1e-4) for x in (image, ref))
    return dict(lum=float((a @ LUM)/(b @ LUM)), rg=float(abs(np.log(a[0]/a[1])-np.log(b[0]/b[1]))),
                bg=float(abs(np.log(a[2]/a[1])-np.log(b[2]/b[1]))), de_abs=metrics.lab_delta(ref, image, mask)['mean'])


def fine_scores(ref, image, mask, px_mm, *, band=(.35, 1.5), search=3):
    """Fine pigment detail: contrast ratio (image/ref std) and correlation of the log-luminance band-pass (sigmas in mm).
    ref, image linear RGB. One whole-view shift of at most `search` px absorbs the registration error of the fitted head."""
    lo, hi = (max(b/px_mm, .3) for b in band)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(np.ceil(2*hi))+search) > 0
    if inner.sum() < 2000:
        return dict(fine_c=float('nan'), fine_r=float('nan'))
    def bandpass(x):
        y = np.log(np.maximum(np.asarray(x, np.float32) @ LUM.astype(np.float32), 1e-3))
        w = mask.astype(np.float32)
        blur = lambda s: cv2.GaussianBlur(np.where(mask, y, 0.).astype(np.float32), (0, 0), s)/np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-4)
        return blur(lo)-blur(hi)
    a, b = bandpass(image), bandpass(ref)
    lim = np.percentile(np.abs(b[inner]), 98)                            # moles stay, brow and nostril edges do not dominate
    use = inner & (np.abs(b) <= 2*lim)
    best = max(float(np.corrcoef(np.roll(a, (dy, dx), (0, 1))[use], b[use])[0, 1])
               for dy in range(-search, search+1) for dx in range(-search, search+1))
    spread = lambda v: 1.4826*np.median(np.abs(v-np.median(v)))
    return dict(fine_c=float(spread(a[use])/max(spread(b[use]), 1e-6)), fine_r=best)


def face_distances(cameras, front=.1):
    """Metres from each camera to the face surface: distance to the point where the optical axes meet, less `front`."""
    axes = {k: -np.asarray(c.rotation)[2] for k, c in cameras.items()}
    planes = {k: np.eye(3)-np.outer(d, d) for k, d in axes.items()}
    centre = np.linalg.lstsq(sum(planes.values()), sum(planes[k] @ np.asarray(c.origin) for k, c in cameras.items()), rcond=None)[0]
    return {k: float(np.linalg.norm(np.asarray(c.origin)-centre))-front for k, c in cameras.items()}


def fine_view(out, mode, sid, view, mask, camera, distance):
    path = out/f'{mode}_{view}_fine.png'
    if not path.is_file():
        return dict(fine_c=float('nan'), fine_r=float('nan'))
    from .ear_bench import V1
    from ..metahuman.images import read_exr
    rgba = np.asarray(Image.open(path)); n = rgba.shape[0]
    ref = np.asarray(read_exr(V1/'samples'/sid/'renders'/f'{view}__basecolor.exr'), np.float32)[..., :3]
    ref = cv2.resize(ref, (n, n), interpolation=cv2.INTER_AREA)
    skin = cv2.resize(mask.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST) > 0
    return fine_scores(ref, _lin(rgba[..., :3]), skin & (rgba[..., 3] > 0) & (ref.sum(-1) > 1e-3),
                       1000*distance/(camera.focal*n/(2*camera.cx)))


def albedo_reference(sid, view, size):
    """Unlit MetaHuman base colour for the same camera, as sRGB uint8, and its exact silhouette."""
    from .ear_bench import V1
    from ..metahuman.images import read_exr
    lin = np.asarray(read_exr(V1/'samples'/sid/'renders'/f'{view}__basecolor.exr'), np.float32)[..., :3]
    cover = cv2.resize((lin.sum(-1) > 1e-5).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    lin = cv2.resize(lin, (size, size), interpolation=cv2.INTER_AREA)/np.maximum(cover[..., None], 1e-6)
    srgb = np.where(lin <= .0031308, 12.92*lin, 1.055*np.power(np.maximum(lin, 0), 1/2.4)-.055)
    return (np.clip(srgb, 0, 1)*255+.5).astype(np.uint8), cover > .99


def _lin(x):
    x = np.asarray(x, np.float32)/255.
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return (np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)*255+.5).astype(np.uint8)


def albedo_gains(parser, fixture, sid, modes, out, size):
    """Per-mode, per-channel linear gain mapping the front projection onto the front albedo reference
    (median ratio over front skin). One photo cannot fix absolute exposure, so the albedo target scores
    shading removal and side-tone consistency under the gain fixed on the front view."""
    lit = np.array(Image.open(fixture/'front.png').convert('RGB').resize((size, size)))
    ref, inside = albedo_reference(sid, 'front', size)
    skin = metrics.drop_specks(metrics.label_mask(parser, lit, ['skin', 'nose'])) & inside
    gains = {}
    for mode in modes:
        image = np.asarray(Image.open(out/f'{mode}_front.png').convert('RGB'))
        m = skin & (np.abs(image.astype(int)-128).max(-1) > 0)
        if m.sum() < 64:
            continue
        gains[mode] = np.median(_lin(ref)[m], 0)/np.maximum(np.median(_lin(image)[m], 0), 1e-4)
    return gains


def apply_gain(image, gain):
    grey = (np.abs(image.astype(int)-128).max(-1) == 0)
    out = _srgb(_lin(image)*gain)
    out[grey] = 128
    return out


def summarize(rows):
    extra = any('de_abs' in r for r in rows)
    lines = ['| Mode | View | N | LPIPS | DISTS | CIE76 | grey |'+(' lum x | R/G | B/G | dE abs | fine c | fine r |' if extra else ''),
             '|---|---|---:|---:|---:|---:|---:|'+('---:|'*6 if extra else '')]
    for mode in (*MODES, *(('native',) if 'uika' in MODES else ())):
        for angle in ('front', '40', '90'):
            selected = [r for r in rows if r['view'].endswith(angle) and r['mode'] == mode]
            if not selected:
                continue
            values = [np.nanmean([float(r.get(k, 'nan')) for r in selected]) for k in ('lpips', 'dists', 'delta_e', 'grey')]
            line = f'| {mode} | {angle} | {len(selected)} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.2f} | {values[3]:.3f} |'
            if extra:       # lum x: geometric mean brightness error factor (1 = right)
                got = lambda k: np.array([float(r.get(k, 'nan')) for r in selected])
                mean = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else float('nan')
                line += (f" {np.exp(mean(np.abs(np.log(got('lum'))))):.2f} | {mean(got('rg')):.3f} | {mean(got('bg')):.3f} | {mean(got('de_abs')):.2f} |"
                         f" {mean(got('fine_c')):.2f} | {mean(got('fine_r')):.2f} |")
            lines.append(line)
    return '\n'.join(lines)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('tmp'))
    p.add_argument('--out', type=Path, default=Path('tmp/uika_appearance'))
    p.add_argument('--ids', nargs='+', default=IDS)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--device', choices=['cpu', 'rocm'], default='cpu')
    stages = p.add_mutually_exclusive_group()
    stages.add_argument('--score-only', action='store_true')
    stages.add_argument('--render-only', action='store_true')
    p.add_argument('--region', choices=['skin', 'ear'], default='skin', help='ear: score only the reference ear pixels')
    p.add_argument('--target', choices=['lit', 'albedo'], default='lit',
                   help='albedo: score against the unlit MetaHuman base-colour render of the same camera')
    p.add_argument('--modes', nargs='+', help='ear_bench_<mode> runs to score; native UIKA only with uika')
    p.add_argument('--maps', action='store_true',
                   help='score the baked UV maps (albedo/normal/detail) per texel against MetaHuman tex/* (uika_maps)')
    a = p.parse_args()
    if a.maps:
        from .uika_maps import run
        run(a.root, a.modes or ('gmr',), a.ids, a.out)
        return
    global MODES
    if a.modes:
        MODES = tuple(a.modes)
    if not a.render_only:
        import lpips
        from DISTS_pytorch import DISTS
        networks = (lpips.LPIPS(net='alex', verbose=False).eval(), DISTS().eval())
    rows = []
    size = a.size
    modes = (*MODES, *(('native',) if 'uika' in MODES else ()))
    for sid in a.ids:
        fixture = a.root/'ear_bench_gmr'/sid/'fixture'
        data = json.loads((fixture/'fixture.json').read_text())
        cameras = {v['camera_id']: Camera.from_dict(v['camera']).scaled(size/(2*v['camera']['cx']))
                   for v in data['views'] if v['camera_id'] in VIEWS}
        distance = face_distances(cameras)
        out = a.out/sid
        out.mkdir(parents=True, exist_ok=True)
        if not a.score_only:
            projections(a.root, sid, cameras, out, size, 'cuda' if a.device == 'rocm' else 'cpu')
        if a.render_only:
            continue
        sheet = Image.new('RGB', (size*len(VIEWS), (size+24)*(len(modes)+1)), '#171923')
        draw = ImageDraw.Draw(sheet)
        with FaceParser() as parser:
            gains = albedo_gains(parser, fixture, sid, modes, out, size) if a.target == 'albedo' else {}
            for col, name in enumerate(VIEWS):
                ref = np.array(Image.open(fixture/f'{name}.png').convert('RGB').resize((size, size)))
                region = ['left_ear', 'right_ear'] if a.region == 'ear' else ['skin', 'nose']
                mask = metrics.label_mask(parser, ref, region)
                mask = mask if a.region == 'ear' else metrics.drop_specks(mask)
                if a.region == 'ear' and mask.sum() < 30:
                    continue                                        # ear not visible in this view
                if a.target == 'albedo':
                    ref, inside = albedo_reference(sid, name, size)
                    mask &= inside
                _, _, box = metrics.bbox_crop(ref, mask)
                if a.region == 'ear' and (box is None or mask.sum() < 30):
                    continue
                if box is None:
                    raise ValueError(f'No reference skin in {sid}/{name}')
                draw.text((col*size+5, 4), name)
                sheet.paste(Image.fromarray(ref), (col*size, 24))
                images, extras = [], []
                for index, mode in enumerate(modes, 1):
                    image = Image.open(out/f'{mode}_{name}.png')
                    if image.size != (size, size):
                        raise ValueError('Projection size mismatch')
                    y = index*(size+24)
                    draw.text((col*size+5, y+4), mode)
                    sheet.paste(image, (col*size, y+24))
                    image = np.asarray(image)
                    if a.target == 'albedo':
                        extras.append(dict(tone_scores(ref, image, mask), **fine_view(out, mode, sid, name, mask, cameras[name], distance[name])))
                    if mode in gains:
                        image = apply_gain(image, gains[mode])
                    images.append(image)
                for k, (mode, values) in enumerate(zip(modes, score(ref, images, mask, box, networks))):
                    rows.append(dict(subject=sid, view=name, mode=mode, pixels=int(mask.sum()), **values, **(extras[k] if extras else {})))
                print(sid, name, flush=True)
        sheet.save(out/'appearance.png')
    if rows:
        with (a.out/'scores.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = summarize(rows)
        (a.out/'summary.md').write_text(summary)
        print(summary)


if __name__ == '__main__':
    main()
