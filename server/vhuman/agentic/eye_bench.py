"""How well do the eyes of a reconstruction match its photo? A close-up render from the photo's camera, turned to the eyes, against the photo in the same view.

python -m server.vhuman.agentic.eye_bench RECONSTRUCTION --photo portrait.png --out DIR [--candidate ASSETS] [--light light.hdr] [--original full.png]"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SIZE = 1024
# tracker points around each opening: outer corner, upper lid, inner corner, lower lid (the subject's own left and right)
RING = dict(left=(263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249), right=(33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7))
OUTER, INNER = 0, 8


def closeup(camera, points, *, size=SIZE, margin=1.5):
    """The photo camera (dict of observations.json) turned to the middle of points (N, 2, photo pixels) with a longer lens; same place, so no parallax."""
    points = np.asarray(points, float); mid = (points.min(0)+points.max(0))/2; wide = np.ptp(points[:, 0])*margin; R = np.asarray(camera['rotation'], float).reshape(3, 3)
    look = np.array([mid[0]-camera['cx'], camera['cy']-mid[1], -camera['focal']])@R; back = -look/np.linalg.norm(look)
    right = np.cross(R[1], back); right /= np.linalg.norm(right)
    return dict(origin=list(camera['origin']), rotation=np.stack([right, np.cross(back, right), back]).tolist(), focal=camera['focal']*size/wide, cx=size/2, cy=size/2, size=size)


def move(points, source, target):
    """Pixels of one camera in another camera at the same place."""
    p = np.asarray(points, float); d = np.stack([p[..., 0]-source['cx'], source['cy']-p[..., 1], np.full(p.shape[:-1], -source['focal'])], -1)@np.asarray(source['rotation'], float).reshape(3, 3)@np.asarray(target['rotation'], float).reshape(3, 3).T
    return np.stack([target['cx']-target['focal']*d[..., 0]/d[..., 2], target['cy']+target['focal']*d[..., 1]/d[..., 2]], -1)


def view(image, camera, close):
    """The photo as the close-up camera sees it. A larger copy of the photo may be given."""
    n = close['size']; k = image.shape[1]/(2*camera['cx']); y, x = np.mgrid[:n, :n]+.5; at = np.float32(move(np.stack([x, y], -1), close, camera)*k-.5)
    return cv2.remap(image, at[..., 0], at[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def fill(ring, size=SIZE):
    """Mask of a closed ring of points, straight between them."""
    mask = np.zeros((size, size), np.uint8); cv2.fillPoly(mask, [np.int32(np.round(np.asarray(ring)*16))], 1, shift=4); return mask > 0


def opening(skin, ring, size=SIZE):
    """What the head shows between its lids: the largest patch without skin around the ring's place."""
    near = cv2.dilate(np.uint8(fill(ring, size)), np.ones((3, 3), np.uint8), iterations=int(.12*np.ptp(np.asarray(ring)[:, 0]))); n, label, stat, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8((skin < .5) & (near > 0)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    if n < 2:
        return np.zeros((size, size), bool)
    return label == 1+stat[1:, cv2.CC_STAT_AREA].argmax()


def compare(want, got, width):
    """Overlap, and the lid lines column by column in % of the eye's width: + means the head's lid is higher than in the photo."""
    out = dict(overlap=float((want & got).sum()/max((want | got).sum(), 1))); a, b = want.any(0), got.any(0); both = np.flatnonzero(a & b)
    if len(both) < 5:
        return out
    n = len(want); top = lambda m: m[:, both].argmax(0); low = lambda m: n-m[::-1][:, both].argmax(0); xa, xb = np.flatnonzero(a), np.flatnonzero(b); mid = both[len(both)//6:-len(both)//6]-both[0]
    out.update(upper=float(np.median((top(want)-top(got))[mid])/width*100), lower=float(np.median((low(want)-low(got))[mid])/width*100), corners=[float((xb[0]-xa[0])/width*100), float((xa[-1]-xb[-1])/width*100)])
    return out


def colours(image, mask, centre, radius):
    """Median linear colour of the iris ring (outside the pupil, inside the dark edge, below the upper lid's shade) and of the eye white; None where too little shows."""
    y, x = np.mgrid[:len(mask), :len(mask)]+.5; r = np.hypot(x-centre[0], y-centre[1])/radius; out = {}
    inner = cv2.erode(np.uint8(mask), np.ones((3, 3), np.uint8), iterations=max(int(radius*.08), 1)) > 0; light = image@np.array([.2126, .7152, .0722], image.dtype)
    for name, zone in (('iris', (r > .55) & (r < .85) & (y > centre[1]-.35*radius)), ('white', (r > 1.2) & (r < 2.2))):
        ok = inner & zone
        if ok.sum() < .02*np.pi*radius**2:
            out[name] = None; continue
        v = image[ok]; g = light[ok]; out[name] = np.median(v[g <= np.quantile(g, .9)], 0).tolist()                          # reflections are the brightest tenth
    return out


def lab(rgb):
    return cv2.cvtColor(np.float32(np.clip(np.asarray(rgb)[None, None], 0, 1))**np.float32(1/2.2), cv2.COLOR_RGB2LAB)[0, 0]


def measure(photo, beauty, skin, rings, irises, truth=None):
    """photo, beauty: the close-up in linear RGB; skin: coverage of the skin in the render; rings, irises: per side the photo's lid ring and dict(want=(x, y, radius), got=...);
    truth: per side the true opening, where it is known, in place of the ring's."""
    out = {}
    for side, ring in rings.items():
        ring = np.asarray(ring); width = float(np.linalg.norm(ring[OUTER]-ring[INNER])); want, got = truth[side] if truth else fill(ring), opening(skin, ring); row = out[side] = compare(want, got, width); eye = irises.get(side)
        if eye:
            from . import eye_observation
            row['visible'] = eye_observation.compare(photo, beauty, want, got, eye['want'], ring, lab)
            a, b = np.array(eye['want']), np.array(eye['got']); row.update(iris_off=float(np.linalg.norm(a[:2]-b[:2])/width*100), iris_size=float(b[2]/a[2]))
            for name, value in colours(photo, want, a[:2], a[2]).items():
                other = colours(beauty, got, b[:2], b[2])[name]
                row[name] = None if value is None or other is None else dict(photo=value, render=other, difference=float(np.linalg.norm(lab(value)-lab(other))))
    return out


def rings_of(photo):
    """Lid rings from the face tracker, photo pixels. photo: uint8 RGB."""
    from ..face_assets import asset_path
    from ..native_landmarks import FaceLandmarker
    with FaceLandmarker(asset_path('mediapipe'), threads=4) as tracker:
        faces = tracker.detect(photo, blendshapes=False)
    if len(faces) != 1:
        raise ValueError(f'expected one face, found {len(faces)}')
    p = faces[0]['landmarks'][:, :2]*[photo.shape[1], photo.shape[0]]
    return {side: p[list(ids)] for side, ids in RING.items()}


def true_openings(path, camera, close, *, scale=8):
    """Openings of a MetaHuman seen by its own camera (npz: left, right, *_origin; `scale` mask pixels per photo pixel) in the close-up."""
    n = close['size']; y, x = np.mgrid[:n, :n]+.5; at = move(np.stack([x, y], -1), close, camera)
    with np.load(path) as z:
        return {s: cv2.remap(np.uint8(z[s]), *np.moveaxis(np.float32((at-z[s+'_origin'])*scale-.5), -1, 0), cv2.INTER_NEAREST) > 0 for s in RING}


def checked_openings(rgb, camera, close, rings, scale):
    from ..reconstruction import lid_fit, lid_line
    weights = lid_line.weights_file()
    if weights:
        try:
            import torch
        except ImportError:
            weights = None
    traces = lid_line.openings(rgb, {k: v/scale for k, v in rings.items()}, weights)
    y, x = np.mgrid[:SIZE, :SIZE]+.5
    points = move(np.stack([x, y], -1), close, camera)/scale
    masks, reports = {}, {}
    for side, (mask, box, report) in traces.items():
        ring = rings[side]/scale
        if report['source'] == 'network':
            centre = (np.nonzero(mask)[1].mean()+.5)/lid_fit.ZOOM+box[0]
            if abs(centre-ring[:, 0].mean()) > .09*np.ptp(ring[:, 0]):
                report.update(source='tracker', reason='displaced trace')
        if report['source'] == 'network':
            grid = np.float32((points-box[:2])*lid_fit.ZOOM-.5)
            masks[side] = cv2.remap(np.uint8(mask), grid, None, cv2.INTER_NEAREST) > 0
        else:
            masks[side] = fill(move(rings[side], camera, close))
        reports[side] = report
    return masks, reports


def comparison(out, baseline, native_width):
    from PIL import Image, ImageDraw
    images = [np.asarray(Image.open(path).convert('RGB')) for path in
              (out/'photo.png', baseline/'eyes.png', out/'eyes.png')]
    images.append(np.uint8(np.minimum(255, 3*np.abs(images[1].astype(int)-images[2]))))
    h, w = images[0].shape[:2]
    for name, size in [('comparison', w), ('native', min(w, max(1, round(native_width))))]:
        height = max(1, round(size*h/w))
        sheet = Image.new('RGB', (max(240, size), 4*(height+22)), 'white')
        for i, (label, image) in enumerate(zip(('Photo', 'Baseline', 'Candidate', 'Absolute change x3'), images)):
            y = i*(height+22)
            ImageDraw.Draw(sheet).text((4, y+3), label, fill='black')
            sheet.paste(Image.fromarray(image).resize((size, height), Image.Resampling.LANCZOS), (0, y+22))
        sheet.save(out/(name+'.png'))


def run(root, photo, out, *, truth=None, candidate=None, light=None, original=None, samples=32, device='cpu', baseline=None, remeasure=False, **render):
    from PIL import Image, ImageDraw, ImageFont
    from ..metahuman.images import read_exr
    from ..reconstruction import offline_render
    from ..reconstruction.reference import photo_camera
    from .photo_light import eye_options
    root, out = Path(root), Path(out); candidate = Path(candidate or root/'assets/candidate'); camera = photo_camera(candidate)
    rgb = np.asarray(Image.open(photo).convert('RGB')); full = np.asarray(Image.open(original).convert('RGB')) if original else rgb; rings = rings_of(rgb); k = 2*camera['cx']/rgb.shape[1]; rings = {s: r*k for s, r in rings.items()}
    close = closeup(camera, np.concatenate(list(rings.values()))); options = dict(eye_options(root), **render); hdri = Path(light or root/'light_v1/light.hdr')
    done = remeasure and (out/'render/truth.exr').is_file() and (out/'render/beauty.exr').is_file()                     # measure again without rendering again
    if remeasure and not (out/'render/render_result.json').is_file():
        raise ValueError('remeasure requires a completed render')
    if remeasure and not done:
        raise ValueError('remeasure needs existing truth and beauty passes')
    if not done:
        offline_render.render(candidate, out/'render', device=device, preset='draft', quality='full', detail_preset='source', samples=samples, resolution=SIZE, skin_normal_map=True, include_hair=False, save_blend=False, truth=True,
                              head_fit=root/'geometry/fit.json', explicit_camera=dict(origin=close['origin'], rotation=close['rotation'], focal_px=close['focal'], size=[SIZE, SIZE]), lighting='hdri', hdri=hdri, hdri_up='y', exposure=0., **options)
    beauty = np.float32(read_exr(out/'render/beauty.exr')[..., :3]); seen = np.clip(view(np.float32(full), camera, close)/255, 0, 1); picture = np.where(seen <= .04045, seen/12.92, ((seen+.055)/1.055)**2.4).astype(np.float32)
    fits = (json.loads((out/'render/scene.json').read_text()).get('optical_eyes') or {}).get('fitting') or {}; irises = {}
    for side, fit in fits.items():
        ok = fit['accepted']; irises[side] = {key: (*move(c, camera, close), r*close['focal']/camera['focal']) for key, c, r in (('want', fit['target_px'], fit['target_radius_px']), ('got', fit['center_after_px' if ok else 'center_before_px'], fit['radius_after_px' if ok else 'radius_before_px']))}
    if truth:
        target, reports = true_openings(truth, camera, close), {s: dict(source='truth') for s in rings}
    else:
        target, reports = checked_openings(rgb, camera, close, rings, k)
    rings = {s: move(r, camera, close) for s, r in rings.items()}; skin = truth_skin(out/'render/truth.exr'); result = measure(picture, beauty, skin, rings, irises, target)
    for side in result:
        result[side]['opening_reference'] = reports[side]
    if all('offset_pct' in row.get('visible', {}) for row in result.values()):
        def separation(key):
            return np.subtract(*(result[s]['visible'][key]['circle'][:2] for s in ('left', 'right')))
        delta = (separation('render')-separation('photo')).tolist()
        for row in result.values():
            row['visible']['binocular_delta_px'] = delta
    (out/'eyes.json').write_text(json.dumps(dict(eyes=result, rings={s: r.tolist() for s, r in rings.items()}, irises=irises), indent=1, default=float))
    crop = slice(int(SIZE*.3), int(SIZE*.7)); pair = [np.uint8(seen*255+.5), np.uint8(np.clip(beauty, 0, 1)**(1/2.2)*255+.5)]; font = ImageFont.load_default(18); sheet = Image.new('RGB', (2*SIZE+8, crop.stop-crop.start+30), 'white'); draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(zip(('photo; yellow = tracker, cyan = evaluation mask', 'render; yellow = the photo\'s lid line, cyan = its own'), pair)):
        im = im.copy(); cv2.polylines(im, [np.int32(r*16) for r in rings.values()], True, (255, 220, 0), 1, cv2.LINE_AA, 4)
        if not i:
            for mask in target.values():
                cv2.drawContours(im, cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 230, 255), 1)
        if i:
            for r in rings.values():
                cv2.drawContours(im, cv2.findContours(np.uint8(opening(skin, r)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 230, 255), 1)
        sheet.paste(Image.fromarray(im[crop]), (i*(SIZE+8), 28)); draw.text((i*(SIZE+8)+4, 4), label, fill='black', font=font)
    sheet.save(out/'lines.png'); [Image.fromarray(im[crop]).save(out/f'{name}.png') for name, im in zip(('photo', 'eyes'), pair)]
    if baseline:
        comparison(out, Path(baseline), SIZE*camera['focal']/close['focal']*full.shape[1]/(2*camera['cx']))
    return result


def truth_skin(path):
    """Share of skin per pixel from a truth render."""
    import OpenEXR
    with OpenEXR.File(str(path), separate_channels=True) as f:
        found = [np.asarray(c.pixels) for part in f.parts for name, c in part.channels.items() if 'skin' in name.lower()]
    if len(found) != 1:
        raise ValueError(f'no skin pass in {path}')
    return found[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path); p.add_argument('--photo', required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--baseline', type=Path, help='baseline bench folder for labelled comparisons')
    p.add_argument('--remeasure', action='store_true', help='explicitly reuse existing render passes')
    p.add_argument('--candidate', type=Path); p.add_argument('--light', type=Path); p.add_argument('--original'); p.add_argument('--truth', help='true openings of a MetaHuman head (npz)'); p.add_argument('--samples', type=int, default=32); a = p.parse_args(argv)
    for side, row in run(a.root, a.photo, a.out, candidate=a.candidate, light=a.light, original=a.original, truth=a.truth, samples=a.samples, baseline=a.baseline, remeasure=a.remeasure).items():
        print(side, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k not in ('iris', 'white', 'visible')}), {k: round(row[k]['difference'], 1) for k in ('iris', 'white') if row.get(k)})


if __name__ == '__main__':
    main()
