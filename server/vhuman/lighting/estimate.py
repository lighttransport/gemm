"""Light of a baked portrait: python -m server.vhuman.lighting.estimate BAKE --photo view.png [--original full_size.jpg] --out DIR

BAKE is a folder of the skin bake with the learned skin colour (geometry.npz, observations.json, learned_*_0). The photo is the view the bake
used; the original only serves the eyes, whose lamps need every pixel. Writes light.hdr (upright, for offline_render hdri_up='y') and light.json."""
import argparse, json
from pathlib import Path
import cv2, numpy as np
from ..reconstruction.reference import photo_camera
from . import envmap, eyes, fit, shadows

AWAY = 20.              # degrees between the fitted eyes' axis and the camera: beyond it the person looks elsewhere


def linear(x):
    return np.where(x <= .04045, x/12.92, ((np.maximum(x, .04045)+.055)/1.055)**2.4).astype(np.float32)


def read(path):
    x = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if x is None:
        raise FileNotFoundError(f'cannot read {path}')
    return x[..., ::-1].astype(np.float32)/255


def plane(path):
    x = cv2.imread(str(path), cv2.IMREAD_UNCHANGED); return x if x is None or x.ndim == 2 else x[..., -1] if x.shape[2] == 4 else x[..., 0]


def place(view, original, *, least=60):
    """(2, 3) map from view pixels to pixels of the original photo it was cut from (scale, turn and shift)."""
    grey = lambda x: cv2.cvtColor(np.uint8(np.clip(x, 0, 1)*255), cv2.COLOR_RGB2GRAY); small = min(1., 2000/max(original.shape[:2])); b = cv2.resize(grey(original), None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
    find = cv2.SIFT_create(4000); (k1, f1), (k2, f2) = find.detectAndCompute(grey(view), None), find.detectAndCompute(b, None)
    pairs = [p[0] for p in cv2.BFMatcher().knnMatch(f1, f2, k=2) if len(p) == 2 and p[0].distance < .7*p[1].distance] if f1 is not None and f2 is not None else []
    if len(pairs) >= least:
        m, ok = cv2.estimateAffinePartial2D(np.float32([k1[p.queryIdx].pt for p in pairs]), np.float32([k2[p.trainIdx].pt for p in pairs]), ransacReprojThreshold=2)
        if m is not None and ok.sum() >= least:
            return m/small
    raise ValueError('the original photo does not contain the view')


def lamps_in_eyes(bake, camera, photo, to_photo, opening=None):
    """([lamps of each eye], notes). photo: linear RGB, to_photo: view pixels -> photo pixels."""
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); points = np.load(Path(bake)/'geometry.npz')['full_captured'][0]; origin = np.asarray(camera['origin'], float); turn = np.asarray(camera['rotation'], float)
    zoom = float(np.hypot(*to_photo[:, 0])); at = lambda q: to_photo[:, :2]@q+to_photo[:, 2]; focal = camera['focal']*zoom; centre = at(np.array([camera['cx'], camera['cy']])); found, notes = [], []
    see = None if opening is None else cv2.warpAffine(np.float32((opening > 0) & (opening <= 80)), np.float64(to_photo), photo.shape[1::-1])
    for side, out in (('left_eye', 1), ('right_eye', -1)):
        ball = points[model.group(side)].mean(0); iris = points[model.group(side) & model.group('irises')].mean(0); axis = (iris-ball)/np.linalg.norm(iris-ball); away = np.degrees(np.arccos(np.clip(axis@(origin-ball)/np.linalg.norm(origin-ball), -1, 1)))
        q = turn@(iris-origin); guess = at(np.array([camera['cx']-camera['focal']*q[0]/q[2], camera['cy']+camera['focal']*q[1]/q[2]])); px = -focal*eyes.HUMAN[1]/q[2]
        if away > AWAY:
            notes.append(f'{side}: looks {away:.0f} degrees past the camera, not used'); continue
        if px < 14 or not (px < guess[0] < photo.shape[1]-px and px < guess[1] < photo.shape[0]-px):
            notes.append(f'{side}: iris too small or outside the photo'); continue
        xy, wide, edge = eyes.find_iris(photo, guess, px)
        if edge < .3 or abs(np.log(wide/px)) > .075:
            notes.append(f'{side}: no clear edge of the iris (contrast {edge:.2f}, width {wide/px:.2f} of expected), not used'); continue
        mirror = eyes.cornea(xy, wide, eyes.looking_at(iris-origin, np.zeros(3), out), focal, centre, turn); lamps = eyes.catchlights(photo, mirror, xy, wide, focal, centre, turn, visible=see)
        found.append(lamps); notes.append(f'{side}: iris {wide:.0f} px, {len(lamps)} lamp(s)')
    return found, notes


def eye_reflections(geometry, camera, photo):
    """Eye-measured lamps of the catchlights in `photo`, including off-axis gazes and lamps cut by a lid.

    These are the small bright sources the eyes mirror; they drive camera-only crisp reflections, not the skin's light.
    """
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); points = np.load(Path(geometry)/'geometry.npz')['full_captured'][0]
    origin = np.asarray(camera['origin'], float); turn = np.asarray(camera['rotation'], float)
    centre = np.array([camera['cx'], camera['cy']]); per_eye = []
    for side, out in (('left_eye', 1), ('right_eye', -1)):
        ball = points[model.group(side)].mean(0); iris = points[model.group(side) & model.group('irises')].mean(0)
        axis = eyes.looking_at(iris-origin, np.zeros(3), out)
        q = turn@(iris-origin); guess = np.array([camera['cx']-camera['focal']*q[0]/q[2], camera['cy']+camera['focal']*q[1]/q[2]])
        px = -camera['focal']*eyes.HUMAN[1]/q[2]
        if px < 14 or not (px < guess[0] < photo.shape[1]-px and px < guess[1] < photo.shape[0]-px):
            continue
        xy, wide, edge = eyes.find_iris(photo, guess, px)
        if edge < .3 or abs(np.log(wide/px)) > .075:
            continue
        mirror = eyes.cornea(xy, wide, axis, camera['focal'], centre, turn)
        per_eye.append(eyes.catchlights(photo, mirror, xy, wide, camera['focal'], centre, turn, reach=1.02, least=.12))
    out = []
    for v in eyes.merge(per_eye, within=22.):
        d = v['direction']
        # A real lamp on a 30 px iris can be just 2 px; only single-pixel lid/tearline glints are noise.
        if d[2] < .2 or abs(d[1]) > .8 or v['pixels'] < 2:
            continue
        # The bright core of a 2 px catchlight hides the lamp's soft edge (1.5 deg floor): widen it to the full spot.
        grow = 1.4 if v['pixels'] <= 2 else 1.
        hu, hv = np.radians(v['half_u']*grow), np.radians(v['half_v']*grow)
        half_u, half_v = round(v['half_u']*grow, 2), round(v['half_v']*grow, 2)
        solid = 4.*hu*hv                                 # solid angle of the soft-edged superellipse in cycles_scene.soft_limbus
        out.append(dict(direction=[round(float(x), 4) for x in v['direction']], spread=round(v['spread'], 2),
                        half_u=half_u, half_v=half_v, angle=round(v['angle'], 1),
                        energy=[float(x*solid) for x in v['radiance']], pixels=v['pixels'], eyes=v['eyes']))
    return out


def estimate(bake, photo, original=None):
    """(light of fit.light, lamps of the eyes, report)."""
    bake = Path(bake); view = read(photo); lin = linear(view); albedo = linear(read(bake/'learned_colour_0.png')); normal = np.load(bake/'learned_normals_0.npz')['normals'].astype(np.float32)
    camera = photo_camera(bake); normal = normal@np.asarray(camera['rotation'], np.float32); masks = read(bake/'learned_hair_0.png'); out = plane(bake/'learned_exclusion_0.png')
    if not lin.shape == albedo.shape == normal.shape == masks.shape:
        raise ValueError('photo and bake differ in size: use the view the bake was made from')
    bare = (masks[..., 2] > .9) & (masks[..., 0] < .08) & (masks[..., 1] < .08) & (lin.max(-1) < .95)
    if out is not None:
        bare &= out < 128
    bare = cv2.erode(np.float32(bare), np.ones((5, 5))); full, m = (lin, np.float64([[1, 0, 0], [0, 1, 0]]))
    if original is not None:
        raw = read(original); m = place(view, raw); full = linear(raw)
        if np.hypot(*m[:, 0]) < 1:                                        # the view is the larger one: nothing to gain
            full, m = lin, np.float64([[1, 0, 0], [0, 1, 0]])
    per_eye, notes = lamps_in_eyes(bake, camera, full, m, plane(bake/'openings_0.png')); lamps = eyes.merge(per_eye); g = np.load(bake/'geometry.npz'); skin, faces = g['captured'][0], g['triangles']
    s, n, at, w = shadows.patches(lin, albedo, normal, shadows.positions(skin, faces, camera, lin.shape), bare); seen = shadows.watcher(skin, faces, at, n)
    light = fit.light(s, n, w, lamps, seen=seen); light['eye_lamps'] = eye_reflections(bake, camera, lin)
    grey = s.mean(1); image = envmap.build(light, height=64); d, area = envmap.directions(24)             # judged by the map itself, with shadows
    small = cv2.resize(image, (48, 24), interpolation=cv2.INTER_AREA).reshape(-1, 3)*area.reshape(-1, 1); d = d.reshape(-1, 3); hit = small.sum(1) > 0; again = (np.clip(n@d[hit].T, 0, None)*seen(d[hit]))@small[hit]/np.pi
    return light, lamps, dict(eyes=notes, skin_error=float(np.median(abs(again.mean(1)/grey-1))), even_light_error=float(np.median(abs(np.median(grey)/grey-1))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('bake', type=Path); p.add_argument('--photo', type=Path, required=True); p.add_argument('--original', type=Path); p.add_argument('--out', type=Path, required=True); a = p.parse_args(argv)
    light, lamps, report = estimate(a.bake, a.photo, a.original); envmap.save(a.out, envmap.build(light), light, report=report)
    for note in report['eyes']:
        print(' ', note)
    for v in light['lamps']:
        x, y, z = v['direction']
        if v['share'] > .02:
            print(f"  {v['source']}: {np.degrees(np.arctan2(x, z)):+.0f} right, {np.degrees(np.arcsin(y)):+.0f} up, {v['share']:.0%} of the light, {v['width']:.0f} degrees wide")
    print(f"{a.out}: skin explained within {report['skin_error']:.0%} (even light {report['even_light_error']:.0%})")


if __name__ == '__main__':
    main()
