"""Render fitted GNM geometry under identical held-out fixture cameras."""
import json
import numpy as np
from PIL import Image, ImageDraw

from . import ear_eval
from ..reconstruction.reference import Camera


def review(runs, sid, out, size=256):
    fixture = runs[0]/sid/'fixture'
    views = json.loads((fixture/'fixture.json').read_text())['views']
    views = {v['camera_id']: Camera.from_dict(v['camera']) for v in views}
    names = ('yaw_m90', 'yaw_m40', 'front', 'yaw_p40', 'yaw_p90')
    canvas = Image.new('RGB', (size*len(names), (size+24)*(1+len(runs))), '#171923')
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(names):
        draw.text((size*i+6, 5), name)
        with Image.open(fixture/f'{name}.png') as im:
            canvas.paste(im.resize((size, size)), (size*i, 24))
    for j, run in enumerate(runs, 1):
        y = (size+24)*j
        draw.text((6, y+5), run.name+' / GNM before ear replacement')
        recon = run/sid/'recon'
        path = run/sid/'registration.json'
        if not path.exists():
            path = next(recon.glob('ear_calibrated_v*/registration.json'))
        reg = json.loads(path.read_text())
        with np.load(recon/'geometry/reconstruction/front/geometry.npz') as z:
            v = ear_eval.transform(z['captured'][0], reg)
            f = z['triangles']
        a, b, c = v[f].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
        for i, name in enumerate(names):
            camera = views[name].scaled(size/(2*views[name].cx))
            ids = ear_eval.raster(camera, v, f, (size, size))
            strength = np.abs(normal@camera.rotation.T@np.array([-.4, .4, .82]))
            rgb = (np.clip(.25+.75*strength[ids, None], 0, 1)*[211, 220, 230]).astype('uint8')
            rgb[ids < 0] = [35, 38, 47]
            canvas.paste(Image.fromarray(rgb), (size*i, y+24))
    canvas.save(out/f'{sid}.png')


def regional_errors(runs, subjects, out, size=256):
    """Evaluation only. Fixed MH-to-GNM binding and existing landmark registration."""
    import csv
    from .ear_bench import V1
    from ..metahuman import binding, register, samples
    gnm = register.load_gnm()
    link = binding.load_binding()
    ids = link['skin_ids']
    if not np.array_equal(ids, gnm['skin_ids']):
        raise ValueError('GNM skin indexing differs from evaluation binding')
    groups = gnm['groups']
    regions = dict(front=groups['hockey_mask'], ears=groups['ears'], chin=groups['chin_region'])
    for name in ('orbital', 'temple', 'cheek', 'parotid'):
        regions[name] = groups['left_'+name+'_region'] | groups['right_'+name+'_region']
    rows = []
    for sid in subjects:
        mh = samples.load_sample(V1/'samples'/sid)
        truth = binding.evaluate(link, samples.to_vhuman(mh['face']['head'][0]))
        fixture = json.loads((runs[0]/sid/'fixture/fixture.json').read_text())
        cameras = {v['camera_id']: Camera.from_dict(v['camera']) for v in fixture['views']}
        canvas = Image.new('RGB', (3*size, (size+24)*len(runs)), '#171923')
        draw = ImageDraw.Draw(canvas)
        for j, run in enumerate(runs):
            root = run/sid
            reg = root/'registration.json'
            if not reg.exists():
                reg = next((root/'recon').glob('ear_calibrated_v*/registration.json'))
            with np.load(root/'recon/geometry/reconstruction/front/geometry.npz') as z:
                v = ear_eval.transform(z['full_captured'][0][ids], json.loads(reg.read_text()))
            error = 1000*np.linalg.norm(v-truth, axis=1)
            row = dict(run=run.name, subject=sid)
            for name, mask in regions.items():
                if mask[ids].any():
                    row[name+'_mm'] = float(error[mask[ids]].mean())
            rows.append(row)
            y = j*(size+24)
            draw.text((5, y+5), run.name+' / bound skin distance, blue 0 mm to red 10+ mm')
            f = gnm['skin_tris']
            t = np.clip(error[f].mean(1)/10, 0, 1)
            colors = np.column_stack([245*t, 175*(1-abs(2*t-1)), 230*(1-t)]).astype('uint8')
            for i, name in enumerate(('yaw_m90', 'front', 'yaw_p90')):
                camera = cameras[name].scaled(size/(2*cameras[name].cx))
                index = ear_eval.raster(camera, v, f, (size, size))
                rgb = colors[index]
                rgb[index < 0] = [35, 38, 47]
                canvas.paste(Image.fromarray(rgb), (size*i, y+24))
        canvas.save(out/f'{sid}_distance.png')
    with (out/'regions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
