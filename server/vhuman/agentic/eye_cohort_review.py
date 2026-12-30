"""Source-camera overlays for the fixed CPU cohort."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from .eye_precision import fit, Camera
from .eye_cpu import lighting


def review(root, output, fallback):
    summary = {}
    for scene in sorted(root.glob('*_off/render_1024')):
        name = scene.parent.name[:-4]
        out = output/name
        rows = fit(scene, out, partial=True)
        lighting(scene, out)
        image = cv2.imread(str(scene/'accessory_source.png'))
        params = json.loads((scene/'scene.json').read_text())['camera']
        params.pop('units', None)
        params['rotation'] = np.array(params['rotation'])
        camera = Camera(**params)
        path = fallback/name/'fit.json'
        override = json.loads(path.read_text()) if path.exists() else {}
        summary[name] = {}
        for side, row in rows.items():
            model = row.get('joint', row['sphere'])
            record = dict(arc=row['supported_arc'], inferred='joint' not in row)
            if row['circle']:
                x,y,r = row['circle']
                cv2.circle(image,(round(x),round(y)),round(r),(0,255,0),1)
                for label, sphere in [('original', model), ('fallback', override.get(side))]:
                    if not sphere:
                        continue
                    axis = np.array(sphere['axis'])
                    point = np.array(sphere['center_m'])+.8*sphere['radius_m']*axis
                    xy, _ = camera.project(point)
                    record[label+'_center_px'] = float(np.linalg.norm(xy-[x,y]))
                    cv2.drawMarker(image,tuple(np.rint(xy).astype(int)),(255,180,0) if label=='original'
                                   else (0,0,255),cv2.MARKER_CROSS,9,1)
            summary[name][side] = record
        cv2.imwrite(str(out/'overlay.png'),image)
        print(name,[round(x['arc'],3) for x in summary[name].values()],flush=True)
    (output/'results.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    review(*map(Path,sys.argv[1:]))
