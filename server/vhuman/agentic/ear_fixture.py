"""Calibrated Multiface ear fixture: full perspective cameras in the tracked head frame.

Tracked geometry is written for evaluation only and must never become a fitting target.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..reconstruction.prepare_datasets import load_krt, multiface_camera

ROOT = Path('/mnt/nvme02/data/vhuman/multiface/extracted')


def _frame(root, expression, frame):
    meshes = sorted((root/('tracked_mesh--'+expression)).rglob(f'{frame}.bin'))
    if not meshes:
        raise FileNotFoundError(f'tracked frame {frame} missing for {expression}')
    mesh = meshes[0]
    return mesh, np.loadtxt(mesh.with_name(mesh.stem+'_transform.txt'))


def build(root=ROOT, expression='E057_Cheeks_Puffed', frame='021897', *, max_pitch=25.,
          holdout_yaw=(40., 75.)):
    """Return fixture dict. One profile per side inside holdout_yaw is reserved for evaluation."""
    mesh, transform = _frame(root, expression, frame)
    images = next(next((root/('images--'+expression)).glob('*/images/*')).parent.glob(expression))
    views = []
    for name, (k, rt) in load_krt(next(root.rglob('KRT'))).items():
        path = images/name/f'{frame}.png'
        if not path.exists():
            continue
        cam = multiface_camera(k, rt, transform)
        x, y, z = cam.origin
        yaw = float(np.degrees(np.arctan2(x, z)))
        pitch = float(np.degrees(np.arctan2(y, np.hypot(x, z))))
        if abs(pitch) > max_pitch:
            continue
        views.append(dict(image=str(path), kind='photo', camera_id=name, yaw=round(yaw, 2),
                          pitch=round(pitch, 2), camera=cam.as_dict()))
    views.sort(key=lambda r: abs(r['yaw'])+abs(r['pitch']))
    if not views:
        raise ValueError('no calibrated views')
    views[0]['role'] = 'front'
    for sign in (-1, 1):
        side = [v for v in views if v.get('role') is None and sign*v['yaw'] > 0
                and holdout_yaw[0] <= abs(v['yaw']) <= holdout_yaw[1]]
        if len(side) > 1:  # keep at least one training profile per side
            side[len(side)//2]['role'] = 'holdout'
    for v in views:
        v.setdefault('role', 'train')
    return dict(expression=expression, frame=frame, tracked_mesh=str(mesh), units='metres',
                note='tracked_mesh is evaluation-only', views=views)


def tracked_points(fixture):
    """Tracked vertices in the camera frame (metres)."""
    return np.fromfile(fixture['tracked_mesh'], dtype=np.float32).reshape(-1, 3).astype(float)*.001


def ear_views(fixture, roles=('train',), min_yaw=35.):
    """views.json rows compatible with ear_fusion (front excluded)."""
    return dict(views=[v for v in fixture['views'] if v['role'] in roles and abs(v['yaw']) >= min_yaw])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--expression', default='E057_Cheeks_Puffed')
    ap.add_argument('--frame', default='021897')
    a = ap.parse_args()
    fx = build(expression=a.expression, frame=a.frame)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'fixture.json').write_text(json.dumps(fx, indent=1))
    (a.out/'views.json').write_text(json.dumps(ear_views(fx)))
    (a.out/'holdout.json').write_text(json.dumps(ear_views(fx, ('holdout',))))
    for v in fx['views']:
        print(v['role'], v['camera_id'], v['yaw'], v['pitch'])


if __name__ == '__main__':
    main()
