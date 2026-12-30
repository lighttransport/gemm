"""Build the three local eye-review movies from a prepared layered portrait."""
import argparse
import os
from pathlib import Path
import subprocess

import numpy as np

from . import eye_rig, eye_recheck, eye_movie
from ..reconstruction import eye_evidence
from ..rig.gnm_model import GNMModel


def deliver(root, folder, blender, light, subject):
    import json

    scripts = Path(__file__).resolve().parents[1]/'reconstruction'
    request = eye_rig.stage(root, folder, max_blink=1., light=light)
    scene = request.parent
    (folder/'P1').mkdir()
    eye_evidence.project(scene, folder/'P1/evidence.npz')
    with np.load(scene/'scene_assets.npz') as data:
        exterior = GNMModel().group('skin_exterior')[data['skin_native_ids']]
    np.save(folder/'exterior.npy', exterior)
    opts = ['--disable-autoexec', '--python-exit-code', '1']

    def run(script, blend, *args):
        command = [str(blender), '-b', '--factory-startup', '-noaudio']
        if blend:
            command.append(str(blend))
        command.extend([*opts, '--python', str(scripts/script), '--', *map(str, args)])
        subprocess.run(command, check=True)

    run('eye_sequence.py', None, request, folder)
    for stage in ['P0', 'P1']:
        path = folder/stage
        rig = path/'final.blend'
        run('eye_stage_check.py', rig, path/'report.json', folder/'exterior.npy')
        records = json.loads((path/'report.json').read_text())
        verify(records)
        run('eye_preview.py', rig, path/'render')
        eye_movie.encode(path)
    path = folder/'P2'
    audit = path/'audit'
    audit.mkdir(parents=True)
    report, evidence = eye_recheck.inspect(root)
    (audit/(subject+'.json')).write_text(json.dumps(report, indent=2))
    (audit/'support.json').write_text(json.dumps({subject: evidence}, indent=2))
    run('eye_calibrate.py', folder/'P1/final.blend', path, scene, audit, subject)
    run('eye_camera.py', path/'final.blend', 'review', path/'views')
    run('eye_camera.py', path/'final.blend', 'movie', path/'render')
    eye_movie.encode(path, cuts=(25, 57))


def verify(records):
    if [r['frame'] for r in records] != list(range(1, 97)):
        raise ValueError('Expected 96 frames at 24 fps')
    for row in records:
        for side in ('left', 'right'):
            if (row[side+'_skin_mm'] < 0 or row[side+'_lash_mm'] < 0
                    or row.get(side+'_fine_lash_mm', 0.) < 0):
                raise ValueError(f'Check shell contact at frame {row["frame"]}')
            if row[side+'_miss_mm'] > .01 or row['neck_mm'] > .01:
                raise ValueError(f'Check tracking at frame {row["frame"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--light', type=Path, required=True)
    parser.add_argument('--blender', default=os.environ.get('VHUMAN_BLENDER', 'blender'))
    args = parser.parse_args()
    deliver(args.root.resolve(), args.folder.resolve(), args.blender, args.light.resolve(), 'portrait')
