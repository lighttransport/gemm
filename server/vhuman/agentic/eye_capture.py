"""Reduce a local frame sequence to a portrait control track without storing the photos."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..face_assets import asset_path
from ..native_landmarks import FaceLandmarker


def controls(shapes):
    # Relative look changes are less sensitive to camera yaw and identity bias.
    def series(name):
        return gaussian_filter1d([s[name] for s in shapes], .55)
    def offset(name):
        v = series(name)
        return v-np.median(v)

    result = {}
    for side in ['Left', 'Right']:
        prefix = side.lower()+'_'
        result[prefix+'blink'] = np.clip(.95*series('eyeBlink'+side), 0, .95)
        result[prefix+'brow_offset'] = np.clip(
            offset('browOuterUp'+side)-offset('browDown'+side), -.5, .5)
    result['blink'] = .5*(result['left_blink']+result['right_blink'])
    for side in ['left', 'right']:
        result[side+'_blink'] -= result['blink']
    result['brow_lift'] = np.clip(offset('browInnerUp'), -.5, 1.)
    result['soft_smile'] = np.clip(.5*(series('mouthSmileLeft')+series('mouthSmileRight')), 0., 1.)
    result['yaw'] = np.clip(9*(offset('eyeLookOutLeft')-offset('eyeLookInLeft')
                              +offset('eyeLookInRight')-offset('eyeLookOutRight')), -10., 10.)
    result['pitch'] = np.clip(8*(offset('eyeLookUpLeft')+offset('eyeLookUpRight')
                                -offset('eyeLookDownLeft')-offset('eyeLookDownRight')), -8., 8.)
    return [{k: float(v[i]) for k, v in result.items()} for i in range(len(shapes))]


def measure(folder):
    rows = []
    with FaceLandmarker(asset_path('mediapipe'), threads=3) as tracker:
        for frame in sorted(folder.glob('*.png')):
            photo = cv2.imread(str(frame))
            if photo is None:
                raise ValueError(f'Unreadable capture {frame.name}')
            faces = tracker.detect(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
            if len(faces) != 1:
                raise ValueError(f'Expected one tracked face at {frame.name}')
            item = faces[0]
            points = item['landmarks'][:, :2]*[photo.shape[1], photo.shape[0]]
            def aperture(top, bottom, a, b):
                return float(np.linalg.norm(points[top]-points[bottom])/np.linalg.norm(points[a]-points[b]))
            rows.append(dict(frame=frame.stem, left=aperture(386, 374, 362, 263),
                             right=aperture(159, 145, 133, 33), shapes=item['blendshapes']))
    if len(rows) < 3:
        raise ValueError('Expected at least three sequential PNGs')
    track = controls([r.pop('shapes') for r in rows])
    return dict(frames=rows, controls=track, timing='one sample per source PNG')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = measure(args.folder)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False))
    print(len(data['frames']), 'frames')
    for side in ['left', 'right']:
        ratio = [r[side] for r in data['frames']]
        blink = [r['blink']+r[side+'_blink'] for r in data['controls']]
        print(side, 'aperture', min(ratio), max(ratio), 'blink', min(blink), max(blink))


if __name__ == '__main__':
    main()
