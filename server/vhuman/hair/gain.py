"""Scalp hair colour gain for one person, from their photo, in place of a value picked by eye.

Scalp strands take their colour from the lit photo and come out darker when they are shaded again (hair/face.py). This renders
the head once at a known gain, compares hair against forehead brightness with the photo, and solves for the gain that matches.
The result is fitted to the same photo: a setting, not a measure of accuracy.

    python -m server.vhuman.hair.gain CANDIDATE --scalp-hair strands.npz --out DIR [--head-fit fit.json] [--device cpu] [--check]

Then set VHUMAN_SCALP_HAIR_GAIN to the printed value when rendering.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from ..reconstruction.reference import srgb_to_linear

# hair brightness goes as gain ** POWER (0.84 to 0.85 on both heads it was measured on, gains 1.5 to 3)
POWER = .84
START = 1.5
LUMINANCE = np.float32([.2126, .7152, .0722])


def ratio(image, labels, confidence, hair_label, skin_label):
    """Median hair brightness over median forehead brightness, both linear."""
    linear = srgb_to_linear(np.float32(image)/255)
    hair = (labels == hair_label) & (confidence > .6)
    skin = (labels == skin_label) & (confidence > .8)
    rows = np.nonzero(skin.any(1))[0]
    if len(rows):
        skin[int(rows[0]+.25*(rows[-1]-rows[0])):] = False          # the upper quarter of the face
    if hair.sum() < 500 or skin.sum() < 500:
        raise ValueError(f'too little hair ({hair.sum()} px) or forehead ({skin.sum()} px) to compare')
    return float(np.median(linear[hair]@LUMINANCE)/np.median(linear[skin]@LUMINANCE))


def solve(photo, rendered, gain=START, power=POWER):
    """The gain at which a render that gave `rendered` at `gain` would give `photo`."""
    if not (photo > 0 and rendered > 0):
        raise ValueError('brightness ratios must be positive')
    return float(gain*(photo/rendered)**(1/power))


def measure(parser, path):
    from ..face_parsing import LABELS
    image = np.asarray(Image.open(path).convert('RGB').resize((1024, 1024), 3))
    labels, confidence = parser.predict(image)
    return ratio(image, labels, confidence, LABELS.index('hair'), LABELS.index('skin'))


def _render(candidate, out, gain, scalp, head_fit, device):
    from ..reconstruction.offline_render import render
    before = os.environ.get('VHUMAN_SCALP_HAIR_GAIN')
    os.environ['VHUMAN_SCALP_HAIR_GAIN'] = str(gain)
    try:
        render(candidate, out, device=device, resolution=512, samples=48, quality='full', detail_preset='source',
               preset='draft', save_blend=False, noisy=False, head_fit=head_fit, scalp_hair=scalp)
    finally:
        if before is None:
            del os.environ['VHUMAN_SCALP_HAIR_GAIN']
        else:
            os.environ['VHUMAN_SCALP_HAIR_GAIN'] = before
    return Path(out)/'beauty.png'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('candidate', type=Path)
    ap.add_argument('--scalp-hair', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='new folder for the renders')
    ap.add_argument('--head-fit', type=Path)
    ap.add_argument('--device', choices=('hip', 'cuda', 'optix', 'cpu'), default='hip')
    ap.add_argument('--check', action='store_true', help='render again at the solved gain and report how close it came')
    args = ap.parse_args(argv)
    from ..face_parsing import FaceParser
    render_args = dict(scalp=args.scalp_hair, head_fit=args.head_fit, device=args.device)
    with FaceParser() as parser:
        photo = measure(parser, args.candidate/'view_0.png')
        first = measure(parser, _render(args.candidate, args.out/'start', START, **render_args))
        gain = round(solve(photo, first), 2)
        report = dict(gain=gain, photo_ratio=round(photo, 3), ratio_at_start=round(first, 3), start=START)
        if not 0 < gain < 10:
            raise ValueError(f'no usable gain: {report}')
        if args.check:
            report['ratio_at_gain'] = round(measure(parser, _render(args.candidate, args.out/'check', gain, **render_args)), 3)
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    main()
