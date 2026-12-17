"""Pipeline-wide skin white balance from a MetaHuman skin-albedo prior.

The source photos (e.g. Multiface) can carry a strong camera cast that every texture inherits (head map, ear bakes).
Skin tone across people varies mostly along the red-blue axis (melanin/haemoglobin), while a green/magenta cast moves
the green axis. We therefore correct only the green-axis component of the subject's median linear log-chroma,
moving it to the median of the MetaHuman basecolor population, keep red-blue balance, and renormalise so the median
skin luminance (Rec.709 Y) is unchanged.
The result is one linear RGB gain applied to the skin material's final Base Color (head map + ear layers), so no seam
can appear between sources. Real photos stay the only colour source; this is a global gain, recorded in the report.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

GREEN_AXIS = np.array([-.5, 1., -.5])/np.linalg.norm([-.5, 1., -.5])
# Median / p10 / p90 of the green-axis log-chroma over 100 local MetaHuman basecolor textures (cheek band of the UV
# atlas, linear), from mh_target(); see README. Recompute with: python -m server.vhuman.agentic.white_balance --mh DIR
MH_TARGET = dict(median=-.1502, p10=-.3135, p90=.0204, samples=100)


def _lin(c):
    return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)


def log_chroma(rgb_linear):
    m = np.median(np.log(np.maximum(rgb_linear, 1e-4)), 0)
    return m-m.mean()


def mh_target(samples_dir, step=5):
    """Green-axis statistics of MetaHuman skin basecolors (for regenerating MH_TARGET)."""
    vals = []
    for f in sorted(Path(samples_dir).glob('*/tex/basecolor.png'))[::step]:
        t = np.asarray(Image.open(f).convert('RGB'), np.float32)/255
        H, W = t.shape[:2]
        vals.append(float(log_chroma(_lin(t[int(H*.35):int(H*.65), int(W*.2):int(W*.4)].reshape(-1, 3)))@GREEN_AXIS))
    v = np.array(vals)
    return dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)),
                samples=len(v))


def estimate(candidate, target=MH_TARGET, strength=1.):
    """Gain for a reconstruction's candidate dir (skin_basecolor.png over skin_coverage.png)."""
    candidate = Path(candidate)
    base = _lin(np.asarray(Image.open(candidate/'skin_basecolor.png').convert('RGB'), np.float32)/255)
    cov = np.asarray(Image.open(candidate/'skin_coverage.png').convert('L')) > 0
    if cov.sum() < 1000:
        return dict(gain=[1., 1., 1.], status='too little observed skin')
    c = log_chroma(base[cov])
    axis = float(c@GREEN_AXIS)
    delta = strength*(target['median']-axis)
    gain = np.exp(delta*GREEN_AXIS)
    # keep the subject's median skin luminance (Rec.709 Y): green carries most of Y, so a pure chroma shift darkens
    med = np.exp(np.median(np.log(np.maximum(base[cov], 1e-4)), 0))
    Y = np.array([.2126, .7152, .0722])
    gain *= float(med@Y)/float((med*gain)@Y)
    return dict(gain=gain.tolist(), subject_green_axis=axis, target=target, strength=strength,
                outside_population=bool(not target['p10'] <= axis <= target['p90']), subject_log_chroma=c.tolist(),
                corrected_log_chroma=(c+delta*GREEN_AXIS).tolist(), status='ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', type=Path)
    ap.add_argument('--mh', type=Path, help='MetaHuman samples dir: print the target statistics')
    a = ap.parse_args()
    if a.mh:
        print(json.dumps(mh_target(a.mh), indent=1))
    if a.candidate:
        print(json.dumps(estimate(a.candidate), indent=1))


if __name__ == '__main__':
    main()
