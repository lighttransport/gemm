"""Shot-local, bidirectional temporal filtering for the P3 eye take."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def correspondence(a, b, solver):
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (a, b)]
    ab = solver.calc(*gray, None)
    ba = solver.calc(*gray[::-1], None)
    grid = np.indices(a.shape[:2], dtype=np.float32)[::-1].transpose(1, 2, 0)

    def mapping(flow, reverse):
        uv = grid+flow
        error = np.linalg.norm(flow+warp(reverse, uv), axis=2)
        interior = ((uv >= 1) & (uv < np.array(a.shape[1::-1])-2)).all(2)
        return uv, interior*np.clip(1-error/.85, 0., 1.)

    return mapping(ab, ba), mapping(ba, ab)


def warp(image, uv):
    return cv2.remap(image, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def stabilize(frame, neighbors):
    # Protect specular peaks and high-contrast lash/iris boundaries.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    spread = cv2.dilate(gray, None)-cv2.erode(gray, None)
    safe = np.clip(1-spread.astype(np.float32)/48, 0., 1.)*(frame.max(2) < 235)
    result = frame.astype(np.float32)
    for other, (uv, confidence) in neighbors:
        delta = warp(other, uv).astype(np.float32)-frame
        weight = .24*safe*confidence*np.clip(1-abs(delta).max(2)/25, 0., 1.)
        result += delta*weight[..., None]
    return result.round().astype(np.uint8)


def process(folder, cuts=(25, 57), count=96):
    cv2.setNumThreads(3)
    solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dest = folder/'render'
    dest.mkdir(exist_ok=True)
    report = []
    for start, end in zip((1, *cuts), (*cuts, count+1)):
        frames = []
        for i in range(start, end):
            image = cv2.imread(str(folder/'raw'/f'{i:04d}.png'))
            if image is None or (frames and frames[0].shape != image.shape):
                raise ValueError(f'Invalid raw frame {i}')
            frames.append(image)
        pairs = [correspondence(a, b, solver) for a, b in zip(frames, frames[1:])]
        filtered = []
        for j, frame in enumerate(frames):
            neighbors = []
            if j:
                neighbors.append((frames[j-1], pairs[j-1][1]))
            if j < len(pairs):
                neighbors.append((frames[j+1], pairs[j][0]))
            filtered.append(stabilize(frame, neighbors))
            path = dest/f'{start+j:04d}.png'
            if not cv2.imwrite(str(path), filtered[-1]):
                raise IOError(path)
        # Evaluate both sequences with identical flow and visibility masks.
        errors = np.zeros(2)
        pixels = 0
        for j, ((uv, confidence), _) in enumerate(pairs):
            valid = confidence > .5
            pixels += valid.sum()
            for k, seq in enumerate((frames, filtered)):
                errors[k] += cv2.absdiff(seq[j], warp(seq[j+1], uv))[valid].sum()
        if not pixels:
            raise ValueError('No consistent frame pairs')
        raw, final = errors/(3*pixels)
        # Track high frequency energy separately: a lower warp error can
        # also result from smoothing away fine eyelashes.
        def energy(seq):
            return float(np.mean([cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                                                 cv2.CV_32F).var() for im in seq]))
        high = energy(frames)
        kept = energy(filtered)/high if high > 0 else None
        report.append(dict(start=start, end=end-1, valid_pixels=int(pixels),
                           raw_warp_mae=raw, filtered_warp_mae=final, laplacian_variance_ratio=kept))
    (folder/'temporal.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    print(process(Path(sys.argv[1])))
