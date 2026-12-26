"""Trace the opening between the eyelids in a photo.

The face tracker gives 16 points around each eye. They run up to a few percent of the eye width beside the real edge of the lids, differently on every face, so a
small network looks at the picture and corrects them. It was trained on MetaHuman renders, where the opening is known. Its weights are not part of the
repository; without them the tracker's own line is used.
"""
import os
from pathlib import Path

import cv2
import numpy as np

from . import lid_fit

N = 128                                        # side of the crop, pixels; it is 1.5 eye widths wide
MIN_AGREE = .55                                # the network may correct the tracker's line, not look elsewhere


def weights_file():
    path = Path(os.environ.get('VHUMAN_LID_LINE') or Path(os.environ.get('VHUMAN_MH_MODELS', '/mnt/nvme01/models/vhuman-mh')).parent/'vhuman-lid-line/current.pt')
    return path if path.is_file() else None


def network(channels=(16, 32, 64, 96)):
    """Input [n, 4, N, N]: normalized RGB and the tracker's opening as -1/1. Output [n, N, N]: logit of the opening."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self, c):
            super().__init__(); block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
            self.down = nn.ModuleList([block(4, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])]); self.up = nn.ModuleList([block(c[3]+c[2], c[2]), block(c[2]+c[1], c[1]), block(c[1]+c[0], c[0])]); self.end = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            keep = []
            for i, step in enumerate(self.down):
                x = step(x if i == 0 else F.avg_pool2d(x, 2)); keep.append(x)
            for step, k in zip(self.up, keep[-2::-1]):
                x = step(torch.cat([F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False), k], 1))
            return self.end(x)[:, 0]
    return Net(channels)


def crop(photo, ring):
    """Network input and the matrix photo -> crop. photo: uint8 RGB. Eyes with the outer corner on the right are mirrored, so all look alike."""
    ring = np.asarray(ring, float); zoom = N/(1.5*np.linalg.norm(ring[lid_fit.NOSE]-ring[lid_fit.OUTER])); c = ring.mean(0); turn = -1. if ring[lid_fit.NOSE, 0] < ring[lid_fit.OUTER, 0] else 1.
    A = np.float64([[turn*zoom, 0, N/2-turn*zoom*c[0]], [0, zoom, N/2-zoom*c[1]]]); im = cv2.warpAffine(np.float32(photo)/255, A, (N, N), flags=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    old, lid_fit.ZOOM = lid_fit.ZOOM, 1
    try:
        mask = lid_fit.fill(ring@A[:, :2].T+A[:, 2], (0., 0., float(N), float(N)))
    finally:
        lid_fit.ZOOM = old
    im = (im-im.mean())/(im.std()+.05); return np.float32(np.concatenate([im.transpose(2, 0, 1), mask[None]*2.-1])), A


def smooth(mask, ring):
    """The same opening with two smooth lid lines: no notches from lashes and highlights, no bays."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    axis = ring[lid_fit.NOSE]-ring[lid_fit.OUTER]; axis = axis/np.linalg.norm(axis)*np.sign(axis[0] or 1); normal = np.array([-axis[1], axis[0]]); lids = []
    for line in lid_fit.lines(mask, axis):
        v = line@normal; chord = np.linspace(v[0], v[-1], len(v)); v = chord+gaussian_filter1d(median_filter(v-chord, 5, mode='nearest'), 1., mode='nearest'); v[[0, -1]] = chord[[0, -1]]; lids.append((line@axis)[:, None]*axis+v[:, None]*normal)
    out = np.zeros(mask.shape, np.uint8); cv2.fillPoly(out, [np.int32(np.round(np.concatenate([lids[0], lids[1][::-1]])*16))], 1, shift=4); return out > 0


def openings(photo, rings, weights=None):
    """{side: (mask, box, report)}, in the form that lid_fit.fit_eye takes."""
    out = {}; net = None
    if weights:
        import torch
        net = network(); net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)); net.eval()
    for side, ring in rings.items():
        box = lid_fit.box_of(ring); mask = lid_fit.fill(ring, box); report = dict(source='tracker')
        if net is not None:
            x, A = crop(photo, ring)
            with torch.no_grad():
                logit = net(torch.from_numpy(x[None]))[0].numpy()
            h, w = mask.shape; y, u = np.mgrid[:h, :w]; at = np.stack([(u+.5)/lid_fit.ZOOM+box[0]-.5, (y+.5)/lid_fit.ZOOM+box[1]-.5], -1)@A[:, :2].T+A[:, 2]
            seen = cv2.remap(np.float32(logit), np.float32(at[..., 0]), np.float32(at[..., 1]), cv2.INTER_CUBIC, borderValue=-9.) > 0; n, label, stat, _ = cv2.connectedComponentsWithStats(np.uint8(seen))
            seen = smooth(label == 1+stat[1:, cv2.CC_STAT_AREA].argmax(), np.asarray(ring, float)) if n > 1 else seen; agree = lid_fit.overlap(seen, mask); report.update(agrees_with_tracker=round(agree, 3))
            if agree >= MIN_AGREE:
                mask = seen; report['source'] = 'network'
        out[side] = mask, box, report
    return out
