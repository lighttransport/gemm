"""Remove the dark patches of a face texture baked from one portrait.

Two things darken it. Skin the portrait does not show (sides, under the jaw, neck) holds a flat or smeared colour, often
of a collar; and one side of a face lit from the side keeps its shadow. The first is replaced by the subject's skin tone,
the second is lifted towards the mirrored side. Only broad brightness changes, so brows, lips and beard stay.
"""
from __future__ import annotations

import numpy as np

from ..rig.bake import dilate, rasterize_uv

LUMA = np.array([.2126, .7152, .0722])
TRUST = (.1, .45)     # confidence at which the portrait starts to count, and counts fully
RADIUS = .012         # metres; brightness is compared over patches of this size
MAX_GAIN = 3.
# Below the chin, and behind and under the jaw, the portrait mostly shows a collar. Metres.
UNDER_CHIN = (0., .006)
UNDER_JAW = (.038, .048)   # below the upper teeth ...
BEHIND_CHIN = (.028, .042) # ... and this far behind the front of the chin
LIFT = .85            # part of the difference to the mirrored side that is removed


def _linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def _srgb(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - .055)


def _smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def clean(texture: np.ndarray, confidence: np.ndarray, positions: np.ndarray, uv: np.ndarray, triangles: np.ndarray,
          res: int = 1024, mouth: float | None = None):
    """(texture, report) with the patches removed.

    ``positions`` are the skin mesh in the face rig's frame, mirrored about x = 0, in metres. ``texture`` and
    ``confidence`` share its atlas, and ``mouth`` is the height of the upper teeth. Returns the input unchanged when too little of the face was seen.
    """
    from PIL import Image
    from scipy.spatial import cKDTree
    size = texture.shape[1::-1]
    conf = np.asarray(Image.fromarray(confidence).resize((res, res))).astype(float) / 255
    small = _linear(np.asarray(Image.fromarray(texture).resize((res, res), Image.Resampling.BOX)).astype(float) / 255)
    tid, bary = rasterize_uv(uv, triangles, res)
    ys, xs = np.nonzero(tid >= 0)
    corners, weights = triangles[tid[ys, xs]], bary[ys, xs].astype(float)
    at = (weights[..., None] * positions[corners]).sum(1)
    colour = small[ys, xs]
    trust = _smoothstep(conf[ys, xs], *TRUST)
    if mouth is not None:
        front = positions[(np.abs(positions[:, 0]) < .01) & (positions[:, 2] > positions[:, 2].max() - .04)]
        chin = front[np.argmin(front[:, 1])]
        neck = np.maximum(_smoothstep(chin[1] - at[:, 1], *UNDER_CHIN),
                          _smoothstep(mouth - at[:, 1], *UNDER_JAW) * _smoothstep(chin[2] - at[:, 2], *BEHIND_CHIN))
        trust = trust * (1 - neck)
    if trust.sum() < .02 * len(trust):
        return texture, {"status": "skipped", "reason": "the portrait shows too little of the face"}
    lum = colour @ LUMA
    seen = trust > .5
    low_cut, high_cut = np.percentile(lum[seen], (35, 85))
    skin = np.median(colour[seen & (lum >= low_cut) & (lum <= high_cut)], axis=0)

    # Broad brightness on a sparse set of surface points, weighted by how well each was seen.
    nodes = positions[::max(len(positions) // 4000, 1)]
    near = cKDTree(at).query_ball_point(nodes, RADIUS, workers=-1)
    log = np.log(lum + .01)
    total = np.array([trust[i].sum() for i in near])
    low = np.array([(log[i] * trust[i]).sum() for i in near]) / np.maximum(total, 1e-6)
    known = _smoothstep(total / max(np.median(total[total > 0]), 1e-6), .05, .5)
    tree = cKDTree(nodes)
    mirror = tree.query(nodes * [-1, 1, 1], workers=-1)[1]
    gain = np.clip(low[mirror] - low, 0, np.log(MAX_GAIN)) * known * known[mirror] * LIFT
    d, j = tree.query(at, k=4, workers=-1)
    w = 1 / np.maximum(d, 1e-4)
    gain = np.exp((gain[j] * w).sum(1) / w.sum(1))

    lifted = np.minimum(colour * gain[:, None], 1)
    result = trust[:, None] * lifted + (1 - trust[:, None]) * skin
    # The change is applied at full resolution, so that seen skin keeps its detail.
    ratio = np.ones((res, res, 3))
    ratio[ys, xs] = np.minimum(gain[:, None] * trust[:, None], MAX_GAIN)
    fill = np.zeros((res, res, 3))
    fill[ys, xs] = (1 - trust[:, None]) * skin
    covered = tid >= 0

    def full(image):
        image = dilate(image, covered, 4)
        return np.stack([np.asarray(Image.fromarray(image[..., c].astype(np.float32), "F").resize(
            size, Image.Resampling.BILINEAR)) for c in range(3)], -1)
    out = _linear(texture.astype(float) / 255) * full(ratio) + full(fill)
    out = np.rint(np.clip(_srgb(out), 0, 1) * 255).astype(np.uint8)
    mask = np.asarray(Image.fromarray(dilate(covered[..., None].astype(np.float32), covered, 4)[..., 0] > .5)
                      .resize(size))
    out[~mask] = texture[~mask]
    lum_after = result @ LUMA
    return out, {"status": "cleaned", "replaced": round(float(1 - trust.mean()), 3),
                 "largest_gain": round(float(gain.max()), 2),
                 "darkest_before": round(float(np.percentile(lum, 5) / max(skin @ LUMA, 1e-6)), 3),
                 "darkest_after": round(float(np.percentile(lum_after, 5) / max(skin @ LUMA, 1e-6)), 3)}
