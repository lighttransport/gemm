"""One body shape from several photos of a person.

SAM 3D Body estimates every photo on its own. Its shape coefficients and bone scales are averaged, and the avatar
keeps the pose, camera and appearance of the main photo. The other photos only contribute to the shape.
"""
from __future__ import annotations

import numpy as np

SCALES = 136    # model_params[136:] are bone scales, so they belong to the shape
FLIP = np.array([1., -1., -1.])   # y-up mesh to SAM 3D Body camera axes


def pool(params: np.ndarray, shape: np.ndarray, others: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The main photo's pose [204] and shape [45], with the shape averaged over it and ``others``.

    ``others`` are SAM 3D Body results (``model_params``, ``shape``) of the other photos.
    """
    scales = np.stack([params[SCALES:]] + [np.asarray(o["model_params"], np.float32)[SCALES:] for o in others])
    shapes = np.stack([shape] + [np.asarray(o["shape"], np.float32) for o in others])
    if not (np.isfinite(scales).all() and np.isfinite(shapes).all()):
        raise ValueError("a shape photo has no finite shape estimate")
    out = params.copy()
    out[SCALES:] = scales.mean(0)
    return out, shapes.mean(0)


def camera(before: np.ndarray, cam_t, after: np.ndarray) -> np.ndarray:
    """The camera position from which ``after`` [N,3] covers the picture as ``before`` did from ``cam_t``.

    A changed shape changes the size of the body; the main photo's outline, garments and colours are matched by
    projecting onto it. Both point sets are y-up, in metres. The focal length does not enter.
    """
    seen = before * FLIP + np.asarray(cam_t, np.float64)
    across = seen[:, :2] / seen[:, 2:]
    moved = after * FLIP
    # moved.xy + t.xy = across * (moved.z + t.z), linear in t
    rows = np.zeros((2 * len(moved), 3))
    rows[0::2, 0] = rows[1::2, 1] = 1
    rows[:, 2] = -across.reshape(-1)
    value = (across * moved[:, 2:] - moved[:, :2]).reshape(-1)
    return np.linalg.lstsq(rows, value, rcond=None)[0]
