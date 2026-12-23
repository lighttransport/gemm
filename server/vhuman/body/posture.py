"""Remove SAM 3D Body's forward stoop from a standing person's MHR pose.

Seen from the front, a neck that juts forward and an upright one look almost the
same, and SAM 3D Body resolves that ambiguity with a stoop. Part of it comes from
the lens: without a focal length it assumes one equal to the image diagonal, which
puts a full-length subject 2.4 m away. ``focal`` gives it a camera about 6 m away
instead; the match to the photograph stays the same and the head pitch halves.

The rest is an average over six standing people (five photographs, one generated
image), measured at four focal lengths, that is subtracted; individual differences
remain. The arms are then solved so that both hands stay in place. A face tracker
found the heads close to level, but chest and neck have no independent measurement:
the assumption is that people stand, on average, like the MHR rest pose.
"""
from __future__ import annotations

import numpy as np

MODES = ("auto", "upright", "estimated")
FOCAL_DIAGONALS = 2.68
# Mean forward pitch in degrees at focal lengths of 1, 1.68, 2.68 and 4.69 image diagonals.
_FOCALS = (1., 1.68, 2.68, 4.69)
_BIAS = {"c_spine3": (15., 12.5, 10.9, 9.9), "c_neck": (18.1, 13.5, 10.6, 8.8), "c_head": (18.2, 11.7, 8., 5.3)}
# MHR flexion parameters; 11 bends the lower three spine joints by 0.64 rad per unit in total.
_LUMBAR, _CHEST, _NECK, _HEAD = 11, 23, 26, 29
_LUMBAR_SHARE, _LUMBAR_GAIN = .5, .64
_ARMS = {"r": np.arange(33, 40), "l": np.arange(43, 50)}  # upper arm 3, elbow, wrist 3
# Pitches from which the average stoop may be removed; anything else is a deliberate pose.
_RANGE = {"c_spine3": (3., 32.), "c_neck": (0., 36.), "c_head": (-4., 40.)}


def focal(width, height) -> float:
    """Focal length in pixels to give SAM 3D Body for a full-length picture of a standing person."""
    return FOCAL_DIAGONALS * float(np.hypot(width, height))


def bias(diagonals=1.) -> dict:
    """Average stoop in degrees for a focal length given in image diagonals."""
    return {k: float(np.interp(np.log(diagonals), np.log(_FOCALS), v)) for k, v in _BIAS.items()}


def _rotations(state):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(state[:, 3:7])


def pitches(state, rest, names) -> dict:
    """Forward pitch in degrees of trunk joints relative to the rest pose, in the person's sagittal plane."""
    ids = {n.removeprefix("mhr_"): i for i, n in enumerate(names)}
    turn = _rotations(state) * _rotations(rest).inv()
    forward = turn[ids["c_spine0"]].apply([0., 0., 1.])
    forward[1] = 0
    forward /= max(np.linalg.norm(forward), 1e-9)
    out = {}
    for name in ("c_spine0", *_BIAS):
        up = turn[ids[name]].apply([0., 1., 0.])
        out[name] = float(np.degrees(np.arctan2(up @ forward, up[1])))
    return out


def _tilt(state, names) -> float:
    """Angle in degrees between vertical and the line from the feet to the neck."""
    ids = {n.removeprefix("mhr_"): i for i, n in enumerate(names)}
    line = state[ids["c_neck"], :3] - (state[ids["l_foot"], :3] + state[ids["r_foot"], :3]) / 2
    return float(np.degrees(np.arccos(np.clip(line[1] / max(np.linalg.norm(line), 1e-9), -1, 1))))


def straighten(params, decode, mode="auto", diagonals=1.) -> tuple[np.ndarray, dict]:
    """(corrected MHR parameters [204], report). ``decode(params[B,204])`` returns (states, joint names).

    ``diagonals`` is the focal length SAM 3D Body used, in image diagonals.
    """
    if mode not in MODES:
        raise ValueError("posture must be " + ", ".join(MODES))
    params = np.asarray(params, np.float32)
    if mode == "estimated":
        return params, {"mode": mode, "applied": False}
    neutral = params.copy()
    neutral[:136] = 0
    (state, rest), names = decode(np.stack([params, neutral]))
    before, tilt = pitches(state, rest, names), _tilt(state, names)
    report = {"mode": mode, "applied": False, "pitch_before_deg": {k: round(v, 1) for k, v in before.items()}}
    reasons = [f"{k} pitch {before[k]:.0f}" for k, (lo, hi) in _RANGE.items() if not lo <= before[k] <= hi]
    if tilt > 15 or abs(before["c_spine0"]) > 20:
        reasons.append("the person is not standing upright")
    if reasons and mode == "auto":
        return params, report | {"reason": "deliberate pose kept: " + ", ".join(reasons)}
    chest, neck, head = np.radians(list(bias(diagonals).values()))
    out = params.astype(np.float64)
    out[_LUMBAR] -= _LUMBAR_SHARE * chest / _LUMBAR_GAIN
    out[_CHEST] -= (1 - _LUMBAR_SHARE) * chest
    out[_NECK] -= neck - chest
    out[_HEAD] -= head - neck
    out = _keep_hands(out, state, names, decode)
    (after,), _ = decode(out[None].astype(np.float32))
    ids = [i for i, n in enumerate(names) if n.removeprefix("mhr_") in ("l_wrist", "r_wrist")]
    return out.astype(np.float32), report | {
        "applied": True, "pitch_after_deg": {k: round(v, 1) for k, v in pitches(after, rest, names).items()},
        "hand_shift_mm": round(float(np.linalg.norm(after[ids, :3] - state[ids, :3], axis=1).max()) * 10, 1)}


def _keep_hands(params, state, names, decode, steps=6):
    """Damped Gauss-Newton on arm parameters: hands fixed, upper arms close to their old direction."""
    ids = {n.removeprefix("mhr_"): i for i, n in enumerate(names)}
    free = np.concatenate(list(_ARMS.values()))
    wrists, arms = [ids["r_wrist"], ids["l_wrist"]], [ids["r_uparm"], ids["l_uparm"]]
    target = _rotations(state)
    start = params[free].copy()

    def residuals(x):
        batch = np.repeat(params[None], len(x), 0)
        batch[:, free] = x
        states, _ = decode(batch.astype(np.float32))
        rows = []
        for s, v in zip(states, x):
            turn = (_rotations(s) * target.inv()).as_rotvec()
            rows.append(np.concatenate([(s[wrists, :3] - state[wrists, :3]).ravel(),  # cm
                                        3. * turn[wrists].ravel(), turn[arms].ravel(), .5 * (v - start)]))
        return np.stack(rows)

    x, eps, damping = start, 1e-2, 1e-2
    best = residuals(x[None])[0]
    for _ in range(steps):
        jac = ((residuals(x + eps * np.eye(len(x))) - best) / eps).T
        step = np.linalg.solve(jac.T @ jac + damping * np.eye(len(x)), -jac.T @ best)
        tries = x + np.array([1., .5, .2])[:, None] * np.clip(step, -.5, .5)
        found = residuals(tries)
        k = int(np.argmin((found ** 2).sum(1)))
        gain = (best ** 2).sum() - (found[k] ** 2).sum()
        if gain <= 0:
            break
        x, best = tries[k], found[k]
        if gain < 1e-3 * max((best ** 2).sum(), 1e-3):
            break
    out = params.copy()
    out[free] = x
    return out


def repose(positions, normals, joints, weights, before, after):
    """Carry skinned points from bind matrices ``before`` to ``after`` [J,4,4]."""
    move = after @ np.linalg.inv(before)
    blend = np.einsum("vk,vkab->vab", weights, move[joints])
    moved = np.einsum("vab,vb->va", blend[:, :3, :3], positions) + blend[:, :3, 3]
    turned = np.einsum("vab,vb->va", blend[:, :3, :3], normals)
    return moved, turned / np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
