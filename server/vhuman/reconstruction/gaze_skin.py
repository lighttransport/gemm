"""Pose-space eyelid follow for GNM eye joints, in a head-local frame (metres)."""
import numpy as np

from .blink_prior import CONTOURS


def _smooth(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def follow_eyes(rest, posed, movable, landmarks, centres, directions, blink):
    """Slide the lids around each globe. Directions are local +Z after eye rotation.

    Bind the falloff and fold to the captured skin, then rotate the already
    expressed points. A blink takes priority over following the gaze.
    """
    result = np.array(posed, dtype=float, copy=True)
    for side, contour in CONTOURS.items():
        centre = np.asarray(centres[side])
        direction = np.asarray(directions[side], float)
        closure = blink[side]
        if (direction.shape != (3,) or not np.isfinite(direction).all()
                or np.linalg.norm(direction) < 1e-8 or not 0 <= closure <= 1):
            raise ValueError('invalid eye direction or blink')
        dx, dy, dz = direction
        yaw = np.clip(np.arctan2(dx, dz), -.61, .61)
        pitch = np.clip(np.arctan2(dy, np.hypot(dx, dz)), -.46, .39)
        if not (yaw or pitch or closure):
            continue
        upper = landmarks[contour['upper']]
        lower = landmarks[contour['lower']]
        corners = upper[[0, -1], 0]
        width = np.ptp(corners)
        if width < 1e-6:
            raise ValueError('degenerate eye corners')
        x = rest[:, 0]
        u = (x-corners.min())/width
        active = movable & (u > 0) & (u < 1) & (np.linalg.norm(rest-centre, axis=1) < .025)
        if not active.any():
            continue
        def curve(points):
            order = np.argsort(points[:, 0])
            return np.interp(x[active], points[order, 0], points[order, 1])

        top, bottom = curve(upper), curve(lower)
        y = rest[active, 1]
        # The lid margins travel furthest. Keep the corners fixed and fade
        # into the brow and cheek without moving the bridge of the nose.
        envelope = np.sin(np.pi*u[active])**2
        envelope *= _smooth((rest[active, 2]-centre[2]+.001)/.006)
        mix = _smooth((y-bottom)/np.maximum(top-bottom, .001))
        above, below = np.maximum(y-top, 0.), np.maximum(bottom-y, 0.)
        span = np.clip(width/.03, .8, 1.2)
        fall = envelope*(1.-_smooth(above/(.011*span)+below/(.008*span)))
        weight = fall*(1.-closure)**1.5
        elevation = pitch*weight*(.23+.28*mix)
        azimuth = yaw*weight*(.10+.055*mix)
        p = posed[active]-centre
        # Both rotations preserve radius, including on a partially shut lid.
        a, b, c = p.T
        h = b*np.cos(elevation)+c*np.sin(elevation)
        z = c*np.cos(elevation)-b*np.sin(elevation)
        q = np.column_stack((a*np.cos(azimuth)+z*np.sin(azimuth), h,
                             z*np.cos(azimuth)-a*np.sin(azimuth)))
        # Compression above the raised margin deepens the crease. During
        # closure the crease relaxes and the lower lid bunches slightly.
        lift = pitch/.39*(1.-closure)
        crease = np.exp(-((above/span-.0042)/.00125)**2)
        roll = np.exp(-((above/span-.0025)/.00115)**2)
        lower_fold = np.exp(-((below/span-.0028)/.0013)**2)
        relief = (.00024*lift-.00010*closure)*(.45*roll-crease)
        relief -= .00010*(closure+max(-lift, 0.))*lower_fold
        q[:, 2] += fall*relief
        result[active] += q-p
    return result


def closure_from_lids(rest_points, posed_points):
    """Approximate each blink from three vertical aperture measurements."""
    closure = {}
    for side, contour in CONTOURS.items():
        upper, lower = contour['upper'][3:6], contour['lower'][3:6]
        def gap(points):
            return points[upper, 1]-points[lower, 1]

        baseline = gap(rest_points)
        valid = baseline > .001
        if valid.any():
            fraction = np.median(gap(posed_points)[valid]/baseline[valid])
            closure[side] = float(np.clip(1.-fraction, 0., 1.))
        else:
            closure[side] = 1.
    return closure


def drive_frame(rest, posed, movable, attachments, alignment, joints, turns, blink=None):
    """Return local skin and its world-space transform for a GNM animation frame.

    Eye rotations are relative to their parent. Apply only the local offsets
    to the input mesh to leave all unweighted vertices bit-exact.
    """
    from ..rig.gnm_model import rotation_matrices

    ids, weights = attachments
    def points(vertices):
        return (vertices[movable][ids]*weights[..., None]).sum(1)

    local = rotation_matrices(turns)
    basis = np.eye(3)
    head = basis+alignment@(local[0]@local[1]-basis)@alignment.T
    bind, current = joints
    origin = current[1]-head@bind[1]
    vertices = (posed-origin)@head
    landmarks = points(rest)
    if blink is None:
        blink = closure_from_lids(landmarks, points(vertices))
    centres = dict(left=bind[2], right=bind[3])
    directions = {side: basis[2]+alignment@(local[i]-basis)@alignment[2]
                  for i, side in enumerate(centres, 2)}
    moved = follow_eyes(rest, vertices, movable, landmarks, centres, directions, blink)
    return moved, vertices, head, blink
