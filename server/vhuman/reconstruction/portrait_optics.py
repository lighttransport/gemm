"""Match the visible edge of the portrait shell to the optical fit. Also used in Blender."""
import numpy as np


def apply_limbus(part, positions, dims, width):
    """Return new positions and optional opacity. Lengths are in local metres.

    The fit uses an inward fade from the limbus. The pupil measurement is relative
    to the apparent iris, so its physical opening follows the half-opacity radius.
    Keep the corneal surface and iris root stationary.
    """
    width = float(np.clip(width, 0., .4))
    radius = np.linalg.norm(positions[:, :2], axis=1)
    if part == 'shell':
        x = np.clip(1+(radius/dims['L']-1)/max(width, 1e-6), 0., 1.)
        opacity = (x**3*(10.-15.*x+6.*x*x))**2
        return positions, np.where(positions[:, 2] > 0, opacity, 1.)
    if part not in ('iris', 'pupil_cup') or not width:
        return positions, None
    # The squared smootherstep reaches half-opacity at x ~= .61435.
    shrink = .38565*width
    adjusted = positions.copy()
    if part == 'iris':
        t = np.clip((radius-dims['pupil'])/(dims['L']-dims['pupil']), 0., 1.)
        adjusted[:, :2] *= (1-shrink*dims['pupil']*(1-t)/np.maximum(radius, 1e-9))[:, None]
    else:
        adjusted[:, :2] *= 1-shrink
    return adjusted, None


def reflection_fallback(lamps, measured, hdri):
    """Recover missing catchlight shapes only for corroborated source lamps."""
    if not measured.get('sha256') or measured['sha256'] != hdri.get('sha256'):
        return []
    found = []
    for row in measured.get('lamps', []):
        if row.get('eyes') != 2 or not all(k in row for k in ('half_u', 'half_v', 'energy', 'angle')):
            continue
        if any(lamp.get('source') == 'eyes' and np.dot(row['direction'], lamp['direction']) > np.cos(np.radians(22))
               for lamp in lamps):
            found.append(row)
    return found


def lid_lining(tear, centre, radius, back):
    """Join eight-point meniscus rings to the scleral sphere, also for a batch of poses.

    Retreat along the head axis first to limit encroachment on the aperture.
    A final radial projection reaches the globe even beyond its silhouette.
    The return ends just inside the sphere, behind the corneal bulge.
    """
    rim = tear.reshape(*tear.shape[:-2], -1, 8, 3).mean(axis=-2)
    delta = rim-np.asarray(centre)[..., None, :]
    distance = np.linalg.norm(delta, axis=-1, keepdims=True)
    gap = np.maximum(distance-radius, 0.)
    inner = delta+.85*gap*np.asarray(back)[..., None, :]
    length = np.linalg.norm(inner, axis=-1, keepdims=True)
    contact = inner*(np.minimum(distance, radius)-.00005)/np.maximum(length, 1e-12)
    end = np.asarray(centre)[..., None, :]+contact
    return np.concatenate((rim, end), axis=-2)


def lining_faces(count, reverse):
    """Connect corresponding samples along two rows, facing the aperture."""
    a = np.arange(count-1)
    b = a+count
    faces = np.vstack((np.column_stack((a, a+1, b)), np.column_stack((b, a+1, b+1))))
    return faces[:, ::-1] if reverse else faces


def shell_frame(data, side, overrides):
    """Fit the layered shell center, radius and optical axis in portrait space."""
    points = np.asarray(data[f'{side}_sclera_positions'], np.float64)
    design = np.column_stack((2.*points, np.ones(len(points))))
    sol = np.linalg.lstsq(design, (points*points).sum(axis=1), rcond=None)[0]
    centre = sol[:3]
    radius = np.sqrt(sol[3]+centre@centre)
    axis = np.asarray(data[f'{side}_cornea_positions'][0], np.float64)-centre
    length = np.linalg.norm(axis)
    if not np.isfinite(radius) or not radius > 0 or not length > 1e-8:
        raise ValueError('invalid optical shell fit')
    axis /= length
    centre = centre+np.asarray(overrides.get(f'eye_offset_{side}_m', [0., 0., 0.]), float)
    centre -= axis*float(overrides.get('peri_eye_back', 0.))
    return centre, radius, axis


def pupil_shape(part, positions, limbus, pupil, amount):
    """Radial deformation after limbus fitting, in the optical frame.

    The opening and its backing cup share a target radius. Keep the cup's
    depth unchanged so its pole stays clear of the rear chamber closure.
    """
    if not (0 < pupil < limbus and -1 <= amount <= 1):
        raise ValueError('invalid pupil geometry or dilation')
    result = np.array(positions, float, copy=True)
    radius = np.linalg.norm(result[:, :2], axis=1)
    target = pupil+amount*(.45*pupil if amount < 0 else min(.65*pupil, .48*(limbus-pupil)))
    if part == 'iris':
        # Radial compression is strongest near the pupil. The slope remains
        # positive even at maximum dilation and reaches one at the root.
        weight = np.clip((limbus-radius)/(limbus-pupil), 0., 1.)**1.5
        result[:, :2] *= (1.+(target-pupil)*weight/np.maximum(radius, 1e-12))[:, None]
    elif part == 'pupil_cup':
        rim = radius.max()
        if rim <= pupil:
            raise ValueError('pupil cup does not cover the aperture')
        if amount < 0:
            result[:, :2] *= target/pupil
        else:
            # Retain an overhang while keeping the rim inside the chamber.
            result[:, :2] *= 1.+(target-pupil)*max(0., .94*limbus-rim)/((limbus-pupil)*rim)
    else:
        raise ValueError('expected iris or pupil_cup')
    return result
