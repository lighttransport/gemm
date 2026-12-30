"""Clear the moving layered eye shell in head coordinates, in metres."""
from itertools import product
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from ..eye2.geometry import Dims, shell_radius
from .portrait_optics import shell_frame


class ShellContact:
    def __init__(self, rest, skin, centre, radius, axis, dims):
        self.centre = centre
        self.axis = axis
        self.dims = dims
        self.scale = radius/dims.R
        # Only the front of the socket can be cleared by advancing the lid.
        local = rest-centre
        self.ids = np.flatnonzero(skin & (local[:, 2] > 0.) &
                                  (np.linalg.norm(local, axis=1) < radius+.009))
        if not len(self.ids):
            raise ValueError('missing skin near eye')
        # Bind the spatial falloff once so adjacent vertices move together.
        points = rest[self.ids]
        dist = cdist(points, points)
        self.kernel = np.exp(-.5*(dist/.003)**2)
        self.kernel[dist > .009] = 0.

    def clearance(self, local, axis):
        distance = np.linalg.norm(local, axis=-1)
        theta = np.arccos(np.clip(local@axis/np.maximum(distance, 1e-12), -1., 1.))
        return distance-self.scale*shell_radius(theta, self.dims)

    def required(self, local, axis, margin=.00012):
        """Smallest forward offset to clear the cornea, including the limbus blend."""
        gap = self.clearance(local, axis)
        active = gap < margin
        result = np.zeros_like(gap)
        if active.any():
            points = local[active]
            lo, hi = np.zeros(len(points)), np.full(len(points), .003)
            if np.any(self.clearance(points+[0., 0., .003], axis) < margin):
                raise ValueError('lid contact requires more than 3 mm of travel')
            for _ in range(16):
                mid = (lo+hi)*.5
                trial = points.copy()
                trial[:, 2] += mid
                inside = self.clearance(trial, axis) < margin
                lo[inside] = mid[inside]
                hi[~inside] = mid[~inside]
            result[active] = hi
        return result

    def spread(self, delta):
        active = delta > 0
        return np.max(self.kernel[:, active]*delta[active], axis=1, initial=0.)

    def correct(self, vertices, rotation, shift):
        local = vertices[self.ids]-self.centre-shift
        axis = rotation@self.axis
        delta = self.spread(self.required(local, axis))
        vertices[self.ids, 2] += delta
        return dict(before_mm=float(self.clearance(local, axis).min()*1000))

    def grid_padding(self, frames, alignment, poses, limit):
        """Share residual penetration at intermediate angles among adjacent keys.

        The rigid corneal apex follows an arc while the skin blends linearly.
        Sample each half cell and spread the worst deficit once per key.
        """
        local = frames[:, self.ids]-self.centre
        extra = np.zeros(local.shape[:2])
        for active, weights, rot in grid_points(poses, limit, 5):
            if active.sum() <= 1:
                continue
            sample = np.einsum('i,ijk->jk', weights, local[active])
            needed = self.required(sample, alignment@rot@alignment.T@self.axis)
            extra[active] = np.maximum(extra[active], needed)
        for frame, delta in zip(frames, extra):
            frame[self.ids, 2] += self.spread(delta)


def grid_points(poses, limit, count):
    """Match Blender's trilinear lid drivers and continuous optical pivots."""
    from .eye_controls import axes

    limits = axes(limit)
    knots = np.array([[row[name] for name, _, _ in limits] for row in poses])
    steps = np.array([(hi-lo)/2 for _, lo, hi in limits])
    for point in product(*(np.linspace(lo, hi, count) for _, lo, hi in limits)):
        weights = np.maximum(0., 1.-np.abs((knots-point)/steps)).prod(1)
        active = weights > 1e-8
        rot = Rotation.from_euler('YX', [point[0], -point[1]], degrees=True).as_matrix()
        yield active, weights[active], rot


def audit_grid(frames, rest, triangles, contacts, alignment, poses, limit):
    """Check a denser grid after area projection, including face interiors."""
    worst = np.full(4, np.inf)
    for shell in contacts.values():
        region = triangles[np.isin(triangles, shell.ids).all(1)]
        if not len(region):
            raise ValueError('no lid triangles near optical shell')
        ids, inverse = np.unique(region, return_inverse=True)
        faces = inverse.reshape(region.shape)
        local = frames[:, ids]-shell.centre
        a, b, c = rest[region].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        normal /= (normal*normal).sum(1, keepdims=True)
        for active, weights, rot in grid_points(poses, limit, 9):
            points = np.einsum('i,ijk->jk', weights, local[active])
            axis = alignment@rot@alignment.T@shell.axis
            face = points[faces]
            a, b, c = face.transpose(1, 0, 2)
            ratio = (np.cross(b-a, c-a)*normal).sum(1)
            edges = (face+face[:, [1, 2, 0]])*.5
            worst = np.minimum(worst, [ratio.min(), shell.clearance(points, axis).min(),
                                       shell.clearance(edges, axis).min(),
                                       shell.clearance(face.mean(1), axis).min()])
    if not np.isfinite(worst).all() or worst[0] < .06 or worst[1:].min() < 0:
        raise ValueError(f'unsafe eye interpolation: area {worst[0]:.5f}, '
                         f'clearance {1000*worst[1:].min():.4f} mm')
    return dict(samples=9**3, min_area_ratio=float(worst[0]), vertex_mm=float(worst[1]*1000),
                edge_midpoint_mm=float(worst[2]*1000), centroid_mm=float(worst[3]*1000))


def bind_shells(root, scene, rest, skin, overrides=None):
    if overrides is None:
        overrides = json.loads((root/'placement/report.json').read_text())['material_overrides']
    contacts = {}
    for joint, side in enumerate(('left', 'right'), 2):
        path = root/'scene'/f'eye2_{side}.json'
        if not path.exists():
            raise ValueError('contact correction needs a prepared layered eye scene')
        dims = json.loads(path.read_text())['dims']
        shape = Dims(**{key: dims[key] for key in ('R', 'L', 'Rc', 'depth', 'pupil', 'fade')})
        contacts[joint] = ShellContact(rest, skin, *shell_frame(scene, side, overrides), shape)
    return contacts


def resolve_track(root, rest, skin, triangles, alignment, arrays, checks, preserve_area, grid_limit=None, overrides=None):
    from ..rig.gnm_model import rotation_matrices

    with np.load(root/'scene/scene_assets.npz') as scene:
        contacts = bind_shells(root, scene, rest, skin, overrides)
        bind = scene['rest_joints']
    if grid_limit is not None:
        from .eye_controls import samples
        if [row.get('controls') for row in checks] != samples(grid_limit):
            raise ValueError('contact padding requires the complete interactive slider grid')
    rotations = alignment@rotation_matrices(arrays['rotations'])@alignment.T
    heads = rotations[:, 0]@rotations[:, 1]
    origins = arrays['joints'][:, 1]-heads@bind[1]
    local = (arrays['vertices']-origins[:, None])@heads
    proposals = local.copy()
    for joint, shell in contacts.items():
        shifts = np.einsum('fi,fij->fj', arrays['joints'][:, joint]-origins, heads)-bind[joint]
        for i, frame in enumerate(proposals):
            # Eye translation in the head frame can vary on captured tracks.
            info = shell.correct(frame, rotations[i, joint], shifts[i])
            checks[i].setdefault('contact', {})['left' if joint == 2 else 'right'] = info
        if grid_limit is not None:
            shell.grid_padding(proposals, alignment, [c['controls'] for c in checks], grid_limit)
    for i, frame in enumerate(proposals):
        fixed, report = preserve_area(rest, frame, triangles)
        checks[i]['min_area_ratio'] = report['min_area_ratio']
        checks[i]['contact_area'] = report
        for joint, shell in contacts.items():
            shift = (arrays['joints'][i, joint]-origins[i])@heads[i]-bind[joint]
            gap = shell.clearance(fixed[shell.ids]-shell.centre-shift, rotations[i, joint]@shell.axis)
            info = checks[i]['contact']['left' if joint == 2 else 'right']
            info['after_mm'] = float(gap.min()*1000)
            info['travel_mm'] = float((frame[shell.ids, 2]-local[i, shell.ids, 2]).max()*1000)
            if gap.min() < 0 or info['travel_mm'] > 3.:
                raise ValueError(f'frame {i+1}: unresolved eye contact or excessive lid travel')
        arrays['vertices'][i] += (fixed-local[i])@heads[i].T
    if grid_limit is not None:
        return audit_grid(arrays['vertices'], rest, triangles, contacts, alignment,
                          [c['controls'] for c in checks], grid_limit)
