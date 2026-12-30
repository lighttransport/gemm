"""Bake eye rotations, lid follow and blinks to a portrait motion track."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..reconstruction import blink_prior, dense_landmarks
from ..reconstruction.observations import sha256


def preserve_area(rest, proposed, triangles):
    """Project small local inversions onto a positive signed area constraint.

    Only supply triangles whose three corners are movable. A valid area
    ratio does not rule out self-intersections or lens contact problems.
    """
    a, b, c = rest[triangles].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    square = (normal*normal).sum(1, keepdims=True)
    if not len(normal) or np.any(square < 1e-30):
        raise ValueError('degenerate rest triangles')
    normal /= square
    moved = np.array(proposed, dtype=float, copy=True)
    for _ in range(80):
        a, b, c = moved[triangles].transpose(1, 0, 2)
        ratio = (np.cross(b-a, c-a)*normal).sum(1)
        if not np.isfinite(ratio).all():
            raise ValueError('nonfinite eyelid deformation')
        bad = ratio < .06
        if not bad.any():
            displacement = np.linalg.norm(moved-proposed, axis=1)
            if displacement.max() > .00025:
                raise ValueError('blink needs more than .25 mm of area correction')
            return moved, dict(min_area_ratio=float(ratio.min()),
                               corrected_vertices=int(np.count_nonzero(displacement)),
                               max_correction_mm=float(displacement.max()*1000))
        # Least-squares step along each triangle's signed area gradient.
        # Average competing corrections at shared vertices.
        n = normal[bad]
        g = np.stack([np.cross(edge[bad], n) for edge in (b-c, c-a, a-b)], axis=1)
        step = (.08-ratio[bad])/np.maximum((g*g).sum((1, 2)), 1e-30)
        indices = triangles[bad]
        count = np.bincount(indices.ravel(), minlength=len(rest))
        np.add.at(moved, indices, step[:, None, None]*g/count[indices, None])
    raise ValueError('blink did not converge to a safe oriented area')


def gaze_track(degrees):
    """Conjugate horizontal rotation in the two local eye joints."""
    return np.stack([controls_to_pose(dict(yaw=t*degrees))[0] for t in (0., .5, 1.)])


def controls_to_pose(row):
    """Degrees in the local eye joints. A positive pitch looks up."""
    from scipy.spatial.transform import Rotation

    keys = {'yaw', 'pitch', 'blink', 'pupil'}
    if not isinstance(row, dict) or row.keys() - keys - {'left', 'right'}:
        raise ValueError('unknown eye controls')
    for group in (row, row.get('left', {}), row.get('right', {})):
        if not isinstance(group, dict) or (group is not row and group.keys() - keys):
            raise ValueError('expected per-eye yaw, pitch, blink and pupil')
        for key in group.keys() & keys:
            if type(group[key]) not in (int, float) or not np.isfinite(group[key]):
                raise ValueError('expected numeric eye controls')
            if key == 'pupil' and not -1 <= group[key] <= 1:
                raise ValueError('pupil must be between -1 and 1')
    values = np.zeros((4, 3))
    blink = {}
    for joint, side in enumerate(('left', 'right'), 2):
        settings = dict(row)
        settings.update(row.get(side, {}))
        yaw, pitch, amount = (float(settings.get(k, 0.)) for k in ('yaw', 'pitch', 'blink'))
        if not (-35 <= yaw <= 35 and -26 <= pitch <= 22 and 0 <= amount <= 1):
            raise ValueError('expected yaw ±35, pitch -26 to 22 and blink 0 to 1')
        values[joint] = Rotation.from_euler('YX', [yaw, -pitch], degrees=True).as_rotvec()
        blink[side] = amount
    return values, blink


def load_motion(source, geometry, vertices, modes):
    meta = json.loads((source/'motion.json').read_text())
    path = source/'motion.npz'
    if meta.get('gaze_skin'):
        raise ValueError('skin already follows the eye joints')
    if (meta.get('candidate_geometry_sha256') != sha256(geometry)
            or meta.get('motion_sha256') != sha256(path)
            or 'skin_min_oriented_area_ratio' not in meta):
        raise ValueError('expected a validated motion for this candidate')
    n = meta['frames']
    if type(n) is not int or n < 1 or not 1 <= meta['fps'] <= 240:
        raise ValueError('invalid motion length or frame rate')
    shapes = dict(vertices=(n, vertices, 3), rotations=(n, 4, 3),
                  joints=(n, 4, 3), expression=(n, modes))
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in shapes}
    for key, shape in shapes.items():
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError('invalid motion array: '+key)
    return arrays, meta


def build(root, out, strength=.95, *, gaze_degrees=0., pitch_degrees=0., controls=None,
          fps=24, motion=None, contact=False, grid_limit=None, overrides=None):
    from ..rig.gnm_model import GNMModel
    from ..reconstruction.gaze_skin import drive_frame

    geometry = root/'assets/candidate/geometry.npz'
    with np.load(geometry) as data:
        rest = data['full_captured'][0].astype(float)
        triangles = data['full_triangles']
        expression = data['gnm_expressions'][:1]
        alignment = data['rotation']
    with np.load(root/'scene/scene_assets.npz') as scene:
        joints = scene['rest_joints']
    skin = GNMModel().group('skin_exterior')
    triangles = triangles[skin[triangles].all(1)]
    ids, weights, _ = dense_landmarks.attachments()
    landmarks = (rest[skin][ids]*weights[..., None]).sum(1)
    centres = dict(left=joints[2], right=joints[3])
    midpoint = (joints[2, 0]+joints[3, 0])/2
    if motion is not None:
        if controls is not None:
            raise ValueError('choose either a motion or controls')
        arrays, meta = load_motion(motion, geometry, len(rest), expression.shape[1])
        fps = meta['fps']
        source = dict(source='GNM eye joint follow', input_motion_sha256=meta['motion_sha256'])
    else:
        if controls is None:
            controls = [dict(blink=strength*t, yaw=gaze_degrees*t, pitch=pitch_degrees*t)
                        for t in (0., .5, 1.)]
        if not isinstance(controls, list) or not controls or not 1 <= fps <= 240:
            raise ValueError('expected a nonempty frame list and 1–240 fps')
        poses = [controls_to_pose(row) for row in controls]
        arrays = dict(rotations=np.stack([item[0] for item in poses]),
                      expression=np.repeat(expression, len(poses), axis=0),
                      joints=np.stack([joints]*len(poses)))
        source = dict(source='synthetic blink and gaze')
    frames, checks = [], []
    for index, turns in enumerate(arrays['rotations']):
        if motion is None:
            blink = poses[index][1]
            posed = rest.copy()
            for amount in set(blink.values()):
                if not amount:
                    continue
                moved, _ = blink_prior.propose_blink(rest, skin, landmarks, centres, amount)
                for side in centres:
                    if blink[side] == amount:
                        select = (rest[:, 0] > midpoint) == (side == 'left')
                        posed[select] = moved[select]
        else:
            posed, blink = arrays['vertices'][index], None
        proposal, local, head, blink = drive_frame(
            rest, posed, skin, (ids, weights), alignment, (joints, arrays['joints'][index]), turns, blink)
        try:
            pose, check = preserve_area(rest, proposal, triangles)
        except ValueError as error:
            raise ValueError(f'frame {index+1}: {error}') from error
        if motion is not None and np.any((pose != proposal).any(1) & (proposal == local).all(1)):
            raise ValueError(f'frame {index+1}: correction outside the driven skin')
        frames.append(posed+(pose-local)@head.T)
        if controls is not None:
            check.update(controls=controls[index], strength=controls[index].get('blink', 0.),
                         gaze_degrees=controls[index].get('yaw', 0.))
        checks.append(dict(blink=blink, **check))
    arrays['vertices'] = np.stack(frames)
    if contact:
        from ..reconstruction.lid_collision import resolve_track
        audit = resolve_track(root, rest, skin, triangles, alignment, arrays, checks, preserve_area, grid_limit, overrides)
        if audit is not None:
            source['contact_grid'] = audit
        source['shell_contact'] = True
    out.mkdir(parents=True, exist_ok=False)
    track = out/'motion.npz'
    count = len(frames)
    np.savez(track, **arrays)
    report = dict(candidate_geometry_sha256=sha256(geometry), motion_sha256=sha256(track),
                  skin_min_oriented_area_ratio=min(c['min_area_ratio'] for c in checks),
                  frames=count, fps=fps, gaze_skin=True, poses=checks, **source)
    (out/'motion.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--strength', type=float, default=.95)
    parser.add_argument('--gaze-degrees', type=float, default=0.,
                        help='horizontal eye yaw at the last frame, relative to the captured pose')
    parser.add_argument('--pitch-degrees', type=float, default=0., help='positive looks up')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--motion', type=Path, help='add eye follow to a native GNM motion directory')
    inputs.add_argument('--controls', type=Path, help='JSON array of per-frame controls instead of the ramp')
    parser.add_argument('--contact', action='store_true', help='clear the layered cornea and sclera')
    parser.add_argument('--fps', type=int, default=24)
    args = parser.parse_args()
    controls = json.loads(args.controls.read_text()) if args.controls else None
    print(json.dumps(build(args.root, args.out, args.strength, gaze_degrees=args.gaze_degrees,
                           pitch_degrees=args.pitch_degrees, controls=controls, fps=args.fps, motion=args.motion,
                           contact=args.contact), indent=2))
