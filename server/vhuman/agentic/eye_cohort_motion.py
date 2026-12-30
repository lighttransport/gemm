"""Stream one take through staged GNM geometries without retaining full vertex tracks."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np

from .eye_blink_probe import controls_to_pose, preserve_area
from ..eye2.geometry import dims_from_params
from ..reconstruction import blink_prior, dense_landmarks, gaze_skin
from ..reconstruction.lid_collision import ShellContact
from ..reconstruction.portrait_optics import shell_frame
from ..rig.gnm_model import GNMModel, rotation_matrices


def head_basis(joints):
    x = np.subtract(joints[2], joints[3]).astype(float)
    if np.linalg.norm(x) < 1e-6:
        raise ValueError('Coincident eye joints')
    x /= np.linalg.norm(x)
    z = np.cross(x, [0., 1., 0.])
    if np.linalg.norm(z) < 1e-6:
        raise ValueError('Cannot determine forward from vertical eye baseline')
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def fit_profile(dims, radius, limit_mm):
    # Maintain the original physical limbus, pupil and chamber dimensions.
    scale = radius/dims.R
    radius = min(radius, .001*limit_mm)
    return radius, replace(dims, R=radius/scale).check()


def export_fit(scene, folder, back_mm, limit_mm):
    """Export the actual contact-tested geometry in captured metres."""
    from ..eye2 import geometry
    dims = dims_from_params(json.loads((scene/'eye_params.json').read_text()), .42, anatomical=False)
    report = {}
    with np.load(scene/'scene_assets.npz') as a:
        report['basis'] = head_basis(a['rest_joints']).tolist()
        for side in ('left', 'right'):
            c, r, z = shell_frame(a, side, {'peri_eye_back': .001*back_mm})
            radius, profile = fit_profile(dims, r, limit_mm)
            x = np.cross([0., 1., 0.], z)
            x /= np.linalg.norm(x)
            rotation = np.column_stack((x, np.cross(z, x), z))
            scale = radius/profile.R
            report[side] = dict(center_m=c.tolist(), axis=z.tolist(), scale=scale,
                                dims=asdict(profile), original_radius_m=r, radius_m=radius)
            arrays = {}
            for name in ('shell', 'iris', 'pupil_cup'):
                part = getattr(geometry, name)(profile)
                arrays[name+'_positions'] = c+scale*part.positions@rotation.T
                arrays[name+'_triangles'] = part.triangles
                arrays[name+'_uvs'] = part.uvs
            np.savez_compressed(folder/(side+'_fit.npz'), **arrays)
    (folder/'fit.json').write_text(json.dumps(report, indent=2))


def check(scene, track, back_mm=0., radius_mm=None):
    candidate = Path(json.loads((scene/'scene.json').read_text())['candidate'])
    with np.load(candidate/'geometry.npz') as data:
        base = data['full_captured'][0].astype(float)
        triangles = data['full_triangles']
        alignment = data['rotation']
    skin = GNMModel().group('skin_exterior')
    triangles = triangles[skin[triangles].all(1)]
    ids, weights, _ = dense_landmarks.attachments()
    landmarks = (base[skin][ids]*weights[..., None]).sum(1)
    dims = dims_from_params(json.loads((scene/'eye_params.json').read_text()), .42, anatomical=False)
    sides = ('left', 'right')
    with np.load(scene/'scene_assets.npz') as a:
        joints = a['rest_joints']
        basis = np.eye(3)
        if radius_mm is not None:
            basis = head_basis(joints)
            base = base@basis
            landmarks = landmarks@basis
            joints = joints@basis
            alignment = basis.T@alignment@basis
        shells = []
        for side in sides:
            c, radius, axis = shell_frame(a, side, {'peri_eye_back': .001*back_mm})
            profile = dims
            if radius_mm is not None:
                radius, profile = fit_profile(dims, radius, radius_mm)
            shells.append(ShellContact(base, skin, c@basis, radius, axis@basis, profile))
    regions = [triangles[np.isin(triangles, shell.ids).all(1)] for shell in shells]
    centers = dict(zip(sides, joints[2:4]))
    split = base[:, 0] > joints[2:4, 0].mean()
    results = []
    for index, controls in enumerate(track, 1):
        turns, blink = controls_to_pose(controls)
        posed = base.copy()
        for side, mask in zip(sides, (split, ~split)):
            if blink[side]:
                moved, _ = blink_prior.propose_blink(base, skin, landmarks, centers, blink[side])
                posed[mask] = moved[mask]
        frame, *_ = gaze_skin.drive_frame(base, posed, skin, (ids, weights), alignment,
                                          (joints, joints), turns, blink)
        rot = alignment@rotation_matrices(turns)@alignment.T
        try:
            frame, _ = preserve_area(base, frame, triangles)
            for shell, r in zip(shells, rot[2:4]):
                shell.correct(frame, r, np.zeros(3))
            frame, report = preserve_area(base, frame, triangles)
            gaps = [float(shell.clearance(frame[shell.ids]-shell.centre, r@shell.axis).min()*1000)
                    for shell, r in zip(shells, rot[2:4])]
            interiors = []
            for shell, region, rotation in zip(shells, regions, rot[2:4]):
                faces = frame[region]-shell.centre
                samples = np.concatenate([faces.mean(1), ((faces+np.roll(faces, 1, axis=1))*.5).reshape(-1, 3)])
                interiors.append(float(shell.clearance(samples, rotation@shell.axis).min()*1000))
            results.append(dict(frame=index, area=report['min_area_ratio'], gaps_mm=gaps,
                                interior_mm=interiors, ok=min(gaps+interiors) >= 0))
        except ValueError as exc:
            results.append(dict(frame=index, ok=False, reason=str(exc)))
    return results


def run(root, controls, out):
    track = json.loads(controls.read_text())
    summary = {}
    for scene in sorted(root.glob('*_off/render_1024')):
        name = scene.parent.name[:-4]
        folder = out/name
        folder.mkdir(exist_ok=True, parents=True)
        trials = [(v, None) for v in (0., .2, .4, .6)]
        trials.extend((.6, limit) for limit in (14., 13.5, 13., 12.5, 12.))
        for back, limit in trials:
            records = check(scene, track, back, limit)
            failures = [r['frame'] for r in records if not r['ok']]
            tag = f'_head_R{limit:.1f}' if limit else ''
            (folder/f'motion_{back:.1f}{tag}.json').write_text(json.dumps(records))
            if not failures:
                break
        if not failures and limit is not None:
            export_fit(scene, folder, back, limit)
        summary[name] = dict(frames=len(records), failed=failures, recession_mm=back,
                             radius_cap_mm=limit, head_local=limit is not None)
        print(name, len(failures), back, flush=True)
        (out/'motion.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
