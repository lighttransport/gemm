# Import avatar_metahuman.glb files and retarget MetaHuman body and face animations onto them.
# Bodies go through Unreal's IK Retargeter; face control curves become weights of the avatar's ARKit morph targets.
# Runs inside UE; needs no GPU. argv: JSON with
#   {"out": result JSON, "avatars": {name: glb}, "clips": [asset paths], "samples": poses per clip (0: every frame),
#    "faces": [[face asset path, matching body asset path]], optional; needs metahuman_map.json next to each glb,
#    "replace": true to delete assets that an earlier run saved for the same avatar names,
#    "save": true to keep the avatars, retargeters and new clips under /Game/VhumanRetarget in the open project}
# The result holds Epic's animation data: keep it local, never in the repository.
import json
import os
import sys
import traceback

import unreal

JOB = json.load(open(sys.argv[1]))
ROOT = '/MetaHumanCharacter/'
SOURCE_MESH, SOURCE_RIG = ROOT + 'Body/IdentityTemplate/SKM_Body', ROOT + 'Animation/Retargeting/IK_MH_IKRig'
SRC, DST = unreal.RetargetSourceOrTarget.SOURCE, unreal.RetargetSourceOrTarget.TARGET
tools = unreal.AssetToolsHelpers.get_asset_tools()


def import_avatar(name, path):
    task = unreal.AssetImportTask()
    for k, v in dict(filename=path, destination_path='/Game/VhumanRetarget/' + name, automated=True, save=False,
                     replace_existing=True).items():
        task.set_editor_property(k, v)
    tools.import_asset_tasks([task])
    meshes = [a for a in (unreal.load_asset(str(p)) for p in task.imported_object_paths) if isinstance(a, unreal.SkeletalMesh)]
    return [next(m for m in meshes if m.get_name().startswith(kind)) for kind in ('body', 'face')]


def make_rig(name, mesh):
    rig = unreal.load_asset(SOURCE_RIG)
    copy = tools.duplicate_asset('IK_' + name, '/Game/VhumanRetarget/' + name, rig)
    if not unreal.IKRigController.get_controller(copy).set_skeletal_mesh(mesh):
        raise RuntimeError('MetaHuman IK rig does not fit the avatar skeleton')
    return copy


def flat_feet(c, mesh):
    """Keep the soles flat in the retarget pose: alignment also pitches feet whose ankles sit higher than MetaHuman's."""
    mod = unreal.SkeletonModifier()
    mod.set_skeletal_mesh(mesh)
    names = {str(n) for n in mod.get_all_bone_names()}

    def posed(name):
        turn = mod.get_bone_transform(name, False).rotation * c.get_rotation_offset_for_retarget_pose_bone(name, DST)
        parent = str(mod.get_parent_name(name))
        return posed(parent) * turn if parent in names else turn
    for name in ('foot_l', 'ball_l', 'foot_r', 'ball_r'):
        rest = mod.get_bone_transform(name, True).rotation
        moved = posed(name) * rest.inversed()
        n = (moved.z ** 2 + moved.w ** 2) ** .5
        yaw = unreal.Quat(0, 0, moved.z / n, moved.w / n)  # of the turn, only the part about the vertical stays
        before = posed(str(mod.get_parent_name(name))) * mod.get_bone_transform(name, False).rotation
        c.set_rotation_offset_for_retarget_pose_bone(name, before.inversed() * (yaw * rest), DST)


def shape_weights(targets, shapes, start):
    """Weights 0..1 of ARKit shapes that best add up to the control curves (each shape sets its curves to 1)."""
    w, left = dict(start), dict(targets)
    for s, curves in shapes.items():
        for k in curves:
            left[k] = left.get(k, 0.) - w[s]
    for _ in range(40):
        change = 0.
        for s, curves in shapes.items():
            new = min(max(w[s] + sum(left[k] for k in curves) / len(curves), 0.), 1.)
            step = new - w[s]
            if step:
                w[s] = new
                change = max(change, abs(step))
                for k in curves:
                    left[k] -= step
        if change < 1e-4:
            break
    return w, left


def add_face(sequence, source, mesh, mapping):
    """Write the face clip's expression into ``sequence`` as morph target curves; returns a report."""
    lib = unreal.AnimationLibrary
    shapes = {s: [c.lower() for c in curves] for s, curves in mapping['arkit_to_metahuman_curves'].items()}
    morphs = {m.get_name() for m in mesh.get_editor_property('morph_targets')}
    shapes = {s: v for s, v in shapes.items() if s in morphs}
    combined = {k: v for k, v in mapping.get('combination_shapes', {}).items() if k in morphs}
    kind = unreal.RawCurveTrackTypes.RCT_FLOAT
    frames, length = lib.get_num_frames(source), source.get_play_length()
    times = [length * i / frames for i in range(frames + 1)]
    curves = {}
    for n in lib.get_animation_curve_names(source, kind):
        name = str(n).lower()
        if name.startswith('ctrl_expressions_'):
            t, v = lib.get_float_keys(source, n)
            if len(v) and max(abs(x) for x in v) > 1e-3:
                # a negative value only repeats the opposite control (blink -0.3 is widen 0.3), which has a curve of its own
                curves[name] = [max(x, 0.) for x in resample(list(t), list(v), times)]
    used = {k for v in shapes.values() for k in v}
    weights, w = {s: [] for s in [*shapes, *combined]}, dict.fromkeys(shapes, 0.)
    miss = total = 0.
    for i in range(len(times)):
        target = {k: v[i] for k, v in curves.items() if k in used}
        w, left = shape_weights(target, shapes, w)
        miss, total = miss + sum(x * x for x in left.values()), total + sum(x * x for x in target.values())
        for s in shapes:
            weights[s].append(w[s])
        for s, inputs in combined.items():
            p = 1.
            for k in inputs:
                p *= w.get(k, 0.)
            weights[s].append(p)
    skeleton = sequence.get_editor_property('skeleton')
    # One edit bracket and whole curves: adding keys one by one recompresses the clip for each of them.
    controller = sequence.get_editor_property('controller')
    controller.open_bracket('vhuman face', False)
    for s, values in weights.items():
        if max(values) <= 1e-3:
            continue
        curve = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(unreal.AnimationCurveIdentifier(), s, kind)
        keys = []
        for t, v in zip(times, values):
            key = unreal.RichCurveKey()
            key.set_editor_property('time', t)
            key.set_editor_property('value', v)
            keys.append(key)
        controller.add_curve(curve, should_transact=False)  # refused, and then overwritten, when the curve exists
        if not controller.set_curve_keys(curve, keys, False):
            raise RuntimeError('cannot write the curve ' + s)
        lib.set_curve_meta_data_morph_target(skeleton, s, True)
    controller.close_bracket(False)
    peak = lambda v: round(max(v), 3)
    return {'times': times, 'weights': {s: [round(x, 5) for x in v] for s, v in weights.items() if max(v) > 1e-3},
            'fit_error': round((miss / total) ** .5, 4) if total else 0.,
            'curves_without_shape': {k[17:]: peak(v) for k, v in sorted(curves.items()) if k not in used and peak(v) > .05}}


def resample(t, v, times):
    out, k = [], 0
    for x in times:
        while k + 1 < len(t) and t[k + 1] <= x:
            k += 1
        if x <= t[0] or k + 1 >= len(t):
            out.append(v[0] if x <= t[0] else v[-1])
        else:
            f = (x - t[k]) / max(t[k + 1] - t[k], 1e-9)
            out.append(v[k] + f * (v[k + 1] - v[k]))
    return out


def make_retargeter(name, source, target, rig, report):
    asset = tools.create_asset('RTG_' + name, '/Game/VhumanRetarget/' + name, unreal.IKRetargeter, unreal.IKRetargetFactory())
    c = unreal.IKRetargeterController.get_controller(asset)
    c.set_ik_rig(SRC, unreal.load_asset(SOURCE_RIG))
    c.set_ik_rig(DST, rig)
    c.set_preview_mesh(SRC, source)
    c.set_preview_mesh(DST, target)
    c.remove_all_ops()
    c.add_default_ops()
    c.assign_ik_rig_to_all_ops(SRC, unreal.load_asset(SOURCE_RIG))
    c.assign_ik_rig_to_all_ops(DST, rig)
    c.auto_map_chains(unreal.AutoMapChainType.EXACT, True)
    c.auto_align_all_bones(DST)
    flat_feet(c, target)
    c.snap_bone_to_ground('foot_l', DST)
    # Epic's rig names no root bone, and the default is then the pelvis: its height would come from the MetaHuman.
    for i in range(c.get_num_retarget_ops()):
        op = c.get_op_controller(i)
        if isinstance(op, unreal.IKRetargetRootMotionController):
            op.set_source_root_bone('root')
            op.set_target_root_bone('root')
            op.set_target_pelvis_bone('pelvis')
    report['ops'] = [str(c.get_op_name(i)) for i in range(c.get_num_retarget_ops())]
    names = [str(x.get_editor_property('chain_name')) for x in unreal.IKRigController.get_controller(rig).get_retarget_chains()]
    report['chains'] = {n: str(c.get_source_chain(n)) for n in names}
    return asset


def poses(sequence, mesh, samples):
    lib, ext = unreal.AnimationLibrary, unreal.AnimPoseExtensions
    length, frames = sequence.get_play_length(), lib.get_num_frames(sequence)
    count = min(samples, frames) if samples else frames
    times = [length * i / max(count, 1) for i in range(count + 1)]
    options = unreal.AnimPoseEvaluationOptions()
    options.set_editor_property('optional_skeletal_mesh', mesh)
    out = {'times': times, 'bones': None, 'world': []}

    def row(t):
        q, p = t.rotation, t.translation
        return [round(v, 6) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)]
    for t in times:
        pose = ext.get_anim_pose_at_time(sequence, t, options)
        if out['bones'] is None:
            out['bones'] = [str(n) for n in ext.get_bone_names(pose)]
            out['reference'] = [row(ext.get_ref_bone_pose(pose, n, unreal.AnimPoseSpaces.WORLD)) for n in out['bones']]
        out['world'].append([row(ext.get_bone_pose(pose, n, unreal.AnimPoseSpaces.WORLD)) for n in out['bones']])
    return out


def main():
    source = unreal.load_asset(SOURCE_MESH)
    pairs = JOB.get('faces', [])
    paths = list(dict.fromkeys(JOB['clips'] + [body for _, body in pairs]))
    clips = [unreal.load_asset(p) for p in paths]
    faces = [unreal.load_asset(p) for p, _ in pairs]
    for p, a in zip(paths + [f for f, _ in pairs], clips + faces):
        if a is None:
            raise RuntimeError('missing clip: ' + p)
    samples = JOB.get('samples', 0)
    result = {'source': {c.get_name(): poses(c, source, samples) for c in clips}, 'avatars': {}}
    for name, path in JOB['avatars'].items():
        folder = '/Game/VhumanRetarget/' + name
        if unreal.EditorAssetLibrary.does_directory_have_assets(folder):
            if not JOB.get('replace'):
                raise RuntimeError(folder + ' already has assets; set "replace" to delete them')
            unreal.EditorAssetLibrary.delete_directory(folder)
        report = result['avatars'][name] = {}
        mesh, face = import_avatar(name, path)
        asset = make_retargeter(name, source, mesh, make_rig(name, mesh), report)
        inputs = unreal.IKRetargetBatchOperationInputs()
        for k, v in dict(assets_to_retarget=[unreal.EditorAssetLibrary.find_asset_data(p) for p in paths],
                         source_mesh=source, target_mesh=mesh, ik_retarget_asset=asset, prefix=name + '_',
                         target_path='/Game/VhumanRetarget/' + name, include_referenced_assets=False,
                         overwrite_existing_files=True).items():
            inputs.set_editor_property(k, v)
        made = [d.get_asset() for d in unreal.IKRetargetBatchOperation.run_batch_retarget(inputs)]
        report['clips'] = {a.get_name()[len(name) + 1:]: poses(a, mesh, samples) for a in made if isinstance(a, unreal.AnimSequence)}
        if len(report['clips']) != len(clips):
            raise RuntimeError(f'{name}: only {sorted(report["clips"])} were retargeted')
        if pairs:
            with open(os.path.join(os.path.dirname(path), 'metahuman_map.json')) as f:
                mapping = json.load(f)
            made = {a.get_name()[len(name) + 1:]: a for a in made}
            report['faces'] = {}
            for (_, body), clip in zip(pairs, faces):
                key = body.rsplit('/', 1)[1].split('.')[0]
                report['faces'][key] = add_face(made[key], clip, face, mapping)
        if JOB.get('save') and not unreal.EditorAssetLibrary.save_directory('/Game/VhumanRetarget/' + name, only_if_is_dirty=False):
            raise RuntimeError('could not save the assets of ' + name)
    return result


try:
    result = dict(ok=True, engine=unreal.SystemLibrary.get_engine_version(), frame='Unreal: cm, +Z up, left-handed', **main())
except Exception:  # noqa: BLE001
    result = dict(ok=False, error=traceback.format_exc())
with open(JOB['out'], 'w') as f:
    json.dump(result, f)
unreal.SystemLibrary.quit_editor()
