# Import avatar_metahuman.glb files and retarget MetaHuman body animations onto them with Unreal's IK Retargeter.
# Runs inside UE; needs no GPU. argv: JSON with
#   {"out": result JSON, "avatars": {name: glb}, "clips": [asset paths], "samples": poses per clip (0: every frame),
#    "save": true to keep the avatars, retargeters and new clips under /Game/VhumanRetarget in the open project}
# The result holds Epic's animation data: keep it local, never in the repository.
import json
import sys
import traceback

import unreal

JOB = json.load(open(sys.argv[1]))
ROOT = '/MetaHumanCharacter/'
SOURCE_MESH, SOURCE_RIG = ROOT + 'Body/IdentityTemplate/SKM_Body', ROOT + 'Animation/Retargeting/IK_MH_IKRig'
SRC, DST = unreal.RetargetSourceOrTarget.SOURCE, unreal.RetargetSourceOrTarget.TARGET
tools = unreal.AssetToolsHelpers.get_asset_tools()


def import_body(name, path):
    task = unreal.AssetImportTask()
    for k, v in dict(filename=path, destination_path='/Game/VhumanRetarget/' + name, automated=True, save=False,
                     replace_existing=True).items():
        task.set_editor_property(k, v)
    tools.import_asset_tasks([task])
    meshes = [a for a in (unreal.load_asset(str(p)) for p in task.imported_object_paths) if isinstance(a, unreal.SkeletalMesh)]
    return next(m for m in meshes if m.get_name().startswith('body'))


def make_rig(name, mesh):
    rig = unreal.load_asset(SOURCE_RIG)
    copy = tools.duplicate_asset('IK_' + name, '/Game/VhumanRetarget/' + name, rig)
    if not unreal.IKRigController.get_controller(copy).set_skeletal_mesh(mesh):
        raise RuntimeError('MetaHuman IK rig does not fit the avatar skeleton')
    return copy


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
    clips = [unreal.load_asset(p) for p in JOB['clips']]
    if None in clips:
        raise RuntimeError('missing clip: ' + JOB['clips'][clips.index(None)])
    samples = JOB.get('samples', 0)
    result = {'source': {c.get_name(): poses(c, source, samples) for c in clips}, 'avatars': {}}
    for name, path in JOB['avatars'].items():
        report = result['avatars'][name] = {}
        mesh = import_body(name, path)
        asset = make_retargeter(name, source, mesh, make_rig(name, mesh), report)
        inputs = unreal.IKRetargetBatchOperationInputs()
        for k, v in dict(assets_to_retarget=[unreal.EditorAssetLibrary.find_asset_data(p) for p in JOB['clips']],
                         source_mesh=source, target_mesh=mesh, ik_retarget_asset=asset, prefix=name + '_',
                         target_path='/Game/VhumanRetarget/' + name, include_referenced_assets=False,
                         overwrite_existing_files=True).items():
            inputs.set_editor_property(k, v)
        made = [d.get_asset() for d in unreal.IKRetargetBatchOperation.run_batch_retarget(inputs)]
        report['clips'] = {a.get_name()[len(name) + 1:]: poses(a, mesh, samples) for a in made if isinstance(a, unreal.AnimSequence)}
        if len(report['clips']) != len(clips):
            raise RuntimeError(f'{name}: only {sorted(report["clips"])} were retargeted')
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
