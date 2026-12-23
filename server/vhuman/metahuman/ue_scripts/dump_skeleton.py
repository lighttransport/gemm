# Dump the MetaHuman body and face skeletons (names, parents, reference pose) and the body IK rig's retarget chains.
# Runs inside UE; needs no GPU. argv: output JSON. The output is Epic content: keep it local, never in the repository.
import json
import sys
import traceback

import unreal

OUT = sys.argv[1]
ROOT = '/MetaHumanCharacter/'
MESHES = {'body': ROOT + 'Body/IdentityTemplate/SKM_Body', 'face': ROOT + 'Face/SKM_Face'}
IK_RIG = ROOT + 'Animation/Retargeting/IK_MH_IKRig'


def bones(path):
    mesh = unreal.load_asset(path)
    if mesh is None:
        raise RuntimeError('missing ' + path)
    mod = unreal.SkeletonModifier()
    if not mod.set_skeletal_mesh(mesh):
        raise RuntimeError('cannot read bones of ' + path)
    out = []
    for name in mod.get_all_bone_names():
        t = mod.get_bone_transform(name, True)
        q, p, s = t.rotation, t.translation, t.scale3d
        parent = str(mod.get_parent_name(name))
        out.append(dict(name=str(name), parent=None if parent in ('None', '') else parent,
                        translation_cm=[p.x, p.y, p.z], quaternion_xyzw=[q.x, q.y, q.z, q.w], scale=[s.x, s.y, s.z]))
    return out


def main():
    info = {k: bones(p) for k, p in MESHES.items()}
    try:
        rig = unreal.IKRigController.get_controller(unreal.load_asset(IK_RIG))
        info['chains'] = [dict(name=str(c.get_editor_property('chain_name')),
                               start=str(rig.get_retarget_chain_start_bone(c.get_editor_property('chain_name'))),
                               end=str(rig.get_retarget_chain_end_bone(c.get_editor_property('chain_name'))))
                          for c in rig.get_retarget_chains()]
        info['retarget_root'] = str(rig.get_retarget_root())
    except Exception:  # noqa: BLE001 - optional information
        info['chains_error'] = traceback.format_exc()
    return info


try:
    result = dict(ok=True, engine=unreal.SystemLibrary.get_engine_version(), frame='Unreal: cm, +Z up, left-handed', **main())
except Exception:  # noqa: BLE001
    result = dict(ok=False, error=traceback.format_exc())
with open(OUT, 'w') as f:
    json.dump(result, f, indent=1)
unreal.SystemLibrary.quit_editor()
