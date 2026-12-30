"""Publish sampled eye geometry with rigid eye joints and portable preview shaders."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, UsdSkel, Vt


def matrix(a):
    return Gf.Matrix4d(*np.asarray(a, float).T.flatten().tolist())


def joint(name):
    return 1 if name.startswith('eye2_left') else 2 if name.startswith('eye2_right') else 0


def local(world):
    return [world[0], *(np.linalg.inv(world[0])@world[1:])]


def material(stage, geom, name, image, opacity, tint=None):
    path = '/Portrait/Looks/'+Tf.MakeValidIdentifier(name)
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    t = Sdf.ValueTypeNames
    hair = 'lash' in name or 'brow' in name.lower()
    tear = 'tearline' in name and 'lining' not in name
    rgb = (.036, .016, .009) if hair else (.42, .19, .14)
    if name == 'Vellus':
        rgb = (.39, .21, .115)
    if name == 'Follicles':
        rgb = tuple(map(float, tint)) if tint is not None else (.134, .046, .031)
    if 'pupil' in name:
        rgb = (.001, .001, .001)
    if tear:
        rgb = (.9, .96, 1.)
        shader.CreateInput('opacity', t.Float).Set(.14)
    wet = tear or 'shell' in name or 'margin' in name
    shader.CreateInput('roughness', t.Float).Set(.06 if wet else .48)
    shader.CreateInput('ior', t.Float).Set(1.336 if wet else 1.45)
    if wet or name == 'skin':
        shader.CreateInput('clearcoat', t.Float).Set(.49 if wet else .065)
        shader.CreateInput('clearcoatRoughness', t.Float).Set(.045 if wet else .29)
    color = shader.CreateInput('diffuseColor', t.Color3f)
    color.Set(Gf.Vec3f(*rgb))
    if image.is_file():
        dest = Path(stage.GetRootLayer().realPath).parent/'maps'/image.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(image, dest)
        reader = UsdShade.Shader.Define(stage, path+'/UV')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', t.String).Set('st')
        tex = UsdShade.Shader.Define(stage, path+'/Albedo')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', t.Asset).Set(Sdf.AssetPath('./maps/'+image.name))
        tex.CreateInput('sourceColorSpace', t.Token).Set('sRGB')
        tex.CreateInput('st', t.Float2).ConnectToSource(reader.CreateOutput('result', t.Float2))
        color.ConnectToSource(tex.CreateOutput('rgb', t.Float3))
    if opacity:
        read = UsdShade.Shader.Define(stage, path+'/Coverage')
        read.CreateIdAttr('UsdPrimvarReader_float')
        read.CreateInput('varname', t.String).Set('coverage')
        shader.CreateInput('opacity', t.Float).ConnectToSource(read.CreateOutput('result', t.Float))
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)


def export(cache, output):
    info = json.loads((cache/'index.json').read_text())
    if output.exists():
        raise FileExistsError(output)
    stage = Usd.Stage.CreateNew(str(output.resolve()))
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(info['frames'])
    stage.SetTimeCodesPerSecond(info['fps'])
    stage.SetFramesPerSecond(info['fps'])
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    root = UsdSkel.Root.Define(stage, '/Portrait')
    stage.SetDefaultPrim(root.GetPrim())
    skel = UsdSkel.Skeleton.Define(stage, '/Portrait/Rig')
    anim = UsdSkel.Animation.Define(stage, '/Portrait/Take')
    tokens = ['Head', 'Head/Left', 'Head/Right']
    skel.CreateJointsAttr(tokens)
    anim.CreateJointsAttr(tokens)
    UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    with np.load(cache/'0001.npz') as first:
        bind = first['joints']
    skel.CreateBindTransformsAttr([matrix(a) for a in bind])
    skel.CreateRestTransformsAttr([matrix(a) for a in local(bind)])
    camera = UsdGeom.Camera.Define(stage, '/Portrait/Camera')
    camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 10.))
    transform = camera.AddTransformOp()
    geoms = {}
    for name in info['sizes']:
        path = '/Portrait/'+Tf.MakeValidIdentifier(name)
        with np.load(cache/(name+'.npz')) as data:
            counts = Vt.IntArray.FromNumpy(data['counts'])
            if 'widths' in data:
                geom = UsdGeom.BasisCurves.Define(stage, path)
                geom.CreateTypeAttr('linear')
                geom.CreateCurveVertexCountsAttr(counts)
                geom.CreateWidthsAttr(Vt.FloatArray.FromNumpy(data['widths']))
                geom.SetWidthsInterpolation('vertex')
            else:
                geom = UsdGeom.Mesh.Define(stage, path)
                geom.CreateSubdivisionSchemeAttr('none')
                geom.CreateFaceVertexCountsAttr(counts)
                geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(data['indices']))
                api = UsdSkel.BindingAPI.Apply(geom.GetPrim())
                api.CreateSkeletonRel().SetTargets([skel.GetPath()])
                api.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
                api.SetRigidJointInfluence(joint(name), 1.)
                primvars = UsdGeom.PrimvarsAPI(geom)
                if 'st' in data:
                    uv = primvars.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying')
                    uv.Set(Vt.Vec2fArray.FromNumpy(data['st']))
                if 'opacity' in data:
                    alpha = primvars.CreatePrimvar('coverage', Sdf.ValueTypeNames.FloatArray, 'vertex')
                    alpha.Set(Vt.FloatArray.FromNumpy(data['opacity']))
            material(stage, geom, name, cache/(name+'.png'), 'opacity' in data, data.get('tint'))
            geoms[name] = geom
    shapes = info.get('shapes', [])
    if shapes:
        names = [Tf.MakeValidIdentifier(s) for s in shapes]
        anim.CreateBlendShapesAttr(names)
        api = UsdSkel.BindingAPI(geoms['skin'].GetPrim())
        api.CreateBlendShapesAttr(names)
        with np.load(cache/'morphs.npz') as data:
            offsets = np.stack([data[s] for s in shapes])
        targets = []
        for name, delta in zip(names, offsets):
            target = UsdSkel.BlendShape.Define(stage, '/Portrait/skin/'+name)
            target.CreateOffsetsAttr(Vt.Vec3fArray.FromNumpy(delta))
            targets.append(target.GetPath())
        api.CreateBlendShapeTargetsRel().SetTargets(targets)
    iris_names = info.get('iris_names', [])
    if iris_names:
        channels = list(names)
        for iris in iris_names:
            api = UsdSkel.BindingAPI(geoms[iris].GetPrim())
            tokens = [iris+'_'+k for k in ('Constrict','Dilate')]
            channels.extend(tokens)
            api.CreateBlendShapesAttr(tokens)
            targets = []
            for token, delta in zip(tokens, np.load(cache/(iris+'_offsets.npy'))):
                shape = UsdSkel.BlendShape.Define(stage, '/Portrait/'+iris+'/'+token)
                shape.CreateOffsetsAttr(Vt.Vec3fArray.FromNumpy(delta))
                targets.append(shape.GetPath())
            api.CreateBlendShapeTargetsRel().SetTargets(targets)
        anim.GetBlendShapesAttr().Set(channels)
    for f in range(1, info['frames']+1):
        with np.load(cache/f'{f:04d}.npz') as data:
            world = data['joints']
            anim.SetTransforms(Vt.Matrix4dArray([matrix(a) for a in local(world)]), f)
            transform.Set(matrix(data['camera']), f)
            # USD focal length and aperture use tenths of one stage unit.
            camera.CreateFocalLengthAttr().Set(float(data['lens'])*.01, f)
            camera.CreateHorizontalApertureAttr().Set(float(data['sensor'])*.01, f)
            camera.CreateVerticalApertureAttr().Set(float(data['sensor'])*.00625, f)
            inverse = bind@np.linalg.inv(world)
            for name, geom in geoms.items():
                if (name.endswith('_shell') or name in iris_names) and f > 1:
                    continue
                points = data[name]
                if isinstance(geom, UsdGeom.Mesh):
                    m = inverse[joint(name)]
                    points = (points@m[:3, :3].T+m[:3, 3]).astype(np.float32)
                if name == 'skin' and shapes:
                    weights = data['morph_weights']
                    all_weights = np.r_[weights, data['iris_weights']] if iris_names else weights
                    anim.CreateBlendShapeWeightsAttr().Set(Vt.FloatArray.FromNumpy(all_weights), f)
                    points -= np.einsum('i,ijk->jk', weights, offsets)
                if name in iris_names:
                    i = iris_names.index(name)*2
                    points -= np.einsum('i,ijk->jk', data['iris_weights'][i:i+2], np.load(cache/(name+'_offsets.npy')))
                pts = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points))
                when = Usd.TimeCode.Default() if name.endswith('_shell') or name in iris_names else f
                geom.CreatePointsAttr().Set(pts, when)
                geom.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(pts), when)
    stage.GetRootLayer().Save()


def verify(cache, output, *, all_frames=False):
    stage = Usd.Stage.Open(str(output.resolve()))
    root = UsdSkel.Root(stage.GetDefaultPrim())
    skel = UsdSkel.Skeleton.Get(stage, '/Portrait/Rig')
    table = UsdSkel.Cache()
    table.Populate(root, Usd.PrimDefaultPredicate)
    query = table.GetSkelQuery(skel)
    info = json.loads((cache/'index.json').read_text())
    report = dict(frames=info['frames'], primitives=len(info['sizes']), max_error_mm=0.)
    n = info['frames']
    frames = range(1, n+1) if all_frames else sorted({1, min(36, n), min(73, n), n})
    report['frames_verified'] = len(frames)
    for f in frames:
        transforms = query.ComputeSkinningTransforms(f)
        with np.load(cache/f'{f:04d}.npz') as data:
            for name in info['sizes']:
                prim = stage.GetPrimAtPath('/Portrait/'+Tf.MakeValidIdentifier(name))
                points = UsdGeom.PointBased(prim).GetPointsAttr().Get(f)
                if prim.IsA(UsdGeom.Mesh):
                    if (name == 'skin' and info.get('shapes')) or name in info.get('iris_names', []):
                        api = UsdSkel.BindingAPI(prim)
                        targets = api.GetBlendShapeTargetsRel().GetTargets()
                        take = UsdSkel.Animation.Get(stage, '/Portrait/Take')
                        order = list(take.GetBlendShapesAttr().Get())
                        all_weights = take.GetBlendShapeWeightsAttr().Get(f)
                        weights = [all_weights[order.index(key)] for key in api.GetBlendShapesAttr().Get()]
                        if len(weights) != len(targets):
                            raise ValueError('Blend shape binding mismatch')
                        pts = np.asarray(points).copy()
                        for weight, path in zip(weights, targets):
                            pts += weight*np.asarray(UsdSkel.BlendShape.Get(stage, path).GetOffsetsAttr().Get())
                        points = Vt.Vec3fArray.FromNumpy(pts)
                        report['shapes'] = len(order)
                    skin = table.GetSkinningQuery(prim)
                    if not skin.ComputeSkinnedPoints(transforms, points, f):
                        raise ValueError('No skinning on '+name)
                error = np.linalg.norm(np.asarray(points)-data[name], axis=1).max()*1000
                if not np.isfinite(error) or error > .01:
                    raise ValueError((name, f, error))
                report['max_error_mm'] = max(float(error), report['max_error_mm'])
    output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    cache, output = map(Path, sys.argv[1:])
    export(cache, output)
    print(verify(cache, output))


def package(cache, output):
    """Bundle the layer and relative textures, then evaluate the packaged take."""
    from pxr import UsdUtils
    archive = output.with_suffix('.usdz')
    if not archive.exists():
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(output.resolve())), str(archive.resolve())):
            raise ValueError('USD packaging failed')
    import zipfile
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() or not set('maps/'+p.name for p in (output.parent/'maps').glob('*.png')).issubset(bundle.namelist()):
            raise ValueError('Incomplete USDZ texture set')
    return verify(cache, archive)
