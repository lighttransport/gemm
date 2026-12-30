"""Portable offline head scene and explicitly selected Cycles GPU rendering."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import numpy as np

from .. import gpu
from .offline_assets import prepare

DEFAULT_BLENDER = Path(os.environ.get('VHUMAN_BLENDER', str(Path.home()/'local/blender-5.2.2-linux-x64/blender')))


# Opt-in photographed fold height (VHUMAN_FOLD_HEIGHT) is stored in metric units in skin_detail.npz;
# this render gain matches the shader displacement amplitude validated against 8-16 mm fold contrast.
FOLD_DISPLACEMENT_SCALE = 3.

PRESETS = {'draft': (512, 32), 'final': (1024, 256), 'hero': (2048, 1024), 'crop': (1024, 1024)}
LIGHTING = ('studio', 'left', 'right', 'rim', 'hdri')
DEFAULT_HDRI = Path(__file__).resolve().parents[3] / 'ref/pixal3d/upstream/assets/hdri/interior.exr'   # CC0, Poly Haven hotel_room 1K
QUALITY = ('baseline', 'full')
ABLATIONS = ('2a', '2b', '2c', '2d', '2e', '2f')


def render(candidate, out, *, device='hip', preset='draft', accessories='keep',
           detail_preset='mature', blender=DEFAULT_BLENDER, gpu_index=0,
           hard_limit_mib=14336, cancel=None, motion=None, frame=1, appearance=None,
           lighting='studio', yaw=0., exposure=-1.5, sss_weight=.08,head_fit=None,parsing_model=None,
           include_hair=True,fit_eyes=False, camera='portrait', pitch=0., distance_scale=None, focal_scale=None,
           hdri=None, hdri_strength=1., hdri_rotation=0., hdri_up='z', samples=None, resolution=None, quality='baseline',
           ablate=(), noisy=True, eyes=None, chart=False, displacement_scale=1., micro_scale=1., save_blend=True,
           lip_coat_scale=.6, lip_coat_roughness=.30, teeth_glow=0., mouth_fill=.02, explicit_camera=None,
           skin_normal_map=False, skin_normal_strength=1., material_overrides=None, stage_only=False, truth=False,
           face_hair=os.environ.get('VHUMAN_FACE_HAIR','1')!='0',
           scalp_hair=None):
    """camera: a render_cameras.CAMERAS preset; yaw/pitch/distance_scale/focal_scale override its values.
    lighting 'hdri' lights the scene with `hdri` (default DEFAULT_HDRI; its sha256 is recorded).
    preset hero = 2048^2 / 1024 spp; samples/resolution override any preset. noisy=True also writes the
    un-denoised beauty (beauty_noisy.exr) from the same render. quality/ablate select the material set
    ('full' = A/B study candidate B; ablate lists stages removed, e.g. ('2d',)).
    hdri_up: 'y' for a map that stands upright in this Y-up scene (lighting.envmap); 'z' keeps the older, tilted lookup.
    explicit_camera: {origin (m), rotation rows right/up/back, focal_px, size} renders exactly that pinhole camera (centred
    principal point) instead of a preset placed from the fitted portrait camera; used by metahuman.compare_render so
    Cycles and the MetaHuman reference renders share one camera.
    truth: also write truth.exr from the same render: base colour (R G B), world-space shading normal and skin coverage.
    stage_only: stop after the prepared inputs and request.json are written (no Blender run, no GPU); used to stage
    renders for another machine (metahuman.win_cycles), where cycles_scene.py + cycles_validate.py run on them."""
    from .render_cameras import CAMERAS
    if device not in ('hip', 'cuda', 'optix', 'cpu') or preset not in PRESETS:
        raise ValueError('invalid render device or preset')
    if material_overrides is not None and not isinstance(material_overrides,dict):
        raise ValueError('material_overrides must be a JSON object')
    if not 1024 <= hard_limit_mib <= 14336:
        raise ValueError('hard GPU limit must be 1024..14336 MiB')
    if lighting not in LIGHTING or not -180<=yaw<=180 or not -89<=pitch<=89:
        raise ValueError('invalid lighting, yaw or pitch')
    if camera not in CAMERAS:
        raise ValueError('unknown camera preset: '+str(camera))
    if explicit_camera is not None:
        explicit_camera=dict(origin=[float(v) for v in explicit_camera['origin']],
                             rotation=np.asarray(explicit_camera['rotation'],float).reshape(3,3).tolist(),
                             focal_px=float(explicit_camera['focal_px']),size=[int(v) for v in explicit_camera['size']])
        if explicit_camera['focal_px']<=0 or explicit_camera['size'][0]!=explicit_camera['size'][1]:
            raise ValueError('explicit camera needs a positive focal length and a square image')
    if not -3<=exposure<=3 or not 0<=sss_weight<=1:
        raise ValueError('exposure must be -3..3 EV and SSS weight 0..1')
    if quality not in QUALITY or any(a not in ABLATIONS for a in ablate):
        raise ValueError('quality must be baseline/full; ablate entries must be stage ids 2a..2f')
    if skin_normal_map and (quality!='full' or '2c' in ablate):
        raise ValueError("the baseline skin ignores the normal map: skin_normal_map needs quality='full' (with stage 2c)")
    from . import skin_profile
    material_overrides=skin_profile.default_overrides(quality,ablate,material_overrides)
    skin_profile.preflight(dict(quality=quality,ablate=ablate,material_overrides=material_overrides))
    if samples is not None and not 1<=samples<=8192:raise ValueError('samples must be 1..8192')
    if resolution is not None and not (256<=resolution<=4096 and resolution%64==0):raise ValueError('resolution must be a multiple of 64 in 256..4096')
    hdri_record=None
    if lighting=='hdri':
        hdri=Path(hdri or DEFAULT_HDRI).resolve()
        if not hdri.is_file():raise FileNotFoundError(f'HDRI not found: {hdri}')
        if hdri_up not in ('y','z'):raise ValueError("hdri_up must be 'y' or 'z'")
        if not 0<hdri_strength<=16:raise ValueError('hdri_strength must be in (0, 16]')
        hdri_record=dict(path=str(hdri),sha256=hashlib.sha256(hdri.read_bytes()).hexdigest(),strength=hdri_strength,
                         rotation_deg=hdri_rotation,**({'up':'y'} if hdri_up=='y' else {}),
                         license='estimated from the photo' if (hdri.parent/'light.json').is_file() else 'CC0 (Poly Haven, via ref/pixal3d/upstream/assets/hdri/license.txt)')
    candidate, out = Path(candidate).resolve(), Path(out).resolve()
    blender = Path(blender).resolve()
    if not blender.is_file():
        raise FileNotFoundError(f'install the pinned Blender first: {blender}')
    if out.exists() and any(out.iterdir()):
        raise ValueError('use an empty output directory to preserve previous renders')
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < 4 * 1024**3:
        raise RuntimeError('offline rendering requires 4 GiB free disk headroom')
    if displacement_scale == 1. and os.environ.get('VHUMAN_FOLD_HEIGHT', '0') == '1':
        displacement_scale = FOLD_DISPLACEMENT_SCALE
    eyes_dir=None if (eyes is None or '2d' in ablate or quality!='full') else Path(eyes).resolve()
    prepare(candidate, out, accessories=accessories, detail_preset=detail_preset,head_fit=head_fit,
            parsing_model=parsing_model,include_hair=include_hair,fit_eyes=fit_eyes,eyes=eyes_dir,
            material_overrides=material_overrides)
    if (material_overrides or {}).get('peri_contact_atlas'):
        from .periocular import build_contact_atlas
        build_contact_atlas(out)
    if quality=='full' and '2c' not in ablate:
        from .skin_templates import build as build_templates
        build_templates(candidate,out,res=2048 if preset=='hero' else 1024)
        if material_overrides.get('skin_micro_isotropic'):
            from .skin_templates import ensure_isotropic_pores
            ensure_isotropic_pores(out)
    if quality=='full' and '2f' not in ablate:
        from .wrinkle_library import augment
        augment(out/'skin_detail.npz')   # appends strain-driven wrinkle channels + drivers (wrinkle_library.json)
    if appearance:
        appearance=Path(appearance).resolve()
        from .observations import sha256
        metadata=json.loads((appearance/'expression_appearance.json').read_text())
        if metadata['candidate_geometry_sha256']!=sha256(candidate/'geometry.npz'):
            raise ValueError('appearance belongs to a different reconstruction')
        for name in ('expression_appearance.npz','expression_appearance.json'):
            shutil.copyfile(appearance/name,out/name)
    if motion:
        motion=Path(motion).resolve()
        track=json.loads((motion/'motion.json').read_text())
        from .observations import sha256
        if track['candidate_geometry_sha256']!=sha256(candidate/'geometry.npz'):
            raise ValueError('motion belongs to a different reconstruction')
        if track.get('motion_sha256') and track['motion_sha256']!=sha256(motion/'motion.npz'):
            raise ValueError('motion file hash mismatch')
        if 'skin_min_oriented_area_ratio' not in track:
            raise ValueError('motion lacks the native skin topology gate; refit this legacy track')
        if not 1<=frame<=track['frames']:raise ValueError('render frame outside motion range')
    face_report=None
    if scalp_hair and not (face_hair and include_hair):
        raise ValueError('scalp strands need the hair and face hair to be on')
    if face_hair:
        # brow and lash strands (hair/face.py); they replace the scene's lash tubes and the painted brows
        from ..hair.face import build as build_face_hair
        face_report=build_face_hair(candidate,out,motion=motion,frame=frame,scalp=scalp_hair,
                                    animate_lashes=save_blend)
    res_px,spp=PRESETS[preset]
    request = dict(out=str(out), device=device, preset=preset, gpu_index=gpu_index,lighting=lighting,yaw=yaw,exposure=exposure,sss_weight=sss_weight,
                   camera=camera,pitch=pitch,distance_scale=distance_scale,focal_scale=focal_scale,hdri=hdri_record,
                   samples=samples or spp,resolution=resolution or res_px,quality=quality,ablate=list(ablate),noisy=bool(noisy),
                   chart=bool(chart),displacement_scale=float(displacement_scale),micro_scale=float(micro_scale),save_blend=bool(save_blend),
                   lip_coat_scale=float(lip_coat_scale), lip_coat_roughness=float(lip_coat_roughness), teeth_glow=float(teeth_glow), mouth_fill=float(mouth_fill), explicit_camera=explicit_camera,
                   skin_normal_map=bool(skin_normal_map), skin_normal_strength=float(skin_normal_strength),
                   material_overrides=dict(material_overrides or {}))
    if face_report:request['face_hair']=face_report
    if truth:
        if not noisy:raise ValueError('truth passes are written by the noisy output node; keep noisy=True')
        request['truth']=True
    if motion:
        request.update(motion=str(motion),frame=frame)
    # A measured tooth shade travels with the candidate (cycles_scene.full_mouth_materials reads out/teeth.json).
    # skin_normal_map: the candidate's per-texel skin_normal.png (Blender tangent convention) enters the 'full' skin graph,
    # whiteout-blended with the tiled pores (cycles_scene.full_skin_graph); off by default, the graph is unchanged then.
    if skin_normal_map:
        if not (Path(candidate)/'skin_normal.png').is_file():raise ValueError('skin_normal_map requested but the candidate has no skin_normal.png')
        from .observations import sha256
        shutil.copyfile(Path(candidate)/'skin_normal.png',out/'skin_normal_map.png');request['skin_normal_sha256']=sha256(out/'skin_normal_map.png')
    if (Path(candidate)/'teeth.json').is_file():
        shutil.copyfile(Path(candidate)/'teeth.json',out/'teeth.json');request['teeth']=str((Path(candidate)/'teeth.json').resolve())
    (out/'request.json').write_text(json.dumps(request, indent=2))
    if stage_only:
        return dict(staged=True, out=str(out), request=request)
    started = time.monotonic()
    peak = 0
    usage_paths = sorted(Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_used'))
    usage_path = usage_paths[gpu_index] if gpu_index < len(usage_paths) else None
    if device == 'hip' and usage_path is None:
        raise RuntimeError('AMD VRAM monitor unavailable; refusing an unbounded HIP render')
    backend='rocm' if device=='hip' else 'cuda' if device in ('cuda','optix') else 'cpu'
    with gpu.execution(backend, gpu_index):
        session = gpu.device_session(4096, cancel) if backend!='cpu' else nullcontext()
        with session, (out/'cycles.log').open('w') as log:
            env = dict(os.environ, TMPDIR=str(out/'cache'), TEMP=str(out/'cache'), TMP=str(out/'cache'))
            # Blender's HIP may need a different ROCm runtime than the calling (PyTorch) process: on the RX 9070 XT
            # host core-10.0 aborts in rocclr thread creation inside Blender while core-10.1 works.
            if os.environ.get('VHUMAN_BLENDER_LD_LIBRARY_PATH'):
                env['LD_LIBRARY_PATH'] = os.environ['VHUMAN_BLENDER_LD_LIBRARY_PATH']
            (out/'cache').mkdir(exist_ok=True)
            process = subprocess.Popen([str(blender), '-b', '--factory-startup', '--python-exit-code', '1',
                '--python', str(Path(__file__).with_name('cycles_scene.py')), '--', str(out/'request.json')],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                next_cuda_poll=0.
                while process.poll() is None:
                    if cancel is not None and cancel.is_set():
                        raise gpu.Cancelled('offline render cancelled')
                    if usage_path is not None and device == 'hip':
                        used = int(usage_path.read_text()) / 1024**2
                        peak = max(peak, used)
                        if used > hard_limit_mib:
                            raise RuntimeError(f'AMD VRAM usage exceeded {hard_limit_mib} MiB')
                    if backend=='cuda' and time.monotonic()>=next_cuda_poll:
                        status=gpu.gpu_status(gpu_index,'cuda')
                        if status is None:raise RuntimeError('NVIDIA VRAM monitor unavailable')
                        used=status['total_mib']-status['free_mib'];peak=max(peak,used)
                        if used>hard_limit_mib:raise RuntimeError(f'NVIDIA VRAM usage exceeded {hard_limit_mib} MiB')
                        next_cuda_poll=time.monotonic()+.5
                    time.sleep(.05)
                if process.returncode:
                    raise RuntimeError(f'Cycles exited {process.returncode}; see {out / "cycles.log"}')
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            if skin_profile.enabled(request):
                def profile_usage():
                    if device=='hip':return int(usage_path.read_text())/1024**2
                    if backend=='cuda':
                        status=gpu.gpu_status(gpu_index,'cuda')
                        if status is None:raise RuntimeError('NVIDIA memory monitor unavailable')
                        return status['total_mib']-status['free_mib']
                    return 0.
                peak=max(peak,skin_profile.finish(request,blender,env=env,hard_limit_mib=hard_limit_mib,
                    memory_usage=profile_usage if backend!='cpu' else None,cancel=cancel))
    # Reopen in a fresh Blender process: live generated buffers can render
    # correctly yet disappear or lose signed values when a scene is saved.
    with (out/'cycles.log').open('a') as log:
        subprocess.run([str(blender),'-b','--factory-startup',str(out/'head.blend'),'--python-exit-code','1',
            '--python',str(Path(__file__).with_name('cycles_validate.py')),'--',str(out)],
            stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    validation=json.loads((out/'asset_validation.json').read_text())
    result = json.loads((out/'render_result.json').read_text())
    if not save_blend:   # validated above; drop the ~30 MB scene for bulk renders (request.json regenerates it)
        (out/'head.blend').unlink(missing_ok=True);result['blend']=None
    result['float_map_storage']=validation['storage']
    result['asset_reload_validated']=validation['passed']
    result.update(elapsed_seconds=time.monotonic()-started, peak_device_used_mib=peak, vram_peak_mib=peak,
                  render_seconds=result.get('seconds'), hdri=hdri_record, hdri_sha256=hdri_record['sha256'] if hdri_record else None,
                  quality=quality, ablate=list(ablate),
                  target_12gib_met=peak <= 12288 if backend!='cpu' else None,
                  memory_measurement=('whole-device NVIDIA usage, sampled every 500 ms' if backend=='cuda' else
                    'whole-device AMD sysfs usage, sampled every 50 ms' if backend=='rocm' else 'CPU'),
                  hard_limit_mib=hard_limit_mib)
    (out/'render_result.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate'); parser.add_argument('--out', required=True)
    parser.add_argument('--device', choices=('hip','cuda','optix','cpu'), default='hip')
    parser.add_argument('--head-fit');parser.add_argument('--parsing-model')
    parser.add_argument('--no-hair',dest='include_hair',action='store_false')
    parser.add_argument('--no-face-hair',dest='face_hair',action='store_false',default=os.environ.get('VHUMAN_FACE_HAIR','1')!='0',
                        help='no brow and lash strands: the painted brows and the few lash tubes of before')
    parser.add_argument('--scalp-hair',type=Path,help='strand file from `hair.scalp grow`; replaces the placeholder scalp hair')
    parser.add_argument('--fit-eyes',action='store_true')
    parser.add_argument('--preset', choices=tuple(PRESETS), default='draft')
    parser.add_argument('--samples',type=int);parser.add_argument('--resolution',type=int)
    parser.add_argument('--camera',default='portrait',help='render_cameras preset name')
    parser.add_argument('--pitch',type=float,default=0.);parser.add_argument('--distance-scale',type=float);parser.add_argument('--focal-scale',type=float)
    parser.add_argument('--hdri',type=Path,help='environment EXR for --lighting hdri (default: repo interior.exr)')
    parser.add_argument('--hdri-strength',type=float,default=1.);parser.add_argument('--hdri-rotation',type=float,default=0.)
    parser.add_argument('--quality',choices=QUALITY,default='baseline');parser.add_argument('--ablate',nargs='*',default=())
    parser.add_argument('--no-noisy',dest='noisy',action='store_false',help='skip the un-denoised beauty output')
    parser.add_argument('--eyes',type=Path,help='eye_personalize output directory (quality full only)')
    parser.add_argument('--chart',action='store_true',help='place a ColorChecker in front of the face (color_chart calibration)')
    parser.add_argument('--accessories', choices=('keep','omit'), default='keep')
    parser.add_argument('--detail-preset', choices=('source','mature'), default='mature')
    parser.add_argument('--blender', type=Path, default=DEFAULT_BLENDER)
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--motion',type=Path,help='native GNM motion directory')
    parser.add_argument('--frame',type=int,default=1)
    parser.add_argument('--appearance',type=Path,help='gated expression appearance directory')
    parser.add_argument('--lighting',choices=LIGHTING,default='studio')
    parser.add_argument('--yaw',type=float,default=0)
    parser.add_argument('--exposure',type=float,default=-1.5,help='display exposure in EV')
    parser.add_argument('--sss-weight',type=float,default=.08,help='authored subsurface weight')
    parser.add_argument('--material-overrides',type=json.loads,default=None,
                        help='JSON object of optional material controls, including experimental eye settings')
    args = parser.parse_args()
    print(json.dumps(render(**vars(args)), indent=2))


if __name__ == '__main__':
    main()
