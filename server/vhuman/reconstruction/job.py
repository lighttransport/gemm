"""Subprocess reconstruction jobs with cancellation and candidate isolation."""
from contextlib import nullcontext
import json
import os
import shutil
import uuid
from pathlib import Path
from .. import gpu
from ..rig.job import DEFAULT_PYTHON, MIN_FREE_MIB
from ..service import ROOT


def publish_direct_rig(folder):
    """Copy the rig of a portrait-built head to HEAD/rig, where body, motion and speech look for it.

    Such a head has no accepted rig that its first reconstruction could displace; an existing
    HEAD/rig is never touched. A copy, not a link, because later tools edit HEAD/rig in place.
    """
    folder = Path(folder)
    target = folder/'rig'
    run = json.loads((folder/'head.json').read_text()).get('reconstruction_run')
    if target.exists() or not isinstance(run,str) or not run.isalnum():
        return False
    source = folder/'reconstruction'/run/'rig'
    if not (source/'rig.glb').is_file():
        return False
    partial = folder/f'.rig-{uuid.uuid4().hex}.partial'
    try:
        shutil.copytree(source,partial)
        partial.rename(target)
    except BaseException:
        shutil.rmtree(partial,ignore_errors=True)
        raise
    return True


def reconstruction_job(service, request, progress, cancel, *, python=None, mock=False, direct=False):
    py = Path(python or DEFAULT_PYTHON)
    if not py.is_file():
        raise ValueError('rig interpreter missing')
    run_id = uuid.uuid4().hex[:16]
    if direct:
        image = Path(request.get('portrait','')).resolve()
        if not image.is_file():
            raise ValueError('portrait must be an existing local image')
        # Direct heads are published only when reconstruction and rig succeed.
        hid = uuid.uuid4().hex[:12]
        folder = service.work/'heads'/f'.{hid}.partial'
    else:
        hid = request.get('head_id')
        folder = service.head_file(hid,'head.json').parent
    model = request.get('face_model','gnm_v3')
    if model not in ('gnm_v3','ict_facekit_light'):
        raise ValueError('reconstruction requires GNM or ICT topology')
    profile = request.get('profile','full')
    if profile not in ('geometry','material','full'):
        raise ValueError('invalid reconstruction profile')
    res, iterations = int(request.get('res',512)),int(request.get('iterations',400))
    if res not in (256,512,1024) or not 10<=iterations<=2000:
        raise ValueError('res must be 256/512/1024; iterations 10..2000')
    threads=request.get('threads',16)
    if type(threads) is not int or not 1<=threads<=256: raise ValueError('threads must be 1..256')
    texture_res=int(request.get('texture_res') or res)
    if texture_res not in (256,512,1024,2048):raise ValueError('invalid texture resolution')
    roughness,f0 = float(request.get('roughness',.55)),float(request.get('f0',.028))
    if not .08<=roughness<=1. or not .005<=f0<=.04:
        raise ValueError('invalid roughness/F0 prior')
    detail_um=float(request.get('detail_um',0.))
    if not 0<=detail_um<=30:raise ValueError('detail must be 0..30 micrometres')
    for option in ('spatial_materials','auto_exclusions'):
        if type(request.get(option,False)) is not bool:
            raise ValueError(option+' must be a boolean')
    count = int(request.get('gaussians',0))
    if count not in (0,2000,8000,20000):
        raise ValueError('gaussians must be 0/2000/8000/20000')
    cmd = [str(py),'-m','server.vhuman.reconstruction.pipeline',str(folder),'--run-id',run_id,
           '--profile',profile,'--face-model',model,'--res',str(res),'--iterations',str(iterations),
           '--roughness',str(roughness),'--f0',str(f0),'--detail-um',str(detail_um),'--texture-res',str(texture_res),'--threads',str(threads)]
    if request.get('spatial_materials',False):cmd.append('--spatial-materials')
    if request.get('auto_exclusions',False):cmd.append('--auto-exclusions')
    occlusion_mode = request.get('occlusion_mode','auto')
    if occlusion_mode not in ('auto','manual'):
        raise ValueError('occlusion mode must be auto or manual')
    cmd.extend(['--occlusion-mode',occlusion_mode])
    if request.get('build_rig',True):
        cmd.append('--rig')
    for key,flag in [('observations','--observations'),('depth_installation','--depth-installation')]:
        if request.get(key):
            cmd.extend([flag,str(request[key])])
    if count:
        cmd.extend(['--gaussians',str(count)])
    if direct:
        cmd.extend(['--portrait',str(image)])
    if request.get('generated_input'):
        cmd.extend(['--generated-input', str(request['generated_input'])])
    tail = []
    try:
        if cancel.is_set():
            raise gpu.Cancelled('cancelled')
        if direct:
            folder.mkdir(parents=True)
        progress(.02,'preparing CPU reconstruction' if gpu.backend()=='cpu' else 'waiting for reconstruction device')
        check=gpu.backend()!='cpu' and not mock and gpu.gpu_status() is not None
        with gpu.device_session(MIN_FREE_MIB,cancel,lock_path=service.work/'mock-gpu.lock' if mock else gpu.LOCK_PATH,
                                check_memory=check) if gpu.backend() != 'cpu' else nullcontext():
            progress(.05,'fitting portrait and baking candidate materials')
            from ..runtime import python_command
            from ..process import run
            def on_line(line):
                tail.append(line)
                del tail[:-12]
            rc = run(python_command(cmd), cancel, on_line, cwd=ROOT,
                     env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS=str(threads),OMP_NUM_THREADS=str(threads)))
        if cancel.is_set():
            raise gpu.Cancelled('cancelled')
        if rc:
            raise RuntimeError('reconstruction failed: '+' | '.join(tail[-5:]))
        baseline_id = run_id
        review = None
        review_path = folder/'reconstruction'/run_id/'multiview_review.json'
        if review_path.is_file():
            review = json.loads(review_path.read_text())
            run_id = review['selected_run_id']
        if direct:
            meta = dict(id=hid,subject=request.get('subject') or 'direct portrait',
                        source='synthetic portrait inputs (see input provenance)' if request.get('generated_input') else 'user portrait + statistical face model',
                        reconstruction_run=run_id)
            (folder/'head.json').write_text(json.dumps(meta,indent=2))
            publish_direct_rig(folder)
            folder.replace(service.work/'heads'/hid)
            folder = service.work/'heads'/hid
        if cancel.is_set():
            raise gpu.Cancelled('cancelled')
        progress(1.,'candidate ready')
        base = f'/v1/heads/{hid}/reconstruction/{run_id}/'
        result = dict(id=hid,run_id=run_id,manifest_url=base+'manifest.json',glb_url=base+'rig/rig.glb' if (folder/'reconstruction'/run_id/'rig/rig.glb').is_file() else None,
                    viewer_url=f'/rig?head={hid}&reconstruction={run_id}' if (folder/'reconstruction'/run_id/'rig/rig.glb').is_file() else None)
        if review:
            result.update(multiview=review,
                          baseline_manifest_url=f'/v1/heads/{hid}/reconstruction/{baseline_id}/manifest.json',
                          baseline_viewer_url=f'/rig?head={hid}&reconstruction={baseline_id}'
                          if (folder/'reconstruction'/baseline_id/'rig/rig.glb').is_file() else None)
        if request.get('session_id'):
            from .. import portrait
            sid = request['session_id']
            with service._lock('portrait-'+sid):
                doc = portrait.load(service, sid)
                doc['reconstructions'].append(dict(result, revision=request['revision']))
                portrait._save(portrait._root(service, sid), doc)
        return result
    except BaseException:
        shutil.rmtree(folder/'reconstruction'/f'.{run_id}.partial',ignore_errors=True)
        shutil.rmtree(folder/'reconstruction'/run_id,ignore_errors=True)
        if direct:
            shutil.rmtree(folder,ignore_errors=True)
        raise
