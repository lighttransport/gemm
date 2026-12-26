"""Virtual-human eyes from the command line.

    python3 -m server.vhuman.cli eye --preset hazel --res 2048 --out tmp/vhuman/hazel [--pair] [--plate ID]
    python3 -m server.vhuman.cli sheet --out tmp/vhuman/presets.png [--size 256]
    python3 -m server.vhuman.cli render --preset blue --yaw 20 --out tmp/vhuman/blue.png
    python3 -m server.vhuman.cli plates --count 8 --seed 1 --color hazel [--style macro] [--mode refine]
    python3 -m server.vhuman.cli study --seeds 8 [--styles macro,clinical,ocularist,minimal]
    python3 -m server.vhuman.cli extract photo.png --out tmp/vhuman/extracted [--add]
    python3 -m server.vhuman.cli replate
    python3 -m server.vhuman.cli head --subject "a 30-year-old woman with short dark hair" [--quality standard]
    python3 -m server.vhuman.cli head-fit --portrait P.png --glb pixal3d.glb
    python3 -m server.vhuman.cli rig --head ID [--res 2048]      (template fit, skeleton, shapes, GLB + USD)
    python3 -m server.vhuman.cli body-motion --head ID --media pose.jpg
    python3 -m server.vhuman.cli rig-track --head ID --track T.txt --out anim.usda   (LightRig track -> UsdSkel)
    python3 -m server.vhuman.cli baseline --source analytic|qwen [--quality preview]
    python3 -m server.vhuman.cli bench

Every command prints a JSON summary on stdout. GPU commands take the backend/
device lock shared with the Pixal3D demo server. Use --backend rocm --device 0
for AMD; the installed ROCm interpreter is selected automatically for Qwen-Image.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .eye import assets, extract, iris, render, sclera
from .eye import params as P
from .service import ROOT, WORK, EyeService

DEFAULT_QWEN_PY = ROOT / "tmp/qimg21-ref-venv/bin/python"


def _params(args) -> dict:
    p = P.preset(args.preset) if getattr(args, "preset", None) else P.defaults()
    if getattr(args, "params", None):
        overrides = json.loads(Path(args.params[1:]).read_text() if args.params.startswith("@") else args.params)
        for group, values in overrides.items():
            p.setdefault(group, {}).update(values)
    if getattr(args, "seed", None) is not None and "structure" in p:
        p["structure"]["seed"] = args.seed
    return P.validate(p)


def _progress(fraction, message):
    print(f"[{fraction * 100:5.1f}%] {message}", file=sys.stderr, flush=True)


def cmd_eye(args) -> dict:
    svc = EyeService(Path(args.work))
    p = _params(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    iris_tex = svc.plate_iris(args.plate, args.res) if args.plate else None
    glb = assets.export_glb(p, out / "eye.glb", args.res, pair=args.pair, iris_tex=iris_tex)
    textures = assets.export_textures(p, out / "textures", args.res, iris_tex=iris_tex)
    live = assets.write_live(p, out / "live", min(args.res, 1024))
    (out / "params.json").write_text(json.dumps(p, indent=1))
    img = render.render(p, 512, render.Camera(yaw_deg=15, pitch_deg=-5), spp=4, iris_tex=iris_tex)
    render.save(img, out / "preview.png")
    return {"out": str(out), "glb": {k: glb[k] for k in ("bytes", "seconds", "res")}, "textures": textures["files"],
            "live": live["timings"], "seconds": round(time.perf_counter() - started, 2)}


def cmd_genia(args) -> dict:
    from .genia import job
    result = job.check(args.observations)
    if not args.check:
        raise ValueError(result["genia"]["reason"])
    return result


def cmd_sheet(args) -> dict:
    size = args.size
    names = list(P.PRESETS)
    cols = 4
    rows = (len(names) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * (size + 22)), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    started = time.perf_counter()
    for k, name in enumerate(names):
        img = render.render(P.preset(name), size, render.Camera(yaw_deg=args.yaw, pitch_deg=args.pitch), spp=4)
        x, y = (k % cols) * size, (k // cols) * (size + 22)
        sheet.paste(Image.fromarray((img[..., :3] * 255 + 0.5).astype(np.uint8)), (x, y))
        draw.text((x + 8, y + size + 5), name.replace("_", " "), fill=(220, 224, 230))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    return {"out": args.out, "presets": names, "seconds": round(time.perf_counter() - started, 2)}


def cmd_render(args) -> dict:
    p = _params(args)
    started = time.perf_counter()
    cam = render.Camera(fov_deg=args.fov, yaw_deg=args.yaw, pitch_deg=args.pitch)
    iris_tex = EyeService(Path(args.work)).plate_iris(args.plate, 1024) if args.plate else None
    img = render.render(p, args.size, cam, spp=args.spp, iris_tex=iris_tex)
    render.save(img, args.out)
    return {"out": args.out, "seconds": round(time.perf_counter() - started, 2)}


def cmd_plates(args) -> dict:
    from . import qwen
    svc = EyeService(Path(args.work))
    req = {"count": args.count, "seed": args.seed_start, "color": args.color, "style": args.style,
           "mode": args.mode, "strength": args.strength, "steps": args.steps}
    if args.mode == "refine":
        req["params"] = _params(args)
    return qwen.plates_job(svc, req, _progress, threading.Event(), python=args.qwen_python, mock=args.mock)


class _GpuSampler:
    """Peak device memory used while a block runs (nvidia-smi, 1 Hz)."""

    def __init__(self):
        from . import gpu
        self.gpu, self.peak, self._stop = gpu, 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            s = self.gpu.gpu_status()
            if s:
                self.peak = max(self.peak, s["total_mib"] - s["free_mib"])
            self._stop.wait(1.0)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def cmd_study(args) -> dict:
    """The prompt study: each style x seeds, colours cycling through the
    presets; pass rate, failure taxonomy, timings and peak GPU memory."""
    from . import gpu, qwen
    svc = EyeService(Path(args.work))
    styles = args.styles.split(",")
    colors = list(qwen.COLORS)
    out = Path(args.out or svc.work / "study" / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    rejected = out / "rejected"
    rejected.mkdir(exist_ok=True)
    results = {"styles": {}, "steps": args.steps, "seeds": args.seeds, "size": 1024}
    started = time.perf_counter()
    base = gpu.gpu_status() or {}
    with _GpuSampler() as sampler, gpu.device_session(gpu.QWEN_MIN_FREE_MIB, check_memory=not args.mock,
                                                      lock_path=(svc.work / "mock-gpu.lock") if args.mock
                                                      else gpu.LOCK_PATH):
        backend = qwen.make_backend(args.qwen_python, args.mock)
        try:
            for style in styles:
                recs = {"kept": [], "rejected": []}
                for k in range(args.seeds):
                    color = colors[(k + styles.index(style) * 3) % len(colors)]
                    r = qwen.generate_plates(backend, svc.plates, rejected, count=1, seed=args.seed_start + k,
                                             color=color, style=style, steps=args.steps,
                                             progress=lambda f, m, s=style: _progress(f, f"{s}: {m}"))
                    recs["kept"] += r["kept"]
                    recs["rejected"] += r["rejected"]
                fails: dict[str, int] = {}
                for rec in recs["rejected"]:
                    for f in (rec.get("quality", {}).get("failures") or [rec.get("error", "error")]):
                        fails[f] = fails.get(f, 0) + 1
                times = [r["generate_seconds"] for r in recs["kept"] + recs["rejected"]]
                results["styles"][style] = {
                    "pass_rate": round(len(recs["kept"]) / args.seeds, 3), "kept": [r["id"] for r in recs["kept"]],
                    "failures": fails, "median_generate_s": round(float(np.median(times)), 2) if times else None,
                    "median_effective_resolution": int(np.median([r["quality"]["effective_resolution"]
                                                                  for r in recs["kept"]])) if recs["kept"] else None}
        finally:
            backend.close()
    results["peak_gpu_mib"] = sampler.peak
    results["gpu_used_before_mib"] = (base.get("total_mib", 0) - base.get("free_mib", 0)) if base else None
    results["seconds"] = round(time.perf_counter() - started, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    return {"out": str(out), **results}


def cmd_extract(args) -> dict:
    plate = extract.extract(args.image)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((plate.masks * 255 + 0.5).astype(np.uint8)).save(out / "iris_masks.png")
    Image.fromarray((plate.photo * 255 + 0.5).astype(np.uint8)).save(out / "iris_photo.png")
    result = {"out": str(out), "quality": plate.quality, "colors": plate.colors,
              "limbus": plate.limbus.as_list(), "pupil": plate.pupil.as_list()}
    if args.add:
        from . import qwen
        svc = EyeService(Path(args.work))
        rec = qwen.save_plate(svc.plates, plate, Path(args.image), {"mode": "photo", "source": str(args.image)})
        result["plate_id"] = rec["id"]
    return result


def _skin_params(args):
    from .head import skin
    raw = args.skin
    return skin.validate(json.loads(Path(raw[1:]).read_text() if raw.startswith("@") else raw)) if raw else skin.validate()


def cmd_head(args) -> dict:
    from .head import pipeline
    svc = EyeService(Path(args.work))
    req = {"subject": args.subject, "seed": args.seed_start, "quality": args.quality, "fov": args.fov,
           "steps": args.steps, "iris_source": args.iris_source, "skin": _skin_params(args), "qwen_preset": args.qwen_preset}
    return pipeline.head_job(svc, req, _progress, threading.Event(), python=args.qwen_python, mock=args.mock)


def cmd_synthetic(args) -> dict:
    """An image-free identity: sampled GNM modes, procedural skin, rendered portrait, fitted head record."""
    from .reconstruction import synthetic
    kw = dict(strength=args.strength, tone=(args.tone_u, args.tone_v), iris=args.iris, fov_deg=args.fov)
    if args.inputs_only:
        return synthetic.head_inputs(args.inputs_only, args.seed, **kw)
    return synthetic.create_head(args.work, args.seed, subject=args.subject, **kw)


def cmd_head_fit(args) -> dict:
    """Fit eyes to an existing portrait + Pixal3D GLB, as a head record."""
    import shutil
    import uuid
    from .head import fit, iris_match, landmarks
    from . import qwen
    skin_params = _skin_params(args)
    started = time.perf_counter()
    svc = EyeService(Path(args.work))
    folder = svc.work / "heads" / uuid.uuid4().hex[:12]
    folder.mkdir(parents=True)
    shutil.copy(args.portrait, folder / "portrait.png")
    shutil.copy(args.glb, folder / "pixal3d.glb")
    plates, iris_info = iris_match.prepare(svc, landmarks.find_eyes(folder / "portrait.png"),
        head_id=folder.name, seed=args.seed_start, source=args.iris_source, progress=_progress,
        cancel=threading.Event(), python=args.qwen_python, mock=args.mock, preset=args.qwen_preset)
    rec = fit.fit_head(folder / "portrait.png", folder / "pixal3d.glb", folder, fov_deg=args.fov,
                       plates=plates, plate_loader=svc.plate_iris, res=1024, iris_info=iris_info, skin_params=skin_params)
    head = {"id": folder.name, "subject": args.subject, "quality": "imported", "fov": args.fov,
            "created": time.time(), "fit": {k: rec[k] for k in ("fit", "plate", "eyes", "seconds")},
            "export": rec["export"], "iris": rec["iris"], "skin": rec["skin"], "seconds": round(time.perf_counter() - started, 2)}
    if rec["iris"]["source"] == "portrait":
        head["license"] = qwen.LICENSE
    (folder / "head.json").write_text(json.dumps(head, indent=1, default=float))
    return {"id": folder.name, "fit": rec["fit"], "plate": rec["plate"], "iris": rec["iris"], "skin": rec["skin"], "seconds": head["seconds"]}


def cmd_replate(args) -> dict:
    from . import qwen
    return qwen.replate(EyeService(Path(args.work)).plates)


def cmd_baseline(args) -> dict:
    from . import baseline
    svc = EyeService(Path(args.work))
    req = {"source": args.source, "quality": args.quality, "color": args.color, "seed": args.seed_start,
           "params": _params(args)}
    return baseline.baseline_job(svc, req, _progress, threading.Event(), mock=args.mock, python=args.qwen_python)



def cmd_rig(args) -> dict:
    """The rig job without the server: a subprocess in the rig interpreter."""
    from .rig import job as rig_job
    svc = EyeService(Path(args.work))
    return rig_job.rig_job(svc, {"head_id": args.head, "res": args.res, "iters": args.iters,
                                 "face_model": args.face_model, "reconstruction_run": args.reconstruction_run}, _progress,
                           threading.Event(), python=args.rig_python)


def cmd_reconstruction(args):
    from .reconstruction.job import reconstruction_job
    req = dict(head_id=getattr(args, 'head', None), portrait=getattr(args, 'portrait', None),
               face_model=args.face_model, observations=args.observations, profile=args.profile,
               gaussians=args.gaussians, depth_installation=args.depth_installation,
               res=args.res, texture_res=args.texture_res, iterations=args.iterations,threads=args.threads, build_rig=not args.no_rig, roughness=args.roughness, f0=args.f0,
               detail_um=args.detail_um,spatial_materials=args.spatial_materials,auto_exclusions=args.auto_exclusions,
               occlusion_mode=args.occlusion_mode)
    return reconstruction_job(EyeService(Path(args.work)), req, _progress, threading.Event(),
                              python=args.rig_python, direct=getattr(args, 'portrait', None) is not None)


def cmd_rig_render(args):
    from .reconstruction.offline_render import render
    return render(args.candidate, args.out, device=args.render_device, preset=args.preset,
                  accessories=args.accessories, detail_preset=args.detail_preset,
                  gpu_index=args.device, motion=args.motion, frame=args.frame, appearance=args.appearance,
                  lighting=args.lighting,yaw=args.yaw,exposure=args.exposure,sss_weight=args.sss_weight,
                  camera=args.camera,pitch=args.pitch,hdri=args.hdri,samples=args.samples,resolution=args.resolution,
                  quality=args.quality,ablate=tuple(args.ablate or ()),noisy=args.noisy,eyes=args.eyes,
                  **({'blender':args.blender} if args.blender else {}))


def cmd_gnm_refine_fit(args):
    import subprocess
    from . import gpu
    from .runtime import python_command
    if not args.rig_python:raise ValueError('a configured CPU fitting interpreter is required')
    command=[args.rig_python,'-m','server.vhuman.reconstruction.refine_fit',args.candidate,
             '--out',args.out,'--iterations',str(args.iterations),'--modes',str(args.modes),
             '--identity-modes',str(args.identity_modes),'--surface-mm',str(args.surface_mm),'--threads',str(args.threads),
             '--device','cpu' if gpu.backend()=='cpu' else f'cuda:{args.device}']
    if args.target_px is not None:command.extend(['--target-px',str(args.target_px)])
    result=subprocess.run(python_command(command),check=True)
    report=json.loads((Path(args.out)/'fit_refinement.json').read_text())
    return dict(report,out=args.out,returncode=result.returncode)


def cmd_mobile_export(args):
    from .mobile.export import export
    result=export(args.candidate,args.out,scene=args.scene,profile=args.profile)
    return dict(out=args.out,triangles=result['triangles'],validation=result['validation'])


def cmd_portrait_create(args):
    import subprocess
    from .runtime import python_command
    command=[args.rig_python,'-m','server.vhuman.reconstruction.create',
        '--portrait',args.portrait,'--out',args.out,'--backend',args.video_backend,
        '--preset',args.preset,'--texture-res',str(args.texture_res),'--accessories',args.accessories,
        '--detail-preset',args.detail_preset,'--render-preset',args.render_preset]
    for name in ('candidate','expression_catalog','motion_root','appearance_root'):
        if getattr(args,name):command.extend(['--'+name.replace('_','-'),str(getattr(args,name))])
    if args.generate_probes:command.append('--generate-probes')
    subprocess.run(python_command(command),check=True,stdout=sys.stderr)
    return json.loads((Path(args.out)/'creation.json').read_text())


def cmd_body(args) -> dict:
    from .body import job as body_job
    svc = EyeService(Path(args.work))
    return body_job.body_job(svc, {"head_id": args.head, "outfit": args.outfit, "seed": args.seed,
                              "quality": args.quality, "steps": args.steps,
                              "qwen_preset": args.qwen_preset, "body_model": args.body_model,
                              "posture": args.posture, "body_height": args.body_height, "fit_outline": args.fit_outline, "metahuman": args.metahuman, "hair": args.hair,
                              "coat_back": args.coat_back, "clothes_sheet": args.clothes_sheet,
                              "collar_band": args.collar_band,
                              "garments": [x.strip() for x in args.garments.split(",") if x.strip()]},
                             _progress, threading.Event(), python=args.qwen_python,
                             rig_python=args.rig_python, model_dir=args.sam3d_body_model,
                             sam3_model=args.sam3_model, clip_bpe=args.clip_bpe, mock=args.mock,
                             body_image=args.body_image, shape_images=args.shape_image)


def cmd_body_metahuman(args) -> dict:
    from .body import metahuman_rig
    folder = EyeService(Path(args.work)).head_file(args.head, "head.json").parent / "body"
    return metahuman_rig.convert_folder(folder, bake_face=not args.bones_only_face) | {
        "glb": str(folder / "avatar_metahuman.glb"), "map": str(folder / "metahuman_map.json")}


def cmd_body_motion(args) -> dict:
    import mimetypes
    from .body import motion
    svc = EyeService(Path(args.work))
    request = {"head_id": args.head, "backend": args.backend, "fixed_camera": args.fixed_camera}
    if args.backend == "terra":
        terrain = args.terrain
        if terrain not in ("auto", "flat"):
            terrain = json.loads(Path(terrain).read_text())
        request.update(terrain=terrain, seed=args.seed, policy_actions=args.policy_actions)
    if args.reference_motion:
        request["reference_motion"] = args.reference_motion
    else:
        media = Path(args.media)
        ctype = mimetypes.guess_type(media.name)[0]
        if not ctype:
            raise ValueError("cannot determine image/video type from file extension")
        with media.open("rb") as stream:
            item = motion.upload(svc, stream, media.stat().st_size, ctype)
        request["upload_id"] = item["id"]
    return motion.fit(svc, request,
                      _progress, threading.Event(), model_dir=args.sam3d_body_model,
                      rig_python=args.rig_python or motion.body_job.DEFAULT_RIG_PYTHON, mock=args.mock,
                      musclemimic_python=args.musclemimic_python, musclemimic_assets=args.musclemimic_assets,
                      musclemimic_device=args.musclemimic_device, terra_python=args.terra_python,
                      terra_assets=args.terra_assets, terra_device=args.terra_device)


def cmd_rig_track(args) -> dict:
    """Evaluate a LightRig face track on a built rig -> a UsdSkel animation layer."""
    from .rig import rigdef, usd
    svc = EyeService(Path(args.work))
    rig_json = svc.rig_file(args.head, "rig.json")
    rig = rigdef.Rig(json.loads(rig_json.read_text()), folder=rig_json.parent)
    times, frames = rigdef.read_track(args.track)
    return usd.write_track(rig, times, frames, Path(args.out), fps=args.fps,
                           rig_layer=str(rig_json.parent / "rig.usda"))


def cmd_rig_speech(args) -> dict:
    from .rig import emotion, speech
    svc = EyeService(Path(args.work))
    emotions = json.loads(Path(args.emotions[1:]).read_text() if args.emotions.startswith("@") else args.emotions)
    req = {"head_id": args.head, "text": args.text, "wav": args.wav, "source_take": args.source_take,
           "speaker": args.speaker, "instruct": args.instruct, "kana": args.kana, "language": args.language,
           "transcript": args.transcript, "seed": args.seed,
           "ref_wav": args.ref_wav, "ref_text": args.ref_text, "xvec_only": args.xvec_only,
           "emotion_keyframes": emotions, "auto_emotion": args.auto_emotion, "speech_strength": args.speech_strength,
           "emotion_strength": args.emotion_strength, "secondary_strength": args.secondary_strength,
           "motion_model":args.motion_model,"threads":args.threads,"inverse_workers":args.inverse_workers,
           "inverse_iterations":args.inverse_iterations,"sensitivity_reuse_frames":args.sensitivity_reuse_frames,
           "sensitivity_probe_substeps":args.sensitivity_probe_substeps,"state_precision":args.state_precision,"mechanics_solver":args.mechanics_solver}
    return speech.speech_job(svc, req, _progress, threading.Event(), model=args.tts_model or speech.DEFAULT_MODEL,
                             aligner=args.aligner or speech.DEFAULT_ALIGNER, backend=args.backend, allow_wav=True,
                             emotion_runner=args.emotion_runner or emotion.DEFAULT_RUNNER,
                             emotion_model=args.emotion_model or emotion.DEFAULT_MODEL,python=args.rig_python)


def cmd_rig_soft_tissue(args) -> dict:
    from .rig import soft_tissue
    svc = EyeService(Path(args.work))
    return soft_tissue.soft_tissue_job(svc, {"head_id": args.head, "take_id": args.take,"mode":args.mode,
                                      "threads":args.threads,"inverse_workers":args.inverse_workers,
                                      "inverse_iterations":args.inverse_iterations,
                                      "sensitivity_reuse_frames":args.sensitivity_reuse_frames,
                                      "sensitivity_probe_substeps":args.sensitivity_probe_substeps,"state_precision":args.state_precision,"mechanics_solver":args.mechanics_solver},
                                      _progress, threading.Event(), python=args.rig_python,
                                      runner=Path(args.lightgeom_runner) if args.lightgeom_runner else soft_tissue.DEFAULT_RUNNER)


def cmd_rig_fit_anatomy(args) -> dict:
    from .rig import anatomy
    return anatomy.anatomy_job(EyeService(Path(args.work)),
        dict(head_id=args.head,take_ids=args.captures,threads=args.threads,fit_sockets=args.fit_sockets,fit_mouth=args.fit_mouth,fit_dentition=args.fit_dentition,fit_tongue=args.fit_tongue,fit_tongue_root=args.fit_tongue_root,sliding_skin=args.sliding_skin,tangent_fibers=args.tangent_fibers,harmonic_tongue_fibers=args.harmonic_tongue_fibers,extrinsic_tongue_cables=args.extrinsic_tongue_cables,mouth_fairing=args.mouth_fairing,mesh_timeout=args.mesh_timeout),_progress,threading.Event(),python=args.rig_python)


def cmd_rig_train_deformer(args) -> dict:
    from .rig import soft_deformer
    svc = EyeService(Path(args.work))
    return soft_deformer.train_job(svc, {"head_id": args.head, "take_ids": args.takes or None},
                                   _progress, threading.Event(), python=args.rig_python)


def cmd_rig_fit_video(args) -> dict:
    import mimetypes
    from .rig import video_fit
    svc = EyeService(Path(args.work))
    media = Path(args.video)
    ctype = mimetypes.guess_type(media.name)[0]
    if ctype not in video_fit.VIDEO_TYPES:
        raise ValueError("video must be MP4, WebM or MOV")
    with media.open("rb") as stream:
        item = video_fit.upload(svc, stream, media.stat().st_size, ctype)
    return video_fit.fit_job(svc, {"head_id": args.head, "upload_id": item["id"],"iterations":args.iterations,"threads":args.threads},
                             _progress, threading.Event(), python=args.rig_python,
                             model=Path(args.model) if args.model else video_fit.MODEL)


def cmd_bench(args) -> dict:
    """Timing targets (cold caches): procedural textures and renders."""
    out = {}
    for res in (1024, 2048):
        p = P.preset("hazel")
        p["structure"]["seed"] = int(time.time()) % 100000      # cold structure cache
        t = time.perf_counter(); it = iris.build(p, res); t_iris = time.perf_counter() - t
        t = time.perf_counter(); sclera.build(p, res); t_sclera = time.perf_counter() - t
        t = time.perf_counter(); iris.bake_color(it, p); t_bake = time.perf_counter() - t
        p["structure"]["seed"] += 1
        t = time.perf_counter(); assets.live_textures(p, res); t_set = time.perf_counter() - t
        svc = EyeService(Path(args.work) / "bench")
        p["structure"]["seed"] += 1
        t = time.perf_counter(); svc.textures(p, res); t_endpoint = time.perf_counter() - t
        out[str(res)] = {"iris_structure_s": round(t_iris, 3), "sclera_s": round(t_sclera, 3),
                         "texture_set_s": round(t_set, 3), "textures_endpoint_s": round(t_endpoint, 3),
                         "iris_bake_s": round(t_bake, 3)}
    t = time.perf_counter(); render.render(P.preset("hazel"), 512, spp=4); out["render_512_spp4_s"] = round(time.perf_counter() - t, 3)
    img, _, _ = extract.synthetic_eye(P.preset("blue"), 1024, 3)
    t = time.perf_counter(); extract.extract(img); out["extract_1024_s"] = round(time.perf_counter() - t, 3)
    return out


def cmd_video(args) -> dict:
    from . import video
    return video.video_job(EyeService(Path(args.work)),
        {"head_id": args.head, "expression": args.expression, "prompt": args.prompt,
         "preset": args.preset, "seed": args.seed, **({"frames": args.frames} if args.frames is not None else {})},
        _progress, threading.Event(), model=args.model, runner=args.runner,
        mock=args.mock, allow_experimental=args.allow_experimental, backend=args.video_backend)


def main(argv=None) -> int:
    from .body import job as body_job
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from . import runtime
    runtime.add_arguments(ap)
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--qwen-python", default=None)
    ap.add_argument("--mock", action="store_true", help="mock Qwen and Pixal3D (no GPU)")
    default_rig = ROOT / "tmp/vhuman-rig-venv/bin/python"
    ap.add_argument("--rig-python", default=None)
    ap.add_argument("--sam3d-body-model", default=None)
    from .body.musclemimic import add_arguments as musclemimic_arguments
    musclemimic_arguments(ap)
    from .body.terra import add_arguments as terra_arguments
    terra_arguments(ap)
    ap.add_argument("--sam3-model", default=None,
                    help="optional SAM 3 garment segmentation checkpoint")
    ap.add_argument("--clip-bpe", default=None,
                    help="directory containing garment tokenizer vocab.json and merges.txt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("genia", help="validate prepared observations and inspect native GenIA readiness")
    sp.add_argument("--observations", required=True, help="prepared scene.json, RGB/masks/Z-depth and cameras")
    sp.add_argument("--check", action="store_true", help="validate without attempting reconstruction")
    sp.set_defaults(fn=cmd_genia)

    def with_params(sp):
        sp.add_argument("--preset", choices=list(P.PRESETS))
        sp.add_argument("--params", help='JSON overrides, e.g. {"pupil": {"dilation": 1.1}}, or @file.json')
        sp.add_argument("--seed", type=int, help="structure seed")
        return sp

    sp = with_params(sub.add_parser("eye", help="textures, GLB, texture set and a preview"))
    sp.add_argument("--res", type=int, choices=(512, 1024, 2048), default=2048)
    sp.add_argument("--out", required=True)
    sp.add_argument("--pair", action="store_true")
    sp.add_argument("--plate", help="an iris plate id as the detail source")
    sp.set_defaults(fn=cmd_eye)
    sp = sub.add_parser("sheet", help="contact sheet of the presets")
    sp.add_argument("--out", required=True)
    sp.add_argument("--size", type=int, default=256)
    sp.add_argument("--yaw", type=float, default=0.0)
    sp.add_argument("--pitch", type=float, default=0.0)
    sp.set_defaults(fn=cmd_sheet)
    sp = with_params(sub.add_parser("render", help="CPU render"))
    sp.add_argument("--out", required=True)
    sp.add_argument("--size", type=int, default=512)
    sp.add_argument("--spp", type=int, default=4)
    sp.add_argument("--yaw", type=float, default=0.0)
    sp.add_argument("--pitch", type=float, default=0.0)
    sp.add_argument("--fov", type=float, default=0.0)
    sp.add_argument("--plate")
    sp.set_defaults(fn=cmd_render)
    sp = with_params(sub.add_parser("plates", help="Qwen iris plates into the library"))
    sp.add_argument("--count", type=int, default=4)
    sp.add_argument("--seed-start", type=int, default=1)
    sp.add_argument("--color", default="hazel")
    sp.add_argument("--style", default="macro")
    sp.add_argument("--mode", choices=("text", "refine"), default="text")
    sp.add_argument("--strength", type=float, default=0.5)
    sp.add_argument("--steps", type=int, default=20)
    sp.set_defaults(fn=cmd_plates)
    sp = sub.add_parser("study", help="prompt study for iris plates")
    sp.add_argument("--styles", default="macro,clinical,ocularist,minimal")
    sp.add_argument("--seeds", type=int, default=8)
    sp.add_argument("--seed-start", type=int, default=100)
    sp.add_argument("--steps", type=int, default=20)
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_study)
    sp = sub.add_parser("extract", help="normalise an iris photo into a plate")
    sp.add_argument("image")
    sp.add_argument("--out", required=True)
    sp.add_argument("--add", action="store_true", help="also add it to the plate library")
    sp.set_defaults(fn=cmd_extract)
    sp = with_params(sub.add_parser("baseline", help="Pixal3D baseline"))
    sp.add_argument("--source", choices=("analytic", "qwen"), default="analytic")
    sp.add_argument("--quality", choices=("preview", "standard", "high"), default="preview")
    sp.add_argument("--color", default="hazel")
    sp.add_argument("--seed-start", type=int, default=7)
    sp.set_defaults(fn=cmd_baseline)
    sp = sub.add_parser("head", help="text -> Qwen portrait -> Pixal3D head -> fitted eyes (GPU)")
    sp.add_argument("--subject", required=True)
    sp.add_argument("--seed-start", type=int, default=11)
    sp.add_argument("--quality", choices=("preview", "standard", "high"), default="standard")
    sp.add_argument("--fov", type=float, default=20.0)
    sp.add_argument("--steps", type=int, default=24)
    sp.add_argument("--iris-source", choices=("portrait", "library"), default="portrait")
    sp.add_argument("--qwen-preset", choices=("fast12", "low8"), default="fast12")
    sp.add_argument("--skin", help="Skin controls as JSON or @file.json")
    sp.set_defaults(fn=cmd_head)
    sp = sub.add_parser("synthetic", help="an image-free synthetic identity (GNM modes) as a fitted head record")
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--strength", type=float, default=1.0, help="identity variation (0 = the template, up to 2)")
    sp.add_argument("--tone-u", type=float, default=0.5, help="skin undertone 0 cool .. 1 warm")
    sp.add_argument("--tone-v", type=float, default=0.35, help="skin pigmentation 0 light .. 1 dark")
    sp.add_argument("--iris", default="brown", choices=sorted(__import__("server.vhuman.reconstruction.synthetic", fromlist=["IRIS_COLORS"]).IRIS_COLORS))
    sp.add_argument("--fov", type=float, default=20.0)
    sp.add_argument("--subject", default=None)
    sp.add_argument("--inputs-only", help="only write pixal3d.glb + portrait.png here (no head fit)")
    sp.set_defaults(fn=cmd_synthetic)
    sp = sub.add_parser("head-fit", help="fit eyes to an existing portrait + Pixal3D GLB")
    sp.add_argument("--portrait", required=True)
    sp.add_argument("--glb", required=True)
    sp.add_argument("--fov", type=float, default=20.0)
    sp.add_argument("--subject", default="imported")
    sp.add_argument("--iris-source", choices=("portrait", "library"), default="library")
    sp.add_argument("--seed-start", type=int, default=11)
    sp.add_argument("--qwen-preset", choices=("fast12", "low8"), default="fast12")
    sp.add_argument("--skin", help="Skin controls as JSON or @file.json")
    sp.set_defaults(fn=cmd_head_fit)
    sp = sub.add_parser("rig", help="facial rig of a fitted head (needs --rig-python: numpy, scipy, torch)")
    sp.add_argument("--head", required=True)
    sp.add_argument("--res", type=int, choices=(1024, 2048, 4096), default=2048)
    sp.add_argument("--iters", type=int, default=600)
    sp.add_argument("--face-model", choices=("gnm_v3", "ict_facekit_light", "procedural"),
                    help="face topology; existing rigs retain their saved model if omitted")
    sp.add_argument("--reconstruction-run", help="build an isolated reconstruction candidate rig")
    sp.set_defaults(fn=cmd_rig)
    for name in ("rig-refine-portrait", "portrait-reconstruct"):
        sp = sub.add_parser(name, help="fit an isolated image-guided facial candidate")
        sp.add_argument("--head" if name == "rig-refine-portrait" else "--portrait", required=True)
        sp.add_argument("--face-model", choices=("gnm_v3", "ict_facekit_light"), default="gnm_v3")
        sp.add_argument("--observations", help="manual face_observations.v1 JSON")
        sp.add_argument("--profile", choices=("geometry", "material", "full"), default="full")
        sp.add_argument("--res", type=int, choices=(256, 512, 1024), default=512)
        sp.add_argument('--texture-res',type=int,choices=(256,512,1024,2048),help='separate skin atlas resolution')
        sp.add_argument("--iterations", type=int, default=400)
        sp.add_argument("--threads",type=int,default=16)
        sp.add_argument("--gaussians", type=int, choices=(0, 2000, 8000, 20000), default=0)
        sp.add_argument("--depth-installation")
        sp.add_argument("--roughness", type=float, default=.55, help="artist prior, .08..1")
        sp.add_argument("--f0", type=float, default=.028, help="dielectric reflectance prior, .005...04")
        sp.add_argument("--detail-um",type=float,default=0.,help="optional authored normal detail, 0..30 micrometres")
        sp.add_argument("--spatial-materials",action="store_true",help="regional fit only with calibrated multi-light observations")
        sp.add_argument("--auto-exclusions",action="store_true",help="photo/model-derived occlusion heuristic for texture baking")
        sp.add_argument("--occlusion-mode",choices=('auto','manual'),default='auto',help='parsing masks before geometry fitting; manual masks take precedence')
        sp.add_argument("--no-rig", action="store_true")
        sp.set_defaults(fn=cmd_reconstruction)
    sp = sub.add_parser('portrait-create',help='one-portrait head/bust with native I2V, anatomy and offline HIP render')
    sp.add_argument('--portrait',required=True);sp.add_argument('--out',required=True)
    sp.add_argument('--candidate');sp.add_argument('--expression-catalog');sp.add_argument('--motion-root');sp.add_argument('--appearance-root')
    sp.add_argument('--video-backend',choices=('wan','h3','h3-fl2va','hv15-rocm'),default='h3-fl2va')
    sp.add_argument('--preset',default='fast5')
    sp.add_argument('--texture-res',type=int,choices=(256,512,1024,2048),default=1024)
    sp.add_argument('--accessories',choices=('keep','omit'),default='keep')
    sp.add_argument('--detail-preset',choices=('source','mature'),default='mature')
    sp.add_argument('--render-preset',choices=('draft','final'),default='final')
    sp.add_argument('--generate-probes',action='store_true')
    sp.set_defaults(fn=cmd_portrait_create)
    sp = sub.add_parser('mobile-export',help='export complete native GNM anatomy for the iPhone reference player')
    sp.add_argument('--candidate',required=True)
    sp.add_argument('--scene',required=True,help='prepared offline scene for the same candidate')
    sp.add_argument('--out',required=True)
    sp.add_argument('--profile',choices=['iphone12'],default='iphone12')
    sp.set_defaults(fn=cmd_mobile_export)
    sp = sub.add_parser('gnm-refine-fit', help='refine native portrait expression with held-out and topology gates')
    sp.add_argument('--candidate',required=True)
    sp.add_argument('--out',required=True)
    sp.add_argument('--iterations',type=int,default=400)
    sp.add_argument('--threads',type=int,default=16)
    sp.add_argument('--modes',type=int,default=64)
    sp.add_argument('--identity-modes',type=int,default=0,help='native identity modes: up to 64; up to 170 with independent calibrated CPU multiview observations')
    sp.add_argument('--surface-mm',type=float,default=0.,help='optional smooth portrait correction bound, up to 5 mm')
    sp.add_argument('--target-px',type=float,help='require held-out mean error below this pixel threshold')
    sp.set_defaults(fn=cmd_gnm_refine_fit)
    sp = sub.add_parser('rig-render', help='render complete GNM anatomy with Cycles HIP')
    sp.add_argument('--candidate', required=True, help='completed reconstruction run directory')
    sp.add_argument('--out', required=True, help='empty artifact directory')
    sp.add_argument('--render-device', choices=('hip','cpu'), default='hip')
    sp.add_argument('--preset', choices=('draft','final','hero','crop'), default='draft')
    sp.add_argument('--samples',type=int);sp.add_argument('--resolution',type=int)
    sp.add_argument('--camera',default='portrait',help='render_cameras preset (front, yaw_p40, ear_left, eye_right, mouth, ...)')
    sp.add_argument('--pitch',type=float,default=0.)
    sp.add_argument('--hdri',help='environment EXR for --lighting hdri')
    sp.add_argument('--quality',choices=('baseline','full'),default='baseline');sp.add_argument('--ablate',nargs='*')
    sp.add_argument('--no-noisy',dest='noisy',action='store_false')
    sp.add_argument('--eyes',help='eye_personalize output directory')
    sp.add_argument('--accessories', choices=('keep','omit'), default='keep')
    sp.add_argument('--detail-preset', choices=('source','mature'), default='mature')
    sp.add_argument('--motion',help='native GNM motion directory')
    sp.add_argument('--frame',type=int,default=1)
    sp.add_argument('--appearance',help='gated I2V appearance directory')
    sp.add_argument('--lighting',choices=('studio','left','right','rim','hdri'),default='studio')
    sp.add_argument('--yaw',type=float,default=0)
    sp.add_argument('--exposure',type=float,default=-1.5,help='display exposure in EV')
    sp.add_argument('--sss-weight',type=float,default=.08,help='authored subsurface weight')
    sp.add_argument('--blender',help='Blender executable (default: $VHUMAN_BLENDER or ~/local/blender-5.2.2-linux-x64/blender)')
    sp.set_defaults(fn=cmd_rig_render)
    sp = sub.add_parser("body", help="Qwen full-body image or --body-image photo -> SAM 3D Body -> Pixal3D -> combined avatar")
    sp.add_argument("--head", required=True, help="existing head with a facial rig")
    sp.add_argument("--body-image", help="existing head-to-toe photo to use instead of generating one with Qwen; "
                                         "a transparent background is kept, otherwise the largest person is cut out "
                                         "(--outfit, --seed, --steps and --qwen-preset are then unused)")
    sp.add_argument("--shape-image", action="append", default=[],
                    help="another head-to-toe photo of the person in --body-image; repeat for more. They are used for "
                         "the body shape only")
    sp.add_argument("--outfit", default="plain fitted shirt, trousers and shoes")
    sp.add_argument("--seed", type=int, default=11)
    sp.add_argument("--quality", choices=("preview", "standard", "high"), default="standard")
    sp.add_argument("--steps", type=int, default=24)
    sp.add_argument("--qwen-preset", choices=("auto", "fast12", "low8"), default="auto",
                    help="select Qwen memory preset automatically from free GPU memory")
    sp.add_argument("--garments", default="shirt,pants,shoes", help="comma-separated SAM 3 garment prompts")
    sp.add_argument("--body-model", choices=("mhr", "soma", "gnm"), default="mhr",
                    help="body model: mhr (default), soma (SOMA-X; needs $VHUMAN_SOMA_PYTHON with py-soma-x) "
                         "or gnm (GNM Body; needs $VHUMAN_GNM_PYTHON with torch)")
    sp.add_argument("--coat-back", choices=("plain", "auto"), default="plain",
                    help="plain: plain cloth on the back of coats and jackets (default); auto: keep the back Pixal3D "
                         "made when it passes the checks")
    sp.add_argument("--clothes-sheet", action="store_true",
                    help="lay photographed clothes that are in no garment mask (shirt, apron) on the body as a thin "
                         "sheet; off by default, it can look flat in Unreal")
    sp.add_argument("--collar-band", action="store_true",
                    help="replace the modelled collar of coats with a plain band; off by default, it reads as a loose ring")
    sp.add_argument("--hair", choices=("auto", "shell", "none"), default="auto",
                    help="scalp hair, for short hair (--body-model gnm only). auto: strands over a shell on the head; "
                         "shell: only the solid shell")
    sp.add_argument("--body-height", type=float,
                    help="the person's standing height in metres (1.2-2.3); scales the body, because one picture "
                         "does not show how tall somebody is")
    sp.add_argument("--fit-outline", action="store_true",
                    help="move the body onto the outline of the picture (--body-model gnm only). For tight clothes or "
                         "bare skin only: loose clothes and coats would make the body larger")
    sp.add_argument("--posture", choices=("auto", "upright", "estimated"),
                    help="auto: remove SAM 3D Body's forward stoop from standing people (default for gnm); "
                         "upright: always; estimated: keep SAM 3D Body's pose (default for mhr and soma)")
    sp.add_argument("--metahuman", action="store_true",
                    help="also write avatar_metahuman.glb with MetaHuman bones (needs --body-model gnm)")
    sp.set_defaults(fn=cmd_body)
    sp = sub.add_parser("body-metahuman", help="convert a finished gnm body avatar to MetaHuman bones for Unreal; no GPU needed")
    sp.add_argument("--head", required=True, help="head with a body avatar built with --body-model gnm")
    sp.add_argument("--bones-only-face", action="store_true",
                    help="leave jaw, eye and tongue motion out of the morph targets, to drive the FACIAL_* bones instead")
    sp.set_defaults(fn=cmd_body_metahuman)
    sp = sub.add_parser("body-motion", help="fit uploaded image/video pose to an existing MHR avatar")
    sp.add_argument("--head", required=True, help="head with an assembled body avatar")
    source = sp.add_mutually_exclusive_group(required=True)
    source.add_argument("--media", help="PNG/JPEG/WebP image or MP4/WebM/MOV video")
    source.add_argument("--reference-motion", help="registered reference ID for the selected motion backend")
    sp.add_argument("--backend", choices=("sam3d", "musclemimic", "terra"), default="sam3d")
    sp.add_argument("--fixed-camera", action="store_true", help="confirm one visible person, fixed camera and flat floor")
    sp.add_argument("--terrain", default="auto", help="Terra: auto, flat, or a canonical TerrainSpec JSON file")
    sp.add_argument("--policy-actions", choices=("sampled", "mean"), default="sampled")
    sp.add_argument("--seed", type=int, default=0, help="Terra policy sampling seed")
    sp.set_defaults(fn=cmd_body_motion)
    sp = sub.add_parser("rig-track", help="LightRig face track (timestamp + 52 controls per line) -> USD animation")
    sp.add_argument("--head", required=True)
    sp.add_argument("--track", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--fps", type=float, default=30.0)
    sp.set_defaults(fn=cmd_rig_track)
    sp = sub.add_parser("rig-speech", help="Japanese or English text or WAV -> synchronized facial take")
    sp.add_argument("--head", required=True)
    source = sp.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--wav")
    source.add_argument("--source-take", help="reuse a completed take's audio and alignment")
    sp.add_argument("--language", choices=("ja", "en"), default="ja", help="ja: Qwen3-TTS Japanese + ja_align; en: English + en_align")
    sp.add_argument("--speaker", default=None, help="Qwen3-TTS speaker (default Ono_Anna for ja, Ryan for en)")
    sp.add_argument("--instruct", default="")
    sp.add_argument("--kana")
    sp.add_argument("--transcript", help="reference text to store with a WAV take")
    sp.add_argument("--seed", type=int, help="TTS/motion seed (default 7; a rebuild reuses its source seed)")
    sp.add_argument("--ref-wav")
    sp.add_argument("--ref-text")
    sp.add_argument("--xvec-only", action="store_true")
    sp.add_argument("--tts-model")
    sp.add_argument("--aligner")
    sp.add_argument("--backend", choices=("auto", "cpu", "cuda", "rocm"), default="auto")
    sp.add_argument("--motion-model",choices=("rig","biomechanics"),default="rig")
    sp.add_argument("--threads",type=int,default=4)
    sp.add_argument("--inverse-workers",type=int,default=1,
                    help="independent CPU muscle trials for biomechanics (1..threads)")
    sp.add_argument("--inverse-iterations",type=int,default=2,
                    help="bounded muscle fitting iterations for biomechanics (0..20)")
    sp.add_argument("--sensitivity-reuse-frames",type=int,default=0,
                    help="subsequent frames allowed to reuse muscle sensitivities, with native trial validation (0..60)")
    sp.add_argument("--sensitivity-probe-substeps",type=int,default=0,
                    help="short native muscle probes, calibrated against a full-duration trial (0=full interval; 1..48)")
    sp.add_argument("--state-precision",choices=("auto","float32","float64"),default="auto",
                    help="native state transport precision for full biomechanics")
    sp.add_argument("--mechanics-solver",choices=("partitioned","coupled","block"),default="partitioned",
                    help="experimental CPU coupled mechanics; block solves jaw attachments simultaneously")
    sp.add_argument("--speech-strength", type=float, default=1.0)
    sp.add_argument("--emotion-strength", type=float, default=.6)
    sp.add_argument("--secondary-strength", type=float, default=1.0,
                    help="strength of baked blink, gaze and head motion (0..1)")
    sp.add_argument("--emotions", default="[]", help="emotion keyframes JSON or @file.json")
    sp.add_argument("--auto-emotion", action="store_true", help="extract emotion keys with SenseVoiceSmall GGUF")
    sp.add_argument("--emotion-runner", help="SenseVoiceSmall GGUF runtime executable")
    sp.add_argument("--emotion-model", help="SenseVoiceSmall GGUF weights")
    sp.set_defaults(fn=cmd_rig_speech)
    sp = sub.add_parser("rig-soft-tissue", help="offline LightGeom facial volume for an existing speech take")
    sp.add_argument("--head", required=True)
    sp.add_argument("--take", required=True)
    sp.add_argument("--lightgeom-runner")
    sp.add_argument("--mode",choices=("patch","full"),default="patch")
    sp.add_argument("--threads",type=int,default=4)
    sp.add_argument("--inverse-workers",type=int,default=1,
                    help="independent CPU muscle trials in full mode (1..threads)")
    sp.add_argument("--inverse-iterations",type=int,default=2,
                    help="bounded muscle fitting iterations in full mode (0..20)")
    sp.add_argument("--sensitivity-reuse-frames",type=int,default=0,
                    help="subsequent frames allowed to reuse muscle sensitivities, with native trial validation (0..60)")
    sp.add_argument("--sensitivity-probe-substeps",type=int,default=0,
                    help="short native muscle probes, calibrated against a full-duration trial (0=full interval; 1..48)")
    sp.add_argument("--state-precision",choices=("auto","float32","float64"),default="auto",
                    help="native state transport precision for full biomechanics")
    sp.add_argument("--mechanics-solver",choices=("partitioned","coupled","block"),default="partitioned",
                    help="experimental CPU coupled mechanics; block solves jaw attachments simultaneously")
    sp.set_defaults(fn=cmd_rig_soft_tissue)
    sp = sub.add_parser("rig-fit-anatomy",help="fit complete face/mouth anatomy for native CPU muscle simulation")
    sp.add_argument("--head",required=True)
    sp.add_argument("--captures",nargs="*",default=[],help="same-subject fitted take IDs")
    sp.add_argument("--fit-sockets",action="store_true",help="condition ocular cavities and bounded eyelid clearance")
    sp.add_argument("--fit-mouth",action="store_true",help="separate overlapping lips and fit inferred oral lining")
    sp.add_argument("--mouth-fairing",type=float,default=0.,help="optional hidden-lining fairing (0..0.5); requires --fit-mouth")
    sp.add_argument("--mesh-timeout",type=int,default=3600,help="per-region CPU meshing timeout in seconds (60..7200)")
    sp.add_argument("--fit-dentition",action="store_true",help="separate overlapping tooth crowns by bounded rigid translations")
    sp.add_argument("--fit-tongue",action="store_true",help="untangle local tongue folds while preserving triangle orientation")
    sp.add_argument("--fit-tongue-root",action="store_true",help="condition inferred tongue base against the lower arch; includes fold fitting")
    sp.add_argument("--sliding-skin",action="store_true",help="use authored tangential skin tethers along inferred skull support")
    sp.add_argument("--tangent-fibers",action="store_true",help="fit facial muscle directions to exterior skin tangents")
    sp.add_argument("--harmonic-tongue-fibers",action="store_true",help="fit authored tongue compartments and harmonic directions on CPU")
    sp.add_argument("--extrinsic-tongue-cables",action="store_true",help="add authored external tongue muscle paths with distributed tissue insertions")
    sp.add_argument("--threads",type=int,default=4)
    sp.set_defaults(fn=cmd_rig_fit_anatomy)
    sp = sub.add_parser("rig-train-deformer", help="distil LightGeom tissue takes into a browser corrective")
    sp.add_argument("--head", required=True)
    sp.add_argument("--takes", nargs="*", help="take ids with rig-soft-tissue samples; default: recent completed takes")
    sp.set_defaults(fn=cmd_rig_train_deformer)
    sp = sub.add_parser("rig-fit-video", help="fit a face video to an existing facial rig")
    sp.add_argument("--head", required=True)
    sp.add_argument("--video", required=True)
    sp.add_argument("--iterations",type=int,default=400)
    sp.add_argument("--threads",type=int,default=16)
    sp.add_argument("--model", help="MediaPipe Face Landmarker task file")
    sp.set_defaults(fn=cmd_rig_fit_video)
    sp = sub.add_parser("video", help="generate a silent expression video from an existing head portrait")
    sp.add_argument("--head", required=True)
    sp.add_argument("--expression", choices=("smile", "laugh", "surprise", "sad", "angry", "blink"), default="smile")
    sp.add_argument("--prompt", default="")
    sp.add_argument("--preset", choices=("quality", "fast12", "fast5"), default="quality")
    sp.add_argument("--frames", type=int, help="backend-specific frame count (Wan: 4*n+1; H3: 17*n+5)")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--model", help="prepared model directory")
    sp.add_argument("--runner", help="native video executable")
    sp.add_argument("--video-backend", choices=("repo", "legacy", "wan", "h3", "h3-fl2va", "hv15-rocm"), default="repo")
    sp.add_argument("--allow-experimental", action="store_true")
    sp.set_defaults(fn=cmd_video)
    sub.add_parser("replate", help="re-extract the plate library from its source images").set_defaults(fn=cmd_replate)
    sub.add_parser("bench", help="timing targets").set_defaults(fn=cmd_bench)
    args = ap.parse_args(argv)
    full_cpu=(args.cmd=='rig-fit-anatomy' or
              (args.cmd=='rig-soft-tissue' and args.mode=='full') or
              (args.cmd=='rig-speech' and args.motion_model=='biomechanics'))
    if full_cpu:
        if args.inference_backend not in ('auto','cpu'):
            ap.error('full face/mouth biomechanics requires --backend cpu')
        args.inference_backend='cpu'
    from . import runtime
    runtime.configure_args(args)
    try:
        result = args.fn(args)
    except (P.ParamError, ValueError, extract.ExtractError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
