"""End-to-end layered portrait, editable motion, Cycles movie and USD delivery."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import eye_movie, eye_temporal


def prepare(args):
    from . import eye_identity_fit, eye_recheck, eye_rig, eye_tissue
    from ..reconstruction import eye_evidence
    from ..rig.gnm_model import GNMModel
    import numpy as np

    work = args.out/'work'
    if args.checkpoint:
        if args.staged:
            work.mkdir(exist_ok=True)
            eye_identity_fit.bake(args.staged, work)
        return
    root = args.root
    if args.front:
        root = args.out/'reconstruction'
        subprocess.run([sys.executable, '-m', 'server.vhuman.agentic.reconstruct', '--front',
                        str(args.front), '--out', str(root), '--portrait-eye2', '--eye-illumination',
                        '--periocular-detail', '--eye-hair-v2', '--no-ear-prior'], check=True)
    light = args.light
    if not light and (root/'light_v1/light.hdr').exists():
        light = root/'light_v1'
    if not light:
        print('No fitted light. Using the bundled interior HDR and skipping source color calibration.')
    request = eye_rig.stage(root, work, max_blink=1., light=light, default_hdri=True, fit_contact=True)
    stage = request.parent
    for name in ('P1', 'audit'):
        (work/name).mkdir()
    eye_evidence.project(stage, work/'P1/evidence.npz')
    with np.load(stage/'scene_assets.npz') as assets:
        np.save(work/'exterior.npy', GNMModel().group('skin_exterior')[assets['skin_native_ids']])
    if not light:
        (work/'audit/default_hdri').touch()
    record, support = eye_recheck.inspect(root)
    (work/'audit/portrait.json').write_text(json.dumps(record))
    (work/'audit/support.json').write_text(json.dumps(dict(portrait=support)))
    eye_tissue.bake(stage, work/'tissue.npz')
    eye_identity_fit.bake(stage, work)


def pipeline(args):
    scripts = Path(__file__).resolve().parents[1]/'reconstruction'
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rig = out/'portrait.blend'

    def blender(script, source, *options):
        cmd = [args.blender, '-b', '--factory-startup', '-noaudio']
        if source:
            cmd.append(str(source.resolve()))
        cmd.extend(['--disable-autoexec', '--python-exit-code', '1', '--python', str(scripts/script),
                    '--', *map(str, options)])
        subprocess.run(cmd, check=True)

    if args.resume:
        if not rig.is_file():
            raise FileNotFoundError(rig)
    else:
        if rig.exists():
            raise FileExistsError(rig)
        prepare(args)
        blender('eye_chain.py', args.checkpoint, out, *([args.track.resolve()] if args.track else []))
    if args.validate:
        exterior = args.exterior or out/'work/exterior.npy'
        blender('eye_stage_check.py', rig, out/'report.json', exterior.resolve(), '--detailed', '--swept')
    if args.usd:
        from .eye_usd import export, package, verify
        cache = out/'cache'
        if not (cache/'index.json').exists():
            blender('eye_cache.py', rig, cache)
        usd = out/'portrait.usdc'
        if not usd.exists():
            export(cache, usd)
        print(verify(cache, usd))
        print(package(cache, usd))
    if args.movie:
        blender('eye_round.py', rig, 'P10', out, args.step, args.width, args.samples, args.backend)
        cuts = tuple(1+(i-1)//args.step for i in (25, 57))
        count = json.loads((out/'render_settings.json').read_text())['frames']//args.step
        eye_temporal.process(out, cuts, count)
        print(eye_movie.encode(out, fps=24//args.step, count=count, cuts=cuts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--front', type=Path)
    source.add_argument('--root', type=Path)
    source.add_argument('--checkpoint', type=Path, help='P9, or P5 with --staged')
    source.add_argument('--resume', action='store_true')
    p.add_argument('--staged', type=Path)
    p.add_argument('--track', type=Path)
    p.add_argument('--light', type=Path)
    p.add_argument('--exterior', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--blender', default=os.environ.get('VHUMAN_BLENDER', 'blender'))
    p.add_argument('--backend', choices=['CPU', 'CUDA', 'OPTIX', 'HIP', 'METAL', 'ONEAPI'], default='CPU')
    p.add_argument('--width', type=int, choices=[640, 864, 1280, 1920, 3840], default=864)
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--step', type=int, choices=[1, 2], default=1)
    for key in ('movie', 'usd', 'validate'):
        p.add_argument('--'+key, action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    if args.samples < 1 or args.resume and args.track:
        p.error('Use a positive sample count and a fresh destination when changing the take')
    if args.checkpoint and args.validate and not args.exterior:
        p.error('Checkpoint validation needs the matching --exterior array')
    pipeline(args)


if __name__ == '__main__':
    main()
