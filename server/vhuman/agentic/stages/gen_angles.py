"""Stage 3 inputs: side views from the front portrait with Edit-2511 + the Multiple-Angles LoRA (Apache-2.0).

python -m server.vhuman.agentic.stages.gen_angles --portrait P --out OUT [--angles 90 -90 40 -40] [--seeds 3]
Writes OUT/raw/<angle>_s<k>.png and OUT/generation.json (prompt, seed, LoRA, timing, peak VRAM). Resumable: views
already on disk are skipped, so an interrupted run continues and accepted samples are never overwritten.
Angles follow portrait.ANGLES (+ = the subject's left side). Gating/registration is side_views.py (CPU).
"""
import argparse
import json
import time
from pathlib import Path

from PIL import Image

from ..vram import VramGuard


def pose_prompt(angle, pitch):
    side = 'right' if angle > 0 else 'left'
    azimuth = {45: f'front-{side} quarter view', 90: f'{side} side view',
               135: f'back-{side} quarter view'}[abs(angle)]
    elevation = {0: 'eye-level shot', 30: 'elevated shot', -30: 'low-angle shot'}[pitch]
    return f'<sks> {azimuth} {elevation} medium shot'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--portrait', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--angles', type=int, nargs='+', default=[90, -90, 40, -40])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=1234)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--lora', default='fal-2511')
    ap.add_argument('--offload-blocks', type=int, default=0)
    ap.add_argument('--backend', default='auto', help='auto picks the native INT4 pack built with the LoRA (GGUF stalls on RDNA4)')
    ap.add_argument('--encoder-device', default='cpu', help='cpu keeps the prompt encoder off the GPU next to the resident DiT')
    ap.add_argument('--ear-poses', action='store_true')
    ap.add_argument('--size', type=int, default=1024)
    a = ap.parse_args(argv)
    from ...portrait import ANGLE_LORAS, EDIT_NEGATIVE, PRESERVE, angle_prompt
    from ...reconstruction import qwen_edit_backend
    out = Path(a.out)
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    log = out / 'generation.json'
    rec = json.loads(log.read_text()) if log.exists() else {'portrait': a.portrait, 'lora': a.lora, 'views': []}
    poses = [(angle, 0) for angle in a.angles]
    if a.ear_poses:
        poses = [(sign*yaw, pitch) for sign in (1,-1)
                 for yaw, pitch in ((90,0),(45,0),(90,30),(90,-30),(135,0),(135,30))]
    todo = []
    for k in range(a.seeds):
        for ang, pitch in poses:
            suffix = f'_e{pitch}' if pitch else ''
            path = out/'raw'/f'{ang}{suffix}_s{k}.png'
            if not path.exists():
                todo.append((ang, pitch, k, path))
    if not todo:
        print('nothing to do')
        return
    ref = Image.open(a.portrait).convert('RGB')
    with VramGuard('gen_angles') as g:
        t0 = time.time()
        editor = qwen_edit_backend.make_editor(a.backend, offload_blocks=a.offload_blocks, loras=ANGLE_LORAS[a.lora],
                                                 encoder_device=a.encoder_device)
        rec['load_s'] = round(time.time() - t0, 1)
        rec['editor'] = type(editor).__name__
        for ang, pitch, k, f in todo:
            prompt = (pose_prompt(ang, pitch) if a.ear_poses else angle_prompt(ang, a.lora)) + ' ' + PRESERVE
            seed = a.seed0 + 1000*k + ang % 360 + {-30: 10000, 0: 0, 30: 20000}[pitch]
            t = time.time()
            img, _ = editor([ref], prompt, steps=a.steps, seed=seed, cfg=4., size=a.size, negative=EDIT_NEGATIVE)
            Image.fromarray(img).save(f)
            rec['views'].append(dict(file=f.name, yaw_deg=ang, pitch_deg=pitch, sample=k, seed=seed, prompt=prompt, steps=a.steps,
                                     seconds=round(time.time() - t, 1)))
            rec['vram'] = g.record()
            log.write_text(json.dumps(rec, indent=1))
            print(f'{f.name} {time.time() - t:.0f}s', flush=True)
    rec['vram'] = g.record()
    log.write_text(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
