"""Dump PyTorch references for the MARCUS IntrinsiX align pass (batched LoRA + cross-batch attention).

Runs upstream's align pipeline as server/marcus/run_marcus.py does (lora_align/33000, guidance 2.0) and records
  align_s0_{cond,uncond}.npz  DiT forward inputs + output velocity at step 0 (batch of 3: albedo, normal, rsd)
  align_latents.npz           initial noise latents [3, 4096, 64], image_latents, ids
  align_prompts.npz           prompt embeds (cond [3, n, 3584], uncond [3, n, 3584])
then stops (no full denoise).

  tmp/marcus-rocm-venv/bin/python rdna4/longcat/tools/dump_align.py --input tmp/marcus_bench/mh_000000/delight.png \
      --out /mnt/nvme01/models/MARCUS-Avatar/native/ref/mh_000000
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'server/marcus'))
import run_marcus  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


class Stop(Exception):
    pass


def f32(t):
    return t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True, help='delight.png')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--calib-steps', type=int, default=8, help='record per-linear activation absmax over this many steps')
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    m = run_marcus.Marcus(steps=31, align=True)
    pipe = m.intrinsix()
    dit = pipe.transformer
    state = {'call': 0}

    def pre(mod, args, kw):
        state['io'] = {k: f32(v) for k, v in kw.items() if torch.is_tensor(v)}

    calib = {}

    def lin_hook(name):
        def h(mod, args):
            x = args[0].detach()
            v = x.abs().reshape(-1, x.shape[-1]).amax(0).float().cpu()
            calib[name] = torch.maximum(calib[name], v) if name in calib else v
        return h
    import re
    for name, mod in dit.named_modules():
        if isinstance(mod, torch.nn.Linear) and 'lora_' not in name:
            parent = name.rsplit('.', 1)[0]
            if name.endswith('.linear') and type(dit.get_submodule(parent)).__name__ == 'LoraInjectedLinear':
                name = re.sub(r'(\.\d+)?\.linear$', '', name)   # <lin>[.<i>].linear -> <lin>
            mod.register_forward_pre_hook(lin_hook(name))

    def post(mod, args, kw, res):
        io = state.pop('io')
        if state['call'] < 2:
            io['out'] = f32(res[0] if isinstance(res, tuple) else res.sample)
            np.savez(out/f"align_s0_{('cond', 'uncond')[state['call']]}.npz", **io)
        state['call'] += 1
        if state['call'] == 2*a.calib_steps:
            raise Stop
    dit.register_forward_pre_hook(pre, with_kwargs=True)
    dit.register_forward_hook(post, with_kwargs=True)
    orig_prep = pipe.prepare_latents

    def prep(*args, **kw):
        res = orig_prep(*args, **kw)
        np.savez(out/'align_latents.npz', **{k: f32(v) for k, v in zip(
            ('latents', 'image_latents', 'latent_ids', 'image_ids'), res) if v is not None})
        return res
    pipe.prepare_latents = prep
    try:
        pipe(Image.open(a.input).convert('RGB'), prompt_albedo=run_marcus.ALIGN[0], prompt_normal=run_marcus.ALIGN[1],
             prompt_rsd=run_marcus.ALIGN[2], negative_prompt_albedo=run_marcus.NEG, negative_prompt_normal=run_marcus.NEG,
             negative_prompt_rsd=run_marcus.NEG, guidance_scale=2.0, num_inference_steps=a.steps,
             num_images_per_prompt=1, generator=torch.Generator('cpu').manual_seed(43))
    except Stop:
        pass
    np.savez(out/'calib_align.npz', **{k: v.numpy() for k, v in calib.items()})
    print('calib', len(calib), list(calib)[:4])
    print('wrote', sorted(q.name for q in out.glob('align_*')))


if __name__ == '__main__':
    main()
