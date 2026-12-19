"""P0: dump PyTorch parity references and SmoothQuant calibration stats for the native LongCat port.

Offline tool (uses tmp/marcus-rocm-venv). Runs one MARCUS LoRA pass and records:
  vl_{cond,uncond}.npz  text encoder kwargs (input_ids, attention_mask, pixel_values, image_grid_thw) + prompt_embeds
  vl_image.png  the half-size image given to the VL processor
  latents.npz   image_latents (packed), image_ids, initial noise latents, timesteps, sigmas
  dit_s{k}_{cond|uncond}.npz   DiT forward inputs + output velocity at the requested steps
  blocks_s0_cond.npz           per-block (encoder_hidden, hidden) outputs at step 0, cond pass
  calib_<pass>.npz             per-linear per-input-channel absmax over all steps of the pass
  vae.npz       decode input latents and output image (float32, [-1,1])

  python rdna4/longcat/tools/dump_reference.py --pass delight --input tmp/marcus_bench/mh_000000/inpaint.png \
      --out /mnt/nvme01/models/MARCUS-Avatar/native/ref/mh_000000 [--steps 31] [--dump-steps 0 15]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'server/marcus'))
import run_marcus  # noqa: E402  (sets model env vars, sys.path to the submodule)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

CFG = {'inpainting': 1.0, 'delight': 2.0, 'albedo': 2.0, 'rsd': 2.0, 'normal': 2.0}
PASS2LORA = {'inpaint': 'inpainting', 'delight': 'delight', 'albedo': 'albedo', 'rsd': 'rsd', 'normal': 'normal'}


def f32(t):
    return t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pass', dest='stage', default='delight', choices=list(PASS2LORA))
    p.add_argument('--input', type=Path, required=True, help='image fed to this pass')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=31)
    p.add_argument('--dump-steps', type=int, nargs='*', default=[0, 15])
    p.add_argument('--no-blocks', action='store_true')
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    image = Image.open(a.input.resolve()).convert('RGB')
    m = run_marcus.Marcus(steps=a.steps, align=False)
    pipe = m.pipe
    lora = PASS2LORA[a.stage]
    pipe.transformer.set_adapter(lora)
    dit = pipe.transformer.base_model.model

    # --- text/vision encoder IO: call 0 = prompt, call 1 = negative prompt (both with the half-size image)
    vl = {'n': 0}

    def te_pre(mod, args, kw):
        vl['in'] = {k: f32(v) for k, v in kw.items() if torch.is_tensor(v)}
        return None
    pipe.text_encoder.register_forward_pre_hook(te_pre, with_kwargs=True)
    orig_encode = pipe._encode_prompt

    def enc(prompt, image_):
        emb = orig_encode(prompt, image_)
        np.savez(out/f"vl_{('cond', 'uncond')[min(vl['n'], 1)]}.npz", prompt_embeds=f32(emb), **vl.pop('in'))
        if vl['n'] == 0:
            image_.save(out/'vl_image.png') if hasattr(image_, 'save') else None
        vl['n'] += 1
        return emb
    pipe._encode_prompt = enc

    # --- DiT IO per call (cond/uncond alternate when CFG > 1)
    state = {'call': 0}
    calls_per_step = 2 if CFG[lora] > 1 else 1

    def pre(mod, args, kw):
        step, sub = divmod(state['call'], calls_per_step)
        state['step'], state['tag'] = step, ('cond', 'uncond')[sub]
        if step in a.dump_steps:
            state['io'] = {k: f32(v) for k, v in kw.items() if torch.is_tensor(v)}
        return None

    def post(mod, args, kw, res):
        if state['step'] in a.dump_steps:
            io = state.pop('io')
            io['out'] = f32(res[0] if isinstance(res, tuple) else res.sample)
            np.savez(out/f"dit_s{state['step']}_{state['tag']}.npz", **io)
        state['call'] += 1
        return None
    dit.register_forward_pre_hook(pre, with_kwargs=True)
    dit.register_forward_hook(post, with_kwargs=True)

    # --- per-block outputs at step 0 cond
    if not a.no_blocks:
        blocks = {}

        def blk_hook(name):
            def h(mod, args, res):
                if state['call'] == 0:
                    rs = res if isinstance(res, tuple) else (res,)
                    for i, t in enumerate(rs):
                        blocks[f'{name}.{i}'] = f32(t)
            return h
        for i, b in enumerate(dit.transformer_blocks):
            b.register_forward_hook(blk_hook(f'double{i}'))
        for i, b in enumerate(dit.single_transformer_blocks):
            b.register_forward_hook(blk_hook(f'single{i}'))

    # --- calibration: per-input-channel absmax for every Linear under the DiT (base + LoRA paths)
    calib = {}

    def lin_hook(name):
        def h(mod, args):
            x = args[0].detach()
            v = x.abs().reshape(-1, x.shape[-1]).amax(0).float().cpu()
            calib[name] = torch.maximum(calib[name], v) if name in calib else v
        return h
    for name, mod in dit.named_modules():
        if isinstance(mod, torch.nn.Linear) and 'lora_' not in name:
            mod.register_forward_pre_hook(lin_hook(name.replace('.base_layer', '')))

    # --- latents / VAE
    orig_prep = pipe.prepare_latents

    def prep(*args, **kw):
        res = orig_prep(*args, **kw)
        lat, img_lat, lat_ids, img_ids = res
        np.savez(out/'latents.npz', **{k: f32(v) for k, v in dict(
            latents=lat, image_latents=img_lat, latent_ids=lat_ids, image_ids=img_ids).items() if v is not None})
        return res
    pipe.prepare_latents = prep
    orig_dec = pipe.vae.decode

    def dec(z, *args, **kw):
        res = orig_dec(z, *args, **kw)
        np.savez(out/'vae.npz', z=f32(z), image=f32(res[0] if isinstance(res, tuple) else res.sample))
        return res
    pipe.vae.decode = dec

    sched = pipe.scheduler
    img = pipe(image, run_marcus.PROMPT, negative_prompt=run_marcus.NEG, guidance_scale=CFG[lora],
               num_inference_steps=a.steps, num_images_per_prompt=1,
               generator=torch.Generator('cpu').manual_seed(43)).images[0]
    img.save(out/f'{a.stage}_ref.png')
    np.savez(out/'sched.npz', timesteps=f32(sched.timesteps), sigmas=f32(sched.sigmas))
    np.savez(out/f'calib_{a.stage}.npz', **{k: v.numpy() for k, v in calib.items()})
    if not a.no_blocks:
        np.savez(out/'blocks_s0_cond.npz', **blocks)
    print('wrote', sorted(p.name for p in out.iterdir()))


if __name__ == '__main__':
    main()
