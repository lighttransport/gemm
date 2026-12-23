"""Train the skin estimator's LoRA. One GPU job, capped memory, resumable: run the same command again to continue.

  python -m server.vhuman.skin_estimator.train --out RUN_DIR --steps 10000 --size 512 [--data ROOT] [--photos 'dir/*.png'] ...

The photo latent goes through the transformer once (no noise), the result is decoded and compared with the target image.
The two backward passes run one after the other - decoder first, then transformer - so their activations never coexist.
"""
import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import DATA, TASK_NAMES
from . import guard, model
from .data import LightMix, Pasted, Resumed

KEEP = ('data', 'photos', 'tones', 'even_tones', 'real_share', 'size', 'pixel_crop', 'batch', 'rank', 'lr', 'warmup', 'decay', 'seed', 'tasks', 'perceptual', 'pattern', 'average')


class Mixed(torch.utils.data.Dataset):
    """Item i comes from the photo set with probability `share`, else from the renders; a pure function of (seed, i)."""

    def __init__(self, renders, photos, share, seed):
        self.renders, self.photos, self.share, self.seed = renders, photos, share, seed

    def __len__(self):
        return len(self.renders or self.photos)

    def __getitem__(self, i):
        if self.renders is None or (self.photos is not None and np.random.default_rng((self.seed, 11, i)).random() < self.share):
            return self.photos[i]
        return self.renders[i]


class VGGLoss(torch.nn.Module):
    """LPIPS (VGG16, BSD-2) without its spatial averaging, so the loss can be weighted per pixel."""

    def __init__(self, device):
        super().__init__()
        import contextlib
        import io
        import lpips
        with contextlib.redirect_stdout(io.StringIO()):
            self.net = lpips.LPIPS(net='vgg', spatial=True, verbose=False).to(device).eval().requires_grad_(False)

    def forward(self, a, b, weight):
        d = self.net(a, b)                                    # (B, 1, H, W)
        return (d*weight).sum((1, 2, 3))/weight.sum((1, 2, 3)).clamp_min(1.)


def checkpoint_resnets(decoder):
    """Recompute each residual block of the VAE decoder in the backward pass instead of storing it."""
    for m in decoder.modules():
        if type(m).__name__ == 'ResnetBlock2D' and not hasattr(m, '_plain'):
            m._plain = m.forward
            m.forward = lambda *a, _f=m._plain, **k: checkpoint(_f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else _f(*a, **k)


def store_blocks(transformer, count):
    """Keep the activations of the last `count` transformer blocks instead of recomputing them in the backward pass."""
    blocks = [*transformer.transformer_blocks, *transformer.single_transformer_blocks]
    kept = {id(b) for b in blocks[len(blocks)-count:]} if count else set()
    transformer._gradient_checkpointing_func = lambda block, *x: block(*x) if id(block) in kept else checkpoint(block, *x, use_reentrant=False)


def pattern_loss(pred, target, weight, cells=(1, 8, 32)):
    """Per item: how far the skin's colour pattern is off once its overall brightness and tint are right, at three scales.

    The overall tone of a face is the most uncertain part of the answer. An absolute loss follows the sign of the error, so that part
    decides the gradient everywhere, and a small steady one, like skin at a slant 5 % too red, stays for thousands of steps."""
    w = weight*(weight > .2); code = lambda x: (x*.5+.5).clamp_min(.03).log()                    # skin only, not the backdrop
    e = code(pred)-code(target); total = w.sum((2, 3), keepdim=True).clamp_min(1.); e = e-(e*w).sum((2, 3), keepdim=True)/total
    out = 0.
    for n in cells:
        ew, wn = (torch.nn.functional.avg_pool2d(x, n) for x in (e*w, w)) if n > 1 else (e*w, w)
        out = out+ew.abs().sum((1, 2, 3))/(3*wn.sum((1, 2, 3)).clamp_min(1./n**2))
    return out/len(cells)


def image_loss(pred, target, weight, task, vgg, perceptual, pattern=None):
    """pred, target (B,3,H,W) in [-1, 1]; weight (B,1,H,W); pattern: weight of pattern_loss per item (colour only). Returns per-item loss
    and L1 (in 0..1 units)."""
    error = (pred-target).abs()/2; mean = lambda x: (x*weight).sum((1, 2, 3))/(3*weight.sum((1, 2, 3)).clamp_min(1.))
    l1 = mean(error)
    # Hair masks: squared error. The absolute one answers "none" wherever hair is less likely than not; after 3750 steps the pilot had not
    # found one eyebrow. The squared one answers with the likely share.
    loss = torch.where(task == 2, 3*mean(error**2), l1)
    if pattern is not None:
        loss = loss+pattern*(task == 0)*pattern_loss(pred, target, weight)
    if perceptual > 0:
        scale = torch.tensor([1., .5, 0.], device=pred.device)[task]      # not for hair masks
        if (scale > 0).any():
            loss = loss+perceptual*scale*vgg(pred.clamp(-1.2, 1.2), target, weight)
    return loss, l1


def lr_at(step, a):
    """Linear warm-up, then exponential decay to a tenth after `decay` steps."""
    return a.lr*min((step+1)/a.warmup, 1.)*.1**(max(step-a.warmup, 0)/a.decay)


def windows(weight, cells, rng):
    """Per item the top-left latent cell of a `cells` x `cells` window around a random scored pixel (weight (B,1,H,W) on the CPU)."""
    out = []
    for w in weight[:, 0]:
        h, v = w.shape; ys, xs = torch.nonzero(w > 0, as_tuple=True)
        k = int(rng.integers(len(ys))) if len(ys) else None
        c = (int(ys[k]), int(xs[k])) if k is not None else (h//2, v//2)
        out.append([int(np.clip(round(q/model.GRID-cells/2), 0, n//model.GRID-cells)) for q, n in zip(c, (h, v))])
    return out


def cut_window(x, at, cells, scale=1):
    n = cells*scale
    return torch.stack([y[..., r*scale:r*scale+n, c*scale:c*scale+n] for y, (r, c) in zip(x, at)])


def retone(answer, tone, skin):
    """An sRGB answer (B, 3, H, W in -1..1) with its skin moved to mean luminance `tone` (B; NaN: unchanged), along the line on which skins go from dark
    to light: red falls and blue rises against green (photo_tone.SLOPE). skin (B, 1, H, W) is the soft head mask; the rest keeps its colour."""
    from .photo_tone import SLOPE
    lum = answer.new_tensor([.2126, .7152, .0722]); x = ((answer.float()+1)/2).clamp(0, 1)
    lin = torch.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4); w = (skin > .8).float()
    mean = (lin*w).sum((2, 3))/w.sum((2, 3)).clamp_min(1.); more = (tone/(mean @ lum).clamp_min(1e-3)).clamp(.25, 4.)
    gain = more[:, None]**torch.stack([torch.full_like(lum[0], v) for v in (1-SLOPE, 1., 1+SLOPE)]); gain = gain*(more*(mean @ lum)/((mean*gain) @ lum).clamp_min(1e-6))[:, None]
    gain = torch.where(torch.isfinite(gain) & (w.sum((2, 3)) > 0), gain, 1.)[..., None, None]
    lin = (lin*(1+(gain-1)*((skin-.5)/.4).clamp(0, 1))).clamp(0, 1)                              # the soft rim of the mask lies on the backdrop
    return torch.where(lin <= .0031308, 12.92*lin, 1.055*lin.clamp_min(1e-8)**(1/2.4)-.055).to(answer.dtype)*2-1


def train_step(nets, batch, params, a, *, target_from_model=False, rng=None):
    """Forward and both backward passes for one batch; gradients are left in params. Returns (loss, per-item L1, prediction).

    With a.pixel_crop only a random window of the predicted latent is decoded for the pixel loss: a window of a latent is the
    latent of that part of the image, and over the steps every part gets its turn. This cuts the decoder's time and memory.
    """
    transformer, vae, prompts, vgg = nets
    dev = prompts.device
    photo, target, weight, task = (batch[k].to(dev, non_blocking=True) for k in ('photo', 'target', 'weight', 'task'))
    with torch.no_grad():
        z0 = model.encode(vae, photo)
        if target_from_model and batch['real'].any():         # own answer on the unaltered photo, as a fixed target
            k = batch['real'].to(dev)
            with model.amp(dev):
                clean = model.predict(transformer, model.encode(vae, target[k]), prompts[task[k]])
            own = model.decode(vae, clean).clamp(-1, 1)
            if 'tone' in batch:                               # with the skin as bright as white cloth in the photo says (photo_tone.py)
                own = retone(own, batch['tone'].to(dev)[k], batch['skin'].to(dev)[k])
            target = target.clone(); target[k] = own.to(target.dtype)
    with model.amp(dev):
        z = model.predict(transformer, z0, prompts[task])
    leaf = z.detach().requires_grad_(True); part = leaf; crop = a.pixel_crop
    if crop and crop < photo.shape[-1]:
        cells = crop//model.GRID; at = windows(batch['weight'], cells, rng or np.random.default_rng(0))
        part = cut_window(leaf, at, cells); target, weight = (cut_window(x, at, cells, model.GRID) for x in (target, weight))
        rim = torch.zeros_like(weight); rim[..., 8:-8, 8:-8] = 1.; weight = weight*rim       # the decoder sees no neighbours there
    pred = model.decode(vae, part)
    pattern = a.pattern*(~batch['real']).float().to(dev) if a.pattern > 0 else None                # photos come without a skin mask
    loss, l1 = image_loss(pred, target, weight, task, vgg, a.perceptual, pattern)
    loss.mean().backward()
    z.backward(leaf.grad)
    return loss.detach(), l1.detach(), pred.detach()


class Average:
    """Running mean of the LoRA weights in main memory. With one image per step the weights jitter; their mean is what inference uses."""
    EVERY = 10

    def __init__(self, transformer, decay):
        self.params = {n: p for n, p in transformer.named_parameters() if 'lora_' in n}
        self.decay = decay**self.EVERY; self.state = {n: p.detach().cpu().clone() for n, p in self.params.items()}

    def update(self, done):
        if done % self.EVERY == 0:
            k = done//self.EVERY; w = 1-min(self.decay, k/(k+9))                  # forgets the untrained start quickly
            for n, p in self.params.items():
                self.state[n].lerp_(p.detach().cpu(), w)

    def load(self, path):
        from safetensors.torch import load_file
        self.state = load_file(str(path))


def save(out, step, transformer, optimizer, a, average=None):
    """<out>/step_XXXXXX/{lora.safetensors, average.safetensors, optimizer.pt, state.json}, complete or absent; older optimizer states are dropped."""
    d = out/f'step_{step:06d}'; tmp = out/f'.tmp_{step:06d}'
    tmp.mkdir(parents=True, exist_ok=True)
    meta = dict(rank=a.rank, step=step, size=a.size, timestep=model.TIMESTEP)
    model.save_lora(transformer, tmp/'lora.safetensors', **meta)
    if average is not None:
        model.save_lora(average.state, tmp/'average.safetensors', averaged=a.average, **meta)
    torch.save(optimizer.state_dict(), tmp/'optimizer.pt')
    (tmp/'state.json').write_text(json.dumps(dict(step=step, config={k: getattr(a, k) for k in KEEP}), indent=1))
    if d.exists():
        import shutil
        shutil.rmtree(d)
    tmp.rename(d)
    for old in sorted(out.glob('step_*'))[:-2]:
        (old/'optimizer.pt').unlink(missing_ok=True)
    return d


def latest(out):
    for d in sorted(out.glob('step_*'), reverse=True):
        if (d/'optimizer.pt').is_file() and (d/'state.json').is_file():
            return d
    return None


def build(a, device='cuda'):
    """Networks with a trainable LoRA and memory-saving switches on."""
    vae = model.load_vae(device, torch.bfloat16)
    for m in (vae.encoder, vae.quant_conv):                  # encoding needs no gradient: float16
        if m is not None:
            m.half()
    transformer = model.load_transformer(device)
    params = model.add_lora(transformer, a.rank)
    transformer.enable_gradient_checkpointing(); transformer.train()
    store_blocks(transformer, a.store_blocks)
    checkpoint_resnets(vae.decoder)
    vgg = VGGLoss(device) if a.perceptual > 0 else None
    return (transformer, vae, model.load_prompts(device), vgg), params


def datasets(a):
    renders = LightMix(a.data, 'train', a.size, tasks=a.tasks, seed=a.seed, backgrounds=sorted(glob.glob(a.backgrounds)) if a.backgrounds else (), even_tones=a.even_tones) if a.data else None
    photos = Pasted(sorted(glob.glob(a.photos)), a.size, seed=a.seed, tones=a.tones, answers=a.answers) if a.photos else None
    if renders is None and photos is None:
        raise SystemExit('give --data and/or --photos')
    return Mixed(renders, photos, a.real_share, a.seed)


def loop(a, log=print):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    state = latest(out); start = 0
    if state is not None:
        old = json.loads((state/'state.json').read_text())
        now = json.loads(json.dumps({k: getattr(a, k) for k in KEEP}))
        diff = [k for k in KEEP if old['config'].get(k, parser().get_default(k)) != now[k]]           # runs from before an option had its default
        if diff and not a.allow_change:
            raise SystemExit(f'{state} was trained with other settings ({", ".join(diff)}); use another --out or --allow-change')
        start = old['step']
    if start >= a.steps:
        log(f'already at step {start}'); return
    data = datasets(a)
    nets, params = build(a)
    transformer, dev = nets[0], nets[2].device; cuda = dev.type == 'cuda'
    if state is not None:
        model.load_lora(transformer, state/'lora.safetensors')
    elif a.init:
        model.load_lora(transformer, a.init)
    average = Average(transformer, a.average) if a.average else None
    optimizer = torch.optim.AdamW(params, lr=a.lr, betas=(.9, .999), weight_decay=0., fused=True)
    if state is not None:
        if average is not None and (state/'average.safetensors').is_file():
            average.load(state/'average.safetensors')
        optimizer.load_state_dict(torch.load(state/'optimizer.pt', map_location=dev, weights_only=True))
        log(f'resumed from {state}')
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch, sampler=Resumed(start*a.batch, a.steps*a.batch), num_workers=a.workers,
                                         prefetch_factor=4 if a.workers else None, pin_memory=cuda, persistent_workers=False)
    n_lora = sum(p.numel() for p in params)
    if cuda:
        log(f'{n_lora/1e6:.1f} M trainable, {torch.cuda.memory_allocated()/2**20:.0f} MiB allocated before the first step', flush=True)
        torch.cuda.reset_peak_memory_stats()
    bad = 0; seen = {k: [] for k in TASK_NAMES}; t0 = time.time(); wait = 0.; last = start
    history = (out/'log.jsonl').open('a')
    it = iter(loader)
    for step in range(start, a.steps):
        t = time.time(); batch = next(it); wait += time.time()-t
        loss, l1, pred = train_step(nets, batch, params, a, target_from_model=a.real_target == 'model', rng=np.random.default_rng((a.seed, 13, step)))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if torch.isfinite(norm) and torch.isfinite(loss).all():
            for g in optimizer.param_groups:
                g['lr'] = lr_at(step, a)
            optimizer.step(); bad = 0
        else:
            bad += 1; log(f'step {step}: non-finite gradient, skipped', flush=True)
            if bad >= 5:
                raise SystemExit('five bad steps in a row')
        optimizer.zero_grad(set_to_none=True)
        if average is not None:
            average.update(step+1)
        for k, v in zip(batch['task'].tolist(), l1.tolist()):
            seen[TASK_NAMES[k]].append(v)
        done = step+1
        if done % a.log_every == 0 or done == a.steps:
            sec = (time.time()-t0)/(done-last)
            row = dict(step=done, lr=lr_at(step, a), grad=float(norm), s_per_step=round(sec, 3), data_wait=round(wait/(done-last), 3),
                       peak_mib=round(torch.cuda.max_memory_reserved()/2**20) if cuda else 0, l1={k: round(float(np.mean(v)), 5) for k, v in seen.items() if v})
            history.write(json.dumps(row)+'\n'); history.flush()
            log(json.dumps(row), flush=True)
            seen = {k: [] for k in TASK_NAMES}; t0 = time.time(); wait = 0.; last = done
        if done % a.save_every == 0 or done == a.steps:
            log(f'saved {save(out, done, transformer, optimizer, a, average)}', flush=True)
        if a.stop_after and done-start >= a.stop_after and done < a.steps:
            log(f'saved {save(out, done, transformer, optimizer, a, average)}; stopping after {a.stop_after} steps', flush=True)
            break
    history.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--data', default=None, help=f'one-light MetaHuman renders ({DATA})')
    p.add_argument('--photos', default=None, help='glob of real portraits for the pasted-shadow batches')
    p.add_argument('--tones', default=None, help='tone.json of photo_tone.py: measured skin brightness of the photos; the ones it holds out are not used')
    p.add_argument('--answers', default=None, help="folder with the estimator's earlier albedo and masks of the photos (with --tones)")
    p.add_argument('--even-tones', action='store_true', help='draw light and dark skinned renders equally often')
    p.add_argument('--backgrounds', default=None, help='glob of images used as blurred backgrounds')
    p.add_argument('--real-share', type=float, default=.15)
    p.add_argument('--real-target', choices=('model', 'photo'), default='model', help='what a pasted-shadow photo must match')
    p.add_argument('--tasks', type=float, nargs=3, default=(.6, .25, .15), help='share of colour, normal and mask items')
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--pixel-crop', type=int, default=320, help='side of the random window decoded for the pixel loss (0 = whole image)')
    p.add_argument('--store-blocks', type=int, default=0, help='transformer blocks whose activations are kept instead of recomputed: about 150 MiB each at 512 px, 2 %% faster per block')
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--decay', type=int, default=20000)
    p.add_argument('--perceptual', type=float, default=.2)
    p.add_argument('--pattern', type=float, default=0., help='weight of the colour pattern without the overall tone (pattern_loss), rendered images only')
    p.add_argument('--average', type=float, default=.999, help='decay per step of the running mean of the weights (0 = none)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--init', default=None, help='LoRA file to start from')
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--stop-after', type=int, default=0, help='save and stop after this many steps, to release the GPU')
    p.add_argument('--allow-change', action='store_true', help='resume although the settings differ')
    p.add_argument('--cap-mib', type=int, default=11264)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if a.size % model.GRID or a.pixel_crop % model.GRID:
        raise SystemExit(f'--size and --pixel-crop must be multiples of {model.GRID}')
    with guard.session(a.cap_mib):
        loop(a)


if __name__ == '__main__':
    main()
