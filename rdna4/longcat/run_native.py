"""MARCUS texture passes (inpaint -> delight -> albedo) with the native RDNA4 LongCat stack. No PyTorch:
numpy + Pillow + tokenizers + libhip_longcat*.so.

Mirrors diffusers LongCatImageEditPipeline.__call__ as used by server/marcus/run_marcus.py (Marcus.edit):
same prompts, LoRAs (alpha/r = 8/32), CFG (1.0 inpaint, 2.0 otherwise), FlowMatchEuler with dynamic shift.
The noise comes from numpy, so results are not bitwise those of the torch seed-43 run.
`--init-latents latents.npz` reuses a dumped torch noise tensor for a like-for-like comparison.

  tmp/longcat-native-venv/bin/python rdna4/longcat/run_native.py --input tmp/marcus_bench/mh_000000/unwrap.png \
      --out tmp/marcus_native/mh_000000 [--dit .../longcat_dit_int8s.safetensors] [--steps 31] [--passes inpaint delight albedo]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import os

import numpy as np
from PIL import Image

os.environ.setdefault('LONGCAT_SAGE', '1')   # SageAttention (INT8 QK / FP8 PV); 0 = fa16 flash attention
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from longcat_native import FluxVAEDecoder, LongCatDiT  # noqa: E402
from longcat_te import TextEncoder, VISION_START, pixel_values  # noqa: E402

ROOT = Path('/mnt/nvme01/models/MARCUS-Avatar')
BASE = ROOT/'LongCat-Image-Edit'
NATIVE = ROOT/'native'
VAE = BASE/'vae/diffusion_pytorch_model.safetensors'
PROMPT = ("Seamlessly restore and complete the missing regions of the provided texture map. Perform context-aware "
          "inpainting that strictly preserves the original global illumination, shading gradients, and volumetric "
          "shadows. Synthesize high-frequency micro-details that perfectly match the surrounding grain, ensuring "
          "pixel-perfect continuity in albedo and surface roughness. The generated fill must exhibit no visible seams, "
          "blurring, or lighting inconsistencies, resulting in a coherent, high-fidelity 8K texture.")
NEG = ("blur, smoothing, flat shading, mismatched lighting, visible seams, artifacts, low resolution, baked lighting "
       "removal, cartoonish, loss of detail, interpolated pixels")
PREFIX = ("<|im_start|>system\nAs an image editing expert, first analyze the content and attributes of the input "
          "image(s). Then, based on the user's editing instructions, clearly and precisely determine how to modify the "
          "given image(s), ensuring that only the specified parts are altered and all other aspects remain consistent "
          "with the original(s).<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
MAX_TOK, PAD_ID = 512, 151643
PASSES = {'inpaint': ('lora_inpainting', None, 1.0), 'delight': ('lora_delight', 'inpaint', 2.0),
          'albedo': ('lora_albedo', 'delight', 2.0), 'rsd': ('lora_rsd', 'delight', 2.0),
          'normal': ('lora_normal', 'delight', 2.0)}
SCALE, SHIFT = 0.3611, 0.1159
ALIGN = [
    "Ultra-High Definition 8K Diffuse Albedo map of a human face texture, flat lighting, unlit base color, pixel-perfect clarity. The texture reveals natural melanin pigmentation, hemoglobin redness, and distinct subsurface scattering warmth zones. It features high-frequency skin details including specific facial moles, freckles, and capillary variations. The chart is completely void of baked shadows, ambient occlusion, or specular highlights, representing pure biological skin color values in UV space.",
    "Ultra-High Definition 8K Surface Normal map of a human face texture in UV space, displaying sharp high-frequency relief with pixel-perfect clarity. The texture emphasizes intricate pore structures, fine wrinkles, and precise skin micro-geometry orientation relative to UV coordinates, where RGB vectors accurately represent surface angles and bumps without any albedo color or lighting information, achieving absolute biological structural realism.",
    "Ultra-High Definition 8K packed RSD technical texture map of a human face in UV space, consisting of three specific PBR channels. The Red channel encodes detailed micro-surface roughness and oiliness zones; the Green channel defines high-fidelity specular reflection intensity; and the Blue channel represents displacement depth for palpable pores and wrinkles. The map captures purely physical skin surface properties distinct from diffuse color or tangent normals.",
]
ALIGN_LORA = ROOT/'ckpts/lora_align/33000.safetensors'
ALIGN_SLOT = 8


class Prompter:
    def __init__(self):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(BASE/'tokenizer/tokenizer.json'))

    def ids(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def text_ids(self, prompt):
        """split_quotation: quoted spans are tokenized character by character."""
        out = []
        for part in re.split(r'''('[^']*'|"[^"]*"|‘[^’]*’|“[^”]*”)''', prompt):
            if not part:
                continue
            if part[0] in '\'"‘“' and len(part) > 1:
                for ch in part:
                    out += self.ids(ch)
            else:
                out += self.ids(part)
        return out[:MAX_TOK]

    def build(self, prompt, n_img_tokens):
        body = self.text_ids(prompt)
        mask_body = [1]*len(body) + [0]*(MAX_TOK - len(body))
        body = body + [PAD_ID]*(MAX_TOK - len(body))
        pre = self.ids(PREFIX.replace('<|image_pad|>', '<|image_pad|>'*n_img_tokens))
        suf = self.ids(SUFFIX)
        ids = np.array(pre + body + suf, np.int64)
        mask = np.array([1]*len(pre) + mask_body + [1]*len(suf), np.int32)
        return ids, mask, pre.index(VISION_START), len(suf)


def pack(z):            # [16, H, W] -> [H/2*W/2, 64]
    c, h, w = z.shape
    return z.reshape(c, h//2, 2, w//2, 2).transpose(1, 3, 0, 2, 4).reshape(h//2*w//2, c*4)


def unpack(p, h, w):    # inverse of pack
    return p.reshape(h//2, w//2, 16, 2, 2).transpose(2, 0, 3, 1, 4).reshape(16, h, w)


def pos_ids(modality, n=None, h=None, w=None, start=0):
    if n is not None:
        return np.stack([np.full(n, modality), np.arange(n)+start, np.arange(n)+start], 1).astype(np.float32)
    hh, ww = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    return np.stack([np.full(h*w, modality), hh.ravel()+start, ww.ravel()+start], 1).astype(np.float32)


def sigmas_for(n, seq_len):
    m = (1.15-0.5)/(4096-256)
    mu = seq_len*m + 0.5 - m*256
    s = np.linspace(1.0, 1.0/n, n)
    s = np.exp(mu)/(np.exp(mu) + (1/s - 1))
    return np.append(s, 0.0).astype(np.float32)


def encode_prompts(te, prompter, img, prompts):
    """img: PIL (1024 square) -> list of prompt embeds [n_txt, 3584] (pipeline's half-size VL image)."""
    vl = img.resize((img.width//2, img.height//2), Image.LANCZOS)
    pix, grid = pixel_values(vl)
    vis = te.vision(pix, grid)
    out = []
    for p in prompts:
        ids, mask, pre, suf = prompter.build(p, len(vis))
        x = te.emb(ids)
        x[ids == 151655] = vis
        from longcat_te import mrope_tables, rope_index
        cos, sin = mrope_tables(rope_index(ids, mask, grid))
        h = np.empty_like(x)
        import ctypes as C
        from longcat_native import _p
        if te.lib.longcat_te_lm(te.r, _p(np.ascontiguousarray(x)), len(ids), _p(cos), _p(sin),
                                mask.ctypes.data_as(C.POINTER(C.c_int)), _p(h)):
            raise RuntimeError('te lm failed')
        out.append(h[pre:len(ids)-suf].copy())
    return out


NOISE = {}


def draw(rng, shape):
    """Starting noise: upstream's own (seed 43) when available for this shape, else numpy."""
    key = 'single' if len(shape) == 3 else 'align'
    if NOISE.get(key) is not None and NOISE[key].shape == shape:
        return NOISE[key]
    return rng.standard_normal(shape).astype(np.float32)


def edit(dit, te_path, prompter, vae, slot, img, cfg, steps, rng, init=None, log=print):
    t0 = time.time()
    te = TextEncoder(dit, te_path)
    embs = encode_prompts(te, prompter, img, [PROMPT] + ([NEG] if cfg > 1.0 else []))
    te.free()
    t_te = time.time()-t0
    x = np.asarray(img, np.float32).transpose(2, 0, 1)/127.5 - 1.0
    ref = pack((vae.encode(VAE, x) - SHIFT)*SCALE)
    h, w = img.height//8, img.width//8
    n_img = (h//2)*(w//2)
    lat = init if init is not None else pack(draw(rng, (16, h, w)))  # rng: fresh per pass
    n_txt = len(embs[0])
    ids = np.concatenate([pos_ids(0, n=n_txt), pos_ids(1, h=h//2, w=w//2, start=n_txt),
                          pos_ids(2, h=h//2, w=w//2, start=n_txt)], 0)
    sig = sigmas_for(steps, n_img)
    t1 = time.time()
    for i in range(steps):
        inp = np.concatenate([lat, ref], 0)[None]
        vc = dit.forward(inp, embs[0][None], ids, float(sig[i]), [slot])[0, :n_img]
        if cfg > 1.0:
            vu = dit.forward(inp, embs[1][None], ids, float(sig[i]), [slot])[0, :n_img]
            v = vu + cfg*(vc - vu)
        else:
            v = vc
        lat = lat + (sig[i+1]-sig[i])*v
    t_dit = time.time()-t1
    z = unpack(lat, h, w)/SCALE + SHIFT
    rgb = vae.decode(z)
    out = Image.fromarray(np.round(np.clip(rgb/2+0.5, 0, 1)*255).astype(np.uint8).transpose(1, 2, 0))
    log(f'  text {t_te:.1f}s  dit {t_dit:.1f}s ({t_dit/steps:.2f}s/step)  total {time.time()-t0:.1f}s')
    return out


def align(dit, te_path, prompter, vae, img, steps, rng, cfg=2.0, init=None, log=print):
    """IntrinsiX align: albedo/normal/rsd as one batch of 3 (batched LoRA slots, joint attention over all 3)."""
    t0 = time.time()
    te = TextEncoder(dit, te_path)
    embs = encode_prompts(te, prompter, img, ALIGN + [NEG])
    te.free()
    cond, unc = np.stack(embs[:3]), np.stack([embs[3]]*3)
    x = np.asarray(img, np.float32).transpose(2, 0, 1)/127.5 - 1.0
    ref = pack((vae.encode(VAE, x) - SHIFT)*SCALE)
    h, w = img.height//8, img.width//8
    n_img = (h//2)*(w//2)
    noise = draw(rng, (3, 16, h, w))  # one draw, like randn((3,16,h,w)): noise[0] = the passes' noise
    lat = init if init is not None else np.stack([pack(n) for n in noise])
    n_txt = cond.shape[1]
    ids = np.concatenate([pos_ids(0, n=n_txt), pos_ids(1, h=h//2, w=w//2, start=n_txt),
                          pos_ids(2, h=h//2, w=w//2, start=n_txt)], 0)
    sig = sigmas_for(steps, n_img)
    slots = [ALIGN_SLOT + i for i in range(3)]
    t1 = time.time()
    for i in range(steps):
        inp = np.concatenate([lat, np.stack([ref]*3)], 1)
        vc = dit.forward(inp, cond, ids, float(sig[i]), slots)[:, :n_img]
        vu = dit.forward(inp, unc, ids, float(sig[i]), slots)[:, :n_img]
        lat = lat + (sig[i+1]-sig[i])*(vu + cfg*(vc - vu))
    t_dit = time.time()-t1
    outs = []
    for b in range(3):
        rgb = vae.decode(unpack(lat[b], h, w)/SCALE + SHIFT)
        outs.append(Image.fromarray(np.round(np.clip(rgb/2+0.5, 0, 1)*255).astype(np.uint8).transpose(1, 2, 0)))
    log(f'  align: dit {t_dit:.1f}s ({t_dit/steps:.2f}s/step)  total {time.time()-t0:.1f}s')
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True, help='unwrap.png (or the source image of the first pass)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--dit', type=Path, default=NATIVE/'longcat_dit_int8s2.safetensors')
    p.add_argument('--te', type=Path, default=NATIVE/'qwen25vl_fp8.safetensors')
    p.add_argument('--steps', type=int, default=31)
    p.add_argument('--passes', nargs='*', default=['inpaint', 'delight', 'albedo'], choices=list(PASSES))
    p.add_argument('--seed', type=int, default=43)
    p.add_argument('--init-latents', type=Path, help='latents.npz from dump_reference.py (torch noise)')
    p.add_argument('--noise', type=Path, default=NATIVE/'noise_seed43_1024.npz',
                   help="upstream's starting noise (torch.Generator('cpu').manual_seed(43), bf16), saved once by "
                        'tools/make_noise.py; used when --seed is 43 and the shape matches, else numpy noise')
    p.add_argument('--align', action='store_true', help='run the IntrinsiX align pass on delight.png afterwards')
    p.add_argument('--align-steps', type=int, default=40)
    p.add_argument('--align-init', type=Path, help='align_latents.npz from tools/dump_align.py')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dit = LongCatDiT(a.dit, BASE/'transformer')
    vae = FluxVAEDecoder(VAE)
    prompter = Prompter()
    if a.seed == 43 and a.noise and a.noise.exists():
        with np.load(a.noise) as z:
            NOISE.update(single=z['single'].astype(np.float32), align=z['align'].astype(np.float32))
    init = np.load(a.init_latents)['latents'][0] if a.init_latents else None
    imgs, timing = {}, {}
    for k, name in enumerate(a.passes):
        lora, src, cfg = PASSES[name]
        dit.load_lora(k, ROOT/'ckpts'/lora/'transformer/adapter_model.safetensors', 8/32)
        if src is None or src not in imgs:
            srcimg = Image.open(a.input if src is None or not (a.out/f'{src}.png').exists() else a.out/f'{src}.png')
        else:
            srcimg = imgs[src]
        srcimg = srcimg.convert('RGB')
        assert srcimg.size == (1024, 1024), srcimg.size
        print(f'{name}: lora {lora}, cfg {cfg}, {a.steps} steps', flush=True)
        t0 = time.time()
        # upstream seeds a new generator (43) for every pipeline call, so all passes start from the same noise;
        # the inputs of later passes were generated from it, which matters for the result
        imgs[name] = edit(dit, a.te, prompter, vae, k, srcimg, cfg, a.steps, np.random.default_rng(a.seed), init)
        timing[name] = time.time()-t0
        imgs[name].save(a.out/f'{name}.png')
    if a.align:
        dit.load_lora(ALIGN_SLOT, ALIGN_LORA, 1.0)
        src = imgs.get('delight') or Image.open(a.out/'delight.png' if (a.out/'delight.png').exists() else a.input)
        print(f'align: {a.align_steps} steps, cfg 2.0', flush=True)
        t0 = time.time()
        ainit = np.load(a.align_init)['latents'] if a.align_init else None
        for name, im in zip(('albedo_align', 'normal_align', 'rsd_align'),
                            align(dit, a.te, prompter, vae, src.convert('RGB'), a.align_steps, np.random.default_rng(a.seed), init=ainit)):
            im.save(a.out/f'{name}.png')
        timing['align'] = time.time()-t0
    (a.out/'timing_native.json').write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


if __name__ == '__main__':
    main()
