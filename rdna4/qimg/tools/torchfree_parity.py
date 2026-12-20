"""Torch references for the torch-free Edit-2511 path (parity only; run with tmp/vhuman-rocm-venv).

  vae    NATIVE.npz OUT.npz          : diffusers VAE encode (argmax) + decode of NATIVE['x'] on the GPU
  prompt IMAGE PROMPT NEG OUT.npz    : QwenImageEditPlusPipeline.encode_prompt (pos, neg) on the GPU, BF16
  cmp    A.npz B.npz key[:key2] ...  : cosine / rel-L2 between arrays
"""
import sys

import numpy as np

BASE = '/mnt/nvme01/models/qwen-image-edit-2511/base'


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), float(np.linalg.norm(a - b) / np.linalg.norm(b))


def vae(native, out):
    import torch
    from diffusers import AutoencoderKLQwenImage
    x = np.load(native)['x']
    m = AutoencoderKLQwenImage.from_pretrained(BASE + '/vae', torch_dtype=torch.float32).to('cuda').eval()
    with torch.no_grad():
        xt = torch.from_numpy(x)[None, :, None].cuda()
        mu = m.encode(xt).latent_dist.mode()[0, :, 0].float().cpu().numpy()
        torch.cuda.empty_cache()
        if x.shape[-1] > 768:   # untiled fp32 decode at 1024^2 does not fit in 16 GB
            np.savez(out, mu=mu); return
        rgb = m.decode(torch.from_numpy(mu)[None, :, None].cuda()).sample[0, :, 0].float().cpu().numpy()
    np.savez(out, mu=mu, rgb=rgb)


def prompt(image, pos, neg, out):
    import torch
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions, CONDITION_IMAGE_SIZE
    te = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE + '/text_encoder', torch_dtype=getattr(torch, __import__('os').environ.get('REF_DTYPE', 'bfloat16')))
    proc = Qwen2VLProcessor.from_pretrained(BASE + '/processor')
    pipe = QwenImageEditPlusPipeline.from_pretrained(BASE, text_encoder=te, processor=proc, transformer=None, vae=None,
                                                     torch_dtype=getattr(torch, __import__('os').environ.get('REF_DTYPE', 'bfloat16')))
    if __import__('os').environ.get('REF_MROPE') == '3d':
        # diffusers does not pass mm_token_type_ids, so transformers 5.x falls back to 1D positions; add them here
        fwd = te.forward
        te.forward = lambda *a, **kw: fwd(*a, mm_token_type_ids=(kw['input_ids'] == 151655).int(), **kw)
    img = Image.open(image).convert('RGB')
    w, h = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
    cond = pipe.image_processor.resize(img, h, w)
    res = {}
    with torch.no_grad():
        for name, p in (('pos', pos), ('neg', neg)):
            e, m = pipe.encode_prompt(image=[cond], prompt=p, device='cpu')
            res[name] = (e[0] if m is None else e[0][m[0].bool()]).float().cpu().numpy()
    np.savez(out, **res)


def cmp(a, b, keys):
    A, B = np.load(a), np.load(b)
    for k in keys:
        ka, _, kb = k.partition(':')
        x, y = A[ka], B[kb or ka]
        if x.shape != y.shape:
            print(f'{k}: shape {x.shape} vs {y.shape}')
            n = min(len(x), len(y)); x, y = x[:n], y[:n]
        c, r = cos(x, y)
        print(f'{k}: cos {c:.6f} rel_l2 {r:.4f}')
        if x.ndim == 2:
            rc = [cos(x[i], y[i])[0] for i in range(len(x))]
            print(f'   per-row cos min {min(rc):.5f} median {np.median(rc):.5f}; first rows {np.round(rc[:4], 4)}; '
                  f'last rows {np.round(rc[-4:], 4)}')


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'vae':
        vae(*args)
    elif cmd == 'prompt':
        prompt(*args)
    else:
        cmp(args[0], args[1], args[2:])
