"""P5 gate: native Qwen2.5-VL text encoder vs the PyTorch dump (vl_cond/vl_uncond.npz + vl_image.png).

  python rdna4/longcat/tools/parity_te.py --ref REF_DIR --te qwen25vl_fp8.safetensors
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from longcat_native import LongCatDiT  # noqa: E402
from longcat_te import TextEncoder, pixel_values, VISION_START  # noqa: E402


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref', type=Path, required=True)
    p.add_argument('--te', type=Path, required=True)
    a = p.parse_args()
    run = LongCatDiT(None, None)
    te = TextEncoder(run, a.te)
    img = Image.open(a.ref/'vl_image.png').convert('RGB')
    pix, grid = pixel_values(img)
    for tag in ('cond', 'uncond'):
        z = np.load(a.ref/f'vl_{tag}.npz')
        if tag == 'cond':
            rp = z['pixel_values']
            print(f'pixel_values {pix.shape} vs {rp.shape}: max abs diff {np.abs(pix-rp).max():.4g}, grid {grid} '
                  f'vs {z["image_grid_thw"][0][1:]}')
        ids = z['input_ids'][0].astype(np.int64)
        mask = z['attention_mask'][0].astype(np.int32)
        ref = z['prompt_embeds'][0]
        t0 = time.time()
        h = te.hidden(ids, mask, pix, grid)
        dt = time.time()-t0
        pre = int(np.nonzero(ids == VISION_START)[0][0])
        out = h[pre:pre+len(ref)]
        rows = (out*ref).sum(1)/(np.linalg.norm(out, axis=1)*np.linalg.norm(ref, axis=1)+1e-30)
        print(f'{tag}: n={len(ids)} cos {cos(out, ref):.6f}  rel {np.linalg.norm(out-ref)/np.linalg.norm(ref):.4f}  '
              f'row cos min {rows.min():.4f} median {np.median(rows):.5f}  {dt:.2f} s')


if __name__ == '__main__':
    main()
