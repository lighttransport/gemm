"""P1/P2/P3 gate: native DiT vs PyTorch dumps (dump_reference.py), no torch.

  python rdna4/longcat/tools/parity_dit.py --ref REF_DIR --dit longcat_dit_int8s.safetensors \
      [--lora /mnt/nvme01/models/MARCUS-Avatar/ckpts/lora_delight/transformer/adapter_model.safetensors] [--blocks]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from longcat_native import LongCatDiT  # noqa: E402

MODEL = '/mnt/nvme01/models/MARCUS-Avatar/LongCat-Image-Edit/transformer'


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))


def rel(a, b):
    return float(np.linalg.norm(a-b)/(np.linalg.norm(b)+1e-30))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref', type=Path, required=True)
    p.add_argument('--dit', type=Path, required=True)
    p.add_argument('--lora', type=Path)
    p.add_argument('--lora-scale', type=float, default=8/32)
    p.add_argument('--steps', nargs='+', default=['s0_cond', 's0_uncond', 's15_cond'])
    p.add_argument('--blocks', action='store_true')
    a = p.parse_args()
    dit = LongCatDiT(a.dit, MODEL)
    slots = None
    if a.lora:
        dit.load_lora(0, a.lora, a.lora_scale)
        slots = [0]
    for tag in a.steps:
        f = a.ref/f'dit_{tag}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        ids = np.concatenate([z['txt_ids'], z['img_ids']], 0)
        t0 = time.time()
        res = dit.forward(z['hidden_states'], z['encoder_hidden_states'], ids, float(z['timestep'].ravel()[0]), slots,
                          dbg=a.blocks and tag == 's0_cond')
        dt = time.time()-t0
        out, blocks = res if isinstance(res, tuple) else (res, None)
        ref = z['out']
        print(f'{tag}: cos {cos(out, ref):.6f}  rel {rel(out, ref):.4f}  (target tokens only: '
              f'cos {cos(out[:, :ref.shape[1]//2], ref[:, :ref.shape[1]//2]):.6f})  {dt:.2f} s')
        if blocks is not None and (a.ref/'blocks_s0_cond.npz').exists():
            rb = np.load(a.ref/'blocks_s0_cond.npz')
            T = z['encoder_hidden_states'].shape[1]
            for i in range(30):
                name = f'double{i}' if i < 10 else f'single{i-10}'
                enc, hid = rb[f'{name}.0'][0], rb[f'{name}.1'][0]
                ref_all = np.concatenate([enc, hid], 0)  # blocks return (encoder, hidden)
                print(f'  {name:9s} cos {cos(blocks[i], ref_all):.6f}  txt {cos(blocks[i][:T], enc):.6f}  '
                      f'img {cos(blocks[i][T:], hid):.6f}')


if __name__ == '__main__':
    main()
