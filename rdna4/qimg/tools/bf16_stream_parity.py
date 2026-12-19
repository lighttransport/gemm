"""Parity of the native DiT (BF16 streamed or INT4 pack) against the diffusers BF16 transformer on CPU.

Tiny shapes (default 2 segments of 8x8 latent tokens + 24 text tokens) keep the CPU oracle cheap while
exercising the edit layout, zero_cond_t, host modulation and every streamed block.

  python bf16_stream_parity.py native --mode bf16 --out a.npz     # GPU, separate process
  python bf16_stream_parity.py oracle --out ref.npz               # CPU diffusers BF16
  python bf16_stream_parity.py compare ref.npz a.npz [b.npz ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

BF16 = '/mnt/nvme01/models/qwen-image-edit-2511/base/transformer'
BASE = '/mnt/nvme02/models/qwen-image-edit-2511/base'
INT4 = '/mnt/nvme02/models/qwen-image-edit-2511/edit2511-int4mix-r128-base.safetensors'
GGUF = '/mnt/nvme01/models/qwen-image-edit-2511/qwen-image-edit-2511-Q4_K_M.gguf'


def inputs(seed, hw, n_txt):
    rng = np.random.default_rng(seed)
    n = 2 * hw * hw
    return dict(tokens=rng.standard_normal((n, 64)).astype(np.float32),
                txt=(rng.standard_normal((n_txt, 3584)) * .5).astype(np.float32),
                t=np.float32(.7), shapes=np.array([[1, hw, hw], [1, hw, hw]]))


def native(a):
    import os
    os.environ['QIMG_HOST_MOD'] = '1'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from qimg_edit_native import NativeDiT, HostModulation, build_stream_lora
    x = inputs(a.seed, a.hw, a.txt)
    if a.lora:
        path, info = build_stream_lora(a.lora); os.environ['QIMG_STREAM_LORA'] = str(path); print('lora', info)
    dit = NativeDiT(dict(bf16=BF16, int4=INT4, gguf=GGUF)[a.mode], mode=a.mode)
    mods = HostModulation(BASE, GGUF if a.mode == 'gguf' else BF16, a.lora)
    dit.set_mod_vectors(*mods(float(x['t'])))
    out = dit.step(x['tokens'], x['txt'], float(x['t']) * 1000., [tuple(s) for s in x['shapes']], True)
    t0 = time.time(); out2 = dit.step(x['tokens'], x['txt'], float(x['t']) * 1000., [tuple(s) for s in x['shapes']], True)
    print(f'second step {time.time() - t0:.2f}s; repeat max|diff| {np.abs(out - out2).max():.3g}')
    if a.pair_check:
        b = inputs(a.seed + 1000, a.hw, a.txt)
        oa, ob = dit.step_pair(x['tokens'], x['txt'], b['tokens'], b['txt'],
                               float(x['t']) * 1000., [tuple(s) for s in x['shapes']], True)
        sa = dit.step(x['tokens'], x['txt'], float(x['t']) * 1000., [tuple(s) for s in x['shapes']], True)
        sb = dit.step(b['tokens'], b['txt'], float(x['t']) * 1000., [tuple(s) for s in x['shapes']], True)
        print(f'pair vs sequential: a max|diff| {np.abs(oa - sa).max():.3g}, b max|diff| {np.abs(ob - sb).max():.3g}')
        if not (np.array_equal(oa, sa) and np.array_equal(ob, sb)):
            raise SystemExit('paired step differs from sequential calls')
    np.savez(a.out, out=out, **x)


def oracle(a):
    import torch
    from diffusers import QwenImageTransformer2DModel
    x = inputs(a.seed, a.hw, a.txt)
    torch.set_num_threads(a.threads)
    m = QwenImageTransformer2DModel.from_pretrained(BF16, torch_dtype=torch.bfloat16).eval()
    if a.lora:   # exact merged reference: W += s * B @ A in f32, rounded to BF16
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from svdquant_from_bf16 import LoraMerge
        merge = LoraMerge(a.lora); mods = dict(m.named_modules()); n = 0
        with torch.no_grad():
            for name in merge.by_module:
                if name in mods and hasattr(mods[name], 'weight'):
                    w = mods[name].weight; w.copy_(merge.apply(name, w.float()).to(w.dtype)); n += 1
        print(f'oracle merged {n}/{len(merge.by_module)} LoRA modules')
    t0 = time.time()
    with torch.no_grad():
        out = m(hidden_states=torch.from_numpy(x['tokens'])[None].bfloat16(),
                encoder_hidden_states=torch.from_numpy(x['txt'])[None].bfloat16(),
                encoder_hidden_states_mask=torch.ones(1, a.txt, dtype=torch.long),
                timestep=torch.tensor([float(x['t'])]).bfloat16(),
                img_shapes=[[tuple(int(v) for v in s) for s in x['shapes']]],
                return_dict=False)[0][0].float().numpy()
    print(f'oracle forward {time.time() - t0:.1f}s (zero_cond_t={m.config.get("zero_cond_t")})')
    np.savez(a.out, out=out, **x)


def compare(a):
    ref = np.load(a.files[0])
    hw = int(ref['shapes'][0][1]); n0 = hw * hw   # only the noisy segment is meaningful
    r = ref['out'][:n0].ravel().astype(np.float64)
    for f in a.files[1:]:
        o = np.load(f)['out'][:n0].ravel().astype(np.float64)
        cos = r @ o / (np.linalg.norm(r) * np.linalg.norm(o) + 1e-30)
        rel = np.linalg.norm(o - r) / (np.linalg.norm(r) + 1e-30)
        print(f'{f}: cos {cos:.6f} rel_l2 {rel:.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['native', 'oracle', 'compare'])
    ap.add_argument('files', nargs='*')
    ap.add_argument('--mode', default='bf16', choices=['bf16', 'int4', 'gguf'])
    ap.add_argument('--out', default='parity.npz')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hw', type=int, default=8)
    ap.add_argument('--txt', type=int, default=24)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--lora', action='append', default=[], help='path[:weight], repeatable')
    ap.add_argument('--pair-check', action='store_true', help='also verify paired CFG step equals two sequential calls')
    a = ap.parse_args()
    dict(native=native, oracle=oracle, compare=compare)[a.cmd](a)
