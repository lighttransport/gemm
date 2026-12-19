"""Pack the LongCat Qwen2.5-VL-7B text encoder for the native runner (numpy only).

LM block linears -> FP8 e4m3 with per-output-channel F32 `.wscale` (`--lm fp8`, default) or kept BF16 (`--lm bf16`).
Vision tower, merger, norms, biases -> BF16. embed_tokens and lm_head are dropped: the host reads embedding rows
from the original shards, and the encoder never needs logits.

  python rdna4/longcat/tools/pack_qwen25vl.py --out /mnt/nvme01/models/MARCUS-Avatar/native/qwen25vl_fp8.safetensors
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longcat_quant import St, e4m3_to_f32, f32_to_e4m3, write_st  # noqa: E402

TE = '/mnt/nvme01/models/MARCUS-Avatar/LongCat-Image-Edit/text_encoder'
LM_LIN = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
          'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=Path(TE))
    p.add_argument('--lm', choices=['fp8', 'bf16'], default='fp8')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    st = St(sorted(glob.glob(str(a.model/'*.safetensors'))))
    out, errs = {}, []
    for k in sorted(st.keys()):
        if k in ('model.embed_tokens.weight', 'lm_head.weight'):
            continue
        dt, shape, raw = st.raw(k)
        name = k
        if k == 'visual.patch_embed.proj.weight':  # conv3d [1280, 3, 2, 14, 14] == linear over pixel_values rows
            shape = (shape[0], int(np.prod(shape[1:])))
        is_lm_lin = k.startswith('model.layers.') and k.endswith('.weight') and any(f'.{s}.' in k+'.' for s in LM_LIN)
        if is_lm_lin and a.lm == 'fp8':
            w = st.f32(k).reshape(shape)
            scale = np.maximum(np.abs(w).max(1)/448.0, 1e-12).astype(np.float32)
            q = f32_to_e4m3(w/scale[:, None])
            errs.append(float(np.linalg.norm(e4m3_to_f32(q)*scale[:, None]-w)/np.linalg.norm(w)))
            out[name] = ('F8_E4M3', q)
            out[name[:-len('.weight')]+'.wscale'] = ('F32', scale)
        else:
            assert dt == 'BF16', (k, dt)
            out[name] = ('BF16', raw.view(np.uint16).reshape(shape))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_st(a.out, out)
    meta = dict(lm=a.lm, n_tensors=len(out), rel_err_mean=float(np.mean(errs)) if errs else 0.0,
                rel_err_max=float(np.max(errs)) if errs else 0.0)
    a.out.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
