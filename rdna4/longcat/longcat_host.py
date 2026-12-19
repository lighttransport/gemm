"""Host-side (NumPy) pieces of the native LongCat-Image DiT: timestep embedding, all AdaLN modulation
vectors (they depend only on the timestep), and the 3-axis RoPE tables.

The modulation linears (1.7B of the 6.27B parameters) therefore never go to the GPU.
"""
import glob
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent/'tools'))
from longcat_quant import St  # noqa: E402

DIM = 3072
AXES = (16, 56, 56)


def silu(x):
    return x/(1.0+np.exp(-x))


def bf16_round(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def timestep_proj(t, dim=256, max_period=10000.0):
    """diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0) on t (already ×1000)."""
    half = dim//2
    freqs = np.exp(-np.log(max_period)*np.arange(half, dtype=np.float32)/half)
    arg = np.float32(t)*freqs
    return np.concatenate([np.cos(arg), np.sin(arg)]).astype(np.float32)


class Modulation:
    """Computes [per block] modulation vectors for a timestep, in fp32 from the bf16 weights.

    Layout returned by `vectors(t)` (float32, contiguous, matching the native runner):
      double: [10, 2, 6, DIM]  (img, txt) x (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
      single: [20, 3, DIM]     (shift, scale, gate)
      out:    [2, DIM]         (scale, shift)   -- AdaLayerNormContinuous order
    """

    def __init__(self, model_dir):
        st = St(sorted(glob.glob(str(Path(model_dir)/'*.safetensors'))))
        g = st.f32
        self.t1 = (g('time_embed.timestep_embedder.linear_1.weight'), g('time_embed.timestep_embedder.linear_1.bias'))
        self.t2 = (g('time_embed.timestep_embedder.linear_2.weight'), g('time_embed.timestep_embedder.linear_2.bias'))
        self.dbl = [[(g(f'transformer_blocks.{i}.{n}.linear.weight'), g(f'transformer_blocks.{i}.{n}.linear.bias'))
                     for n in ('norm1', 'norm1_context')] for i in range(10)]
        self.sgl = [(g(f'single_transformer_blocks.{i}.norm.linear.weight'),
                     g(f'single_transformer_blocks.{i}.norm.linear.bias')) for i in range(20)]
        self.out = (g('norm_out.linear.weight'), g('norm_out.linear.bias'))
        self.cache = {}

    def temb(self, t):
        x = bf16_round(timestep_proj(t))
        x = silu(self.t1[0]@x+self.t1[1])
        return self.t2[0]@x+self.t2[1]

    def vectors(self, timestep):
        """timestep as the pipeline passes it to the transformer (t/1000); the model multiplies by 1000."""
        key = float(np.float32(timestep))
        if key not in self.cache:
            e = silu(bf16_round(self.temb(np.float32(timestep)*np.float32(1000.0))))
            dbl = np.stack([np.stack([(w@e+b).reshape(6, DIM) for w, b in blk]) for blk in self.dbl])
            sgl = np.stack([(w@e+b).reshape(3, DIM) for w, b in self.sgl])
            out = (self.out[0]@e+self.out[1]).reshape(2, DIM)
            self.cache[key] = (np.ascontiguousarray(dbl, np.float32), np.ascontiguousarray(sgl, np.float32),
                               np.ascontiguousarray(out, np.float32))
        return self.cache[key]


def rope_tables(ids, theta=10000.0, axes=AXES):
    """FLUX-style 3-axis RoPE: returns cos, sin [n_tok, 128] in repeat-interleaved layout
    (pairs (2i, 2i+1) share a frequency), float32."""
    ids = np.asarray(ids, np.float64)
    cos, sin = [], []
    for i, d in enumerate(axes):
        freqs = 1.0/(theta**(np.arange(0, d, 2, dtype=np.float64)/d))
        ang = np.outer(ids[:, i], freqs)
        cos.append(np.repeat(np.cos(ang), 2, axis=1))
        sin.append(np.repeat(np.sin(ang), 2, axis=1))
    return np.concatenate(cos, 1).astype(np.float32), np.concatenate(sin, 1).astype(np.float32)
