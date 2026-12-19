"""Save upstream MARCUS's starting noise for seed 43 (one-off; needs the PyTorch venv, the runtime does not).

Every upstream pipeline call uses torch.Generator(...).manual_seed(43) and diffusers' randn_tensor in bf16, so
all passes start from the same noise and the align pass draws (3, 16, h, w) from a fresh generator. The noise
depends only on seed and shape, so it is stored once and reused for every subject.
  tmp/marcus-rocm-venv/bin/python rdna4/longcat/tools/make_noise.py
"""
import numpy as np
import torch
from diffusers.utils.torch_utils import randn_tensor

OUT = '/mnt/nvme01/models/MARCUS-Avatar/native/noise_seed43_1024.npz'
cpu = torch.device('cpu')
n1 = randn_tensor((1, 16, 128, 128), generator=torch.Generator('cpu').manual_seed(43), device=cpu, dtype=torch.bfloat16)
n3 = randn_tensor((3, 16, 128, 128), generator=torch.Generator('cpu').manual_seed(43), device=cpu, dtype=torch.bfloat16)
np.savez(OUT, single=n1.float().numpy()[0], align=n3.float().numpy())
print('wrote', OUT)
