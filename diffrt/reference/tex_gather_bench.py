"""Micro-benchmark: is the per-hit texture gather (grid_sample) a real bottleneck in the head fit?

A `torch.profiler` run reported `grid_sampler_2d_backward` at ~106 ms for 2 calls, but that per-op CUDA time is
ROCTracer-inflated on this setup. Timed in isolation (n=294912 hits, 64x64x3 texture, forward+backward), the gather is
~1.3 ms; a manual bilinear gather (index_add backward) is slower (1.9 ms) and a contiguous input is neutral. So the
texture gather is NOT a bottleneck and should not be optimized further.

Run: python diffrt/reference/tex_gather_bench.py
"""
import time

import torch
import torch.nn.functional as Fn

dev = 'cuda'
H = W = 64
C = 3
n = 294912
tex = torch.rand(H, W, C, device=dev, requires_grad=True)
uv = torch.rand(n, 2, device=dev)


def gs(contig=False):
    img = tex.permute(2, 0, 1)[None]
    if contig:
        img = img.contiguous()
    grid = torch.stack([uv[:, 0] * 2 - 1, (1 - uv[:, 1]) * 2 - 1], -1).view(1, 1, -1, 2)
    out = Fn.grid_sample(img, grid, mode='bilinear', padding_mode='border', align_corners=False)
    out.sum().backward()
    tex.grad = None
    return out[0, :, 0, :].transpose(0, 1)


def manual():
    uvw = uv % 1.0
    fx, fy = uvw[:, 0] * W - 0.5, (1 - uvw[:, 1]) * H - 0.5
    x0f, y0f = torch.floor(fx), torch.floor(fy)
    tx, ty = fx - x0f, fy - y0f
    x0 = x0f.long().clamp(0, W - 1)
    y0 = y0f.long().clamp(0, H - 1)
    x1 = (x0f.long() + 1).clamp(0, W - 1)
    y1 = (y0f.long() + 1).clamp(0, H - 1)
    tf = tex.reshape(H * W, C)
    g = lambda yy, xx: tf[yy * W + xx]
    out = (g(y0, x0) * ((1 - tx) * (1 - ty))[:, None] + g(y0, x1) * (tx * (1 - ty))[:, None]
           + g(y1, x0) * ((1 - tx) * ty)[:, None] + g(y1, x1) * (tx * ty)[:, None])
    out.sum().backward()
    tex.grad = None
    return out


print('manual vs grid_sample max diff', float((gs() - manual()).abs().max()))
for name, f in (('grid_sample', lambda: gs(False)), ('gs-contiguous', lambda: gs(True)), ('manual', manual)):
    f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(6):
        f()
    torch.cuda.synchronize()
    print(f'{name:14s} {(time.perf_counter() - t0) / 6 * 1e3:.2f} ms (forward+backward)')
