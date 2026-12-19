"""Tiled canonical Gaussian preview. Camera looks along -Z in FLAME space."""
import argparse
import ctypes
import os
from functools import lru_cache
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch


@lru_cache(maxsize=1)
def _cpu_splat():
    source = Path(__file__).with_name('uika_splat.c')
    root = source.parents[3]/'tmp'
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        so = Path(work)/'splat.so'
        subprocess.run(['cc', '-O3', '-std=c11', '-Wall', '-Wextra', '-Wpedantic',
                        '-fPIC', '-shared', str(source), '-lm', '-o', str(so)], check=True,
                       cwd=work, env={**os.environ, 'TMPDIR': work})
        fn = ctypes.CDLL(str(so)).uika_splat
        buf = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        fn.argtypes = [buf, ctypes.c_size_t, ctypes.c_int, buf]
        fn.restype = None
        return fn


def render(gs, yaw, size, device, *, camera=None):
    if camera is None:
        rot = Rotation.from_euler('y', yaw, degrees=True).as_matrix()
        xyz = gs['xyz'] @ rot.T
        depth = .75-xyz[:, 2]
        focal = size*2.
        center = size/2
    else:
        if yaw or camera.skew or camera.focal_y not in (None, camera.focal):
            raise ValueError('Use a square-pixel fixture camera with zero additional yaw')
        rot = camera.rotation
        xyz = (gs['xyz']-camera.origin) @ rot.T
        depth = -xyz[:, 2]
        if np.any(depth <= 0):
            raise ValueError('Fixture camera intersects avatar')
        focal = camera.focal
        center = np.array([camera.cx, camera.cy])
    axes = Rotation.from_quat(gs['rotation'][:, [1, 2, 3, 0]]).as_matrix()
    axes = (rot @ axes)*gs['scaling'][:, None, :]
    project = np.zeros((len(xyz), 2, 3))
    project[:, 0, 0] = 1
    project[:, 1, 1] = -1
    project[:, :, 2] = xyz[:, :2]*[1, -1]/depth[:, None]
    project *= (focal/depth)[:, None, None]
    uv = center+project[:, :, 2]*depth[:, None]
    axes = project @ axes
    cov = axes @ axes.transpose(0, 2, 1)+.3*np.eye(2)
    radius = 3*np.sqrt(cov.diagonal(axis1=1, axis2=2))
    order = np.argsort(depth)
    xx, xy, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    inverse = np.column_stack([yy, -xy, -xy, xx])/(xx*yy-xy*xy)[:, None]
    values = np.column_stack([uv, inverse, gs['opacity'],
                              gs['shs'].reshape(len(xyz), -1)[:, :3], depth])
    if device == 'cpu':
        rows = np.ascontiguousarray(np.column_stack((values, radius))[order], dtype=np.float32)
        if rows.shape != (len(order), 13) or not np.isfinite(rows).all():
            raise ValueError('Invalid Gaussian parameters')
        result = np.zeros((size, size, 5), dtype=np.float32)
        _cpu_splat()(rows, len(rows), size, result)
        result[:, :, :4] /= np.maximum(result[:, :, 4:], 1e-7)
        return result
    values = torch.as_tensor(values, device=device, dtype=torch.float32)
    output = torch.zeros(size, size, 5, device=device)
    for y in range(0, size, 32):
        for x in range(0, size, 32):
            tile = output[y:y+32, x:x+32]
            h, w = tile.shape[:2]
            visible = ((uv+radius >= [x, y]) & (uv-radius < [x+w, y+h])).all(1) & (depth > 0)
            ids = order[visible[order]]
            yy, xx = torch.meshgrid(torch.arange(y, y+h, device=device),
                                    torch.arange(x, x+w, device=device), indexing='ij')
            pixels = torch.stack([xx, yy], -1).reshape(-1, 2)+.5
            trans = torch.ones(h*w, device=device)
            for i in range(0, len(ids), 512):
                g = values[torch.as_tensor(ids[i:i+512], device=device)]
                d = pixels[None]-g[:, None, :2]
                q = ((d @ g[:, 2:6].reshape(-1, 2, 2))*d).sum(-1)
                a = (g[:, 6:7]*torch.exp(-.5*q)).clamp(0, .99)
                t = torch.cat([trans[None], 1-a]).cumprod(0)
                tile[:, :, :4] += ((a*t[:-1]).T @ g[:, 7:11]).reshape(h, w, 4)
                trans = t[-1]
            tile[:, :, 4] = 1-trans.reshape(h, w)
    output[:, :, :4] /= output[:, :, 4:].clamp_min(1e-7)
    return output.cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('avatar', type=Path)
    p.add_argument('--device', choices=['cpu', 'rocm'], default='cpu')
    p.add_argument('--size', type=int, default=512)
    a = p.parse_args()
    with np.load(a.avatar) as gs:
        for yaw in (0, -45, 45, -90, 90):
            result = render(gs, yaw, a.size, 'cuda' if a.device == 'rocm' else 'cpu')
            rgba = result[:, :, [0, 1, 2, 4]]
            Image.fromarray((255*rgba.clip(0, 1)).astype('uint8')).save(a.avatar.parent/f'yaw_{yaw}.png')
            np.save(a.avatar.parent/f'depth_{yaw}.npy', result[:, :, 3])


if __name__ == '__main__':
    main()
