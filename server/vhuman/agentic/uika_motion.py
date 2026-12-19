"""Drive a cached canonical UIKA avatar with a UIKA/VHAP FLAME motion sequence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from .uika_predict import ROOT, PYTHON
from .uika_render import render
from ..reconstruction.reference import Camera


def motion_camera(frame, size):
    if frame['w'] != frame['h'] or not np.isclose(frame['fl_x'], frame['fl_y']):
        raise ValueError('Expected square views with equal x/y focal length')
    matrix = np.asarray(frame['transform_matrix'], float)
    return Camera(float(frame['fl_x']), float(frame['cx']), float(frame['cy']),
                  matrix[:3, 3], matrix[:3, :3].T).scaled(size/frame['w'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('avatar', type=Path)
    p.add_argument('--motion', type=Path, default=ROOT/'source/assets/motion/0000')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['rocm', 'cpu'], default='cpu')
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--frames', type=int, default=0, help='0 selects the complete sequence')
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--video', action='store_true')
    args = p.parse_args()
    if args.size < 2 or args.frames < 0 or args.fps <= 0 or (args.video and args.size % 2):
        p.error('Invalid size, frame count or FPS. Video dimensions must be even.')
    if Path(sys.prefix) != PYTHON.parent.parent:
        from ..rocm_runtime import library_path
        env = dict(os.environ, LD_LIBRARY_PATH=library_path()+':'+os.getenv('LD_LIBRARY_PATH', ''),
                   TMPDIR=str(Path('tmp').resolve()))
        os.execve(PYTHON, [str(PYTHON), '-m', 'server.vhuman.agentic.uika_motion', *sys.argv[1:]], env)
    motion, out, avatar = args.motion.resolve(), args.out.resolve(), args.avatar.resolve()
    frames = json.loads((motion/'transforms.json').read_text())['frames']
    frames = frames[:args.frames or len(frames)]
    if not frames:
        raise ValueError('No motion frames')
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(avatar.read_bytes())
    digest.update(json.dumps(frames, sort_keys=True).encode())
    for frame in frames:
        digest.update((motion/frame['flame_param_path']).read_bytes())
    key = dict(inputs=digest.hexdigest(), size=args.size, device=args.device, version=1)
    receipt = out/'inputs.json'
    if args.resume:
        if not receipt.exists() or json.loads(receipt.read_text()) != key:
            raise ValueError('Resume requires matching avatar, sequence, size and device')
    else:
        if any(out.glob('*.png')) or receipt.exists():
            raise ValueError('Choose an empty directory or pass --resume')
        receipt.write_text(json.dumps(key, indent=2))
    os.chdir(ROOT/'source')
    sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parent)]
    import torch
    from uika.models.rendering.uvgs_renderer import UVGSRenderer
    from uika.models.rendering.gaussian_model import GaussianModel
    device = torch.device('cuda' if args.device == 'rocm' else 'cpu')
    if device.type == 'cuda' and not (torch.version.hip and torch.cuda.is_available()):
        raise RuntimeError('ROCm unavailable')
    renderer = UVGSRenderer(uv_attr_map_size=384).eval().to(device)
    with np.load(avatar) as data:
        if not np.array_equal(data['vertex_ids'], renderer.flame_model.pix_to_v_idx_flatten.cpu().numpy()):
            raise ValueError('Avatar UV indexing does not match the FLAME renderer')
        gs = {k: data[k] for k in ('xyz', 'opacity', 'scaling', 'rotation', 'offset', 'shs')}
    canonical = GaussianModel(**{k: torch.as_tensor(v, device=device) for k, v in gs.items()})
    fields = ('expr', 'rotation', 'neck_pose', 'jaw_pose', 'eyes_pose', 'translation')
    with torch.no_grad():
        for i, frame in enumerate(frames):
            path = out/f'{i:05d}.png'
            if args.resume and path.exists():
                with Image.open(path) as image:
                    image.verify()
                continue
            with np.load(motion/frame['flame_param_path']) as data:
                params = {k: torch.as_tensor(data[k], device=device, dtype=torch.float32).reshape(1, -1)
                          for k in fields}
            params['betas'] = torch.zeros(1, 300, device=device)
            animated = renderer.animate_gs(canonical, params)[0]
            gs['xyz'] = animated.xyz.cpu().numpy()
            rgba = render(gs, 0, args.size, 'cpu', camera=motion_camera(frame, args.size))
            pixels = (rgba[:, :, [0, 1, 2, 4]].clip(0, 1)*255).astype('uint8')
            temp = path.with_suffix('.partial')
            Image.fromarray(pixels).save(temp, format='PNG')
            temp.replace(path)
    if args.video:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(args.fps),
                        '-i', str(out/'%05d.png'), '-frames:v', str(len(frames)),
                        '-vf', 'format=rgba,premultiply=inplace=1,format=yuv420p',
                        '-c:v', 'libx264', '-crf', '16', str(out/'motion.mp4')], check=True)
    (out/'metadata.json').write_text(json.dumps(dict(avatar=str(avatar), motion=str(motion),
        frames=len(frames), fps=args.fps, size=args.size, deformation=args.device, raster='cpu'), indent=2))


if __name__ == '__main__':
    main()
