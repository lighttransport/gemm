"""Sapiens surface normals on ear crops (standalone; run in a venv with torch + torchvision, e.g. tmp/sam3-venv).

usage: python sapiens_normals.py --fixture fixture.json --masks SAM3_DIR --out DIR [--ckpt ...pt2]
For each side view with a cached SAM 3 ear mask, a 3:4 (w:h) window around the ear (1.4x the mask extent) is resized to
the model's 1024x768 input. Writes DIR/<camera_id>.npz: normals (h,w,3) float16 in the network's camera convention,
box (x0,y0,x1,y1) in image pixels. Weights: Meta Sapiens normal 1B (CC BY-NC 4.0), local file only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CKPT = '/mnt/nvme01/models/sapiens-normal-1b/sapiens_1b_normal_render_people_epoch_115_torchscript.pt2'
MEAN = np.array([123.5, 116.5, 103.5], np.float32)
STD = np.array([58.5, 57.0, 57.5], np.float32)


def ear_box(mask, shape, scale=1.4, aspect=.75):
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min()+xs.max())/2, (ys.min()+ys.max())/2
    h = max(np.ptp(ys), np.ptp(xs)/aspect)*scale
    w = h*aspect
    x0, y0 = int(round(cx-w/2)), int(round(cy-h/2))
    return x0, y0, x0+int(round(w)), y0+int(round(h))


def crop(img, box):
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    out = np.zeros((y1-y0, x1-x0, 3), img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    out[sy0-y0:sy1-y0, sx0-x0:sx1-x0] = img[sy0:sy1, sx0:sx1]
    return out


@torch.inference_mode()
def predict(model, rgb):
    import torch.nn.functional as F
    h, w = rgb.shape[:2]
    x = np.asarray(Image.fromarray(rgb).resize((768, 1024), Image.BILINEAR), np.float32)
    x = torch.from_numpy(((x-MEAN)/STD).transpose(2, 0, 1))[None]
    y = model(x)
    y = F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False)[0]
    y = y/torch.linalg.norm(y, dim=0, keepdim=True).clamp_min(1e-6)
    return y.permute(1, 2, 0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixture', type=Path, required=True)
    ap.add_argument('--masks', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ckpt', default=CKPT)
    ap.add_argument('--min-score', type=float, default=.3)
    a = ap.parse_args()
    fx = json.loads(a.fixture.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = torch.jit.load(a.ckpt, map_location='cpu').eval()
    for v in fx['views']:
        src = a.masks/f"{v['camera_id']}.npz"
        dst = a.out/f"{v['camera_id']}.npz"
        if dst.exists() or not src.exists():
            continue
        z = np.load(src)
        if not len(z['scores']) or z['scores'].max() < a.min_score:
            continue
        h, w = z['shape'][1:]
        m = np.unpackbits(z['masks'], axis=-1)[..., :w].astype(bool)[int(np.argmax(z['scores']))]
        rgb = np.asarray(Image.open(v['image']).convert('RGB'))
        box = ear_box(m, rgb.shape)
        n = predict(model, crop(rgb, box))
        np.savez_compressed(dst, normals=n.astype(np.float16), box=np.array(box), image=v['image'])
        print(v['camera_id'], v['yaw'], box, flush=True)


if __name__ == '__main__':
    main()
