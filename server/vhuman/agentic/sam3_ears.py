"""SAM 3 text-prompted ear masks (standalone; run in a venv with transformers>=5 Sam3Model).

usage: python sam3_ears.py --fixture fixture.json --out DIR [--phrase ear] [--ckpt sam3.model.safetensors]
Writes DIR/<camera_id>.npz with all candidate masks (bool, full resolution, packed), scores and boxes.
Weights: Meta SAM 3 (SAM License), local file only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CKPT = '/mnt/nvme01/models/sam3/sam3.model.safetensors'


def load(ckpt=CKPT):
    from safetensors.torch import load_file
    from transformers import Sam3Config, Sam3Model, Sam3ImageProcessor, Sam3Processor, CLIPTokenizer
    cfg = Sam3Config()
    model = Sam3Model(cfg).eval()
    sd = {(k[len('detector_model.'):] if k.startswith('detector_model.') else k): v for k, v in load_file(ckpt).items()}
    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        print('[warn] missing', len(missing), missing[:3], file=sys.stderr)
    ip = Sam3ImageProcessor()
    tok = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    return model, Sam3Processor(image_processor=ip, tokenizer=tok), cfg


@torch.inference_mode()
def segment(model, proc, cfg, img, phrase='ear', threshold=.05):
    pv = proc.image_processor(images=img, return_tensors='pt')['pixel_values'].float()
    enc = proc.tokenizer(phrase, padding='max_length', max_length=cfg.text_config.max_position_embeddings,
                         return_tensors='pt', truncation=True)
    out = model(pixel_values=pv, input_ids=enc['input_ids'], attention_mask=enc['attention_mask'])
    W, H = img.size
    res = proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=.5, target_sizes=[(H, W)])[0]
    return res['masks'].cpu().numpy().astype(bool), res['scores'].float().cpu().numpy(), res['boxes'].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixture', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--phrase', default='ear')
    ap.add_argument('--ckpt', default=CKPT)
    ap.add_argument('--min-yaw', type=float, default=25.)
    a = ap.parse_args()
    fx = json.loads(a.fixture.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    model, proc, cfg = load(a.ckpt)
    for v in fx['views']:
        if abs(v['yaw']) < a.min_yaw:
            continue
        dst = a.out/f"{v['camera_id']}.npz"
        if dst.exists():
            continue
        img = Image.open(v['image']).convert('RGB')
        m, s, b = segment(model, proc, cfg, img, a.phrase)
        np.savez_compressed(dst, masks=np.packbits(m, axis=-1), shape=np.array(m.shape), scores=s, boxes=b,
                            phrase=a.phrase, image=v['image'])
        print(v['camera_id'], v['yaw'], 'candidates', len(s), np.round(s[:4], 3).tolist(), flush=True)


if __name__ == '__main__':
    main()
