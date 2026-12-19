"""Run UIKA's learned UV displacement heads without a parametric renderer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .uika_geometry_setup import BUNDLE, WEIGHTS
from .uika_predict import PYTHON, REV


def crop(image, gmr):
    import cv2
    doc = json.loads((gmr/'gmr.json').read_text())
    x0, y0, x1, y1 = doc['box']
    side = max(x1-x0, y1-y0)*1.7
    if not np.isfinite(side) or side <= 0:
        raise ValueError('Invalid GMR box')
    center = np.array([(x0+x1)/2, (y0+y1)/2])
    affine = np.column_stack((np.eye(2)*512/side, 256-center*512/side))
    rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
    patch = cv2.warpAffine(rgb, affine, (512, 512), borderValue=(255, 255, 255))
    # Use GMR's projected head instead of a separate head detector or matting model.
    with np.load(gmr/'gmr_vertices.npz') as z:
        v = z['vertices']
    proj = v @ np.array(doc['camera_to_image']).T
    if not np.isfinite(proj).all() or np.any(proj[:, 2] <= 0):
        raise ValueError('Invalid GMR camera projection')
    xy = (proj[:, :2]/proj[:, 2:] - center)*512/side+256
    mask = np.zeros((512, 512), np.uint8)
    head = xy[xy[:, 1] < 480]
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(head).astype(np.int32)), 1)
    mask = cv2.dilate(mask, np.ones((17, 17), np.uint8))
    patch[mask == 0] = 255
    return patch, mask, xy, v[:, 2]


def input_digest(patch, mask):
    digest = hashlib.sha256(patch.tobytes())
    digest.update(mask.tobytes())
    return digest.hexdigest()


def estimate(patch, mask, device):
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from uika.models.modeling_uika import ModelUIKA
    from uika.models.uv_modules import uv_reproject

    torch.manual_seed(0)
    torch._dynamo.config.disable = True
    cfg = dict(OmegaConf.load(BUNDLE/'configs/uika_base.yaml').model)
    cfg.update(encoder_pretrained=False, fuvt_ckpt_path=None, fuvt_load_pretrained=False,
               fuvt_pretrained_patch_embed=False)
    model = ModelUIKA(**cfg).eval()
    if hasattr(model, 'renderer'):
        raise ValueError('Expected the geometry-only model')
    model.load_state_dict(load_file(BUNDLE/'geometry.safetensors'), strict=True)
    with torch.no_grad():
        images = torch.as_tensor(patch, device=device).permute(2, 0, 1)[None, None].float()/255
        masks = torch.as_tensor(mask, device=device)[None, None, None].float()
        model.uv_wrapper.to(device)
        uv = model.uv_wrapper(images)
        plane, colors = uv_reproject(images, masks, uv, 512, model.uv_attr_map_size)
        model.uv_wrapper.cpu()
        model.encoder.to(device)
        model.transformer.to(device)
        tokens = model.forward_uv_token(images, plane)
        model.encoder.cpu()
        model.transformer.cpu()
        decoder = model.gs_decoder.to(device)
        features = decoder.dpt_decoder(token_list=tokens, uv_token_size=decoder.uv_token_size,
                                       reproj_rgb=colors).flatten(2).transpose(1, 2)
        # No template or UV validity mask. Only decode locations selected by FUVT.
        n = model.uv_attr_map_size
        indices = (uv[0, 0].clamp(0, 1)*(n-1)).round().long()
        unique, inverse = torch.unique(indices[1]*n+indices[0], return_inverse=True)
        hidden = decoder.mlp_net(features[:, unique])
        heads = decoder.gs_net.out_layers
        delta = (heads['xyz'](hidden).sigmoid()-.5)*decoder.gs_net.xyz_offset_max_step
        alpha = heads['opacity'](hidden).sigmoid()
        output = torch.cat((delta, alpha), dim=-1)[0][inverse]
        return output.cpu().numpy(), uv[0, 0].permute(1, 2, 0).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--gmr', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'rocm'], default='cpu')
    args = p.parse_args()
    manifest = json.loads((BUNDLE/'manifest.json').read_text())
    if manifest["sha256"] != WEIGHTS or manifest["revision"] != REV or manifest['tensors'] != 1554:
        raise ValueError('Rebuild the UIKA geometry bundle')
    patch, mask, _, _ = crop(args.image, args.gmr)
    key = dict(input=input_digest(patch, mask), checkpoint=manifest['sha256'], device=args.device, version=2)
    meta = args.out/'metadata.json'
    if meta.exists() and (args.out/'offsets.npz').exists() and json.loads(meta.read_text())['key'] == key:
        return
    if Path(sys.prefix) != PYTHON.parent.parent:
        from ..rocm_runtime import library_path
        env = dict(os.environ, LD_LIBRARY_PATH=library_path()+':'+os.getenv('LD_LIBRARY_PATH', ''),
                   TMPDIR=str(Path('tmp').resolve()))
        os.execve(PYTHON, [str(PYTHON), '-m', 'server.vhuman.agentic.uika_geometry', *sys.argv[1:]], env)
    import torch
    if args.device == 'rocm' and not (torch.version.hip and torch.cuda.is_available()):
        raise RuntimeError('ROCm unavailable')
    sys.path.insert(0, str(BUNDLE))
    start = time.monotonic()
    result, uv = estimate(patch, mask, 'cuda' if args.device == 'rocm' else 'cpu')
    if not np.isfinite(result).all() or not np.isfinite(uv).all():
        raise ValueError('Invalid UIKA output')
    args.out.mkdir(exist_ok=True, parents=True)
    meta.unlink(missing_ok=True)
    np.savez_compressed(args.out/'offsets.npz', field=result, uv=uv)
    meta.write_text(json.dumps(dict(key=key, seconds=time.monotonic()-start,
        peak_bytes=torch.cuda.max_memory_allocated() if args.device == 'rocm' else 0), indent=2))


if __name__ == '__main__':
    main()
