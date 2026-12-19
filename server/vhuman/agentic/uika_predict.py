"""Single-reference UIKA canonical Gaussian extraction, without a driving sequence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path('/mnt/nvme01/models/UIKA')
PYTHON = Path('/mnt/nvme01/venvs/gemm/uika/bin/python')
REV = 'c539f41df842ff21faba49cd60e65e73774e8fbd'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'rocm'], default='cpu')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    image, out = args.image.resolve(), args.out.resolve()
    key = dict(image=hashlib.sha256(image.read_bytes()).hexdigest(), revision=REV,
               device=args.device, version=1)
    metadata = out / 'metadata.json'
    if not args.force and metadata.exists() and (out/'avatar.npz').exists() and (out/'avatar.ply').exists():
        if json.loads(metadata.read_text())['key'] == key:
            return
    if Path(sys.prefix) != PYTHON.parent.parent:
        from ..rocm_runtime import library_path
        lib = library_path()
        env = dict(os.environ, LD_LIBRARY_PATH=lib+':'+os.getenv('LD_LIBRARY_PATH', ''),
                   TMPDIR=str(Path('tmp').resolve()), HF_HOME=str(ROOT/'hf'))
        os.execve(PYTHON, [str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], env)
    import subprocess
    revision = subprocess.check_output(["git", "-C", str(ROOT/"source"), "rev-parse", "HEAD"], text=True).strip()
    if revision != REV:
        raise RuntimeError(f"UIKA revision {revision} does not match {REV}")
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT/'source')
    sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parent)]
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from uika.runners.infer.checkpoint import build_model_from_config, load_checkpoint_into_model
    from uika.runners.infer.reference import load_references
    start = time.monotonic()
    torch.manual_seed(0)
    torch._dynamo.config.disable = True
    device = torch.device('cpu' if args.device == 'cpu' else 'cuda')
    if device.type == 'cuda' and not (torch.version.hip and torch.cuda.is_available()):
        raise RuntimeError('ROCm device unavailable')
    cfg = OmegaConf.load('configs/uika_base.yaml')
    inf = OmegaConf.load('configs/infer_uika.yaml').inference
    refs = load_references(image, source_size=512, patch_size=16,
                           matting_weights=inf.matting.weights,
                           head_detection_weights=inf.head_detection.weights,
                           head_expand_scale=1.5, head_confidence_threshold=0.5,
                           device=torch.device('cpu'), background_color=1.)
    model = build_model_from_config(cfg, skip_pretrained_weights=True).eval()
    report = load_checkpoint_into_model(model, inf.checkpoint)
    missing = set(report.missing).intersection(dict(model.named_parameters()))
    if missing:
        raise ValueError(f'Missing model parameters: {sorted(missing)[:5]}')
    if not model.cano_shape:
        raise ValueError("Expected released UIKA canonical shape configuration")
    with torch.no_grad():
        images = refs.images[None].to(device)
        masks = refs.masks[None].to(device)
        model.uv_wrapper.to(device)
        uv, colors = model.forward_uv_projection(images, masks)
        model.uv_wrapper.cpu()
        model.encoder.to(device)
        model.transformer.to(device)
        tokens = model.forward_uv_token(images, uv)
        model.encoder.cpu()
        model.transformer.cpu()
        model.renderer.to(device)
        model.gs_decoder.to(device)
        base = model.renderer.get_shaped_cano_verts(torch.zeros(1, 300, device=device), device)
        gs = model.gs_decoder(tokens, base, colors)[0]
        arrays = {name: getattr(gs, name).cpu().numpy()
                  for name in ('xyz', 'offset', 'opacity', 'rotation', 'scaling', 'shs')}
        flame = model.renderer.flame_model
        arrays["template"] = flame.v_template.cpu().numpy()
        arrays["vertex_ids"] = flame.pix_to_v_idx_flatten.cpu().numpy()
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Nonfinite Gaussian parameters')
        metadata.unlink(missing_ok=True)
        gs.save_ply(str(out/'avatar.ply'))
        np.savez(out/'avatar.npz', **arrays)
        metadata.write_text(json.dumps(dict(key=key, seconds=time.monotonic()-start,
            count=len(arrays['xyz']), peak_bytes=torch.cuda.max_memory_allocated()
            if device.type == 'cuda' else 0), indent=2))


if __name__ == '__main__':
    main()
