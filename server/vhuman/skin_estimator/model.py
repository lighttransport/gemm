"""One-step dense prediction with FLUX.2-klein-base-4B: latents in, latents out, no noise (Marigold V2 formulation)."""
import json
from pathlib import Path

import torch

from . import BASE, PROMPTS, TASK_NAMES

TIMESTEP = .5          # fixed; the transformer sees the photo latent where it expects a half-noised one
GRID = 16              # pixels per latent token
LORA_TARGETS = (r'(x_embedder|proj_out|norm_out\.linear|(double_stream_modulation_(img|txt)|single_stream_modulation)\.linear'
                r'|transformer_blocks\.\d+\.(attn\.(to_[qkv]|to_out\.0|add_[qkv]_proj|to_add_out)|ff(_context)?\.linear_(in|out))'
                r'|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out))')


def load_vae(device='cuda', dtype=torch.float16):
    """float16 is three times closer to float32 than bfloat16, faster, and needs 1.9 instead of 6.4 GiB to decode 1024 px (measured
    2026-12-22), but its gradients underflow: decode with bfloat16 where a backward pass follows."""
    from diffusers import AutoencoderKLFlux2
    return AutoencoderKLFlux2.from_pretrained(BASE/'vae', torch_dtype=dtype).to(device).eval().requires_grad_(False)


def load_transformer(device='cuda', dtype=torch.bfloat16):
    from diffusers import Flux2Transformer2DModel
    m = Flux2Transformer2DModel.from_pretrained(BASE/'transformer', torch_dtype=dtype, low_cpu_mem_usage=True)
    return m.to(device).eval().requires_grad_(False)


def load_prompts(device='cuda', dtype=torch.bfloat16):
    from safetensors.torch import load_file
    p = load_file(str(PROMPTS))
    return torch.stack([p[k] for k in TASK_NAMES]).to(device, dtype)


def amp(device):
    """Mixed precision around predict: the LoRA is stored in float32 and computed in bfloat16."""
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16)


def _stats(vae, like):
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(like)
    return mean, torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1)+vae.config.batch_norm_eps).to(like)


def encode(vae, x):
    """Image (B,3,H,W) in [-1, 1], sides divisible by 16 -> normalised latent (B,128,H/16,W/16), float32."""
    z = vae.encode(x.to(next(vae.encoder.parameters()).dtype)).latent_dist.mode().float()
    b, c, h, w = z.shape
    z = z.view(b, c, h//2, 2, w//2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c*4, h//2, w//2)
    mean, std = _stats(vae, z)
    return (z-mean)/std


def decode(vae, z):
    """Inverse of encode; differentiable. Returns (B,3,H,W), about [-1, 1], float32."""
    mean, std = _stats(vae, z)
    z = z*std+mean
    b, c, h, w = z.shape
    z = z.view(b, c//4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c//4, h*2, w*2)
    dtype = next(vae.decoder.parameters()).dtype            # training keeps the encoder in another type
    y = vae.decode(z.to(dtype), return_dict=False)[0].float()
    if dtype == torch.float16 and not torch.isfinite(y).all():      # overflow: this one in full precision
        parts = [m for m in (vae.decoder, vae.post_quant_conv) if m is not None]
        for m in parts:
            m.float()
        y = vae.decode(z.float(), return_dict=False)[0]
        for m in parts:
            m.half()
    return y


def predict(transformer, z, prompt):
    """Photo latent (B,128,h,w) + prompt embedding (B,L,7680) -> latent of the requested map."""
    b, c, h, w = z.shape
    ids = torch.cartesian_prod(torch.arange(1), torch.arange(h), torch.arange(w), torch.arange(1)).to(z.device)
    txt = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(prompt.shape[1])).to(z.device)
    v = transformer(hidden_states=z.flatten(2).transpose(1, 2).to(prompt.dtype), encoder_hidden_states=prompt,
                    timestep=torch.full((b,), TIMESTEP, device=z.device, dtype=prompt.dtype), img_ids=ids, txt_ids=txt,
                    guidance=None, return_dict=False)[0]
    return z-v.float().transpose(1, 2).reshape(b, c, h, w)


def add_lora(transformer, rank=64):
    """Trainable LoRA (float32) on every linear layer of the blocks plus the input, output and modulation layers."""
    from peft import LoraConfig
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0., init_lora_weights='gaussian', target_modules=LORA_TARGETS))
    params = [p for n, p in transformer.named_parameters() if 'lora_' in n]
    for p in params:
        p.data = p.data.float(); p.requires_grad_(True)
    return params


def lora_state(transformer):
    return {n: p.detach().cpu() for n, p in transformer.named_parameters() if 'lora_' in n}


def save_lora(weights, path, **meta):
    """weights: the transformer, or a {name: tensor} state such as lora_state returns."""
    from safetensors.torch import save_file
    path = Path(path); tmp = path.with_suffix('.tmp')
    state = weights if isinstance(weights, dict) else lora_state(weights)
    save_file({k: v.contiguous() for k, v in state.items()}, str(tmp), metadata={'config': json.dumps(meta)})
    tmp.replace(path)


def load_lora(transformer, path):
    """Attach the LoRA stored by save_lora. Returns its metadata."""
    from safetensors import safe_open
    with safe_open(str(path), 'pt') as f:
        meta = json.loads(f.metadata()['config']); state = {k: f.get_tensor(k) for k in f.keys()}
    if not any('lora_' in n for n, _ in transformer.named_parameters()):
        add_lora(transformer, meta['rank'])
    own = dict(transformer.named_parameters())
    missing = [n for n in own if 'lora_' in n and n not in state]
    if missing or any(k not in own for k in state):
        raise ValueError(f'LoRA layout mismatch in {path} ({len(missing)} layers missing)')
    with torch.no_grad():
        for k, v in state.items():
            own[k].copy_(v.to(own[k]))
    return meta
