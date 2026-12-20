"""Qwen-Image-Edit-2511 end to end without PyTorch (numpy + Pillow + tokenizers + native HIP libs).

Stages (each frees its GPU memory before the next starts):
  1. prompt encode  : stock Qwen2.5-VL-7B through rdna4/longcat (libhip_longcat.so, FP8 LM pack), Edit-Plus template
  2. VAE encode     : libhip_qimg_vae.so (qimg_vae_enc.c), posterior mean, (mu - mean) / std
  3. denoise        : libhip_qimg.so streamed GGUF Q4_K_M DiT, unmerged LoRAs (QIMG_STREAM_LORA), host modulation
                      computed here in numpy, FlowMatch Euler (dynamic exponential shift + shift_terminal), true CFG
                      with norm rescale, CFG pair per streamed block pass
  4. VAE decode     : libhip_qimg_vae.so hip_qimg_vae_decode on a Wan-renamed copy of the diffusers VAE file
Mirrors diffusers QwenImageEditPlusPipeline (one reference image). Noise comes from numpy.

  tmp/longcat-native-venv/bin/python rdna4/qimg/qimg_edit_torchfree.py --image in.png --out out.png \
      --prompt 'Neutral uniform lighting Preserve identity and composition' \
      --lora /mnt/nvme02/models/loras-extra/studio-delight/QIE-2511-Studio-DeLight-5000.safetensors
See TORCHFREE.md.
"""
import argparse
import ctypes as C
import glob
import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'rdna4/longcat'))
sys.path.insert(0, str(REPO / 'rdna4/longcat/tools'))
from longcat_quant import St, to_bf16, write_st  # noqa: E402

MODEL = Path('/mnt/nvme01/models/qwen-image-edit-2511')
BASE = MODEL / 'base'
GGUF = MODEL / 'qwen-image-edit-2511-Q4_K_M.gguf'
TE_PACK = Path('/mnt/nvme01/models/MARCUS-Avatar/native/qwen25vl_fp8.safetensors')   # == stock Qwen2.5-VL-7B (md5-checked)
VAE_FILE = BASE / 'vae/diffusion_pytorch_model.safetensors'
CACHE = REPO / 'tmp/qimg-torchfree'
FP = C.POINTER(C.c_float)

TEMPLATE = ("<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, "
            "background), then explain how the user's text instruction should alter or modify the image. Generate a new "
            "image that meets the user's requirements while maintaining consistency with the original input where "
            "appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
DROP_IDX = 64
IMG_PROMPT = "Picture {}: <|vision_start|><|image_pad|><|vision_end|>"
CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE = 384 * 384, 1024 * 1024
STREAM_SUFFIXES = ('attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'attn.add_q_proj', 'attn.add_k_proj',
                   'attn.add_v_proj', 'attn.to_add_out', 'img_mlp.net.0.proj', 'img_mlp.net.2', 'txt_mlp.net.0.proj',
                   'txt_mlp.net.2')


def _p(a):
    return None if a is None else a.ctypes.data_as(FP)


def bf16r(x):
    """Round float32 -> bf16 -> float32 (RNE)."""
    x = np.asarray(x, np.float32)
    return (to_bf16(x).astype(np.uint32) << 16).view(np.float32).reshape(x.shape)


def calculate_dimensions(target_area, ratio):
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


# ----------------------------------------------------------------------------------------------- VRAM monitor
class VramMonitor:
    """Peak VRAM of this process (KFD sysfs vram_<gpu>) and of the whole device (includes other users)."""
    def __init__(self, period=0.05):
        cands = sorted(glob.glob('/sys/class/drm/card*/device/mem_info_vram_used'))
        self.dev_path = cands[0] if cands else None
        self.base = self._dev()
        self.peak = self.stage_peak = 0
        self.dev_peak = self.dev_stage_peak = self.base
        self._stop = False
        threading.Thread(target=self._run, args=(period,), daemon=True).start()

    def _dev(self):
        try:
            return int(open(self.dev_path).read()) if self.dev_path else 0
        except OSError:
            return 0

    @staticmethod
    def _proc():
        tot = 0
        for f in glob.glob(f'/sys/class/kfd/kfd/proc/{os.getpid()}/vram_*'):
            try:
                tot += int(open(f).read())
            except OSError:
                pass
        return tot

    def _run(self, period):
        while not self._stop:
            v, d = self._proc(), self._dev()
            self.peak, self.stage_peak = max(self.peak, v), max(self.stage_peak, v)
            self.dev_peak, self.dev_stage_peak = max(self.dev_peak, d), max(self.dev_stage_peak, d)
            time.sleep(period)

    def stage(self):
        r = (self.stage_peak, self.dev_stage_peak)
        self.stage_peak, self.dev_stage_peak = self._proc(), self._dev()
        return r


# ----------------------------------------------------------------------------------------------- stage 1: prompt
class PromptEncoder:
    def __init__(self, te_pack=TE_PACK, device=0):
        from longcat_native import LongCatDiT
        from longcat_te import TextEncoder
        from tokenizers import Tokenizer
        import longcat_te
        self.tok = Tokenizer.from_file(str(BASE / 'processor/tokenizer.json'))
        self.dit = LongCatDiT(None, None, device=device, verbose=0)
        longcat_te.TE_DIR = str(BASE / 'text_encoder')
        self.te = TextEncoder.__new__(TextEncoder)
        L = self.te.lib = self.dit.lib
        self.te.r = self.dit.r
        IP = C.POINTER(C.c_int)
        L.longcat_te_load.argtypes = [C.c_void_p, C.c_char_p]
        L.longcat_te_free.argtypes = [C.c_void_p]
        L.longcat_te_vision.argtypes = [C.c_void_p, FP, C.c_int, FP, FP, IP, FP]
        L.longcat_te_lm.argtypes = [C.c_void_p, FP, C.c_int, FP, FP, IP, FP]
        if L.longcat_te_load(self.te.r, str(te_pack).encode()) != 0:
            raise RuntimeError(f'text encoder load failed: {te_pack}')
        self.te.emb = longcat_te.Embeddings(str(BASE / 'text_encoder'))

    @staticmethod
    def condition_image(img):
        """Edit-Plus: VaeImageProcessor.resize to ~384^2 (Lanczos)."""
        w, h = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
        return img.resize((w, h), Image.LANCZOS)

    def vision(self, cond):
        from longcat_te import pixel_values
        pix, grid = pixel_values(cond)
        return self.te.vision(pix, grid), grid

    def encode(self, prompt, vis, grid, mrope='3d'):
        """-> prompt embeds [n, 3584] (template rows dropped), as _get_qwen_prompt_embeds."""
        from longcat_te import IMAGE_TOKEN, mrope_tables, rope_index
        text = TEMPLATE.format(IMG_PROMPT.format(1) + prompt).replace('<|image_pad|>', '<|image_pad|>' * len(vis))
        ids = np.array(self.tok.encode(text, add_special_tokens=False).ids, np.int64)
        mask = np.ones(len(ids), np.int32)
        x = self.te.emb(ids)
        sel = ids == IMAGE_TOKEN
        if sel.sum() != len(vis):
            raise RuntimeError(f'image token count {sel.sum()} != vision rows {len(vis)}')
        x[sel] = vis
        if mrope == '3d':     # Qwen2.5-VL M-RoPE (transformers 4.x; what the model was trained with)
            pos = rope_index(ids, mask, grid)
        else:                 # '1d': what diffusers + transformers 5.x compute (mm_token_type_ids not passed)
            pos = np.broadcast_to(np.arange(len(ids)), (3, len(ids))).copy()
        cos, sin = mrope_tables(pos)
        out = np.empty_like(x)
        if self.te.lib.longcat_te_lm(self.te.r, _p(np.ascontiguousarray(x)), len(ids), _p(cos), _p(sin),
                                     mask.ctypes.data_as(C.POINTER(C.c_int)), _p(out)):
            raise RuntimeError('te lm failed')
        return out[DROP_IDX:].copy()

    def close(self):
        self.te.lib.longcat_te_free(self.te.r)
        self.dit.close()


# ----------------------------------------------------------------------------------------------- VAE
LATENTS_MEAN = LATENTS_STD = None


def vae_stats():
    cfg = json.load(open(BASE / 'vae/config.json'))
    return (np.array(cfg['latents_mean'], np.float32)[:, None, None], np.array(cfg['latents_std'], np.float32)[:, None, None])


def wan_vae_file():
    """Diffusers decoder names -> the Wan names hip_qimg_vae_decode reads (header rewrite, same bytes)."""
    out = CACHE / 'qwen_image_vae_wan.safetensors'
    if out.is_file():
        return out
    st = St([str(VAE_FILE)])
    res = {'norm1.gamma': 'residual.0.gamma', 'conv1.': 'residual.2.', 'norm2.gamma': 'residual.3.gamma',
           'conv2.': 'residual.6.', 'conv_shortcut.': 'shortcut.'}

    def rn(k):
        if k.startswith('post_quant_conv.'):
            return 'conv2.' + k.split('.', 1)[1]
        if not k.startswith('decoder.'):
            return None
        s = k[len('decoder.'):]
        for a, b in (('conv_in.', 'conv1.'), ('norm_out.gamma', 'head.0.gamma'), ('conv_out.', 'head.2.'),
                     ('mid_block.attentions.0.', 'middle.1.')):
            if s.startswith(a):
                return 'decoder.' + b + s[len(a):]
        parts = s.split('.')
        if parts[0] == 'mid_block':                      # mid_block.resnets.{0,1}.x
            pre, rest = f'middle.{2 * int(parts[2])}', '.'.join(parts[3:])
        elif parts[0] == 'up_blocks':
            i = int(parts[1])
            if parts[2] == 'resnets':
                pre, rest = f'upsamples.{4 * i + int(parts[3])}', '.'.join(parts[4:])
            else:                                        # upsamplers.0.{resample.1,time_conv}.x
                return f'decoder.upsamples.{4 * i + 3}.' + '.'.join(parts[4:])
        else:
            raise KeyError(k)
        for a, b in res.items():
            if rest.startswith(a):
                rest = b + rest[len(a):]
                break
        return f'decoder.{pre}.{rest}'
    tensors = {}
    for k in st.keys():
        n = rn(k)
        if n:
            dt, shape, raw = st.raw(k)
            tensors[n] = (dt, np.frombuffer(raw, np.uint16).reshape(shape) if dt == 'BF16' else np.asarray(raw))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    write_st(tmp, tensors)
    tmp.replace(out)
    return out


class NativeVAE:
    def __init__(self, device=0, verbose=0):
        L = self.lib = C.CDLL(str(HERE / 'libhip_qimg_vae.so'))
        L.hip_qimg_init.restype = C.c_void_p
        L.hip_qimg_init.argtypes = [C.c_int, C.c_int]
        L.hip_qimg_load_vae.argtypes = [C.c_void_p, C.c_char_p]
        L.hip_qimg_vae_encode.argtypes = [C.c_void_p, C.c_char_p, FP, C.c_int, C.c_int, FP]
        L.hip_qimg_vae_decode.argtypes = [C.c_void_p, FP, C.c_int, C.c_int, FP]
        L.hip_qimg_free.argtypes = [C.c_void_p]
        self.r = L.hip_qimg_init(device, verbose)
        if not self.r:
            raise RuntimeError('hip_qimg_init failed')
        self.decoder_loaded = False

    def encode(self, rgb):
        """rgb [3,H,W] in [-1,1] -> posterior mean [16,H/8,W/8] (raw)."""
        rgb = np.ascontiguousarray(rgb, np.float32)
        _, H, W = rgb.shape
        out = np.empty((16, H // 8, W // 8), np.float32)
        if self.lib.hip_qimg_vae_encode(self.r, str(VAE_FILE).encode(), _p(rgb), H, W, _p(out)) != 0:
            raise RuntimeError('vae encode failed')
        return out

    def decode(self, z):
        """z [16,h,w] raw latent -> [3,8h,8w] (unclamped)."""
        if not self.decoder_loaded:
            if self.lib.hip_qimg_load_vae(self.r, str(wan_vae_file()).encode()) != 0:
                raise RuntimeError('vae load failed')
            self.decoder_loaded = True
        z = np.ascontiguousarray(z, np.float32)
        _, h, w = z.shape
        out = np.empty((3, h * 8, w * 8), np.float32)
        if self.lib.hip_qimg_vae_decode(self.r, _p(z), h, w, _p(out)) != 0:
            raise RuntimeError('vae decode failed')
        return out

    def close(self):
        if self.r:
            self.lib.hip_qimg_free(self.r)
            self.r = None


def preprocess(img, w, h):
    """VaeImageProcessor.preprocess for a PIL RGB image: Lanczos resize, [-1,1], CHW."""
    if img.size != (w, h):
        img = img.resize((w, h), Image.LANCZOS)
    return (np.asarray(img, np.float32) / 255.0 * 2.0 - 1.0).transpose(2, 0, 1).copy()


def pack(z):            # [16, H, W] -> [H/2*W/2, 64]
    c, h, w = z.shape
    return np.ascontiguousarray(z.reshape(c, h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2, 4).reshape(h // 2 * w // 2, c * 4))


def unpack(p, h, w):    # inverse of pack; h, w = latent size
    return np.ascontiguousarray(p.reshape(h // 2, w // 2, 16, 2, 2).transpose(2, 0, 3, 1, 4).reshape(16, h, w))


# ----------------------------------------------------------------------------------------------- LoRA
class Lora:
    """PEFT (`lora_A[.default].weight`), kohya (`lora_down.weight` + `.alpha`) keys -> {module: [(A, B, scale)]}."""
    def __init__(self, specs):
        self.by_module = {}
        self.specs = list(specs)
        for spec in specs:
            path, _, weight = spec.partition(':')
            weight = float(weight or 1.0)
            st = St([path])
            from longcat_quant import read_header
            meta = read_header(path)[0].get('__metadata__', {}) or {}
            peft_alpha = None
            if 'lora_adapter_metadata' in meta:
                m = json.loads(meta['lora_adapter_metadata'])
                peft_alpha = m.get('transformer.lora_alpha', m.get('lora_alpha'))
            keys = set(st.keys())
            n = 0
            for k in keys:
                for a_suf, b_suf in (('.lora_A.weight', '.lora_B.weight'), ('.lora_A.default.weight', '.lora_B.default.weight'),
                                     ('.lora_down.weight', '.lora_up.weight')):
                    if not k.endswith(a_suf) or k[:-len(a_suf)] + b_suf not in keys:
                        continue
                    mod = k[:-len(a_suf)]
                    A, B = st.f32(k), st.f32(mod + b_suf)
                    r = A.shape[0]
                    alpha = float(st.f32(mod + '.alpha').reshape(-1)[0]) if mod + '.alpha' in keys else (peft_alpha or r)
                    for pre in ('transformer.', 'diffusion_model.'):
                        mod = mod[len(pre):] if mod.startswith(pre) else mod
                    self.by_module.setdefault(mod, []).append((A, B, weight * alpha / r))
                    n += 1
            print(f'[lora] {path}: {n} modules, weight {weight}', file=sys.stderr)

    def ident(self):
        out = []
        for spec in self.specs:
            path, _, weight = spec.partition(':')
            s = os.stat(path)
            out.append([os.path.realpath(path), s.st_size, s.st_mtime, weight or '1.0'])
        return out


def build_stream_lora(lora, n_blocks=60):
    """Same file layout as qimg_edit_native.build_stream_lora (read by the runner via QIMG_STREAM_LORA)."""
    key = hashlib.sha256(json.dumps(['np1'] + lora.ident()).encode()).hexdigest()[:16]
    out = CACHE / f'lora_{key}.safetensors'
    meta = CACHE / f'lora_{key}.json'
    if out.is_file() and meta.is_file():
        return out, json.loads(meta.read_text())
    tensors, used = {}, set()
    for b in range(n_blocks):
        for suf in STREAM_SUFFIXES:
            name = f'transformer_blocks.{b}.{suf}'
            parts = lora.by_module.get(name)
            if not parts:
                continue
            down = np.concatenate([A for A, _, _ in parts], 0)
            up = np.concatenate([B * sc for _, B, sc in parts], 1)
            pad = (-down.shape[0]) % 32
            if pad:
                down = np.concatenate([down, np.zeros((pad, down.shape[1]), np.float32)], 0)
                up = np.concatenate([up, np.zeros((up.shape[0], pad), np.float32)], 1)
            tensors[name + '.lora_down'] = ('BF16', to_bf16(down))
            tensors[name + '.lora_up'] = ('BF16', to_bf16(up))
            used.add(name)
    mods = {m for m in lora.by_module if m.endswith(('img_mod.1', 'txt_mod.1'))}
    other = sorted(set(lora.by_module) - used - mods)
    if other:
        print(f'[lora] WARNING: {len(other)} modules not applied, e.g. {other[:4]}', file=sys.stderr)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    write_st(tmp, tensors)
    tmp.replace(out)
    info = dict(specs=lora.specs, streamed_linears=len(used), modulation_modules=len(mods), unapplied=other)
    meta.write_text(json.dumps(info, indent=1))
    return out, info


# ----------------------------------------------------------------------------------------------- modulation
def timestep_proj(t, dim=256):
    """diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)."""
    half = dim // 2
    freqs = np.exp(-math.log(10000) * np.arange(half, dtype=np.float32) / half)
    e = 1000.0 * np.asarray(t, np.float32)[:, None] * freqs[None]
    return np.concatenate([np.cos(e), np.sin(e)], 1).astype(np.float32)


def silu(x):
    with np.errstate(over="ignore"):
        return x / (1.0 + np.exp(-x))


class HostModulation:
    """Per-block img_mod / txt_mod vectors from the BF16 transformer weights (+ LoRA deltas), numpy, disk-cached."""
    def __init__(self, lora=None, source=BASE / 'transformer'):
        self.src = Path(source)
        self.lora = lora
        idx = self.src / 'diffusion_pytorch_model.safetensors.index.json'
        ident = [str(self.src.resolve()), os.path.getmtime(idx)] + (lora.ident() if lora else [])
        self.disk = CACHE / 'modcache' / hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:16]
        self.cache = {}
        self.n = 60

    @staticmethod
    def key(t):
        return round(float(np.float32(t)), 5)

    def prefetch(self, ts):
        ts = sorted({self.key(t) for t in ts} | {0.0})
        for t in ts:
            f = self.disk / f'{t:.5f}.npz'
            if t not in self.cache and f.is_file():
                with np.load(f) as z:
                    self.cache[t] = (z['img'], z['txt'])
        todo = [t for t in ts if t not in self.cache]
        if not todo:
            return
        st = St(sorted(glob.glob(str(self.src / '*.safetensors'))))
        g = lambda k: st.f32(k)
        pre = 'time_text_embed.timestep_embedder.'
        x = bf16r(timestep_proj(todo))
        h = bf16r(silu(bf16r(x @ g(pre + 'linear_1.weight').T + g(pre + 'linear_1.bias'))))
        temb = bf16r(h @ g(pre + 'linear_2.weight').T + g(pre + 'linear_2.bias'))
        xs = bf16r(silu(temb))                                                    # [T, 3072]
        res = {}
        for kind in ('img_mod', 'txt_mod'):
            outs = []
            for b in range(self.n):
                name = f'transformer_blocks.{b}.{kind}.1'
                y = xs @ g(name + '.weight').T + g(name + '.bias')
                for A, B, sc in (self.lora.by_module.get(name, []) if self.lora else []):
                    y += sc * ((xs @ A.T) @ B.T)
                outs.append(y.astype(np.float32))
            res[kind] = np.stack(outs, 1)                                         # [T, 60, 18432]
        self.disk.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(todo):
            self.cache[t] = (res['img_mod'][i], res['txt_mod'][i])
            tmp = self.disk / f'.{t:.5f}.{os.getpid()}.npz'
            np.savez(tmp, img=self.cache[t][0], txt=self.cache[t][1])
            tmp.replace(self.disk / f'{t:.5f}.npz')

    def __call__(self, t):
        k = self.key(t)
        if k not in self.cache or 0.0 not in self.cache:
            self.prefetch([k])
        return self.cache[k][0], self.cache[k][1], self.cache[0.0][0]


# ----------------------------------------------------------------------------------------------- DiT
class NativeDiT:
    """Torch-free ctypes wrapper for libhip_qimg.so (streamed GGUF / BF16)."""
    def __init__(self, path, mode='gguf', device=0, verbose=1):
        L = self.lib = C.CDLL(str(HERE / 'libhip_qimg.so'))
        L.hip_qimg_init.restype = C.c_void_p
        L.hip_qimg_init.argtypes = [C.c_int, C.c_int]
        L.hip_qimg_load_dit_bf16.argtypes = [C.c_void_p, C.c_char_p]
        L.hip_qimg_load_dit_gguf.argtypes = [C.c_void_p, C.c_char_p]
        L.hip_qimg_set_edit_layout.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_int]
        L.hip_qimg_dit_step.argtypes = [C.c_void_p, FP, C.c_int, FP, C.c_int, C.c_float, FP]
        L.hip_qimg_dit_step_pair.argtypes = [C.c_void_p, FP, C.c_int, FP, C.c_int, FP, FP, C.c_int, C.c_float, FP, FP]
        L.hip_qimg_set_mod_vectors.argtypes = [C.c_void_p, FP, FP, FP]
        L.hip_qimg_free.argtypes = [C.c_void_p]
        self.r = L.hip_qimg_init(device, verbose)
        if not self.r:
            raise RuntimeError('hip_qimg_init failed')
        load = L.hip_qimg_load_dit_gguf if mode == 'gguf' else L.hip_qimg_load_dit_bf16
        if load(self.r, str(path).encode()) != 0:
            raise RuntimeError(f'DiT load failed: {path}')
        self.layout = None

    def set_layout(self, shapes, zero_cond_t):
        fhw = tuple(int(v) for s in shapes for v in s)
        if fhw != self.layout:
            self.lib.hip_qimg_set_edit_layout(self.r, len(shapes), (C.c_int * len(fhw))(*fhw), int(zero_cond_t))
            self.layout = fhw

    def set_mod(self, img, txt, img0):
        self._keep = [np.ascontiguousarray(a, np.float32) for a in (img, txt, img0)]
        if self.lib.hip_qimg_set_mod_vectors(self.r, *[_p(a) for a in self._keep]) != 0:
            raise RuntimeError('set_mod_vectors failed')

    def step(self, tok, txt, t1000):
        tok, txt = np.ascontiguousarray(tok, np.float32), np.ascontiguousarray(txt, np.float32)
        out = np.zeros_like(tok)
        if self.lib.hip_qimg_dit_step(self.r, _p(tok), len(tok), _p(txt), len(txt), C.c_float(t1000), _p(out)):
            raise RuntimeError('dit step failed')
        return out

    def step_pair(self, tok, txt_a, txt_b, t1000):
        tok = np.ascontiguousarray(tok, np.float32)
        xa, xb = np.ascontiguousarray(txt_a, np.float32), np.ascontiguousarray(txt_b, np.float32)
        if len(xa) != len(xb):
            return self.step(tok, xa, t1000), self.step(tok, xb, t1000)
        oa, ob = np.zeros_like(tok), np.zeros_like(tok)
        if self.lib.hip_qimg_dit_step_pair(self.r, _p(tok), len(tok), _p(xa), len(xa), _p(tok), _p(xb), len(xb),
                                           C.c_float(t1000), _p(oa), _p(ob)):
            raise RuntimeError('dit step_pair failed')
        return oa, ob

    def close(self):
        if self.r:
            self.lib.hip_qimg_free(self.r)
            self.r = None


# ----------------------------------------------------------------------------------------------- scheduler
def schedule(n, seq_len):
    cfg = json.load(open(BASE / 'scheduler/scheduler_config.json'))
    m = (cfg['max_shift'] - cfg['base_shift']) / (cfg['max_image_seq_len'] - cfg['base_image_seq_len'])
    mu = seq_len * m + cfg['base_shift'] - m * cfg['base_image_seq_len']
    s = np.linspace(1.0, 1.0 / n, n).astype(np.float32).astype(np.float64)
    s = math.exp(mu) / (math.exp(mu) + (1.0 / s - 1.0))
    if cfg.get('shift_terminal'):
        om = 1.0 - s
        s = 1.0 - om / (om[-1] / (1.0 - cfg['shift_terminal']))
    sig = s.astype(np.float32)
    ts = sig * np.float32(1000.0)
    return ts, np.append(sig, np.float32(0.0))


def t_model(t):
    """The pipeline feeds (t.to(bf16) / 1000) in bf16 to the transformer."""
    return float(bf16r(bf16r(np.float32(t)).reshape(-1)[0] / np.float32(1000.0)).reshape(-1)[0])


# ----------------------------------------------------------------------------------------------- pipeline
def edit(image, prompt, negative=' ', *, steps=20, cfg=4.0, seed=0, loras=(), size=None, noise=None,
         device=0, log=print, dump=None, mrope='3d'):
    """image: PIL RGB. Returns (PIL image, info dict)."""
    timing, vram = {}, VramMonitor()
    info = dict(timing=timing, mrope=mrope, device_vram_baseline_mb=round(vram.base / 2**20))
    t0 = time.time()

    def mark(name, t):
        timing[name] = round(time.time() - t, 2)
        p, d = vram.stage()
        info[f'vram_peak_{name}_mb'] = round(p / 2**20)
        info[f'device_vram_peak_{name}_mb'] = round(d / 2**20)
        log(f'[{name}] {timing[name]:.1f}s, process VRAM peak {round(p / 2**20)} MiB (device {round(d / 2**20)} MiB)')

    W, H = size or calculate_dimensions(1024 * 1024, image.width / image.height)
    W, H = W // 16 * 16, H // 16 * 16
    vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, image.width / image.height)

    t = time.time()
    pe = PromptEncoder(device=device)
    vis, grid = pe.vision(PromptEncoder.condition_image(image))
    pos = pe.encode(prompt, vis, grid, mrope)
    neg = pe.encode(negative, vis, grid, mrope) if cfg > 1 else None
    pe.close()
    del pe
    mark('prompt_encode', t)

    t = time.time()
    mean, std = vae_stats()
    vae = NativeVAE(device=device)
    mu = vae.encode(preprocess(image, vw, vh))
    ref = pack((mu - mean) / std)
    vae.close()
    mark('vae_encode', t)

    t = time.time()
    lora = Lora(loras) if loras else None
    if lora:
        path, linfo = build_stream_lora(lora)
        os.environ['QIMG_STREAM_LORA'] = str(path)
        info['lora'] = linfo
    else:
        os.environ.pop('QIMG_STREAM_LORA', None)
    lh, lw = H // 8, W // 8
    n_img = (lh // 2) * (lw // 2)
    ts, sig = schedule(steps, n_img)
    mods = HostModulation(lora)
    mods.prefetch([t_model(v) for v in ts])
    mark('host_prep', t)

    t = time.time()
    os.environ['QIMG_HOST_MOD'] = '1'
    os.environ.setdefault('QIMG_DIT_VRAM_MB', '6144')
    dit = NativeDiT(GGUF, 'gguf', device=device)
    dit.set_layout([(1, lh // 2, lw // 2), (1, vh // 16, vw // 16)], True)
    mark('dit_load', t)

    t = time.time()
    if noise is None:
        noise = np.random.default_rng(seed).standard_normal((16, lh, lw), dtype=np.float32)
    lat = pack(noise.astype(np.float32))
    for i, tt in enumerate(ts):
        tm = t_model(tt)
        dit.set_mod(*mods(tm))
        tok = np.concatenate([lat, ref], 0)
        if neg is not None:
            pv, nv = dit.step_pair(tok, pos, neg, tm * 1000.0)
            pv, nv = pv[:n_img], nv[:n_img]
            comb = nv + cfg * (pv - nv)
            pred = comb * (np.linalg.norm(pv, axis=-1, keepdims=True) / np.linalg.norm(comb, axis=-1, keepdims=True))
        else:
            pred = dit.step(tok, pos, tm * 1000.0)[:n_img]
        lat = (lat + (sig[i + 1] - sig[i]) * pred).astype(np.float32)
        log(f'  step {i + 1}/{steps} t={tt:.1f} {time.time() - t:.1f}s')
    dit.close()
    del dit
    mark('denoise', t)
    info['s_per_step'] = round(timing['denoise'] / steps, 2)

    t = time.time()
    z = unpack(lat, lh, lw) * std + mean
    vae = NativeVAE(device=device)
    rgb = vae.decode(z)
    vae.close()
    mark('vae_decode', t)
    if dump:
        np.savez(dump, pos=pos, neg=neg if neg is not None else np.zeros(0), ref=ref, mu=mu, noise=noise, lat=lat, rgb=rgb)
    img = Image.fromarray((np.clip(rgb / 2 + 0.5, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8))
    timing['total'] = round(time.time() - t0, 2)
    info['vram_peak_mb'] = round(vram.peak / 2**20)
    info['device_vram_peak_mb'] = round(vram.dev_peak / 2**20)
    vram._stop = True
    return img, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', required=True, nargs='+')
    ap.add_argument('--out', required=True, nargs='+')
    ap.add_argument('--prompt', default='Neutral uniform lighting Preserve identity and composition')
    ap.add_argument('--negative', default='shadows, highlights, dramatic lighting, rim light, blur, different person, '
                                          'makeup, retouching, text')
    ap.add_argument('--lora', action='append', default=[], help='path[:weight]')
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--cfg', type=float, default=4.0)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--size', type=int, default=1024)
    ap.add_argument('--mrope', choices=('3d', '1d'), default='3d',
                    help="prompt-encoder image positions: 3d = Qwen2.5-VL M-RoPE; 1d = the installed diffusers/transformers-5 torch path")
    ap.add_argument('--dump', help='npz with intermediates (single image)')
    a = ap.parse_args()
    if len(a.image) != len(a.out):
        raise SystemExit('--image and --out need the same count')
    for src, dst in zip(a.image, a.out):
        img = Image.open(src).convert('RGB')
        out, info = edit(img, a.prompt, a.negative, steps=a.steps, cfg=a.cfg, seed=a.seed, loras=a.lora,
                         size=(a.size, a.size), dump=a.dump, mrope=a.mrope)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        out.save(dst)
        Path(dst).with_suffix('.json').write_text(json.dumps(dict(source=src, prompt=a.prompt, negative=a.negative,
                                                                 loras=a.lora, steps=a.steps, cfg=a.cfg, seed=a.seed, **info),
                                                            indent=1))
        print(json.dumps(info))


if __name__ == '__main__':
    main()
