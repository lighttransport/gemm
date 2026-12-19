"""Qwen-Image-Edit-2511 with the native RDNA4 mixed INT4/INT8 DiT (libhip_qimg.so) under diffusers.

diffusers' QwenImageEditPlusPipeline runs on cuda with a tiled VAE; the Qwen2.5-VL prompt/vision encoder
stays on the CPU and the caller passes embeddings (server/vhuman/reconstruction/qwen_edit_backend.NativeEditor).
The transformer is an empty meta-device shell whose forward() calls hip_qimg_set_edit_layout +
hip_qimg_dit_step; per-block modulation is computed exactly from host BF16 weights (HostModulation).
See EDIT_PORT_PLAN.md for the parity investigation behind this layout.
"""
import ctypes
import sys
import os
from pathlib import Path
import time

import numpy as np
import torch

LIB = Path(__file__).resolve().parent / 'libhip_qimg.so'


def pin_hip_runtime():
    """Point rocew at the HIP runtime this process already loaded (e.g. PyTorch's), so the runner and its plugins
    (SageAttention) share one runtime instance; two libamdhip64 builds in one process do not order each other's work."""
    if 'ROCEW_ROCM_LIB' in os.environ:
        return os.environ['ROCEW_ROCM_LIB']
    try:
        for line in open('/proc/self/maps'):
            path = line.split()[-1] if line.strip() else ''
            if '/libamdhip64.so' in path:
                os.environ['ROCEW_ROCM_LIB'] = str(Path(path).parent)
                return os.environ['ROCEW_ROCM_LIB']
    except OSError:
        pass
    return None

# Large quantized linears through hipBLASLt (libqimg_blaslt.so, built by `make libqimg_blaslt.so`): DiT 156.8 ->
# 142.1 s per 20-step CFG view, same image to 46.5 dB. Default on when the plugin is built; QIMG_BLASLT=0 disables.
if (Path(__file__).resolve().parent / 'libqimg_blaslt.so').is_file():
    os.environ.setdefault('QIMG_BLASLT', '1')

# No shipped MIOpen find-db for gfx1201 here ("fdb.txt unreadable"): every new process re-searched the VAE's
# conv3d kernels. Persist MIOpen's user db / kernel cache and use the fast find mode.
_MIOPEN_CACHE = Path(os.environ.get('QIMG_MIOPEN_CACHE', str(Path(__file__).resolve().parents[2] / 'tmp/miopen-cache')))
os.environ.setdefault('MIOPEN_USER_DB_PATH', str(_MIOPEN_CACHE / 'db'))
os.environ.setdefault('MIOPEN_CUSTOM_CACHE_DIR', str(_MIOPEN_CACHE / 'kernels'))
os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
for _d in ('db', 'kernels'):
    try:
        (_MIOPEN_CACHE / _d).mkdir(parents=True, exist_ok=True)
    except OSError:
        pass


class NativeDiT:
    def __init__(self, int4_path, device=0, verbose=1, mode='int4'):
        """mode 'int4': logical-INT4 pack file. mode 'bf16': diffusers BF16 transformer/ dir, streamed per block
        within QIMG_DIT_VRAM_MB (needs QIMG_HOST_MOD=1)."""
        pin_hip_runtime()
        self.lib = ctypes.CDLL(str(LIB))
        L = self.lib
        L.hip_qimg_init.restype = ctypes.c_void_p
        L.hip_qimg_init.argtypes = [ctypes.c_int, ctypes.c_int]
        L.hip_qimg_load_dit_int4.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.hip_qimg_load_dit_bf16.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.hip_qimg_load_dit_gguf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.hip_qimg_set_edit_layout.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        fp = ctypes.POINTER(ctypes.c_float)
        L.hip_qimg_dit_step.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, fp, ctypes.c_int, ctypes.c_float, fp]
        L.hip_qimg_dit_step_pair.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, fp, ctypes.c_int,
                                             fp, fp, ctypes.c_int, ctypes.c_float, fp, fp]
        L.hip_qimg_free.argtypes = [ctypes.c_void_p]
        L.hip_qimg_set_mod_vectors.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_float)] * 3
        self.r = L.hip_qimg_init(device, verbose)
        if not self.r:
            raise RuntimeError('hip_qimg_init failed')
        load = dict(bf16=L.hip_qimg_load_dit_bf16, gguf=L.hip_qimg_load_dit_gguf).get(mode, L.hip_qimg_load_dit_int4)
        if load(self.r, str(int4_path).encode()) != 0:
            raise RuntimeError(f'hip_qimg {mode} DiT load failed: {int4_path}')
        self.mode = mode
        self.layout = None
        self.seconds = 0.
        self.calls = 0

    def step(self, tokens, txt, t1000, img_shapes, zero_cond_t):
        """tokens [N,64] f32 (noisy + refs), txt [T,3584] f32 -> velocity [N,64] (ref rows meaningless)."""
        fhw = tuple(int(v) for s in img_shapes for v in s)
        if fhw != self.layout:
            arr = (ctypes.c_int * len(fhw))(*fhw)
            self.lib.hip_qimg_set_edit_layout(self.r, len(img_shapes), arr, int(zero_cond_t))
            self.layout = fhw
        tokens = np.ascontiguousarray(tokens, np.float32)
        txt = np.ascontiguousarray(txt, np.float32)
        out = np.zeros_like(tokens)
        fp = ctypes.POINTER(ctypes.c_float)
        started = time.time()
        rc = self.lib.hip_qimg_dit_step(self.r, tokens.ctypes.data_as(fp), len(tokens), txt.ctypes.data_as(fp),
                                        len(txt), ctypes.c_float(t1000), out.ctypes.data_as(fp))
        self.seconds += time.time() - started
        if rc != 0:
            raise RuntimeError('hip_qimg_dit_step failed')
        return out

    def step_pair(self, tokens_a, txt_a, tokens_b, txt_b, t1000, img_shapes, zero_cond_t):
        """Two CFG states (same token shapes) through one streamed block pass. Returns (velocity_a, velocity_b)."""
        if tokens_a.shape != tokens_b.shape:
            raise ValueError('paired CFG states must have the same image token shape')
        fhw = tuple(int(v) for s in img_shapes for v in s)
        if fhw != self.layout:
            arr = (ctypes.c_int * len(fhw))(*fhw)
            self.lib.hip_qimg_set_edit_layout(self.r, len(img_shapes), arr, int(zero_cond_t))
            self.layout = fhw
        ta = np.ascontiguousarray(tokens_a, np.float32)
        xa = np.ascontiguousarray(txt_a, np.float32)
        tb = np.ascontiguousarray(tokens_b, np.float32)
        xb = np.ascontiguousarray(txt_b, np.float32)
        oa, ob = np.zeros_like(ta), np.zeros_like(tb)
        fp = ctypes.POINTER(ctypes.c_float)
        started = time.time()
        rc = self.lib.hip_qimg_dit_step_pair(
            self.r, ta.ctypes.data_as(fp), len(ta), xa.ctypes.data_as(fp), len(xa),
            tb.ctypes.data_as(fp), xb.ctypes.data_as(fp), len(xb), ctypes.c_float(t1000),
            oa.ctypes.data_as(fp), ob.ctypes.data_as(fp))
        self.seconds += time.time() - started
        if rc != 0:
            raise RuntimeError('hip_qimg_dit_step_pair failed')
        return oa, ob

    def set_mod_vectors(self, img, txt, img0):
        fp = ctypes.POINTER(ctypes.c_float)
        ptr = lambda a: None if a is None else np.ascontiguousarray(a, np.float32).ctypes.data_as(fp)
        keep = [np.ascontiguousarray(a, np.float32) if a is not None else None for a in (img, txt, img0)]
        if self.lib.hip_qimg_set_mod_vectors(self.r, *[None if a is None else a.ctypes.data_as(fp) for a in keep]) != 0:
            raise RuntimeError('hip_qimg_set_mod_vectors failed')

    def close(self):
        if self.r:
            self.lib.hip_qimg_free(self.r)
            self.r = None


def tkey(t):
    """Cache key for a timestep: the forward sees float32 t/1000, the scheduler list is double."""
    return round(float(np.float32(float(t))), 5)


class HostModulation:
    """Exact BF16 modulation vectors (img_mod / txt_mod per block) computed off the INT4 DiT.

    RTN-INT4 modulation weights dominated the native edit error (late-step rel_l2 21% -> 2% with BF16 mods), but
    6.8 B parameters do not fit beside the DiT. Mods are a mat-vec on the timestep embedding only, so the BF16
    weights stay in host RAM, are streamed per block to the GPU, and the vectors are cached per timestep.
    """

    def __init__(self, base, source=None, loras=(), cache_dir=None):
        """source: BF16 transformer dir (index + shards); default <base>/transformer. loras: 'path[:weight]' specs whose
        img_mod.1 / txt_mod.1 deltas are merged here (the INT4 pack carries the rest of the same LoRA).

        The vectors depend only on the timestep (and the merged LoRA), so they are also cached on disk under
        cache_dir (default <repo>/tmp/qimg-modcache), keyed by the source and LoRA files. The 13.6 GB of BF16
        modulation weights are read only when a timestep misses that cache."""
        import hashlib, json, os
        self.tdir = Path(source) if source else Path(base) / 'transformer'
        self.loras = list(loras)
        self.gguf = None
        if self.tdir.suffix == '.gguf':   # quantized source: dequantize the mod/time-embed tensors on the host
            from gguf import GGUFReader
            self.gguf = {t.name: t for t in GGUFReader(str(self.tdir)).tensors}
            self.where = {k: None for k in self.gguf}
            stamp = self.tdir
        else:
            self.where = json.load(open(self.tdir / 'diffusion_pytorch_model.safetensors.index.json'))['weight_map']
            stamp = self.tdir / 'diffusion_pytorch_model.safetensors.index.json'
        self.n = 1 + max(int(k.split('.')[1]) for k in self.where if k.startswith('transformer_blocks.'))
        ident = [str(self.tdir.resolve()), os.path.getmtime(stamp)]
        for spec in self.loras:
            path, _, weight = spec.partition(':')
            st = os.stat(path); ident.append([os.path.realpath(path), st.st_size, st.st_mtime, weight or '1.0'])
        key = hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:16]
        root = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[2] / 'tmp/qimg-modcache'
        self.disk = root / key
        self.w = None; self.emb = None; self.merged = None
        self.cache = {}
        self.stats = dict(disk_hits=0, computed=0)

    def _get(self, name, files={}):
        if self.gguf is not None:
            from gguf import dequantize
            t = self.gguf[name]
            a = dequantize(t.data, t.tensor_type).reshape([int(v) for v in reversed(t.shape)])
            return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(torch.bfloat16)
        from safetensors import safe_open
        f = self.where[name]
        if f not in files:
            files[f] = safe_open(str(self.tdir / f), 'pt', 'cpu')
        return files[f].get_tensor(name)

    def _load_weights(self):
        from diffusers.models.embeddings import Timesteps, TimestepEmbedding
        self.proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)
        self.emb = TimestepEmbedding(in_channels=256, time_embed_dim=3072)
        self.emb.load_state_dict({k.split('timestep_embedder.', 1)[1]: self._get(k) for k in self.where
                                  if k.startswith('time_text_embed.timestep_embedder.')})
        self.emb = self.emb.to('cuda', torch.bfloat16)
        self.w = {kind: [(self._get(f'transformer_blocks.{b}.{kind}.1.weight'), self._get(f'transformer_blocks.{b}.{kind}.1.bias'))
                         for b in range(self.n)] for kind in ('img_mod', 'txt_mod')}
        self.merged = 0
        if self.loras:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent / 'tools'))
            from svdquant_from_bf16 import LoraMerge
            merge = LoraMerge(self.loras)
            for kind in ('img_mod', 'txt_mod'):
                for b in range(self.n):
                    name = f'transformer_blocks.{b}.{kind}.1'
                    if name in merge.by_module:
                        w, bias = self.w[kind][b]
                        self.w[kind][b] = (merge.apply(name, w.float()).to(w.dtype), bias)
                        self.merged += 1

    @torch.no_grad()
    def prefetch(self, ts):
        """Load cached vectors from disk; compute the rest in one pass over the streamed weights and store them."""
        ts = sorted({tkey(t) for t in ts} | {0.0})
        for t in [t for t in ts if t not in self.cache]:
            f = self.disk / f'{t:.5f}.npz'
            if f.is_file():
                with np.load(f) as z:
                    self.cache[t] = (z['img'], z['txt']); self.stats['disk_hits'] += 1
        todo = [t for t in ts if t not in self.cache]
        if not todo:
            return
        if self.w is None:
            self._load_weights()
        x = torch.nn.functional.silu(self.emb(self.proj(torch.tensor(todo, device='cuda')).to(torch.bfloat16)))
        res = {}
        for kind in ('img_mod', 'txt_mod'):
            res[kind] = torch.stack([torch.nn.functional.linear(x, w.to('cuda', non_blocking=True), b.to('cuda')).float()
                                     for w, b in self.w[kind]], 1).cpu().numpy()          # [len(todo), n_blocks, 6*dim]
        self.disk.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(todo):
            self.cache[t] = (res['img_mod'][i], res['txt_mod'][i]); self.stats['computed'] += 1
            tmp = self.disk / f'.{t:.5f}.{os.getpid()}.npz'
            np.savez(tmp, img=self.cache[t][0], txt=self.cache[t][1]); tmp.replace(self.disk / f'{t:.5f}.npz')

    def release(self):
        """Drop the BF16 weights once the schedule's vectors are cached."""
        self.w = None

    def __call__(self, t):
        key = tkey(t)
        if key not in self.cache or 0.0 not in self.cache:
            self.prefetch([key])
        return self.cache[key][0], self.cache[key][1], self.cache[0.0][0]


STREAM_SUFFIXES = ('attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'attn.add_q_proj', 'attn.add_k_proj',
                   'attn.add_v_proj', 'attn.to_add_out', 'img_mlp.net.0.proj', 'img_mlp.net.2', 'txt_mlp.net.0.proj',
                   'txt_mlp.net.2')


def build_stream_lora(specs, n_blocks=60, cache_dir=None):
    """LoRA specs ('path[:weight]') -> one BF16 safetensors with per-linear lora_down [r,in] and scale-folded lora_up
    [out,r] for the 12 streamed linears of each block (several LoRAs concatenated along r, padded to r % 32 == 0),
    read by the streamed runner via QIMG_STREAM_LORA. Modulation-layer deltas are merged by HostModulation instead.
    Returns (path, info); the file is cached by the specs' paths, sizes, mtimes and weights."""
    import hashlib, json
    ident = []
    for spec in specs:
        path, _, weight = spec.partition(':')
        st = os.stat(path); ident.append([os.path.realpath(path), st.st_size, st.st_mtime, weight or '1.0'])
    key = hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:16]
    root = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[2] / 'tmp/qimg-loracache'
    out = root / f'{key}.safetensors'; meta = root / f'{key}.json'
    if out.is_file() and meta.is_file():
        return out, json.loads(meta.read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'tools'))
    from svdquant_from_bf16 import LoraMerge
    from safetensors.torch import save_file
    merge = LoraMerge(specs)
    tensors = {}; used = set()
    for b in range(n_blocks):
        for suf in STREAM_SUFFIXES:
            name = f'transformer_blocks.{b}.{suf}'
            parts = merge.by_module.get(name)
            if not parts:
                continue
            down = torch.cat([A for A, _, _ in parts], 0)
            up = torch.cat([B * sc for _, B, sc in parts], 1)
            pad = (-down.shape[0]) % 32
            if pad:
                down = torch.cat([down, down.new_zeros(pad, down.shape[1])], 0)
                up = torch.cat([up, up.new_zeros(up.shape[0], pad)], 1)
            tensors[name + '.lora_down'] = down.to(torch.bfloat16).contiguous()
            tensors[name + '.lora_up'] = up.to(torch.bfloat16).contiguous()
            used.add(name)
    mod_names = {m for m in merge.by_module if m.endswith(('img_mod.1', 'txt_mod.1'))}
    other = sorted(set(merge.by_module) - used - mod_names)
    if other:
        print(f'[lora] WARNING: {len(other)} LoRA modules not applied by the streamed DiT, e.g. {other[:4]}', file=sys.stderr)
    root.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f'.{os.getpid()}.tmp')
    save_file(tensors, str(tmp)); tmp.replace(out)
    info = dict(specs=list(specs), streamed_linears=len(used), modulation_modules=len(mod_names), unapplied=other,
                bytes=sum(t.numel() * 2 for t in tensors.values()))
    meta.write_text(json.dumps(info, indent=1))
    return out, info


def paired_denoise(pipe, *, image, prompt_embeds, prompt_embeds_mask, negative_prompt_embeds,
                   negative_prompt_embeds_mask, true_cfg_scale, height, width,
                   num_inference_steps, sigmas=None, latents=None, generator=None):
    """The Edit-Plus call path with the two CFG views run in one streamed block pass.

    Image preprocessing, the scheduler, true-CFG rescaling and VAE decode follow the installed
    QwenImageEditPlusPipeline; only the transformer invocation is paired. The prompt encoder is not used:
    callers pass prompt embeddings. init_image/strength reductions arrive as explicit latents + sigmas.
    """
    import numpy as np
    import torch
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        calculate_dimensions, calculate_shift, retrieve_timesteps, VAE_IMAGE_SIZE)
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import QwenImagePipelineOutput

    if negative_prompt_embeds is None or true_cfg_scale <= 1:
        raise ValueError('paired denoise needs CFG with a negative prompt embedding')
    if prompt_embeds.shape[0] != 1 or negative_prompt_embeds.shape[0] != 1:
        raise ValueError('paired denoise supports batch size 1')
    multiple_of = pipe.vae_scale_factor * 2
    height = (height or 1024) // multiple_of * multiple_of
    width = (width or 1024) // multiple_of * multiple_of
    device = pipe._execution_device
    budget = int(os.environ.get('QIMG_VRAM_BUDGET_MB', '0') or 0)
    cpu_vae = os.environ.get('QIMG_VAE_CPU', '1' if 0 < budget <= 4096 else '0') != '0'
    if cpu_vae:
        # The tiled torch VAE uses ~9 GB at 1024², more than an 8 GiB process budget beside other GPU users.
        pipe.vae.to('cpu')
        torch.cuda.empty_cache()

    images = image if isinstance(image, list) else [image]
    vae_images, vae_image_sizes = [], []
    for img in images:
        image_width, image_height = img.size
        vae_width, vae_height = calculate_dimensions(VAE_IMAGE_SIZE, image_width / image_height)
        vae_image_sizes.append((vae_width, vae_height))
        vae_images.append(pipe.image_processor.preprocess(img, vae_height, vae_width).unsqueeze(2))

    num_channels_latents = pipe.transformer.config.in_channels // 4
    if cpu_vae:
        # prepare_latents moves reference images to the device passed in, which would run VAE encode on the GPU.
        latents, _ = pipe.prepare_latents(
            None, 1, num_channels_latents, height, width, prompt_embeds.dtype,
            device, generator, latents)
        packed = []
        with torch.no_grad():
            for vi in vae_images:
                vi = vi.to(dtype=pipe.vae.dtype)   # already on the CPU
                z = pipe._encode_vae_image(vi, generator)
                c, h, w = z.shape[1], z.shape[3], z.shape[4]
                packed.append(pipe._pack_latents(z, 1, c, h, w))
        image_latents = torch.cat(packed, dim=1).to(device=device, dtype=prompt_embeds.dtype)
    else:
        latents, image_latents = pipe.prepare_latents(
            vae_images, 1, num_channels_latents, height, width, prompt_embeds.dtype,
            device, generator, latents)
    img_shapes = [[
        (1, height // pipe.vae_scale_factor // 2, width // pipe.vae_scale_factor // 2),
        *[(1, vae_height // pipe.vae_scale_factor // 2, vae_width // pipe.vae_scale_factor // 2)
          for vae_width, vae_height in vae_image_sizes],
    ]]

    if budget <= 8192:
        torch.cuda.empty_cache()   # let the paired block workspace reuse torch's VAE-encode cache
    if sigmas is None:
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    cfg = pipe.scheduler.config
    mu = calculate_shift(latents.shape[1], cfg.get('base_image_seq_len', 256), cfg.get('max_image_seq_len', 4096),
                         cfg.get('base_shift', .5), cfg.get('max_shift', 1.15))
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    def text_for(mask, emb):
        e = emb[0] if emb.ndim == 3 else emb
        if mask is not None:
            m = mask[0] if mask.ndim == 2 else mask
            e = e[m.bool()]
        return np.ascontiguousarray(e.float().cpu().numpy(), np.float32)

    pos_txt, neg_txt = text_for(prompt_embeds_mask, prompt_embeds), text_for(negative_prompt_embeds_mask, negative_prompt_embeds)
    mods = getattr(pipe, 'host_mod', None)
    if mods is not None:
        mods.prefetch([float(v) / 1000.0 for v in timesteps])
    native = pipe.native
    zero_cond_t = bool(getattr(pipe.transformer, 'config', {}).get('zero_cond_t', False))
    shapes = [tuple(int(v) for v in s) for s in img_shapes[0]]
    pipe.scheduler.set_begin_index(0)
    bf16 = torch.bfloat16

    with torch.no_grad():
        for i, t in enumerate(timesteps):
            model_input = latents if image_latents is None else torch.cat([latents, image_latents], dim=1)
            # The pipeline passes timestep/1000 as bf16 to the transformer; match its rounding for mods and RoPE.
            tm = (t.expand(1).to(latents.dtype) / 1000)[0]
            if mods is not None:
                native.set_mod_vectors(*mods(float(tm)))
            img = model_input[0].float().cpu().numpy()
            pos_v, neg_v = native.step_pair(img, pos_txt, img, neg_txt, float(tm) * 1000.0, shapes, zero_cond_t)
            n_img = latents.shape[1]
            pos = torch.from_numpy(pos_v[:n_img]).to(device=device, dtype=bf16)[None]
            neg = torch.from_numpy(neg_v[:n_img]).to(device=device, dtype=bf16)[None]
            comb = neg + true_cfg_scale * (pos - neg)
            cond_norm = torch.norm(pos, dim=-1, keepdim=True)
            noise_norm = torch.norm(comb, dim=-1, keepdim=True)
            pred = comb * (cond_norm / noise_norm)
            latents_dtype = latents.dtype
            latents = pipe.scheduler.step(pred, t, latents, return_dict=False)[0]
            if latents.dtype != latents_dtype and torch.backends.mps.is_available():
                latents = latents.to(latents_dtype)

        latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor).to(pipe.vae.dtype)
        latents_mean = (torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1)
                        .to(latents.device, latents.dtype))
        latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype)
        latents = latents / latents_std + latents_mean
        if cpu_vae:
            # Decode on the host (slower) and put the weights back for the next call's image encode.
            latents = latents.to('cpu')
            torch.cuda.empty_cache()
            image = pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = pipe.image_processor.postprocess(image, output_type='pil')
            pipe.vae.to(device)
            torch.cuda.empty_cache()
        else:
            image = pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = pipe.image_processor.postprocess(image, output_type='pil')
    return QwenImagePipelineOutput(images=image)


def load_pipeline(base, int4_path, *, zero_cond_t=None, mod_source=None, mod_loras=(), mode='int4'):
    """Edit-Plus pipeline (cuda device, tiled cuda VAE, CPU text encoder) whose transformer forward is NativeDiT.

    This is the GGUF editor's flow, which preserved identity; an earlier CPU-device flow with VAE/vision
    wrappers lost it even with a correct DiT. Prompts must be encoded by the caller on the CPU.
    """
    from accelerate import init_empty_weights
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    config = QwenImageTransformer2DModel.load_config(str(Path(base) / 'transformer'))
    with init_empty_weights():
        shell = QwenImageTransformer2DModel.from_config(config).to(torch.bfloat16)
    zc = bool(config.get('zero_cond_t', False)) if zero_cond_t is None else zero_cond_t
    host_mod = os.environ.setdefault('QIMG_HOST_MOD', '1') == '1'   # read by hip_qimg_load_dit_int4
    if mode in ('bf16', 'gguf') and not host_mod:
        raise ValueError('the BF16 streamed DiT needs QIMG_HOST_MOD=1')
    lora_info = None
    if mode in ('bf16', 'gguf'):
        if mod_loras:
            lora_path, lora_info = build_stream_lora(list(mod_loras))
            os.environ['QIMG_STREAM_LORA'] = str(lora_path)
        else:
            os.environ.pop('QIMG_STREAM_LORA', None)
    native = NativeDiT(int4_path, mode=mode)
    mods = HostModulation(base, mod_source, mod_loras) if host_mod else None
    holder = {}

    def forward(hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, timestep=None,
                img_shapes=None, txt_seq_lens=None, guidance=None, attention_kwargs=None, return_dict=True, **_):
        outs = []
        native.calls += 1
        for b in range(hidden_states.shape[0]):
            txt = encoder_hidden_states[b]
            if encoder_hidden_states_mask is not None:   # drop padding: native attention has no mask
                txt = txt[encoder_hidden_states_mask[b].bool()]
            if mods is not None:
                sched = getattr(holder.get('pipe'), 'scheduler', None)
                ts = getattr(sched, 'timesteps', None)
                if ts is not None and tkey(timestep[b]) not in mods.cache:
                    mods.prefetch([float(v) / 1000.0 for v in ts])   # whole schedule in one weight pass
                native.set_mod_vectors(*mods(float(timestep[b])))
            v = native.step(hidden_states[b].float().cpu().numpy(), txt.float().cpu().numpy(),
                            float(timestep[b]) * 1000.0, img_shapes[b], zc)
            outs.append(torch.from_numpy(v))
            dump = os.environ.get('QIMG_EDIT_DUMP')
            want = int(os.environ.get('QIMG_EDIT_DUMP_CALL', '1'))   # 1-based DiT call to dump (CFG: 2 per step)
            if dump and native.calls == want and not Path(dump).exists():   # parity oracle inputs/outputs
                np.savez(dump, tokens=hidden_states[b].float().cpu().numpy(), txt=txt.float().cpu().numpy(),
                         timestep=float(timestep[b]), img_shapes=np.array(img_shapes[b]), out=v)
        out = torch.stack(outs).to(hidden_states.device, hidden_states.dtype)
        return Transformer2DModelOutput(sample=out) if return_dict else (out,)

    shell.forward = forward
    pipe = QwenImageEditPlusPipeline.from_pretrained(str(base), transformer=shell, torch_dtype=torch.bfloat16)
    pipe.vae.to('cuda'); pipe.vae.enable_tiling()
    budget = int(os.environ.get('QIMG_VRAM_BUDGET_MB', '0') or 0)
    tile = int(os.environ.get('QIMG_VAE_TILE', '192' if 0 < budget <= 8192 else '0'))
    if tile:
        pipe.vae.enable_tiling(tile_sample_min_height=tile, tile_sample_min_width=tile)
    type(pipe)._execution_device = property(lambda self: torch.device('cuda'))
    pipe.native = native
    pipe.host_mod = mods
    pipe.stream_lora = lora_info
    holder['pipe'] = pipe
    return pipe
