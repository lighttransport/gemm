"""ctypes wrapper for libhip_longcat.so (no torch)."""
import ctypes as C
from pathlib import Path

import numpy as np

from longcat_host import Modulation, rope_tables

HERE = Path(__file__).resolve().parent
FP = C.POINTER(C.c_float)


def _p(a):
    if a is None:
        return None
    if not a.flags['C_CONTIGUOUS'] or a.dtype != np.float32:
        raise ValueError(f'expected C-contiguous float32, got {a.dtype} {a.flags["C_CONTIGUOUS"]=}')
    return a.ctypes.data_as(FP)


class LongCatDiT:
    def __init__(self, dit_path, model_dir, device=0, verbose=1, lib=HERE/'libhip_longcat.so'):
        self.lib = C.CDLL(str(lib))
        L = self.lib
        L.longcat_init.restype = C.c_void_p
        L.longcat_init.argtypes = [C.c_int, C.c_int]
        L.longcat_load_dit.argtypes = [C.c_void_p, C.c_char_p]
        L.longcat_load_lora.argtypes = [C.c_void_p, C.c_int, C.c_char_p, C.c_float]
        L.longcat_forward.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int), FP, C.c_int, FP, C.c_int,
                                      FP, FP, FP, FP, FP, FP, FP]
        self.r = L.longcat_init(device, verbose)
        if not self.r:
            raise RuntimeError('longcat_init failed')
        if dit_path is not None and L.longcat_load_dit(self.r, str(dit_path).encode()) != 0:
            raise RuntimeError(f'longcat_load_dit failed: {dit_path}')
        self.mod = Modulation(model_dir) if dit_path is not None else None

    def close(self):
        if self.r:
            self.lib.longcat_free.argtypes = [C.c_void_p]
            self.lib.longcat_free(self.r)
            self.r = None

    def load_lora(self, slot, path, scale):
        n = self.lib.longcat_load_lora(self.r, slot, str(path).encode(), float(scale))
        if n < 0:
            raise RuntimeError(f'load_lora failed: {path}')
        return n

    def forward(self, img, txt, ids, timestep, slots=None, dbg=False):
        """img [B, n_img, 64], txt [B, n_txt, 3584], ids [n_txt+n_img, 3] (txt then img), timestep = t/1000."""
        img = np.ascontiguousarray(img, np.float32)
        txt = np.ascontiguousarray(txt, np.float32)
        B, n_img, _ = img.shape
        n_txt = txt.shape[1]
        cos, sin = rope_tables(ids)
        d, s, o = self.mod.vectors(timestep)
        out = np.empty((B, n_img, 64), np.float32)
        blocks = np.empty((30, B*(n_txt+n_img), 3072), np.float32) if dbg else None
        sl = (C.c_int*B)(*slots) if slots is not None else None
        rc = self.lib.longcat_forward(self.r, B, sl, _p(img), n_img, _p(txt), n_txt, _p(cos), _p(sin),
                                      _p(d), _p(s), _p(o), _p(out), _p(blocks))
        if rc != 0:
            raise RuntimeError('longcat_forward failed')
        return (out, blocks) if dbg else out


class FluxVAEDecoder:
    """FLUX.1 16-ch AutoencoderKL decoder via the rdna4/flux2 HIP VAE (libhip_longcat_vae.so).
    decode() takes the *unscaled* latent the pipeline hands to vae.decode: z = lat/0.3611 + 0.1159."""

    def __init__(self, vae_path, device=0, verbose=0, wmma=True, lib=HERE/'libhip_longcat_vae.so'):
        L = self.lib = C.CDLL(str(lib))
        L.hip_flux2_init.restype = C.c_void_p
        L.hip_flux2_init.argtypes = [C.c_int, C.c_int]
        L.hip_flux2_load_vae.argtypes = [C.c_void_p, C.c_char_p]
        L.hip_flux2_set_vae_wmma.argtypes = [C.c_void_p, C.c_int]
        L.hip_flux2_vae_decode.argtypes = [C.c_void_p, FP, C.c_int, C.c_int, FP]
        self.r = L.hip_flux2_init(device, verbose)
        if not self.r or L.hip_flux2_load_vae(self.r, str(vae_path).encode()) != 0:
            raise RuntimeError(f'VAE load failed: {vae_path}')
        L.hip_flux2_set_vae_wmma(self.r, int(wmma))

    def decode(self, z):
        """z [16, h, w] -> image [3, 8h, 8w] in [-1, 1] (unclamped)."""
        z = np.ascontiguousarray(z, np.float32)
        c, h, w = z.shape
        out = np.empty((3, h*8, w*8), np.float32)
        if self.lib.hip_flux2_vae_decode(self.r, _p(z), h, w, _p(out)) != 0:
            raise RuntimeError('vae decode failed')
        return out

    def encode(self, vae_path, rgb):
        """rgb [3, H, W] in [-1, 1] -> posterior mean [16, H/8, W/8] (unscaled)."""
        L = self.lib
        L.longcat_vae_encode.argtypes = [C.c_void_p, C.c_char_p, FP, C.c_int, C.c_int, FP]
        rgb = np.ascontiguousarray(rgb, np.float32)
        _, H, W = rgb.shape
        out = np.empty((16, H//8, W//8), np.float32)
        if L.longcat_vae_encode(self.r, str(vae_path).encode(), _p(rgb), H, W, _p(out)) != 0:
            raise RuntimeError('vae encode failed')
        return out
