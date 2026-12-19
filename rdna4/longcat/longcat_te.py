"""Host side of the native Qwen2.5-VL text encoder (numpy only): image -> pixel_values, vision RoPE and
window ids, embedding lookup, M-RoPE positions (HF get_rope_index), prompt slicing as in
LongCatImageEditPipeline._encode_prompt."""
import ctypes as C
import glob
from pathlib import Path

import numpy as np
from PIL import Image

from longcat_native import FP, _p

TE_DIR = '/mnt/nvme01/models/MARCUS-Avatar/LongCat-Image-Edit/text_encoder'
IMAGE_TOKEN, VISION_START = 151655, 151652
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
PATCH, TPATCH, MERGE, WINDOW = 14, 2, 2, 112


def smart_resize(h, w, factor=28, min_pixels=3136, max_pixels=12845056):
    hb, wb = round(h/factor)*factor, round(w/factor)*factor
    if hb*wb > max_pixels:
        beta = np.sqrt(h*w/max_pixels)
        hb, wb = int(np.floor(h/beta/factor))*factor, int(np.floor(w/beta/factor))*factor
    elif hb*wb < min_pixels:
        beta = np.sqrt(min_pixels/(h*w))
        hb, wb = int(np.ceil(h*beta/factor))*factor, int(np.ceil(w*beta/factor))*factor
    return hb, wb


def pixel_values(img):
    """PIL RGB -> (pixel_values [n, 1176], (gh, gw)), as Qwen2VLImageProcessor."""
    w, h = img.size
    hb, wb = smart_resize(h, w)
    if (hb, wb) != (h, w):
        img = img.resize((wb, hb), Image.BICUBIC)
    x = (np.asarray(img, np.float32)/255.0 - MEAN)/STD             # [H, W, 3]
    x = np.repeat(x.transpose(2, 0, 1)[None], TPATCH, 0)            # [2, 3, H, W]
    gh, gw = hb//PATCH, wb//PATCH
    x = x.reshape(1, TPATCH, 3, gh//MERGE, MERGE, PATCH, gw//MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(gh*gw, 3*TPATCH*PATCH*PATCH)), (gh, gw)


def _merged_order(gh, gw):
    """(h, w) of every patch in processor order (2x2 merge groups)."""
    hp = np.broadcast_to(np.arange(gh)[:, None], (gh, gw)).reshape(gh//2, 2, gw//2, 2).transpose(0, 2, 1, 3).ravel()
    wp = np.broadcast_to(np.arange(gw)[None, :], (gh, gw)).reshape(gh//2, 2, gw//2, 2).transpose(0, 2, 1, 3).ravel()
    return hp, wp


def vision_tables(gh, gw):
    hp, wp = _merged_order(gh, gw)
    inv = 1.0/(10000.0**(np.arange(0, 40, 2, dtype=np.float64)/40))   # 20 freqs (head_dim 80 -> rotary dim 40)
    rot = np.concatenate([hp[:, None]*inv, wp[:, None]*inv], 1)       # [n, 40]
    emb = np.concatenate([rot, rot], 1)                                # [n, 80]
    lw = gw//2
    ws = WINDOW//MERGE//PATCH                                          # 4 merged units per window side
    mh, mw = hp//2, wp//2
    win = (mh//ws)*((lw + ws - 1)//ws) + mw//ws
    return (np.ascontiguousarray(np.cos(emb), np.float32), np.ascontiguousarray(np.sin(emb), np.float32),
            np.ascontiguousarray(win, np.int32))


def rope_index(ids, mask, grid):
    """HF Qwen2_5_VL get_rope_index for one sequence with one image (t=1). -> [3, n] positions."""
    n = len(ids)
    pos = np.ones((3, n), np.int64)
    valid = np.nonzero(mask)[0]
    tok = ids[valid]
    gh, gw = grid[0]//MERGE, grid[1]//MERGE
    out, st = [], 0
    imgs = np.nonzero(tok == IMAGE_TOKEN)[0]
    if len(imgs):
        ed = imgs[0]
        text_len = ed - st
        out.append(np.broadcast_to(np.arange(text_len), (3, text_len)))
        st_idx = text_len
        hh = np.broadcast_to(np.arange(gh)[:, None], (gh, gw)).ravel()
        ww = np.broadcast_to(np.arange(gw)[None, :], (gh, gw)).ravel()
        out.append(np.stack([np.zeros(gh*gw, np.int64), hh, ww]) + st_idx)
        st = ed + gh*gw
    st_idx = out[-1].max() + 1 if out else 0
    rest = len(tok) - st
    out.append(np.broadcast_to(np.arange(rest), (3, rest)) + st_idx)
    pos[:, valid] = np.concatenate(out, 1)
    return pos


def mrope_tables(pos, theta=1e6, hd=128, section=(16, 24, 24)):
    inv = 1.0/(theta**(np.arange(0, hd, 2, dtype=np.float64)/hd))      # 64
    comp = np.repeat(np.arange(3), section)                             # freq j -> position component
    f = pos[comp, :].T.astype(np.float64)*inv[None, :]                 # [n, 64]
    emb = np.concatenate([f, f], 1)
    return np.ascontiguousarray(np.cos(emb), np.float32), np.ascontiguousarray(np.sin(emb), np.float32)


class Embeddings:
    def __init__(self, te_dir=TE_DIR):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent/'tools'))
        from longcat_quant import St
        self.st = St(sorted(glob.glob(str(Path(te_dir)/'*.safetensors'))))
        _, shape, raw = self.st.raw('model.embed_tokens.weight')
        self.tab = raw.view(np.uint16).reshape(shape)

    def __call__(self, ids):
        return (self.tab[ids].astype(np.uint32) << 16).view(np.float32)


class TextEncoder:
    def __init__(self, dit, path):
        """dit: longcat_native.LongCatDiT (its runner hosts the encoder)."""
        L = self.lib = dit.lib
        self.r = dit.r
        L.longcat_te_load.argtypes = [C.c_void_p, C.c_char_p]
        L.longcat_te_free.argtypes = [C.c_void_p]
        IP = C.POINTER(C.c_int)
        L.longcat_te_vision.argtypes = [C.c_void_p, FP, C.c_int, FP, FP, IP, FP]
        L.longcat_te_lm.argtypes = [C.c_void_p, FP, C.c_int, FP, FP, IP, FP]
        if L.longcat_te_load(self.r, str(path).encode()) != 0:
            raise RuntimeError(f'text encoder load failed: {path}')
        self.emb = Embeddings()

    def free(self):
        self.lib.longcat_te_free(self.r)

    def vision(self, pix, grid):
        cos, sin, win = vision_tables(*grid)
        out = np.empty((len(pix)//4, 3584), np.float32)
        ip = win.ctypes.data_as(C.POINTER(C.c_int))
        if self.lib.longcat_te_vision(self.r, _p(np.ascontiguousarray(pix, np.float32)), len(pix), _p(cos), _p(sin), ip, _p(out)):
            raise RuntimeError('te vision failed')
        return out

    def hidden(self, ids, mask, pix, grid):
        """ids/mask [n] -> final hidden states [n, 3584]."""
        ids = np.asarray(ids, np.int64)
        mask = np.asarray(mask, np.int32)
        x = self.emb(ids)
        img = np.nonzero(ids == IMAGE_TOKEN)[0]
        if len(img):
            x[img] = self.vision(pix, grid)
        cos, sin = mrope_tables(rope_index(ids, mask, grid))
        out = np.empty_like(x)
        if self.lib.longcat_te_lm(self.r, _p(np.ascontiguousarray(x)), len(ids), _p(cos), _p(sin),
                                  mask.ctypes.data_as(C.POINTER(C.c_int)), _p(out)):
            raise RuntimeError('te lm failed')
        return out
