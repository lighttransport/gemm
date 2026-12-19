"""Quantize the LongCat-Image DiT to 8 bits for the native RDNA4 runner. NumPy only (no torch).

Writes one safetensors file, holding:

  <lin>.weight   I8 or F8_E4M3 [n_out, n_in]   quantized linears: every block linear except modulation
  <lin>.wscale   F32 [n_out]                   per-output-channel weight scale
  <lin>.smooth   F32 [n_in]                    int8s only: SmoothQuant divisor. The runner uses
                                               x/smooth, and the weight is pre-multiplied by smooth.
  <lin>.bias     BF16 [n_out]
  everything else (x_embedder, context_embedder, time_embed, norm_out, proj_out, norms) BF16, unchanged.
  The modulation linears (norm1*.linear, single .norm.linear) are omitted: the runner gets host-computed
  modulation vectors (they depend only on the timestep), see modulation.py.

  python rdna4/longcat/tools/longcat_quant.py --format int8s --calib REF_DIR [--alpha 0.5] --out FILE
  python rdna4/longcat/tools/longcat_quant.py --format fp8 --out FILE
  python rdna4/longcat/tools/longcat_quant.py --format bf16 --out FILE   (original weights, no quantization)
"""
import argparse
import glob
import json
import struct
from pathlib import Path

import numpy as np

DT = {'BF16': (np.uint16, 2), 'F32': (np.float32, 4), 'I8': (np.int8, 1), 'F8_E4M3': (np.uint8, 1), 'F16': (np.float16, 2)}


def read_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n)), 8+n


class St:
    """Minimal memory-mapped safetensors reader (BF16 widened to float32)."""

    def __init__(self, paths):
        self.idx = {}
        for p in paths:
            h, off = read_header(p)
            mm = np.memmap(p, np.uint8, 'r')
            for k, v in h.items():
                if k != '__metadata__':
                    self.idx[k] = (mm, off, v)

    def keys(self):
        return self.idx.keys()

    def raw(self, k):
        mm, off, v = self.idx[k]
        a, b = v['data_offsets']
        return v['dtype'], v['shape'], mm[off+a:off+b]

    def f32(self, k):
        dt, shape, buf = self.raw(k)
        if dt == 'BF16':
            return (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return buf.view(DT[dt][0]).astype(np.float32).reshape(shape)


def to_bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round-to-nearest-even


def f32_to_e4m3(x):
    """Round-to-nearest-even float32 -> OCP e4m3fn bytes (saturating at ±448, no inf)."""
    x = np.clip(np.asarray(x, np.float32), -448.0, 448.0)
    sign = (np.signbit(x)).astype(np.uint8) << 7
    a = np.abs(x).astype(np.float64)
    out = np.zeros(a.shape, np.uint8)
    nz = a >= 2.0**-10  # below half the smallest subnormal (2^-9) rounds to 0
    e = np.floor(np.log2(np.where(nz, a, 1.0)))
    e = np.clip(e, -6, 8)  # normal exponents -6..8; below -6 -> subnormal grid with step 2^-9
    step = 2.0**(e-3)
    q = np.round(a/step)*step  # numpy round = half-to-even
    # re-normalise after rounding (mantissa overflow into next binade)
    e2 = np.floor(np.log2(np.where(q > 0, q, 1.0)))
    sub = q < 2.0**-6
    exp_field = np.where(sub, 0, np.clip(e2, -6, 8)+7).astype(np.int64)
    mant = np.where(sub, np.round(q/2.0**-9), np.round(q/2.0**np.clip(e2, -6, 8)*8)-8).astype(np.int64)
    out = ((exp_field << 3) | np.clip(mant, 0, 7)).astype(np.uint8)
    out[~nz | (q == 0)] = 0
    return out | sign


def e4m3_to_f32(b):
    b = np.asarray(b, np.uint8)
    s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF
    m = b & 7
    v = np.where(e == 0, m/8.0*2.0**-6, (1+m/8.0)*2.0**(e.astype(np.float64)-7))
    return (s*v).astype(np.float32)


def is_mod(k):
    return k.endswith('norm1.linear.weight') or k.endswith('norm1_context.linear.weight') or \
        ('single_transformer_blocks' in k and k.endswith('.norm.linear.weight'))


def is_block_linear(k, shape):
    return k.endswith('.weight') and len(shape) == 2 and 'transformer_blocks.' in k and not is_mod(k)


def load_calib(ref):
    """Merge per-pass calibration files: elementwise max of per-input-channel absmax."""
    acc = {}
    for f in sorted(Path(ref).glob('calib_*.npz')):
        with np.load(f) as z:
            for k in z.files:
                acc[k] = np.maximum(acc[k], z[k]) if k in acc else z[k].astype(np.float32)
    if not acc:
        raise SystemExit(f'no calib_*.npz under {ref}')
    return acc


def write_st(path, tensors):
    header, blobs, off = {}, [], 0
    for k, (dt, arr) in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        header[k] = {'dtype': dt, 'shape': list(arr.shape), 'data_offsets': [off, off+len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(',', ':')).encode()
    h += b' '*((8-len(h) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=Path('/mnt/nvme01/models/MARCUS-Avatar/LongCat-Image-Edit/transformer'))
    p.add_argument('--format', choices=['int8s', 'int8', 'fp8', 'bf16'], required=True)
    p.add_argument('--calib', type=Path, help='dir with calib_*.npz (int8s)')
    p.add_argument('--alpha', type=float, default=0.5, help='SmoothQuant migration strength')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    st = St(sorted(glob.glob(str(a.model/'*.safetensors'))))
    calib = load_calib(a.calib) if a.format == 'int8s' else None
    out, report = {}, []
    for k in sorted(st.keys()):
        dt, shape, _ = st.raw(k)
        if is_mod(k) or (is_mod(k.replace('.bias', '.weight')) and k.endswith('.bias')):
            continue
        if not is_block_linear(k, shape):
            out[k] = ('BF16', st.f32(k) if dt != 'BF16' else st.raw(k)[2].view(np.uint16).reshape(shape))
            if dt != 'BF16':
                out[k] = ('BF16', to_bf16(out[k][1]))
            continue
        base = k[:-len('.weight')]
        if a.format == 'bf16':  # original weights, unquantized (modulation still dropped)
            out[k] = ('BF16', st.raw(k)[2].view(np.uint16).reshape(shape))
            report.append((base, 0.0))
            continue
        w = st.f32(k)
        if a.format == 'int8s':
            amax_x = calib.get(base)
            if amax_x is None:
                raise SystemExit(f'missing calibration for {base}')
            amax_w = np.abs(w).max(0)
            smooth = np.clip(np.maximum(amax_x, 1e-5)**a.alpha/np.maximum(amax_w, 1e-5)**(1-a.alpha), 1e-2, 1e2)
            w = w*smooth[None, :]
            out[base+'.smooth'] = ('F32', smooth.astype(np.float32))
        scale = np.abs(w).max(1)/(127.0 if a.format.startswith('int8') else 448.0)
        scale = np.maximum(scale, 1e-12).astype(np.float32)
        if a.format.startswith('int8'):
            q = np.clip(np.round(w/scale[:, None]), -127, 127).astype(np.int8)
            deq = q.astype(np.float32)*scale[:, None]
            out[k] = ('I8', q)
        else:
            q = f32_to_e4m3(w/scale[:, None])
            deq = e4m3_to_f32(q)*scale[:, None]
            out[k] = ('F8_E4M3', q)
        out[base+'.wscale'] = ('F32', scale)
        err = np.linalg.norm(deq-w)/max(np.linalg.norm(w), 1e-12)
        report.append((base, float(err)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_st(a.out, out)
    errs = np.array([e for _, e in report])
    worst = sorted(report, key=lambda t: -t[1])[:5]
    meta = dict(format=a.format, alpha=a.alpha, n_quant=len(report), rel_err_mean=float(errs.mean()),
                rel_err_max=float(errs.max()), worst=worst)
    a.out.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
