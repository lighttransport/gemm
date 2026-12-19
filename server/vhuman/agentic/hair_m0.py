"""Hair M0 spike: synthetic round trip through Qwen-Image-Edit-2511 (Apache-2.0).

MetaHuman bench renders are bald, which gives a known bald ground truth. For each subject:
  1. haired  = edit(bald GT, "add <style> hair")      synthetic test input
  2. bald    = edit(haired, "make bald")              the step under test
  3. score bald against GT, and the hair mask from |haired - bald| against |haired - GT|.

See HAIR_RECONSTRUCTION_RESEARCH.md (M0). Measurements only; nothing here is a pipeline yet.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

STYLES = ('short curly black hair', 'long straight brown hair past the shoulders',
          'shoulder-length wavy blonde hair', 'a short undercut with dark hair', 'a tight high bun with black hair')
ADD = ('Add {style} to this person. Keep the face, identity, skin, ears where visible, pose, camera, lighting, '
       'clothing and the plain gray background exactly unchanged. Photorealistic natural hair.')
BALD = ('Make this person completely bald: remove all scalp hair so the bare skull and scalp skin are visible, '
        'with natural ears. Keep the face, identity, skin tone, eyebrows, pose, camera, lighting, clothing and the '
        'plain gray background exactly unchanged.')
NEG_ADD = 'blurry, hat, glasses, text, changed face, changed background'
NEG_BALD = 'blurry, hair, wig, hat, glasses, text, changed face, changed background, stubble shadow'


def load(p, size=1024):
    return np.asarray(Image.open(p).convert('RGB').resize((size, size), Image.Resampling.LANCZOS))


def diff_mask(a, b, thr=0.12):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32)).max(-1) / 255.
    m = d > thr
    try:  # light cleanup; scipy is in the vhuman envs
        from scipy import ndimage
        m = ndimage.binary_opening(m, iterations=2)
        m = ndimage.binary_closing(m, iterations=4)
        m = ndimage.binary_fill_holes(m)
    except ImportError:
        pass
    return m


def psnr(a, b, mask=None):
    e = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    e = e[mask] if mask is not None else e
    mse = float(e.mean()) if e.size else 0.
    return 99. if mse == 0 else 10 * np.log10(255. ** 2 / mse)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.


def metrics(gt, haired, bald):
    hair_gt = diff_mask(haired, gt)          # where hair was added (pseudo-GT, includes any edit drift)
    hair_pred = diff_mask(haired, bald)      # what the bald edit removed
    keep = ~(hair_gt | hair_pred)            # pixels that should not change at all
    return dict(hair_mask_iou=iou(hair_gt, hair_pred), hair_gt_frac=float(hair_gt.mean()),
                psnr_bald_vs_gt=psnr(bald, gt), psnr_bald_vs_gt_hair_region=psnr(bald, gt, hair_gt),
                psnr_bald_vs_gt_unchanged=psnr(bald, gt, keep), psnr_haired_vs_gt_unchanged=psnr(haired, gt, keep)), \
        hair_gt, hair_pred


def sheet(out, imgs):
    Image.fromarray(np.concatenate([np.asarray(Image.fromarray(i).resize((384, 384))) for i in imgs], 1)).save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='tmp/ear_bench_gmr')
    ap.add_argument('--subjects', nargs='*', default=None)
    ap.add_argument('--out', default='tmp/hair_m0')
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--seed', type=int, default=317)
    ap.add_argument('--backend', default=None)
    ap.add_argument('--mock', action='store_true', help='no model: identity edits, for wiring tests')
    a = ap.parse_args()
    bench, out = Path(a.bench), Path(a.out)
    subjects = a.subjects or sorted(p.name for p in bench.glob('mh_*') if (p / 'fixture/front.png').is_file())
    if a.mock:
        editor = lambda images, prompt, **k: (images[-1], 0.)
        meta = dict(generator='mock')
    else:
        from ..reconstruction.qwen_edit_backend import make_editor, LICENSE
        editor = make_editor(a.backend)
        meta = dict(getattr(editor, 'metadata', {}), license=LICENSE)
    rows = {}
    for i, s in enumerate(subjects):
        d = out / s; d.mkdir(parents=True, exist_ok=True)
        gt = load(bench / s / 'fixture/front.png'); Image.fromarray(gt).save(d / 'bald_gt.png')
        style = STYLES[i % len(STYLES)]
        if not (d / 'haired.png').is_file() or a.mock:
            img, t1 = editor([gt], ADD.format(style=style), steps=a.steps, seed=a.seed + i, size=1024, negative=NEG_ADD)
            Image.fromarray(img).save(d / 'haired.png')
        haired = load(d / 'haired.png')
        img, t2 = editor([haired], BALD, steps=a.steps, seed=a.seed + 100 + i, size=1024, negative=NEG_BALD)
        Image.fromarray(img).save(d / 'bald_pred.png')
        m, hg, hp = metrics(gt, haired, img)
        m.update(style=style, seconds=float(t2))
        Image.fromarray((hg * 255).astype(np.uint8)).save(d / 'hair_mask_gt.png')
        Image.fromarray((hp * 255).astype(np.uint8)).save(d / 'hair_mask_pred.png')
        sheet(d / 'sheet.png', [gt, haired, img, np.repeat((hg * 255).astype(np.uint8)[..., None], 3, -1),
                                np.repeat((hp * 255).astype(np.uint8)[..., None], 3, -1)])
        rows[s] = m
        print(s, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
        (out / 'summary.json').write_text(json.dumps(dict(editor=meta, prompts=dict(add=ADD, bald=BALD), subjects=rows), indent=1, default=str))


if __name__ == '__main__':
    main()
