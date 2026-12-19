"""Compose a results PNG from uika_appearance projections of the MARCUS bench.

  python -m server.marcus.render_results [--appearance tmp/marcus_appearance] [--out tmp/marcus_results.png]

Per subject: one row per mode (reference first) over the five views, plus MARCUS's unwrap,
delit, albedo and aligned-albedo UV maps. Mean ±90°/front LPIPS per mode from scores.csv are
printed in the row labels.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

VIEWS = ('yaw_m90', 'yaw_m40', 'front', 'yaw_p40', 'yaw_p90')
MODES = ('gmr2', 'uika-flame', 'marcus', 'marcus-albedo', 'marcus-delight', 'marcus-unwrap',
         'marcusn', 'marcusn-albedo', 'marcusn-delight', 'marcusn-unwrap')
UV = ('unwrap.png', 'delight.png', 'albedo.png', 'albedo_align.png')


def lpips_table(path):
    acc = defaultdict(list)
    if path.exists():
        for r in csv.DictReader(path.open()):
            key = 'front' if r['view'] == 'front' else '90' if r['view'].endswith('90') else None
            if key:
                acc[(r['subject'], r['mode'], key)].append(float(r['lpips']))
                acc[('all', r['mode'], key)].append(float(r['lpips']))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('tmp'))
    p.add_argument('--appearance', type=Path, default=Path('tmp/marcus_appearance'))
    p.add_argument('--marcus', type=Path, default=Path('tmp/marcus_bench'))
    p.add_argument('--out', type=Path, default=Path('tmp/marcus_results.png'))
    p.add_argument('--size', type=int, default=256)
    a = p.parse_args()
    s, label = a.size, 150
    table = lpips_table(a.appearance/'scores.csv')
    sids = sorted(d.name for d in a.appearance.iterdir() if d.is_dir())
    modes = [m for m in MODES if all((a.appearance/sid/f'{m}_front.png').exists() for sid in sids)]
    rows_per = 1+len(modes)
    width = label+s*(len(VIEWS)+len(UV))
    sheet = Image.new('RGB', (width, 30+len(sids)*(rows_per*s+28)), '#171923')
    d = ImageDraw.Draw(sheet)
    summary = '   '.join(f"{m}: ±90 {table.get(('all', m, '90'), float('nan')):.4f} / front "
                           f"{table.get(('all', m, 'front'), float('nan')):.4f}" for m in modes)
    d.text((6, 8), f'LPIPS (mean over subjects)  {summary}', fill='white')
    y = 30
    for sid in sids:
        d.text((6, y+8), sid, fill='#ffd479')
        for j, v in enumerate(VIEWS):
            d.text((label+j*s+5, y+8), v, fill='white')
        for j, name in enumerate(UV):
            d.text((label+(len(VIEWS)+j)*s+5, y+8), f'UV {name[:-4]}', fill='white')
        y += 28
        for i, mode in enumerate(('reference', *modes)):
            yy = y+i*s
            if mode == 'reference':
                d.text((6, yy+s//2), 'reference', fill='white')
            else:
                d.text((6, yy+s//2-8), mode, fill='white')
                d.text((6, yy+s//2+8), f"±90 {table.get((sid, mode, '90'), float('nan')):.3f}", fill='#9ad')
                d.text((6, yy+s//2+22), f"front {table.get((sid, mode, 'front'), float('nan')):.3f}", fill='#9ad')
            for j, v in enumerate(VIEWS):
                src = (a.root/'ear_bench_gmr'/sid/'fixture'/f'{v}.png' if mode == 'reference'
                       else a.appearance/sid/f'{mode}_{v}.png')
                sheet.paste(Image.open(src).convert('RGB').resize((s, s)), (label+j*s, yy))
        for j, name in enumerate(UV):
            f = a.marcus/sid/name
            if f.exists():
                sheet.paste(Image.open(f).convert('RGB').resize((s, s)), (label+(len(VIEWS)+j)*s, y))
        y += rows_per*s
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print(a.out, sheet.size)


if __name__ == '__main__':
    main()
