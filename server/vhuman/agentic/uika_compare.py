"""Compare paired single-image ear scores, excluding calibrated multi-view fits."""
import argparse
import csv
import json
from pathlib import Path

from .ear_bench import table


IDS = ('mh_000000', 'mh_000001', 'mh_000002', 'mh_000031', 'mh_000258')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", action="store_true")
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ref', help='run name to report deltas against, e.g. ear_bench_uika-flame')
    p.add_argument('--ids', nargs='+', default=list(IDS))
    p.add_argument('runs', type=Path, nargs='+')
    args = p.parse_args()
    rows = []
    for run in args.runs:
        cases = []
        for sid in args.ids:
            data = json.loads((run/sid/'bench.json').read_text())
            if data['subject'] != sid:
                raise ValueError(f'{sid}: benchmark ID mismatch')
            cases.append(data)
        for sid, items in [('mean', cases), *zip(args.ids, [[case] for case in cases])]:
            for method, metrics in table(items)[1]:
                if method in ('gnm', 'prior'):
                    rows.append(dict(run=run.name, subject=sid, ear=method, **metrics))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'ears.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'ears.json').write_text(json.dumps(rows, indent=2))
    lines = ['| Run | Ear | Error mm | Shape mm | IoU | Flips |',
             '|---|---|---:|---:|---:|---:|']
    for r in rows:
        if r['subject'] == 'mean':
            lines.append('| {run} | {ear} | {acc:.2f} | {shape_acc:.2f} | {iou:.3f} | {flipped:.1f} |'.format(**r))
    (args.out/'ears.md').write_text('\n'.join(lines)+'\n')
    print(*lines, sep='\n')
    if args.review:
        from .uika_review import review, regional_errors
        regional_errors(args.runs, args.ids, args.out)
        for sid in args.ids:
            review(args.runs, sid, args.out)
        summary(rows, args.out, args.ref)


def summary(rows, out, ref):
    """One row per run: means of ear and regional errors, with deltas against ``ref``."""
    import numpy as np
    with (out/'regions.csv').open() as f:
        regions = list(csv.DictReader(f))
    cols = [('gnm ear', 'gnm', 'acc'), ('prior ear', 'prior', 'acc'), ('prior shape', 'prior', 'shape_acc'),
            ('prior IoU', 'prior', 'iou'), ('flips', 'prior', 'flipped')]
    names = ['front_mm', 'temple_mm', 'orbital_mm', 'cheek_mm', 'ears_mm']
    table = {}
    for run in dict.fromkeys(r['run'] for r in rows):
        line = {}
        for label, ear, key in cols:
            line[label] = next(r[key] for r in rows if r['run'] == run and r['ear'] == ear and r['subject'] == 'mean')
        for n in names:
            line[n[:-3]] = float(np.mean([float(r[n]) for r in regions if r['run'] == run]))
        table[run] = line
    keys = list(next(iter(table.values())))
    lines = ['| run | '+' | '.join(keys)+' |', '|---|'+'---:|'*len(keys)]
    for run, line in table.items():
        cells = []
        for k in keys:
            cell = f'{line[k]:.3f}' if k == 'prior IoU' else f'{line[k]:.2f}'
            if ref in table and run != ref:
                d = line[k]-table[ref][k]
                cell += f' ({d:+.2f})'
            cells.append(cell)
        lines.append(f'| {run} | '+' | '.join(cells)+' |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    print(*lines, sep='\n')


if __name__ == '__main__':
    main()
