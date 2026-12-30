"""Filter, encode, verify and compare a sampled Cycles portrait sequence."""
import argparse
import base64
import json
from pathlib import Path

import cv2

from .eye_movie import encode
from .eye_temporal import process


def gallery(folder, previous, stage, step, previous_step):
    html = ['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<style>body{background:#14191e;color:#ebe8df;font:16px system-ui;max-width:1480px;margin:4vw auto;padding:0 3vw}
section{display:grid;grid-template-columns:1fr 1fr;gap:1em}figure{margin:0}img{width:100%}
h2{font-size:18px;margin:2em 0 .5em}figcaption{color:#89dcc5}</style>''',
            f'<title>P{stage} eye review</title><h1>P{stage} · Portrait study</h1>',
            '<p>Matched poses. Each caption gives the native render size. The movie frames include temporal filtering.</p>']

    def pair(title, images):
        html.append(f'<h2>{title}</h2><section>')
        for label, path in images:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(path)
            h, w = image.shape[:2]
            uri = base64.b64encode(path.read_bytes()).decode()
            html.append(f'<figure><img src="data:image/png;base64,{uri}" alt="{label} {title}">'
                        f'<figcaption>{label} · {w} × {h}</figcaption></figure>')
        html.append('</section>')

    for frame in (1, 25, 37, 41, 73, 83, 95, 117, 135):
        rows = [(f'P{stage-i*(2 if stage >= 20 else 1)}', root/'render'/f'{(frame-1)//stride+1:04d}.png')
                for i, root, stride in [(1, previous, previous_step), (0, folder, step)]]
        if frame <= 95 or all(path.exists() for _, path in rows):
            pair(f'Frame {frame}', rows)
    if stage in (14, 15, 16, 17, 18, 20, 22, 24):
        for title, first, second in [('Convergence and partial blink', 217, 229),
                                     ('Double blink', 273, 283)]:
            pair(title, [(f'Frame {frame}', folder/'render'/f'{(frame-1)//step+1:04d}.png')
                         for frame in (first, second)])
    if stage == 7:
        pair('Additional fixation and blink', [('Gaze change', folder/'render'/f'{116//step+1:04d}.png'),
                                               ('Closure', folder/'render'/f'{126//step+1:04d}.png')])
    if stage == 8 and (folder/'reference/source.png').exists():
        pair('Fitted camera', [('P7', previous/'reference/source.png'), ('P8', folder/'reference/source.png')])
    if stage == 9:
        for label in ('novel_-78', 'novel_80', 'heldout_hdr'):
            pair(label.replace('_', ' '), [(f'{s} samples', previous/'reference'/f'{label}_{s}.png')
                                          for s in (6, 32)])
        pair('Native macro references', [('1080p', previous/'reference/macro_1080.png'),
                                         ('4K', previous/'reference/macro_4k.png')])
    for path in sorted((folder/'review').glob('*.png')):
        before = previous/'review'/path.name
        if stage == 20 and (folder.parent/'P18/review'/path.name).is_file():
            before = folder.parent/'P18/review'/path.name
        pair(path.stem.replace('_', ' '), ([(f'P{stage-2 if stage >= 20 else stage-1}', before)] if before.exists() else [])
             + [(f'P{stage}', path)])
    (folder/'comparison.html').write_text('\n'.join(html))


def finish(folder, previous, stage, count, step, previous_step):
    cuts = tuple(1+(i-1)//step for i in (25, 57))
    process(folder, cuts=cuts, count=count)
    stats = encode(folder, fps=24//step, count=count, cuts=cuts)
    gallery(folder, previous, stage, step, previous_step)
    print(json.dumps(stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('stage', type=int)
    parser.add_argument('count', type=int)
    parser.add_argument('--step', type=int, choices=(1, 2), default=2)
    parser.add_argument('--previous-step', type=int, choices=(1, 2), default=2)
    finish(**vars(parser.parse_args()))
