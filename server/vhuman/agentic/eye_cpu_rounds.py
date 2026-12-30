"""Rebuild the CPU eye reviews from a P10 portrait and matching staged assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .eye_cpu import analyze
from .eye_round_review import finish
from ..reconstruction.eye_evidence import project


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def index(root):
    titles = ['Iris and lid fit', 'Cornea, iris and tear film', 'Skin, brows and lashes',
              'Fixation and blink stress test', 'Portrait lighting and delivery']
    for stage, title in [(16, 'Scleral vessels and lower lashes'), (17, 'Lid folds, lash roots and vascular detail'),
                         (18, 'Lid texture, tear reflections and brow coverage')]:
        if (root/f'P{stage}/eyes.mp4').exists():
            titles.append(title)
    final = f'P{10+len(titles)}'
    links = []
    for stage, title in enumerate(titles, 11):
        links.append(f'<section><span>P{stage}</span><b>{title}</b>'
                     f'<a href="P{stage}/eyes.mp4">MP4</a>'
                     f'<a href="P{stage}/comparison.html">Compare</a></section>')
    html = ('''<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Eye reconstruction · CPU reviews</title><style>
body{background:#121718;color:#edeae3;font:17px/1.5 system-ui;max-width:1000px;margin:4vw auto;padding:0 5vw}
h1{font:500 clamp(2em,5vw,4em) Georgia;margin:.25em 0}p{color:#b7bfbd}span,a{color:#9ee2c6}
a{padding:.2em 0;text-underline-offset:4px}video{width:100%;max-height:62vh}
nav,section{display:flex;gap:1em;align-items:center;flex-wrap:wrap}section{border-top:1px solid #384342;padding:1em 0}
b{flex:1;min-width:45%}</style>
<span>SINGLE PORTRAIT &nbsp; / &nbsp; CPU CYCLES</span><h1>Eye reconstruction</h1>
''' + f'''<nav><a href="{final}/portrait.blend">Blender rig</a>''' +
        (f'<a href="{final}/portrait.usdz">USDZ</a>' if (root/final/'portrait.usdz').exists() else '') +
        f'''<a href="{final}/report.json">Clearance results</a></nav>
<p>{final} · 15 seconds · 12 fps</p>
<video controls loop playsinline preload=metadata src="{final}/eyes.mp4" poster="{final}/render/0037.png"></video>
<p>The first six seconds show matched poses. Later takes continue with near and far fixation and a double blink.</p>'''
        + ''.join(links) + '<p>Unseen iris and hair detail are estimates. USD uses simplified preview materials.</p></html>')
    (root/'index.html').write_text(html)


def reviews(args):
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    previous = args.p10.resolve()
    staged = args.staged.resolve()
    scripts = Path(__file__).resolve().parents[1]/'reconstruction'
    inputs = [previous/'portrait.blend', args.exterior, staged/'accessory_source.png',
              staged/'scene_assets.npz', staged/'scene.json']
    hashes = [digest(p) for p in inputs]
    manifest = root/'sources.json'
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError('Different input assets require a new review directory')
    manifest.write_text(json.dumps(hashes))
    shutil.copyfile(inputs[1], root/'exterior.npy')
    shutil.copyfile(inputs[2], root/'source.png')
    project(staged, root/'evidence.npz')
    analyze((staged, root/'P11'))
    for i in range(11, args.through+1):
        out = root/f'P{i}'
        out.mkdir(exist_ok=True)
        if i == 15:
            shutil.copyfile(root/'P11/light.json', out/'light.json')
        if i == 17 and not (out/'portrait.blend').exists():
            from .eye_rebake import maps
            maps(staged, out)
        rig = out/'portrait.blend'
        def blender(script, source, *params):
            subprocess.run([args.blender, '-b', '--factory-startup', '-noaudio', str(source),
                            '--disable-autoexec', '--python-exit-code', '1', '--python', str(scripts/script),
                            '--', *map(str, params)], check=True)
        blender('eye_round.py', rig if rig.exists() else previous/'portrait.blend',
                f'P{i}', out, 2, args.width, args.samples, 'CPU')
        settings = json.loads((out/'render_settings.json').read_text())
        old = json.loads((previous/'render_settings.json').read_text())
        finish(out, previous, i, (settings['frames']+1)//2, 2, old['step'])
        if i in (12, args.through):
            blender('check_eye_optics.py', rig)
            blender('eye_stage_check.py', rig, out/'report.json', root/'exterior.npy',
                    '--detailed', '--swept', *(['--triangles'] if i >= 15 else []))
        previous = out
    if args.usd:
        subprocess.run([sys.executable, '-m', 'server.vhuman.agentic.eye_pipeline',
                        '--blender', args.blender, '--resume', '--out', str(previous),
                        '--no-validate', '--no-movie'], check=True)
        from .eye_usd import verify
        verify(previous/'cache', previous/'portrait.usdz', all_frames=True)
        if args.through >= 17:
            from ..reconstruction.eye_attachment import audit
            audit(previous/'cache')
    index(root)
    products = [p for p in root.glob('P*/*') if p.suffix in ('.blend', '.json', '.mp4', '.html', '.usdz')]
    (root/'sha256.json').write_text(json.dumps({str(p.relative_to(root)): digest(p)
                                              for p in sorted(products)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--p10', type=Path)
    source.add_argument('--p18', type=Path, help='Run only milestone previews from a packed P18 review')
    parser.add_argument('--exterior', type=Path)
    for name in ('staged', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--blender', default=os.environ.get('VHUMAN_BLENDER', 'blender'))
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--through', type=int, choices=(15, 16, 17, 18, 20, 22, 24))
    parser.add_argument('--usd', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.through = args.through or (24 if args.p18 else 18)
    if args.p18:
        if args.through < 20:
            parser.error('--p18 requires --through 20, 22 or 24')
        from .eye_milestone_run import run
        run(args)
    else:
        if not args.exterior or args.through > 18:
            parser.error('--p10 requires --exterior and ends at P18')
        reviews(args)
