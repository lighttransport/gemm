"""Resumable CPU milestones from an existing P18 review."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from . import eye_movie, eye_temporal, eye_round_review, eye_regression


def gallery(root, staged, identity, through, baseline):
    import cv2
    rows = []
    stats = {}
    x, y, w, h = json.loads((root/'P18/review/crop.json').read_text())
    source = cv2.imread(str(staged/'accessory_source.png'))
    if not cv2.imwrite(str(root/'reference.png'), source[y:y+h, x:x+w]):
        raise OSError('Could not save portrait reference')
    for i in range(18, through+1, 2):
        out = root/f'P{i}'
        review = out/'review'
        stats[str(i)] = eye_regression.source(review, staged, identity)
        stats[str(i)]['opening'] = json.loads((out/'opening.json').read_text())
        if i == 18:
            continue
        eye_round_review.gallery(out, baseline if i == 20 else root/f'P{i-2}', i, 2, 2)

        rows.append(f'''<article><h2>P{i} · {['Optics and skin','Hair and motion','Reconstruction and delivery'][(i-20)//2]}</h2>
        <video controls playsinline preload="metadata" poster="P{i}/review/macro.png" src="P{i}/eyes.mp4"></video>
        <p><a href="P{i}/eyes.mp4">Movie</a> · <a href="P{i}/comparison.html">P{i-2} and P{i}</a>
        · <a href="P{i}/portrait.blend">Blender</a> · <a href="P{i}/report.json">Clearance</a></p></article>''')
    links = []
    for path, label in [('P24/stress/eyes.mp4','1080p stress test'),('P24/macro_4k.png','4K close-up'),
                        ('P24/portrait.usdz','USDZ'),('cohort/results.json','Cohort')]:
        if (root/path).exists():
            links.append(f'<a href="{path}">{label}</a>')
    links.append('<a href="regression.json">Source measurements</a>')
    figures = ['<figure><img alt="Input crop" src="reference.png"><figcaption>Source portrait</figcaption></figure>']
    for stage, values in stats.items():
        left, right = (values[s]['mae_8bit'] for s in ('left','right'))
        figures.append(f'<figure><img alt="P{stage}" src="P{stage}/review/source.png">'
                       f'<figcaption>P{stage} · {left:.2f} / {right:.2f}</figcaption></figure>')
    rows.append('<h2>Source pose</h2><p>Mean absolute 8-bit error inside each eye mask, left / right. Lower is closer.</p>'
                '<section>'+''.join(figures)+'</section>')
    (root/'regression.json').write_text(json.dumps(stats,indent=2))
    (root/'index.html').write_text('''<!doctype html><meta charset="utf-8"><meta name=viewport content="width=device-width">
<title>Eye reconstruction</title><style>body{max-width:960px;margin:5vw auto;background:#131a1d;
color:#ebe8df;font:17px/1.6 system-ui;padding:0 4vw}article{border-top:1px solid #445156;margin-top:2em}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:1em}
figure{margin:0}img,video{width:100%}a{color:#9bdfc6}h1{font:48px Georgia}</style><h1>Eye reconstruction</h1>
<p>CPU Cycles · 15 seconds · 12 fps</p>'''+' · '.join(links)+''.join(rows))
    files = [p for p in root.rglob('*') if p.is_file() and p.suffix in
             ('.blend','.html','.mp4','.usdz','.json','.png') and not {'raw','cache','render','initial','draft'} & set(p.parts)
             and p.name != 'sha256.json']
    (root/'sha256.json').write_text(json.dumps({str(p.relative_to(root)): digest(p) for p in sorted(files)},indent=2))


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def run(args):
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    scripts = Path(__file__).resolve().parents[1]/'reconstruction'
    baseline = args.p18.resolve()
    inputs = root/'inputs'
    inputs.mkdir(exist_ok=True)
    files = [baseline.parent/p for p in ['P11/identity.json','P11/identity.npz','P12/reflection.json',
                                        'evidence.npz','exterior.npy']]
    hashes = {p.name:digest(p) for p in files+[baseline/'portrait.blend',args.staged/'scene.json',
                                               args.staged/'accessory_source.png']}
    stamp = root/'sources.json'
    if stamp.exists() and json.loads(stamp.read_text()) != hashes:
        raise ValueError('Inputs changed. Use a new review directory.')
    stamp.write_text(json.dumps(hashes))
    for p in files:
        shutil.copyfile(p, inputs/p.name)
    def blender(script, rig, *opts):
        subprocess.run([args.blender,'-b','--factory-startup','-noaudio',str(rig),
                        '--disable-autoexec','--python-exit-code','1','--python',str(scripts/script),
                        '--',*map(str,opts)],check=True)
    previous = baseline/'portrait.blend'
    for i in range(18, args.through+1):
        out = root/f'P{i}'
        out.mkdir(exist_ok=True)
        rig = previous if i == 18 else out/'portrait.blend'
        if not rig.exists():
            if i == 22:
                from .eye_separate import fit
                draft = root/'draft'
                draft.mkdir(exist_ok=True)
                if not (draft/'portrait.blend').exists():
                    blender('eye_round.py',previous,'P22',draft,0)
                blender('eye_cache.py',draft/'portrait.blend',draft/'cache')
                fit(draft/'cache',draft/'corrections.npz')
                blender('eye_shaft_keys.py',draft/'portrait.blend',draft/'corrections.npz',rig)
            else:
                blender('eye_round.py',previous,f'P{i}',out,0)
        previous = rig
        if i%2:
            continue
        if i > 18:
            blender('check_eye_optics.py',rig)
            blender('eye_stage_check.py',rig,out/'report.json',inputs/'exterior.npy',
                    '--detailed','--swept','--triangles')
        def views(mode):
            blender('eye_milestone_views.py',rig,out,args.staged,inputs/'identity.json',mode)
        blender('eye_opening_check.py',rig,args.staged,inputs/'identity.npz',out/'opening.json')
        views('views')
        if i == 18:
            continue
        before = baseline if i == 20 else root/f'P{i-2}'
        blender('eye_round.py',rig,f'P{i}',out,2,args.width,args.samples,'CPU')
        if not (out/'video.json').exists():
            eye_round_review.finish(out,before,i,180,2,2)
        if i == 24:
            views('4k')
            views('stress')
            stress = out/'stress'
            if not (stress/'video.json').exists():
                eye_temporal.process(stress,(),72)
                eye_movie.encode(stress,24,72,cuts=())
            if args.usd:
                from .eye_usd import verify
                from ..reconstruction.eye_attachment import audit
                subprocess.run([sys.executable,'-m','server.vhuman.agentic.eye_pipeline','--blender',
                                args.blender,'--resume','--out',str(out),'--no-validate','--no-movie'],check=True)
                verify(out/'cache',out/'portrait.usdz',all_frames=True)
                audit(out/'cache')
                from .eye_lash_audit import audit as overlap
                if any(n for n, depth in overlap(out/'cache').values()):
                    raise ValueError('Residual lash contact in sampled take')
        gallery(root,args.staged,inputs/'identity.npz',i,baseline)
