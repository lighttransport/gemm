"""Report paired eye studies, keeping development, held-out and individual results separate."""
import argparse
import json
from pathlib import Path

from .eye_study import summarize


def pair(root, variant, reference='baseline'):
    if reference == variant:
        raise ValueError('choose a different reference')
    def read(folder, file):
        return json.loads((root/folder/'bench'/file).read_text())

    before, after = [read(v, 'render/request.json') for v in (reference, variant)]
    for key in ('device', 'quality', 'samples', 'resolution', 'explicit_camera', 'lighting', 'hdri', 'exposure'):
        if before[key] != after[key]:
            raise ValueError(f'{root.name}: unmatched {key}')
    if (root/reference/'bench/photo.png').read_bytes() != (root/variant/'bench/photo.png').read_bytes():
        raise ValueError(f'{root.name}: unmatched source image')
    a, b = [read(v, 'eyes.json') for v in (reference, variant)]
    if a['rings'] != b['rings'] or any(row['opening_reference'] != b['eyes'][s]['opening_reference']
                                      for s, row in a['eyes'].items()):
        raise ValueError(f'{root.name}: unmatched reference')
    return (a['eyes'], b['eyes']), {k: before[k] for k in ('samples', 'resolution', 'device', 'quality')}


def report(root, names, held_out, variant='combined', reference='baseline'):
    if not names or len(names) != len(set(names)) or set(held_out)-set(names):
        raise ValueError('supply unique subjects including all held-out subjects')
    groups = {'development': [], 'held_out': []}
    individuals = {}
    settings = None
    for name in names:
        rows, config = pair(root/name, variant, reference)
        if settings and config != settings:
            raise ValueError(f'{name}: different render settings')
        settings = config
        group = 'held_out' if name in held_out else 'development'
        groups[group].append(rows)
        individuals[name] = dict(group=group, metrics=summarize([rows]))
    return dict(reference=reference, variant=variant, settings=settings, groups={k: summarize(v) for k, v in groups.items() if v},
                subjects=individuals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('subjects', nargs='+')
    p.add_argument('--held-out', nargs='+', required=True)
    p.add_argument('--reference', default='baseline')
    p.add_argument('--variant', default='combined')
    a = p.parse_args()
    print(json.dumps(report(a.root, a.subjects, a.held_out, a.variant, a.reference), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
