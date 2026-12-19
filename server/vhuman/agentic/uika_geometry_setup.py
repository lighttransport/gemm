"""Prepare a local UIKA feature worker without renderer code or renderer tensors."""
import hashlib
import json
import urllib.request
import subprocess

from .uika_predict import ROOT, REV

BUNDLE = ROOT/'geometry'
CHECKPOINT = 'a1d7f56e0e8073de5699f9ad247c08c88f203c79bff37babdfdc84e7641eb46a'
PREFIXES = ('encoder.', 'uv_wrapper.', 'transformer.', 'gs_decoder.')


WEIGHTS = '725d325e1e7c063c7c60461d9ff0254872fa7cc2d9b244a078e3c308d13a88e6'
HEADER = 'b3c93a46ff2363489d01dcd04816a03db9248097c9de961f32574d3e468ada7c'
URL = 'https://huggingface.co/Yuukki/UIKA/resolve/8ee9cb54a4b444845d389046e7c459b8e3ad0f2b/uika.safetensors'


def remote_read(start, end):
    request = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end-1}'})
    with urllib.request.urlopen(request, timeout=120) as r:
        expected = f'bytes {start}-{end-1}/4862276736'
        if r.status != 206 or r.headers.get('Content-Range') != expected:
            raise ValueError('Server did not return the requested UIKA byte range')
        return r.read(end-start)


def extract(src, dst, expected=None):
    """Copy only allowlisted safetensors byte ranges. Never fetch the full remote file."""
    from contextlib import nullcontext
    with (src.open('rb') if src else nullcontext()) as stream:
        def read(start, end):
            if stream is None:
                return remote_read(start, end)
            stream.seek(start)
            return stream.read(end-start)

        length = read(0, 8)
        n = int.from_bytes(length, 'little')
        if not 0 < n <= 100_000_000:
            raise ValueError('Invalid checkpoint header')
        header = read(8, 8+n)
        if expected and hashlib.sha256(length+header).hexdigest() != HEADER:
            raise ValueError('Unknown UIKA checkpoint header')
        fields, spans, offset = {}, [], 0
        for name, spec in json.loads(header).items():
            if not name.startswith(PREFIXES):
                continue
            start, end = spec['data_offsets']
            if not 0 <= start <= end:
                raise ValueError(name)
            if spans and start == spans[-1][1]:
                spans[-1][1] = end
            else:
                spans.append([start, end])
            fields[name] = dict(spec, data_offsets=[offset, offset+end-start])
            offset += end-start
        if not fields:
            raise ValueError('No UIKA estimation tensors')
        raw = json.dumps(fields, separators=(',', ':')).encode()
        raw += b' '*(-len(raw) % 8)
        part = dst.with_suffix('.partial')
        with part.open('wb') as out:
            out.write(len(raw).to_bytes(8, 'little'))
            out.write(raw)
            for start, end in spans:
                for pos in range(start, end, 64 << 20):
                    stop = min(end, pos+(64 << 20))
                    chunk = read(8+n+pos, 8+n+stop)
                    if len(chunk) != stop-pos:
                        raise EOFError('Truncated UIKA checkpoint')
                    out.write(chunk)
        with part.open('rb') as f:
            if expected and hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError('Geometry checkpoint checksum mismatch')
        part.replace(dst)
    return len(fields)


def main():
    src = ROOT/'source'
    checkpoint = src/'model_zoo/uika/uika.safetensors'
    def git(*args):
        return subprocess.check_output(['git', '-C', str(src), *args])
    paths = git('ls-tree', '-r', '--name-only', REV, 'uika/models', 'LICENSES').decode().splitlines()
    for name in ['LICENSE', 'configs/uika_base.yaml', 'uika/__init__.py', *paths]:
        if name.startswith('uika/models/rendering/') and name.split('/')[-1] not in (
                '__init__.py', 'gaussian_model.py', 'typing.py'):
            continue
        if 'flame' in name.lower() or name.endswith('p3dmm.py'):
            continue
        text = git('show', f'{REV}:{name}')
        if name.endswith('modeling_uika.py'):
            code = text.decode().replace('from uika.models.rendering.uvgs_renderer import UVGSRenderer','')
            code = code[:code.index('        # renderer')]+code[code.index('        # decoder'):]
            code = code.replace('self.renderer.uv_valid_mask_flatten',
                                'torch.ones(uv_attr_map_size ** 2, dtype=torch.bool)')
            text = code[:code.index('    def forward(')].encode()
        if name.endswith('uv_modules/__init__.py'):
            text = text.replace(b'from uika.models.uv_modules.p3dmm import pixel3dmm', b'')
        if name.endswith('uvgs_decoder.py'):
            text = text.split(b'if __name__ ==')[0]
        dst = BUNDLE/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(text)
    path = BUNDLE/'geometry.safetensors'
    count = extract(checkpoint if checkpoint.exists() else None, path, WEIGHTS)
    info = dict(revision=REV, source_sha256=CHECKPOINT, tensors=count, sha256=WEIGHTS)
    (BUNDLE/'manifest.json').write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == '__main__':
    main()
