"""Read the strands of an Unreal groom asset (.uasset) without Unreal and without a GPU.

A groom keeps its imported curves (FHairDescription) as one compressed block, and the head it was made on keeps its mesh
(FMeshDescription) the same way. Both are lists of named arrays, decoded here with numpy. The blocks are packed with Oodle; the
library comes with the installed engine and is loaded from there.

The MetaHuman grooms are Epic's content: use what this returns on this PC only, to measure our own hair. Never write strands,
styles fitted to them or per-style numbers into the repository.
"""
import ctypes
import os
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..metahuman import MH_PLUGIN, UE_ROOT

GROOMS = MH_PLUGIN / 'Content/Optional/Grooms'
OODLE = Path(os.environ.get('VHUMAN_OODLE', UE_ROOT / 'Engine/Source/Runtime/OodleDataCompression/Sdks/2.9.15/lib/Linux/liboo2corelinux64.so.9'))
MAGIC = struct.pack('>I', 0xb7756362)       # start of a compressed block (FCompressedBuffer)
HEADER = 64
SCALAR = {0: ('<f4', 4), 1: ('<f4', 3), 2: ('<f4', 2), 3: ('<f4', 1), 4: ('<i4', 1), 5: ('u1', 1)}      # attribute type: number format, numbers per element
NAME = 6


@dataclass
class Groom:
    """Strands of one style. points (P, 3) in metres, x to the left of the face, y up, z ahead; strand i is points[start[i]:start[i]+count[i]], root first."""
    style: str
    points: np.ndarray
    start: np.ndarray
    count: np.ndarray
    width: np.ndarray | None        # (P,) metres. Not trustworthy: similar styles differ fifty-fold
    guide: np.ndarray               # (S,) bool: a guide curve for the simulation, not a hair that is drawn
    head: str | None = None         # the mesh the style was made on

    def __len__(self):
        return len(self.count)

    @property
    def roots(self):
        return self.points[self.start]

    def lengths(self):
        step = np.linalg.norm(np.diff(self.points, axis=0), axis=1); step[self.start[1:]-1] = 0
        return np.add.reduceat(np.append(step, 0), self.start)

    def subset(self, rows):
        """The chosen strands as a groom of their own."""
        rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
        count = self.count[rows]; start = np.r_[0, np.cumsum(count)[:-1]].astype(int)
        at = np.repeat(self.start[rows]-start, count)+np.arange(count.sum())
        return Groom(self.style, self.points[at], start, count, None if self.width is None else self.width[at], self.guide[rows], self.head)


def to_metres(p):
    """Unreal centimetres (x left, y ahead, z up) to metres (x left, y up, z ahead)."""
    return np.asarray(p, float)[..., [0, 2, 1]]*.01


@lru_cache(maxsize=1)
def _oodle():
    call = ctypes.CDLL(str(OODLE)).OodleLZ_Decompress
    p, n, i = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    call.argtypes = [p, n, p, n, i, i, i, p, n, p, p, p, n, i]; call.restype = n
    return call


def unpack(block):
    """The bytes of one compressed block that starts at block[0]."""
    block = memoryview(block)
    if bytes(block[:4]) != MAGIC:
        raise ValueError('not a compressed Unreal block')
    method, piece = block[8], 1 << block[11]; pieces, = struct.unpack_from('>I', block, 12); size, _ = struct.unpack_from('>QQ', block, 16)
    if method == 0:
        return np.frombuffer(block[HEADER:HEADER+size], np.uint8)
    if method != 3:
        raise ValueError(f'compression method {method} is not supported')
    packed = struct.unpack_from(f'>{pieces}I', block, HEADER); at = HEADER+4*pieces; out = np.empty(size, np.uint8)
    for k, n in enumerate(packed):
        want = min(piece, size-k*piece); source = bytes(block[at:at+n]); at += n
        if len(source) != n:
            raise ValueError('the block is cut short')
        if n == want:                       # stored as it is
            out[k*piece:k*piece+want] = np.frombuffer(source, np.uint8)
        elif _oodle()(source, n, out.ctypes.data+k*piece, want, 1, 0, 0, None, 0, None, None, None, 0, 3) != want:
            raise ValueError('Oodle could not unpack the block')
    return out


def first_block(path):
    """The first compressed block of a .uasset: the source strands of a groom, the finest level of a mesh."""
    data = Path(path).read_bytes(); at = data.find(MAGIC)
    if at < 0:
        raise ValueError(f'{path} holds no compressed block')
    return unpack(memoryview(data)[at:])


def _text(raw, at):
    n, = struct.unpack_from('<i', raw, at)
    if not 0 <= n < 4096:
        raise ValueError(f'no text at byte {at}')
    return bytes(raw[at+4:at+4+max(n-1, 0)]).decode('latin1'), at+4+n


def _attributes(raw, at):
    """One set of named arrays: ({name: array (N, k)}, end). Arrays of names come back as None, and nothing after them is read (end None)."""
    _, many = struct.unpack_from('<2i', raw, at); at += 8; out = {}
    for _ in range(many):
        name, at = _text(raw, at); kind, extent, elements, channels, _ = struct.unpack_from('<5i', raw, at); at += 20
        if kind == NAME:
            out[name] = None; return out, None
        if kind not in SCALAR or channels != 1:
            raise ValueError(f'attribute {name}: type {kind} with {channels} channels is not supported')
        size, n = struct.unpack_from('<2i', raw, at); at += 8; dtype, width = SCALAR[kind]
        if size != np.dtype(dtype).itemsize*width or n != elements*extent:
            raise ValueError(f'attribute {name}: {n} elements of {size} bytes do not fit its type')
        out[name] = np.frombuffer(raw, dtype, n*width, at).reshape(n, width); at += n*size+size+4      # then the default value and the flags
    return out, at


def parse(raw, style='', head=None):
    """Groom from the bytes of an FHairDescription."""
    raw = memoryview(raw); points, strands = struct.unpack_from('<2i', raw, 0)
    vertex, at = _attributes(raw, 8)
    if at is None or vertex.get('position') is None:
        raise ValueError('the groom has no strand points')
    strand, _ = _attributes(raw, at); count = strand['vertexcount'][:, 0].astype(int)
    if len(vertex['position']) != points or len(count) != strands or count.sum() != points or (count < 1).any():
        raise ValueError(f'the strands do not add up: {count.sum()} of {points} points in {len(count)} of {strands} strands')
    width, guide = vertex.get('groom_width'), strand.get('groom_guide')
    return Groom(style, to_metres(vertex['position']), np.r_[0, np.cumsum(count)[:-1]].astype(int), count,
                 None if width is None else width[:, 0].astype(float)*.01,
                 np.zeros(strands, bool) if guide is None else guide[:, 0] > 0, head)


def styles(kind=None):
    """{style: path} of the installed grooms; kind: Eyebrows, Eyelashes, Beards, Mustaches, Hair, Peachfuzz. One folder does not have the name of its file."""
    out = {}
    for folder in sorted((GROOMS/'GroomAssets').glob(f'{kind or "*"}/*')):
        files = sorted(folder.glob('*.uasset'), key=lambda f: len(f.name))
        if files:
            out[files[0].stem] = files[0]
    return out


def head_name(style):
    """The head mesh a style was made on, read from its binding."""
    for path in (GROOMS/'Bindings').glob(f'*/{style}_Binding.uasset'):
        with path.open('rb') as f:
            found = set(re.findall(rb'/GroomMesh/(\w+)', f.read(400000)))
        if len(found) == 1:
            return found.pop().decode()
    return None


def load(style):
    found = styles()
    if style not in found:
        raise FileNotFoundError(f'no installed groom is called {style}')
    return parse(first_block(found[style]), style, head_name(style))


def _array(raw, name, after=0):
    """The first array called `name` at or behind byte `after`, found by its name: skin weights in between have no simple layout."""
    key = struct.pack('<i', len(name)+1)+name.encode()+b'\0'; at = raw.find(key, after)
    if at < 0:
        raise ValueError(f'the mesh has no {name}')
    kind, extent, elements, channels, _, size, n = struct.unpack_from('<7i', raw, at+len(key)); dtype, width = SCALAR[kind]
    if size != np.dtype(dtype).itemsize*width or n != elements*extent:
        raise ValueError(f'{name} has a layout that is not supported')
    return np.frombuffer(raw, dtype, n*width, at+len(key)+28).reshape(n//extent, -1), at


@lru_cache(maxsize=3)
def head_mesh(name):
    """(vertices (V, 3) in metres, triangles (T, 3)) of a groom head mesh. 'Position ' is spelled with a space in these files."""
    raw = first_block(GROOMS/f'GroomMesh/{name}.uasset').tobytes(); section = lambda s: raw.find(struct.pack('<i', len(s)+1)+s.encode()+b'\0')
    points, _ = _array(raw, 'Position ', section('Vertices')); corner, _ = _array(raw, 'VertexIndex', section('VertexInstances')); tri, _ = _array(raw, 'VertexInstanceIndex', section('Triangles'))
    return to_metres(points), corner[:, 0][tri].astype(int)
