"""Labelled comparison sheets: every compare/debug PNG gets a title, column headers, row labels and a legend.

    from server.vhuman.sheet import sheet
    sheet('out.png', rows=[('salda', [img_a, img_b]), ...], cols=['photo', 'before', 'after'],
          title='hairline mask: before vs after', legend=['before: t60 default', 'after: mask + edge gate',
          'red overlay = texels rejected by the edge gate'])

Images may be paths, PIL images or HxWx3 arrays (uint8 or float 0..1); None leaves a grey cell.
Needs Pillow and numpy.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/TTF/DejaVuSans.ttf',
              '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'):
        if Path(f).is_file():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _img(x, cell):
    if x is None:
        return Image.new('RGB', cell, (60, 60, 60))
    if isinstance(x, (str, Path)):
        x = Image.open(x)
    if isinstance(x, np.ndarray):
        a = x.astype(np.float32)
        if a.max() <= 1.0 + 1e-6 and x.dtype != np.uint8:
            a = a*255
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, -1)
        x = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)[..., :3])
    x = x.convert('RGB')
    x.thumbnail(cell, Image.LANCZOS)
    out = Image.new('RGB', cell, (0, 0, 0))
    out.paste(x, ((cell[0]-x.width)//2, (cell[1]-x.height)//2))
    return out


def _wrap(text, font, width):
    """Split a line at spaces so that no part is wider than `width` pixels."""
    out = []
    for line in str(text).split('\n'):
        cur = ''
        for word in line.split(' '):
            if cur and font.getlength(f'{cur} {word}') > width:
                out.append(cur); cur = word
            else:
                cur = f'{cur} {word}' if cur else word
        out.append(cur)
    return out


def sheet(path, rows, cols=None, title=None, legend=(), cell=(384, 384), label_w=170):
    """rows: [(row_label, [image, ...]), ...]; cols: column headers; legend: lines explaining runs/colours."""
    ncol = max(len(r[1]) for r in rows)
    f_t, f_h, f_l = _font(26), _font(20), _font(18)
    W = label_w + ncol*cell[0]
    title = _wrap(title, f_t, W-20) if title else []
    cols = [_wrap(c, f_h, cell[0]-14) for c in cols or ()]
    legend = [part for line in legend for part in _wrap(line, f_l, W-20)]
    head = 12 + 32*len(title) if title else 8
    colh = 8 + 24*max(map(len, cols)) if cols else 0
    leg_h = 14 + 26*len(legend) if legend else 0
    H = head + colh + len(rows)*cell[1] + leg_h
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    if title:
        d.multiline_text((10, 8), '\n'.join(title), fill=(0, 0, 0), font=f_t, spacing=4)
    if cols:
        for j, c in enumerate(cols):
            d.multiline_text((label_w + j*cell[0] + 8, head + 4), '\n'.join(c), fill=(0, 0, 0), font=f_h, spacing=2)
    for i, (label, ims) in enumerate(rows):
        y = head + colh + i*cell[1]
        d.multiline_text((8, y + 8), str(label), fill=(0, 0, 0), font=f_h, spacing=4)
        for j in range(ncol):
            canvas.paste(_img(ims[j] if j < len(ims) else None, cell), (label_w + j*cell[0], y))
    if legend:
        y = head + colh + len(rows)*cell[1] + 8
        for k, line in enumerate(legend):
            d.text((10, y + 26*k), str(line), fill=(30, 30, 30), font=f_l)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
