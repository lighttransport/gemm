"""Maps for one or more photos: python -m server.vhuman.skin_estimator.infer --weights RUN/step_XXXXXX PHOTO... --out DIR"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from . import MODELS, TASK_NAMES
from . import guard, model
from .data import linear, srgb

TILE, OVERLAP = 1088, 96          # two tiles and their overlap cover the 2048 px a 2K bake takes from the photo


def weights_file(path):
    """A LoRA file, a step_XXXXXX directory (its averaged weights when there are any) or a run directory (its last step)."""
    path = Path(path)
    if path.is_dir() and not (path/'lora.safetensors').is_file():
        path = sorted(p for p in path.glob('step_*') if (p/'lora.safetensors').is_file())[-1]
    if not path.is_dir():
        return path
    return next(p for p in (path/'average.safetensors', path/'lora.safetensors') if p.is_file() or p.name == 'lora.safetensors')


def cuts(length, size, overlap):
    """Starts of the fewest evenly spaced windows of `size` that cover `length` with at least `overlap` in common."""
    n = max(int(np.ceil((length-overlap)/(size-overlap))), 1)
    return [round(i*(length-size)/max(n-1, 1)) for i in range(n)]


def split(photo, size=TILE, overlap=OVERLAP):
    """[(None, whole photo at `size`), ((y, x), tile at full resolution), ...]; only the photo itself when it is not much larger."""
    h, w = photo.shape[:2]
    if max(h, w) <= 1.15*size:
        return [(None, photo)]
    k = size/max(h, w); small = cv2.resize(photo, (round(w*k), round(h*k)), interpolation=cv2.INTER_AREA)
    return [(None, small)]+[((y, x), photo[y:y+size, x:x+size]) for y in cuts(h, min(size, h), overlap) for x in cuts(w, min(size, w), overlap)]


def fuse(shape, places, maps, task, sigma=24.):
    """Results of split() -> one map: fine detail from the tiles, everything broader than `sigma` px from the pass over the whole
    photo, so tiles that judge the light a little differently leave no seams."""
    base = maps[0]
    if len(maps) == 1:
        return base
    h, w = shape; enc, dec = (lambda x: np.log(linear(x)+.004), lambda x: srgb(np.maximum(np.exp(x)-.004, 0))) if task == 'albedo' else (lambda x: x, lambda x: x)
    base = enc(np.clip(cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1).astype(np.float32)); low = lambda x: cv2.GaussianBlur(x, (0, 0), sigma)
    total, weight = np.zeros_like(base), np.zeros((h, w, 1), np.float32)
    for (y, x), m in zip(places[1:], maps[1:]):
        m = enc(m.astype(np.float32)); th, tw = m.shape[:2]; at = (slice(y, y+th), slice(x, x+tw))
        ramp = [np.minimum(np.minimum(np.arange(n)+1., n-np.arange(n)), OVERLAP)/OVERLAP for n in (th, tw)]
        g = (ramp[0][:, None]*ramp[1][None])[..., None].astype(np.float32)
        total[at] += g*(m+low(base[at])-low(m)); weight[at] += g
    return np.clip(dec(total/weight), 0, 1).astype(np.float32)


class Estimator:
    """maps(photo) -> {'albedo': HxWx3 sRGB, 'normal': HxWx3 unit camera space, 'masks': HxWx3}.

    The image coder and the transformer take turns on the GPU: at 1024 px they do not fit into 11 GB together."""

    def __init__(self, weights=None, device='cuda'):
        self.device, self.meta = device, {}
        self.vae = model.load_vae(device)
        self.transformer = model.load_transformer('cpu')
        if weights is not None:
            self.meta = model.load_lora(self.transformer, weights_file(weights))
        self.prompts = model.load_prompts(device)

    def _use(self, wanted):
        for name in ('vae', 'transformer'):
            net = getattr(self, name)
            if name != wanted and next(net.parameters()).device.type != 'cpu':
                net.to('cpu')
        if torch.device(self.device).type == 'cuda':
            torch.cuda.empty_cache()
        getattr(self, wanted).to(self.device)

    @torch.no_grad()
    def each(self, count, load, save, tasks=TASK_NAMES):
        """load(i) -> photo HxWx3 float sRGB 0..1; save(i, {task: HxWx3 float 0..1}). Works at the photo's size rounded to 16 px."""
        g = model.GRID; todo = []
        self._use('vae')
        for i in range(count):
            photo = load(i); h, w = photo.shape[:2]; H, W = max(round(h/g), 1)*g, max(round(w/g), 1)*g
            x = photo if (H, W) == (h, w) else cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA if H < h else cv2.INTER_CUBIC)
            x = torch.from_numpy(np.ascontiguousarray(np.clip(x, 0, 1).transpose(2, 0, 1))).float()[None].to(self.device)*2-1
            todo.append((model.encode(self.vae, x).cpu(), h, w))
        self._use('transformer'); maps = []
        for z, _, _ in todo:
            with model.amp(self.device):
                maps.append({t: model.predict(self.transformer, z.to(self.device), self.prompts[TASK_NAMES.index(t)][None]).cpu() for t in tasks})
        self._use('vae')
        for i, ((_, h, w), latents) in enumerate(zip(todo, maps)):
            out = {}
            for t, z in latents.items():
                y = (model.decode(self.vae, z.to(self.device))[0]*.5+.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                out[t] = y if y.shape[:2] == (h, w) else np.clip(cv2.resize(y, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
            save(i, out)

    def raw(self, photo, tasks=TASK_NAMES):
        """One photo HxWx3 float sRGB 0..1 -> {task: HxWx3 float 0..1}."""
        got = {}
        self.each(1, lambda i: photo, lambda i, maps: got.update(maps), tasks)
        return got

    def large(self, count, load, save, tasks=TASK_NAMES, tile=TILE):
        """`each` for photos of any size: beyond about 1.15 x tile the photo is also read in tiles at its own resolution (split, fuse)."""
        items = []; shapes = []
        for i in range(count):
            photo = load(i); shapes.append(photo.shape[:2]); items += [(i, at, part) for at, part in split(photo, tile)]
        got = [[] for _ in range(count)]; left = [sum(j == i for j, _, _ in items) for i in range(count)]

        def keep(n, maps):
            i = items[n][0]; got[i].append((items[n][1], maps))
            if len(got[i]) == left[i]:
                save(i, {t: fuse(shapes[i], [at for at, _ in got[i]], [m[t] for _, m in got[i]], t) for t in tasks}); got[i] = []
        self.each(len(items), lambda n: items[n][2], keep, tasks)

    def maps(self, photo, tasks=TASK_NAMES):
        out = self.raw(photo, tasks)
        if 'normal' in out:
            n = out['normal']*2-1; out['normal'] = n/np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('photos', nargs='+')
    p.add_argument('--weights', default=str(MODELS/'current'))
    p.add_argument('--out', required=True)
    p.add_argument('--tasks', nargs='+', default=list(TASK_NAMES), choices=TASK_NAMES)
    p.add_argument('--tile', type=int, default=TILE, help='px the model sees at once: the whole photo reduced to this, and tiles of this size')
    p.add_argument('--cap-mib', type=int, default=11264)
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with guard.session(a.cap_mib):
        def save(i, maps):
            for k, v in maps.items():
                cv2.imwrite(str(out/f'{Path(a.photos[i]).stem}_{k}.png'), (v[..., ::-1]*255+.5).astype(np.uint8))
        Estimator(a.weights).large(len(a.photos), lambda i: cv2.imread(a.photos[i], cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)/255, save, a.tasks, a.tile)
        print(f'peak {torch.cuda.max_memory_reserved()/2**20:.0f} MiB')


if __name__ == '__main__':
    main()
