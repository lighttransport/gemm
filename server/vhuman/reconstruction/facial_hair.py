"""Facial hair (brows, stubble, moustache, beard) as its own layer over the clean skin colour.

The estimator (server/vhuman/skin_estimator) returns the skin without hair and a coarse hair mask; the photo shows both. With the
light divided out, every photo pixel lies between the skin colour behind it and the colour of the hair in front of it, so the
coverage of single strands can be solved (`matte`). The bake writes the result as skin_facial_hair.png: sRGB hair colour, straight
alpha. skin_basecolor.png stays hair-free. Previews put the layer back on (`preview_map`, and mix nodes in Cycles) unless
VHUMAN_FACIAL_HAIR=0 or the caller switches it off; strands can replace it.
"""
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .reference import linear_to_srgb, srgb_to_linear

NAME = 'skin_facial_hair.png'
LUM = np.array([.2126, .7152, .0722])
ROUGH, GLOSS = .85, .25        # hair breaks up the reflection of the skin under it: its roughness, and what is left of the shine (also in cycles_scene.py)


def enabled(choice=None):
    return os.environ.get('VHUMAN_FACIAL_HAIR', '1') != '0' if choice is None else bool(choice)


def blur(x, sigma):
    """Gaussian blur of (H, W[, C]). A wide one works on a reduced copy: within .7 % of the exact result, many times faster."""
    x = np.asarray(x, np.float32); h, w = x.shape[:2]; k = int(sigma//8); size = max(round(w/max(k, 1)), 1), max(round(h/max(k, 1)), 1)
    small = cv2.resize(x, size, interpolation=cv2.INTER_AREA) if k > 1 else x
    small = cv2.GaussianBlur(small, (0, 0), np.sqrt((sigma/k)**2-.25) if k > 1 else sigma, borderType=cv2.BORDER_REPLICATE)     # the resizing blurs a little as well
    return (cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR) if k > 1 else small).astype(float).reshape(x.shape)


def _blur(x, weight, sigma):
    """Weighted Gaussian mean of (H, W, C) and the weight it rests on."""
    w = blur(weight, sigma)
    return blur(x*weight[..., None], sigma)/np.maximum(w, 1e-9)[..., None], w


def _blocks(x, n):
    """(H, W) -> (rows, columns, n*n): the pixels of each n x n block, the border repeated."""
    h, w = x.shape; H, W = -(-h//n), -(-w//n)
    return np.pad(x, ((0, H*n-h), (0, W*n-w)), mode='edge').reshape(H, n, W, n).swapaxes(1, 2).reshape(H, W, n*n)


def _rank(order, share):
    """Value at `share` (0..1, per block) of the sorted block pixels, back at pixel size."""
    k = np.clip(np.rint(share*(order.shape[-1]-1)).astype(int), 0, order.shape[-1]-1)
    return np.take_along_axis(order, k[..., None], -1)[..., 0]


def full_beard(cover, sigma):
    """0 for stubble, 1 in and around hair that hides more than half of the skin."""
    return np.clip(blur(cover, 1.5*sigma)/.25-1, 0, 1)


def shading(photo, skin, cover, *, sigma, skin_seen=None):
    """Light on the face, log (H, W, 3), and whether the hair is darker than the skin.

    Read from photo / skin colour on the skin seen between the strands: where the mask says that a share m of a small block is hair,
    the other 1 - m of its pixels are skin - the brightest ones for dark hair, the darkest ones for a white beard. In a full
    beard and at its edge the skin lies in the hair's own shadow, which belongs to its look, so the light is taken from around it."""
    ratio = np.log(np.maximum(photo, 1e-4))-np.log(np.maximum(skin, 1e-4)); h, w = cover.shape; y = ratio@LUM
    seen = np.ones((h, w)) if skin_seen is None else skin_seen
    n = max(int(round(.7*sigma)), 4); order = _blocks(y, n); m = _blocks(cover, n).mean(-1)
    near, weight = _blur(y[..., None], np.clip(1-cover/.1, 0, 1)*seen, 1.5*sigma)
    # dark or light hair: single strands make a tail on their side, and the hair differs from the bare skin right next to it
    tail = (order.mean(-1)-np.median(order, -1))*(m > .04)*(m < .4); step = _blocks((y-near[..., 0])*cover*np.clip(weight/.15, 0, 1), n).mean(-1)
    dark = float(((tail+step)*_blocks(seen, n).mean(-1)).sum()) <= 0
    order = np.sort(order, -1); up = lambda v: cv2.resize(v.astype(np.float32), (v.shape[1]*n, v.shape[0]*n), interpolation=cv2.INTER_LINEAR)[:h, :w]
    edge = up(_rank(order, m if dark else 1-m)); bare = np.where(cover < .02, 1., y >= edge-.03 if dark else y <= edge+.03)
    limit = .5-.42*full_beard(cover, sigma); bare = bare*np.clip((limit-cover)/(.6*limit), 0, 1)*seen
    out = np.zeros_like(ratio); have = np.zeros((h, w))
    for s in (.35*sigma, .7*sigma, 1.5*sigma, 3*sigma, 8*sigma):
        value, weight = _blur(ratio, bare, s)
        take = np.clip(weight/.12, 0, 1)*(1-have); out += value*take[..., None]; have += take
    out += (1-have)[..., None]*(ratio*bare[..., None]).sum((0, 1))/max(float(bare.sum()), 1e-9)
    return out, dark


def matte(photo, skin, mask, skin_seen=None, *, sigma=None, support=(.06, .16)):
    """Hair colour (H, W, 3) and coverage (H, W) from the photo and the hair-free skin colour, all linear.

    mask: estimated facial-hair coverage 0..1. It decides how much hair there is (at least, in a full beard); the photo decides which pixels carry it.
    skin_seen: weight of pixels that show face skin or facial hair (0 on scalp hair, eyes, background).
    support: mask values below the first are no hair (bare skin reads .02-.05), above the second they count fully."""
    photo, skin = np.asarray(photo, float), np.asarray(skin, float); h, w = mask.shape
    sigma = max(h, w)*.012 if sigma is None else sigma
    seen = np.ones((h, w)) if skin_seen is None else np.asarray(skin_seen, float); mask = np.clip(np.asarray(mask, float), 0, 1)*seen
    cover = np.clip(blur(mask, sigma/3), 0, 1)
    if cover.max() < support[0] or (seen*(cover < .05)).sum() < 16:
        return np.zeros((h, w, 3)), np.zeros((h, w))
    light, dark = shading(photo, skin, cover, sigma=sigma, skin_seen=seen)
    flat = np.clip(photo/np.exp(light), 0, 2)                                   # the photo without its light
    level = np.exp(light)@LUM; sure = np.clip(level/(.08*max(float(np.median(level[seen > .5])), 1e-6))-.3, 0, 1)       # nothing can be read in a black shadow
    want = np.clip(blur(mask, 1.5*sigma), 0, 1); most = want+(1-want)*full_beard(cover, sigma); alpha = cover; limit = skin@LUM      # shaded gaps in a beard look like hair
    # flat = skin (1 - alpha) + hair alpha: least squares for the hair colour over a neighbourhood and for the coverage of every pixel, twice
    for _ in range(2):
        hair, _ = _blur((flat-skin*(1-alpha[..., None]))/np.maximum(alpha, .05)[..., None], seen*sure*alpha**2+1e-9, 4*sigma)
        contrast = np.linalg.norm(hair-skin, axis=-1)/np.maximum(np.linalg.norm(skin, axis=-1), 1e-4)
        y = np.maximum(hair@LUM, 1e-4)[..., None]; warm = np.clip((hair[..., :1]-hair[..., 2:])/(.15*y), 0, 1)
        goal = (np.minimum(y[..., 0], .8*limit) if dark else np.maximum(y[..., 0], 1.2*limit)).clip(.004, 1)[..., None]
        tint = np.maximum(y+(hair-y)*warm, 0)                                  # hair is grey or warm, never bluish; at most auburn: in near-black pixels
        tint = np.maximum(tint, tint.max(-1, keepdims=True)*np.array([0, .33, .18]))
        hair = np.clip(tint/np.maximum((tint@LUM)[..., None], 1e-6)*goal, 0, 1)     # the ratio of the channels is noise (a red brow, s1, 2026-12-23)
        axis = hair-skin; alpha = np.clip(((flat-skin)*axis).sum(-1)/np.maximum((axis**2).sum(-1), 1e-6), 0, 1); alpha = alpha*sure+cover*(1-sure)
        for _ in range(3):                                                     # as much hair as the mask says, pixel pattern as in the photo
            have = blur(alpha, 1.5*sigma)
            alpha = np.where(have > most, alpha*most/np.maximum(have, 1e-6), np.where(have < want, 1-(1-alpha)*(1-want)/np.maximum(1-have, 1e-6), alpha)).clip(0, 1)
    room = np.clip((cover-support[0])/(support[1]-support[0]), 0, 1)
    return hair, alpha*room*room*(3-2*room)*seen*np.clip((contrast-.1)/.15, 0, 1)      # hair of the skin's own colour cannot be told apart


def face_seen(facial, scalp, head):
    """Weight of photo pixels that show the face or hair on it, from the three masks of the estimator: 0 on cloth and background, and where
    there is more scalp hair than facial hair. A dense beard reads .1-.2 as scalp hair as well and must not lose its density for it."""
    return np.clip(head/.6, 0, 1)*np.clip(1-np.maximum(scalp-facial, 0)/.3, 0, 1)


def from_view(view, pixels):
    """Hair colour, coverage and whether the face is in sight (not under scalp hair) per texel from a view that carries 'photo_path' and 'hair_masks_path' (learned_colour.learned_views)
    next to its estimated skin colour. pixels (N, 2): where each texel falls in the view."""
    read = lambda key: np.asarray(Image.open(view[key]).convert('RGB'), np.float32)/255
    facial, scalp, head = np.moveaxis(read('hair_masks_path'), -1, 0)           # head: its surface, also under hair; cloth and background are 0
    colour, alpha = matte(srgb_to_linear(read('photo_path')), srgb_to_linear(read('image_path')), facial, shown := face_seen(facial, scalp, head))
    from scipy.ndimage import map_coordinates
    at = [pixels[:, 1]-.5, pixels[:, 0]-.5]; take = lambda x: map_coordinates(x, at, order=1, mode='nearest')
    a = np.clip(take(alpha), 0, 1); c = np.stack([take(colour[..., k]*alpha) for k in range(3)], -1)/np.maximum(a, 1e-6)[:, None]
    return np.clip(c, 0, 1), a, np.clip(take(shown), 0, 1)


def off_lids(near=.006, far=.009):
    """Per GNM skin_exterior vertex: 0 on the eyelids, 1 from `far` metres away from the eye opening. Lashes stand in front of the lids in
    the photo; they are not hair on that skin. The brows start about 9 mm from the opening."""
    from scipy.spatial import cKDTree
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); exterior = model.group('skin_exterior'); points = model.data['template_vertex_positions']
    d = cKDTree(points[model.group('eye_sockets')]).query(points[exterior])[0]
    return np.clip((d-near)/(far-near), 0, 1)


def off_cloth(cloth, px_mm, near=2., far=8.):
    """Weight per photo pixel: 0 on clothes and up to `near` mm beside them, 1 from `far` mm on. The dark line along a collar looks like hair to
    the estimator (.1-.4 in its mask; varas, 2026-12-23), and a beard that reaches the shirt may as well end in a soft edge there."""
    if not cloth.any():
        return np.ones(cloth.shape, np.float32)
    away = cv2.distanceTransform(np.uint8(~cloth), cv2.DIST_L2, 5)*px_mm
    return np.clip((away-near)/(far-near), 0, 1)


def jaw_line():
    """Per GNM skin_exterior vertex: metres below the edge of the face (0 on the face, the scalp and the ears' height), and 1. on the
    face below the mouth, else 0."""
    from scipy.spatial import cKDTree
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); ext = model.group('skin_exterior'); points = model.data['template_vertex_positions']
    face = ext & np.any([model.group(str(n)) for n in model.data['vertex_group_names'] if str(n).endswith('_region')], 0); mouth = points[model.group('lower_lip')][:, 1].min()
    below = np.where(face | (points[:, 1] > mouth+.05), 0, cKDTree(points[face]).query(points)[0])
    return below[ext], (face & (points[:, 1] < mouth))[ext].astype(float)


def hanging(alpha, seen, below, lower, *, reach=(.010, .022), full=(.6, .8)):
    """Weight 0..1 per texel: 0 on the neck under a full beard. Such a beard hangs in front of the neck, and the photo's pixels of it landed on the
    neck behind, a dark band with bare skin above it (s2_beard, 2026-12-23). Stubble lies on the skin and stays. A beard is full when it
    covers more than `full` of the visible lower face (s2 .90; a short beard .49, stubble .27)."""
    w = seen*(lower > .5); share = float((alpha*w).sum()/w.sum()) if w.sum() > 50 else 0.
    thick = np.clip((share-full[0])/(full[1]-full[0]), 0, 1)
    return 1-thick*np.clip((below-reach[0])/(reach[1]-reach[0]), 0, 1), share


def brow_area(far=.008):
    """Two weights per GNM skin_exterior vertex, for the left and the right eyebrow: 1 on it, 0 from `far` metres away."""
    from scipy.spatial import cKDTree
    from ..rig.gnm_model import GNMModel
    model = GNMModel(); ext = model.group('skin_exterior'); points = model.data['template_vertex_positions']
    return tuple(np.clip(1-cKDTree(points[model.group(f'{side}_brow_region') & ext]).query(points[ext])[0]/far, 0, 1) for side in ('left', 'right'))


def hidden_brow(seen, brows, *, ratio=(.5, .62)):
    """Weight 0..1 per texel for `seen`, and how well each eyebrow is seen. An eyebrow that is seen much worse than the other one, under
    scalp hair (s1) or at a grazing angle on a turned head (filippetti), is taken from the other side as a whole: the part of it that is
    in the photo is a fragment or a smear (2026-12-23)."""
    sight = [float((seen*b).sum()/b.sum()) if b.sum() > 50 else 0. for b in brows]; best = max(sight); out = np.ones(np.shape(seen))
    if best > .3:
        for b, s in zip(brows, sight):
            out = out*(1-np.clip(b/.5, 0, 1)*(1-np.clip((s/best-ratio[0])/(ratio[1]-ratio[0]), 0, 1)))
    return out, sight


def bake_layer(texels, yy, xx, res, covered, keep=None, jaw=None, brows=None):
    """Atlas layer (res, res, 4 uint8) and report from (colour, coverage, visibility) per texel of the front view. keep: weight per texel;
    jaw: (below, lower) per texel (jaw_line). brows: weights of the two eyebrows per texel (brow_area)."""
    grid = lambda v: (lambda g: (g.__setitem__((yy, xx), v), g)[1])(np.zeros((res, res)+np.shape(v)[1:]))
    colour, alpha, shown, seen = texels; share = sight = None
    if jaw is not None:
        w, share = hanging(alpha, seen, *jaw); keep = w if keep is None else keep*w
    if brows is not None:
        w, sight = hidden_brow(seen*shown, brows); seen = seen*w
    c, a = mirrored(grid(colour), grid(alpha if keep is None else alpha*keep), grid(np.clip(seen/.3, 0, 1)), feather=6.*res/1024)
    layer = encode(c, a*covered)
    return layer, dict(status='photographed facial hair over estimated skin', map=NAME, texels=int((layer[..., 3] > 25).sum()),
                       beard_share=None if share is None else round(share, 3),
                       brow_sight=None if sight is None else [round(s, 3) for s in sight], unseen_side='mirrored', switch='VHUMAN_FACIAL_HAIR=0')


def composite(base, layer, strength=1.):
    """Layer (H, W, 4 uint8, straight alpha) over base (H, W, 3 uint8) in linear light."""
    base, layer = np.asarray(base), np.asarray(layer)
    if layer.shape[:2] != base.shape[:2]:
        raise ValueError('the facial-hair layer does not have the size of the skin colour map')
    a = layer[..., 3:4]/255.*strength; keep = a[..., 0] == 0
    out = np.uint8(np.clip(linear_to_srgb(srgb_to_linear(base[..., :3]/255.)*(1-a)+srgb_to_linear(layer[..., :3]/255.)*a)*255+.5, 0, 255))
    out[keep] = base[..., :3][keep]
    return out


def preview_colour(folder, choice=None):
    """The colour map a preview shows: skin with the facial-hair layer, when the bake wrote one and it is not switched off."""
    folder = Path(folder); base = Image.open(folder/'skin_basecolor.png')
    if not (enabled(choice) and (folder/NAME).is_file()):
        return base
    return Image.fromarray(composite(np.asarray(base.convert('RGB')), np.asarray(Image.open(folder/NAME).convert('RGBA'))))


def preview_map(folder, channel, choice=None):
    """The map skin_<channel>.png as a preview shows it. Under facial hair the skin loses its shine, which would whiten dark brows."""
    folder = Path(folder)
    if channel == 'basecolor':
        return preview_colour(folder, choice)
    image = Image.open(folder/f'skin_{channel}.png')
    if channel not in ('orm', 'specular') or not (enabled(choice) and (folder/NAME).is_file()):
        return image
    a = np.asarray(Image.open(folder/NAME).convert('RGBA').getchannel('A'), float)/255; x = np.array(image.convert('RGB' if channel == 'orm' else 'L'))
    if a.shape != x.shape[:2]:
        raise ValueError(f'the facial-hair layer does not have the size of the {channel} map')
    if channel == 'orm':
        x[..., 1] = np.uint8(x[..., 1]*(1-a)+ROUGH*255*a+.5)
    else:
        x = np.uint8(x*(1-(1-GLOSS)*a)+.5)
    return Image.fromarray(x)


def mirrored(colour, alpha, seen, *, feather=6.):
    """Fill the side of the face the photo does not show from the other one (the atlas is mirror symmetric)."""
    w = blur(seen, feather); w = np.clip((np.minimum(w, seen)-.2)/.6, 0, 1); other = w[:, ::-1]*(1-w)
    total = np.maximum(w+other, 1e-6)
    a = (alpha*w+alpha[:, ::-1]*other)
    c = (colour*(alpha*w)[..., None]+colour[:, ::-1]*(alpha[:, ::-1]*other)[..., None])/np.maximum(a, 1e-6)[..., None]
    return np.where((a > 1e-6)[..., None], c, colour), a/np.maximum(total, 1.)


def encode(colour, alpha):
    """RGBA uint8 with the hair colour carried a little past its edge, so filtering does not darken it."""
    a = np.clip(alpha, 0, 1); spread = np.zeros_like(colour); have = np.zeros(a.shape)
    for s in (1., 3., 9.):
        value, w = _blur(colour, a, s); take = np.clip(w/1e-3, 0, 1)*(1-have); spread += value*take[..., None]; have += take
    colour = np.where((a > .02)[..., None], colour, spread)
    return np.dstack([np.uint8(np.clip(linear_to_srgb(np.clip(colour, 0, 1))*255+.5, 0, 255)), np.uint8(a*255+.5)])
