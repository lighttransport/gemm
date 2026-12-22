"""Job list of the one-light-at-a-time MetaHuman renders that train the skin-colour model (server/vhuman/skin_estimator).

usage: python -m server.vhuman.metahuman.estimator_jobs [--out jobs.json] [--seed N] [--max-stubble 0..3] [--share-hair] [--pilot]

A look is one head with its own skin, make-up, hair and clothes, seen by a few cameras; every camera has its own 14 lights.
  train  the 450 heads outside held_out_ids, two looks of four cameras each, never a held-out face texture
  test   the 49 held-out heads, one look of two cameras each; 30 of them wear the 12 held-out face textures
Everything is drawn from the seed: the same seed and head measurements give the same file. Shares (make-up 25 %, scalp hair
75 %, beard or moustache 35 %, freckles 40 %) are exact quotas dealt to shuffled looks, and grooms and textures are dealt from
shuffled decks, so every asset appears about equally often. Nothing about hair or skin depends on the face shape.

Beard shadow. Some MetaHuman skin textures carry the stubble of the person who was scanned, and no switch removes it: as a
target they would teach the model to leave stubble in the skin colour. Epic rates every texture (skin.texture_ratings.stubble:
0 none, 1 low, 2 medium, 3 high). Train looks only use textures up to --max-stubble (default 1, 104 of 141; 3 = all).

Frames. Positions are in vhuman metres (x subject's left, y up, z the way the face looks), like v1 cameras.json, with the UE
values next to them (centimetres; x left, y facing, z up). A light's position is given by azimuth (0 = in front of the face,
+ = subject's left) and elevation around the centre of the face.

Light strength. `radiance` is the emitter radiance that gives a white matte card at the centre of the face, turned to the
light, radiance 1 when nothing is in the way. Images of different lights are therefore comparable and stay near 0..1 on skin.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import MH_PLUGIN
from .render_plan import FACE_LANDMARKS, vh_to_ue
from .samples import HEAD_VERTS, V1
from .mesh_io import read_mesh_bin

VERSION = 1
CHIN_VERTEX = 2977              # underside of the chin on the midline (DNA vertex order, found on the mean of the 499 v1 heads)
SEED = 20261222
SIZE = 1024
SENSOR_MM = 24.                 # the square image is the 24 mm side of a full-frame photo cropped to a square
N_TEXTURES = 153
MAX_STUBBLE = 1
OUT = V1.parent / 'estimator_v1' / 'jobs.json'

HAIR = ['WI_Hair_' + n for n in (
    'S_LowPonytail S_BuzzCut M_BobStraight M_BobCurly S_UpdoBraids S_BobLayered S_CurlyFade M_BobSlick S_SideSweptFringe S_SlickBack '
    'S_BrushCut L_StraightBangs S_360Waves S_CoilBuzzCut S_HairLoss S_RecedeMessy M_Mohawk M_Layered S_SweptUp M_TwistedBraids '
    'L_MessyClumps S_UpdoBuns L_Straight S_Cornrows M_BobMessy S_Clean M_FauxMohawk S_Pixie S_Coil S_AfroFade S_BaldingStubble '
    'S_Messy L_AfroCurly S_Updo S_Casual S_PulledBack M_BobBangs M_SideSweptFringe').split()]
EYEBROWS = ['WI_Eyebrows_' + n for n in (
    'M_Thin L_Scraggly M_Unruly M_SlightArch M_Dense M_Full M_Wide S_Shaded M_FlatThick M_Slit M_Swept L_Shaded M_Natural M_Thick '
    'M_Fine M_Shaded M_Messy S_FlatThin').split()]
EYELASHES = ['WI_Eyelashes_' + n for n in 'L_ThickCurl L_SlightCurl S_Sparse S_Thin S_Fine L_Curl'.split()]
BEARD_STUBBLE = ['WI_Beard_M_Stubble', 'WI_Beard_S_Stubble']
BEARD = ['WI_Beard_' + n for n in 'S_Curly M_MuttonChops S_Uneven L_Full M_Curly L_Messy S_PencilThin S_Full'.split()] + \
        ['WI_Goatee_' + n for n in 'M_Soulpatch L_Wavy S_ChinStrap L_Scraggly M_Pointed S_SoulpatchStrip'.split()]
MUSTACHE_STUBBLE = ['WI_Mustache_' + n for n in 'M_Stubble S_Stubble L_Stubble'.split()]
MUSTACHE = ['WI_Mustache_' + n for n in (
    'S_PencilThin S_Horseshoe S_ChinStrap S_Full L_Full M_Gunslinger L_Scraggly L_Handlebar L_Messy S_Uneven S_Curly M_Curly L_Wavy').split()]
LONG_HAIR = tuple('WI_Hair_' + n for n in ('L_StraightBangs', 'L_MessyClumps', 'L_Straight', 'L_AfroCurly'))

SPLITS = dict(train=dict(looks=2, cameras=4), test=dict(looks=1, cameras=2))
SHARE = dict(hair=.75, facial=.35, makeup=.25, freckles=.40, tight=.60)
# of the looks with facial hair: stubble, a real beard, only a moustache
FACIAL_KINDS = (('stubble', .45), ('beard', .38), ('mustache', .17))

LIGHT_KINDS = ('soft',) * 2 + ('large',) * 4 + ('medium',) * 5 + ('small',) * 3          # order of L00..L13
# emitter edge (m) and distance (m) per kind
LIGHT_SIZE = dict(soft=(2., 3.5), large=(.6, 1.2), medium=(.1, .4), small=(.01, .05))
LIGHT_DISTANCE = dict(soft=(1.5, 2.5), large=(1.1, 2.2), medium=(.8, 2.), small=(.8, 2.5))
# UE shadows treat an area light as one point-like source with blurred edges, so large ones are split into n x n smaller lights
LIGHT_GRID = dict(soft=6, large=4, medium=3, small=1)
PLACES = ('front',) * 7 + ('side',) * 2 + ('top', 'under', 'rim')                       # dealt to the 12 lights that are not soft
N_BLOCKED = 4
BLOCKED = (('large', 'medium', 'medium', 'small'), ('large', 'medium', 'small', 'small'), ('large', 'large', 'medium', 'small'))
MIN_BLOCKER_M = .14             # in front of the centre of the face: clears the nose
HEAD_RADII = (.10, .15, .13)    # half sizes (m) of the head with some hair, blockers stay outside

# median linear base colour of the MetaHuman skin sliders: exp of a cubic in (u, v), fitted to the 499 v1 textures (3-4 % median error)
TONE = np.array([[-.401, -1.436, -.098, .312, -.097, -.154, -1.414, .11, -.174, .165],
                 [-1.136, -2.141, .088, .744, .078, -.331, -1.866, .111, -.192, .295],
                 [-1.508, -2.729, .326, .109, .437, -.415, -1.363, .37, -.352, .365]])


def skin_tone(u, v):
    return np.exp(TONE @ np.array([1, u, v, u*u, u*v, v*v, u**3, u*u*v, u*v*v, v**3]))


def rnd(x, n=5):
    """Plain rounded python numbers, so the file is the same on every machine."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, n) for v in x]
    return round(float(x), n)


def texture_ratings():
    """Epic's rating of the 153 face textures: [{stubble 0..3, wrinkles 0..2, marks 0..2}] (names in the plugin's own file)."""
    a = json.loads(next((MH_PLUGIN / 'Content/Optional/TextureSynthesis').glob('*/texture_attributes.json')).read_text())['attributes']
    return [dict(stubble=s, wrinkles=w, marks=m) for s, w, m in zip(*[a[k]['values'] for k in ('Face Stubble', 'Face Wrinkles', 'Face Marks')])]


# --- head measurements --------------------------------------------------------------------------------------------------------

def head_frame(verts, marks):
    """Face centre and sizes (vhuman metres) from the head's vertices (UE cm, DNA order) and the plugin's landmark ids."""
    v = np.asarray(verts, float)[:HEAD_VERTS]
    ids = lambda k: np.atleast_1d(marks[k].get('vIDs', marks[k].get('vID'))).astype(int)
    brow = v[np.concatenate([ids('brow_middle_line_l'), ids('brow_middle_line_r')])].mean(0)
    lip = v[ids('pt_lip_lower_outer_m')[0]]
    eyes = v[np.concatenate([ids('pt_eye_corner_outer_l'), ids('pt_eye_corner_outer_r')])].mean(0)
    chin = float(v[CHIN_VERTEX, 2])
    face_h = 1.5*(brow[2]-chin)                           # brow..chin is two of the three equal thirds from hairline to chin
    top = float(v[:, 2].max())
    centre = np.array([eyes[0], .5*(brow[1]+lip[1]), chin+.5*face_h])
    vh = lambda p: np.array([p[0], p[2], p[1]])/100
    skull = v[v[:, 2] > chin]
    return dict(centre=rnd(vh(centre)), axis=rnd(vh([eyes[0], .5*(skull[:, 1].min()+skull[:, 1].max()), centre[2]])),
                face_height=rnd(face_h/100), chin=rnd(chin/100), top=rnd(top/100))


def load_heads(root=V1, ids=None):
    """{id: dict(frame, eyes, coefficients_sha256)} of every finished v1 head."""
    marks = json.loads(FACE_LANDMARKS.read_text()); out = {}
    for d in sorted((root / 'samples').iterdir()):
        if (ids and d.name not in ids) or not (d / 'done.json').is_file():
            continue
        p = json.loads((d / 'params.json').read_text())
        verts, _ = read_mesh_bin(d / 'meshes' / 'Face.bin')
        out[d.name] = dict(frame=head_frame(verts, marks), eyes=p['eyes'],
                           coefficients_sha256=hashlib.sha256(json.dumps(p['coefficients']).encode()).hexdigest())
    return out


# --- drawing without gaps -----------------------------------------------------------------------------------------------------

def quota(rng, n, share):
    """n booleans, exactly round(share*n) of them true."""
    out = np.zeros(n, bool); out[:int(round(share*n))] = True
    return rng.permutation(out)


def deck(rng, items, n):
    """n cards from repeatedly shuffled copies of items: counts differ by at most one."""
    out = []
    while len(out) < n:
        out += [items[i] for i in rng.permutation(len(items))]
    return out[:n]


def spread(rng, n):
    """n points in the unit square, each axis hit once per 1/n, chosen for large gaps (best of 40 Latin squares)."""
    best = None
    for _ in range(40):
        p = np.stack([(rng.permutation(n)+rng.random(n))/n for _ in range(2)], -1)
        q = p[rng.permutation(n)[:200]]
        d = np.linalg.norm(q[:, None]-p[None], axis=-1); d[d == 0] = 9
        score = float(np.sort(d, 1)[:, 0].mean())
        if best is None or score > best[0]:
            best = score, p
    return best[1]


def between(rng, lo, hi, log=False):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if log else float(rng.uniform(lo, hi))


def clipped(rng, mean, sd, lo, hi):
    return float(np.clip(rng.normal(mean, sd), lo, hi))


# --- appearance -------------------------------------------------------------------------------------------------------------

def draw_skin(rng, u, v, texture, freckles):
    skin = dict(u=rnd(u), v=rnd(v), face_texture_index=int(texture), roughness=rnd(rng.uniform(.85, 1.15)), freckles=None, accents={})
    if freckles:
        skin['freckles'] = dict(density=rnd(rng.uniform(.1, .6)), strength=rnd(rng.uniform(.2, .8)), saturation=rnd(rng.uniform(.5, 1.)),
                                tone_shift=rnd(rng.uniform(0., .5)), mask=int(rng.integers(1, 4)))
    for r in ('scalp', 'forehead', 'nose', 'under_eye', 'cheeks', 'lips', 'chin', 'ears'):
        skin['accents'][r] = {k: rnd(clipped(rng, .5, .1, 0, 1)) for k in ('redness', 'saturation', 'lightness')}
    return skin


def hsv(h, s, v):
    """Linear RGB of a hue (0..1), saturation and value given in display terms."""
    k = (np.array([5., 3., 1.])+h*6) % 6
    c = v-v*s*np.clip(np.minimum(k, 4-k), 0, 1)
    return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)


def draw_makeup(rng, tone):
    """Foundation, blush, eyes, lips: each worn with probability .55, at least one; strength from faint to heavy."""
    worn = rng.random(4) < .55
    worn[rng.integers(4)] = True
    out = {}
    if worn[0]:
        shade = tone*np.exp(rng.normal(0, .16))*np.exp(rng.normal(0, .05, 3))
        out['foundation'] = dict(color=rnd(np.clip(shade, 0, 1)), intensity=rnd(rng.uniform(.2, 1.)), roughness=rnd(rng.uniform(.35, .9)),
                                 concealer=rnd(rng.uniform(.2, .9)))
    if worn[1]:
        out['blush'] = dict(type=str(rng.choice(['ANGLED', 'APPLE', 'LOW_SWEEP', 'HIGH_CURVE'])),
                            color=rnd(hsv(rng.uniform(-.06, .05) % 1, rng.uniform(.45, .85), rng.uniform(.45, .9))),
                            intensity=rnd(rng.uniform(.15, .8)), roughness=rnd(rng.uniform(.4, .8)))
    if worn[2]:
        dark = rng.random() < .55
        colour = lambda: hsv(rng.uniform(.0, .12), rng.uniform(.2, .6), rng.uniform(.05, .35)) if dark else hsv(rng.random(), rng.uniform(.2, .8), rng.uniform(.2, .75))
        out['eyes'] = dict(type=str(rng.choice(['THIN_LINER', 'SOFT_SMOKEY', 'FULL_THIN_LINER', 'CAT_EYE', 'PANDA_SMUDGE', 'DRAMATIC_SMUDGE', 'DOUBLE_MOD', 'CLASSIC_BAR'])),
                           primary_color=rnd(colour()), secondary_color=rnd(colour()), roughness=rnd(rng.uniform(.4, .9)),
                           opacity=rnd(rng.uniform(.3, 1.)), metalness=rnd(rng.uniform(0, .25)))
    if worn[3]:
        out['lips'] = dict(type=str(rng.choice(['NATURAL', 'HOLLYWOOD', 'CUPID'])),
                           color=rnd(hsv((rng.uniform(-.09, .04) if rng.random() < .85 else rng.random()) % 1, rng.uniform(.35, .95), rng.uniform(.2, .85))),
                           roughness=rnd(rng.uniform(.15, .7)), opacity=rnd(rng.uniform(.3, 1.)), metalness=rnd(rng.uniform(0, .25)))
    return out


def hair_colour(rng):
    """Melanin mostly dark, some mid and light (below .1 is bleached white); one look in eight greying."""
    k = rng.random()
    melanin = rng.uniform(.6, 1.) if k < .5 else rng.uniform(.3, .6) if k < .75 else rng.uniform(.1, .3)
    return dict(Melanin=melanin, Redness=rng.uniform(0, .35) if rng.random() < .82 else rng.uniform(.35, 1.), Roughness=rng.uniform(.18, .55),
                Whiteness=rng.uniform(.2, 1.) if rng.random() < .12 else 0.)


def groom(rng, name, base, *, darker=0.):
    """One groom with the look's hair colour, slightly varied."""
    p = dict(Melanin=clipped(rng, base['Melanin']+darker, .06, 0, 1), Redness=clipped(rng, base['Redness'], .05, 0, 1),
             Roughness=clipped(rng, base['Roughness'], .05, .12, .7), Whiteness=clipped(rng, base['Whiteness'], .08, 0, 1) if base['Whiteness'] else 0.)
    return dict(asset=name, params={k: rnd(v) for k, v in p.items()})


def draw_outfit(rng):
    """The plugin's T-shirt, plain neutral or coloured."""
    if rng.random() < .45:
        c = np.full(3, rng.uniform(.02, .85))*np.exp(rng.normal(0, .03, 3))
    else:
        c = hsv(rng.random(), rng.uniform(.15, .8), rng.uniform(.15, .85))
    return dict(asset='WI_DefaultGarment', params=dict(PrimaryColorShirt=rnd(np.clip(c, 0, 1)), SecondaryColorShirt=rnd(np.clip(c*rng.uniform(.6, 1.1), 0, 1))))


# --- cameras ------------------------------------------------------------------------------------------------------------------

def rotation(yaw, pitch, roll):
    """Rows right, up, back of a camera orbiting the head: + yaw looks from the subject's left, + pitch from above."""
    y, p, r = np.deg2rad([yaw, pitch, roll])
    back = np.array([np.sin(y)*np.cos(p), np.sin(p), np.cos(y)*np.cos(p)])
    right = np.array([np.cos(y), 0., -np.sin(y)]); up = np.cross(back, right)
    return np.stack([np.cos(r)*right+np.sin(r)*up, np.cos(r)*up-np.sin(r)*right, back])


def draw_camera(rng, frame, yaw, tight, size):
    pitch = clipped(rng, 0, 9, -20, 20); roll = clipped(rng, 0, 4, -10, 10)
    focal_mm = between(rng, 35, 105, log=True)
    share = rng.uniform(.62, .78) if tight else rng.uniform(.45, .55)            # face height / image height
    field = frame['face_height']/share                                           # metres across the image at the aim point
    r = rotation(yaw, pitch, roll)
    centre, axis = np.array(frame['centre']), np.array(frame['axis'])
    # aim a little inside the face, further in for side views, so that the visible part stays in the middle
    aim = centre+(axis-centre)*(.25+.5*abs(np.sin(np.deg2rad(yaw))))
    aim = aim+(0. if tight else -.03)*field*np.array([0, 1, 0])+r[0]*rng.uniform(-.04, .04)*field+r[1]*rng.uniform(-.04, .04)*field
    distance = field*focal_mm/SENSOR_MM
    origin = aim+r[2]*distance; focal_px = focal_mm/SENSOR_MM*size
    ue = vh_to_ue(origin)
    return dict(vhuman=dict(origin=rnd(origin, 6), rotation=rnd(r, 8), focal_px=rnd(focal_px, 4), size=[size, size], units='metres'),
                ue=dict(location_cm=rnd(ue, 4), forward=rnd(vh_to_ue(-r[2])/100, 8), up=rnd(vh_to_ue(r[1])/100, 8), fov_deg=rnd(np.rad2deg(2*np.arctan(.5*size/focal_px)), 6)),
                yaw=rnd(yaw, 3), pitch=rnd(pitch, 3), roll=rnd(roll, 3), focal_mm=rnd(focal_mm, 3), distance_m=rnd(distance), face_share=rnd(share),
                framing='face' if tight else 'head_and_neck')


def draw_yaws(rng, n):
    """One view near the front, the others from a bell curve that is dense in front and reaches both sides."""
    side = rng.choice([-1, 1]); out = [rng.uniform(-12, 12)]
    for i in range(n-1):
        out.append(side*(1 if i % 2 else -1)*min(abs(rng.normal(0, 34)), rng.uniform(52, 60)))
    return rng.permutation(out)


# --- lights -------------------------------------------------------------------------------------------------------------------

def direction(azimuth, elevation):
    a, e = np.deg2rad([azimuth, elevation])
    return np.array([np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)])


def draw_place(rng, place):
    sign = rng.choice([-1, 1])
    if place == 'front':
        return clipped(rng, 0, 32, -65, 65), rng.uniform(-10, 55)
    if place == 'side':
        return sign*rng.uniform(65, 110), rng.uniform(-10, 45)
    if place == 'top':
        return rng.uniform(-60, 60), rng.uniform(60, 85)
    if place == 'under':
        return rng.uniform(-60, 60), rng.uniform(-50, -20)
    if place == 'rim':
        return sign*rng.uniform(115, 165), rng.uniform(0, 55)
    if place == 'fill_front':
        return clipped(rng, 0, 30, -60, 60), rng.uniform(-5, 45)
    return rng.uniform(-120, 120), rng.uniform(10, 75)                           # fill_any: window or sky side


def form_factor(w, h, d):
    """Share of the hemisphere (cosine weighted) that a w x h card fills, seen from distance d on its axis."""
    x, y = .5*w/d, .5*h/d; a, b = np.sqrt(1+x*x), np.sqrt(1+y*y)
    return float(4/(2*np.pi)*(x/a*np.arctan(y/a)+y/b*np.arctan(x/b)))


def axes_of(d):
    """Right and up of a card facing along d (unit)."""
    up = np.array([0., 1., 0.]) if abs(d[1]) < .98 else np.array([0., 0., 1.])
    right = np.cross(up, d); right /= np.linalg.norm(right)
    return right, np.cross(d, right)


def head_exit(p, d, axis):
    """Distance from p along the unit vector d until it leaves the ellipsoid around the head's axis point."""
    r = np.array(HEAD_RADII); a, b = (np.asarray(p)-axis)/r, d/r
    q = (a @ b)**2-(b @ b)*(a @ a-1)
    return max(float((-(a @ b)+np.sqrt(q))/(b @ b)), 0.) if q > 0 else 0.


def draw_blocker(rng, kind, position, size, centre, axis):
    """A few boxes or balls between light and face. Shapes are laid out as the shadow wanted on the plane through the face
    (cm-scale numbers in metres), then shrunk towards the light, so the shadow lands where intended."""
    d = position-centre; dist = float(np.linalg.norm(d)); d = d/dist
    # shadow edge width on the face = emitter size * h/(dist-h): pick a width, solve for the height h above the face
    lo, hi = dict(large=(.03, .10), medium=(.006, .06), small=(.0005, .012))[kind]
    width = between(rng, lo, hi, log=True)
    h = float(np.clip(width*dist/(size+width), max(MIN_BLOCKER_M, head_exit(centre, d, axis)+.03), .6*dist)); k = (dist-h)/dist
    right, up = axes_of(d)
    shape = str(rng.choice(['edge', 'edge', 'bar', 'blinds', 'ball', 'leaves', 'corner']))
    angle = rng.uniform(0, np.pi); a = np.array([np.cos(angle), np.sin(angle)]); b = np.array([-a[1], a[0]])
    p = rng.normal(0, .03, 2); parts = []
    box = lambda c, along, w, l: parts.append(('box', c, along, w, l))
    if shape == 'edge':                                                          # half of the face in shadow
        box(p+a*.35, a, .70, .90)
    elif shape == 'corner':
        box(p+a*.35, a, .70, .90); box(p+b*.35, b, .70, .90)
    elif shape == 'bar':
        box(p, a, rng.uniform(.02, .06), .90)
    elif shape == 'blinds':
        w = rng.uniform(.012, .035); pitch = w*rng.uniform(1.7, 2.6); n = int(rng.integers(4, 9))
        for i in range(n):
            box(p+a*(i-.5*(n-1))*pitch, a, w, .90)
    elif shape == 'ball':
        parts.append(('ball', p*1.6, a, *[rng.uniform(.06, .14)]*2))
    else:
        for _ in range(int(rng.integers(9, 17))):
            q = rng.normal(0, .07, 2); t = rng.uniform(0, np.pi); s = rng.uniform(.018, .06)
            parts.append(('ball', q, np.array([np.cos(t), np.sin(t)]), s, s*rng.uniform(.35, .9)))
    out = []
    for form, c, along, w, l in parts:
        along3 = along[0]*right+along[1]*up; across3 = -along[1]*right+along[0]*up
        spot = centre+c[0]*right+c[1]*up
        q = position+(spot-position)*k
        out.append(dict(form=form, position=rnd(q, 6), x_axis=rnd(along3, 6), y_axis=rnd(across3, 6), size=rnd([w*k, l*k, .003 if form == 'box' else min(w, l)*k], 6)))
    return dict(shape=shape, height_m=rnd(h), shadow_edge_m=rnd(size*h/(dist-h)), parts=out)


def draw_lights(rng, frame):
    centre = np.array(frame['centre'])
    places = ['fill_front', 'fill_any'] + [PLACES[i] for i in rng.permutation(len(PLACES))]
    want = Counter(BLOCKED[int(rng.integers(len(BLOCKED)))]); blocked = set()
    for kind, n in want.items():
        blocked |= set(rng.permutation([i for i, k in enumerate(LIGHT_KINDS) if k == kind])[:n].tolist())
    rim = places.index('rim')
    if rim in blocked:                                                           # light from behind draws no shadow edges on the face
        i = int(rng.choice([i for i in range(2, len(LIGHT_KINDS)) if i not in blocked])); places[rim], places[i] = places[i], places[rim]
    out = []
    for i, kind in enumerate(LIGHT_KINDS):
        (s0, s1), (d0, d1) = LIGHT_SIZE[kind], LIGHT_DISTANCE[kind]
        if kind == 'large' and i in blocked:                                     # smaller and further away: a shadow edge remains
            s1, d0 = .8, 1.6
        edge = between(rng, s0, s1, log=True); aspect = between(rng, .7, 1.43, log=True) if kind in ('large', 'medium') else 1.
        w, h = np.clip([edge*np.sqrt(aspect), edge/np.sqrt(aspect)], s0, s1)
        dist = between(rng, d0, d1); az, el = draw_place(rng, places[i])
        position = centre+direction(az, el)*dist
        aim = centre+rng.normal(0, .02, 3); f = aim-position; f /= np.linalg.norm(f)
        roll = rng.uniform(0, 90) if kind != 'soft' else 0.; r0, u0 = axes_of(f); c, s = np.cos(np.deg2rad(roll)), np.sin(np.deg2rad(roll))
        radiance = 1/form_factor(w, h, dist)                                     # white card at the face centre -> radiance 1
        block = draw_blocker(rng, kind, position, float(np.sqrt(w*h)), centre, np.array(frame['axis'])) if i in blocked else None
        out.append(dict(kind=kind+('+blocker' if block else ''), place=places[i], type='rect', position=rnd(position, 6), direction=rnd(f, 8),
                        up=rnd(c*u0+s*r0, 8), size=rnd([w, h], 6), distance_m=rnd(dist), azimuth=rnd(az, 3), elevation=rnd(el, 3),
                        radiance=rnd(radiance, 6), grid=LIGHT_GRID[kind], color=[1., 1., 1.], blocker=block))
    return out


# --- the list -----------------------------------------------------------------------------------------------------------------

def build_looks(rng, split, heads, eye_donors, textures, ratings, plan, size):
    """Looks of one split. textures: one index per look, already dealt."""
    ids = sorted(heads); k = plan['looks']; n = len(ids)*k
    tone = spread(rng, n)
    has = {name: quota(rng, n, SHARE[name]) for name in ('hair', 'facial', 'makeup', 'freckles')}
    kinds = iter(rng.permutation(sum(([name]*int(np.ceil(p*has['facial'].sum())) for name, p in FACIAL_KINDS), []))[:has['facial'].sum()].tolist())
    cards = {name: iter(deck(rng, items, n)) for name, items in (
        ('hair', HAIR), ('brows', EYEBROWS), ('lashes', EYELASHES), ('beard', BEARD), ('mustache', MUSTACHE), ('beard_stubble', BEARD_STUBBLE), ('mustache_stubble', MUSTACHE_STUBBLE))}
    tight = quota(rng, n*plan['cameras'], SHARE['tight']); looks = []
    for i in range(n):
        head = ids[i//k]; frame = heads[head]['frame']; base = hair_colour(rng); facial = next(kinds) if has['facial'][i] else None
        skin = dict(draw_skin(rng, *tone[i], textures[i], has['freckles'][i]), texture_ratings=ratings[textures[i]])
        donor = head if i % k == 0 else eye_donors[int(rng.integers(len(eye_donors)))]
        grooms = dict(Eyebrows=groom(rng, next(cards['brows']), base, darker=.1), Eyelashes=groom(rng, next(cards['lashes']), base, darker=.25))
        if has['hair'][i]:
            grooms['Hair'] = groom(rng, next(cards['hair']), base)
        if facial == 'stubble':                                                  # moustache area shaved in one of five
            grooms['Beard'] = groom(rng, next(cards['beard_stubble']), base)
            if rng.random() < .8:
                grooms['Mustache'] = groom(rng, next(cards['mustache_stubble']), base)
        elif facial == 'beard':
            grooms['Beard'] = groom(rng, next(cards['beard']), base)
            if rng.random() < .85:
                grooms['Mustache'] = groom(rng, next(cards['mustache']), base)
        elif facial == 'mustache':
            grooms['Mustache'] = groom(rng, next(cards['mustache']), base)
        yaws = draw_yaws(rng, plan['cameras']); cams, lights = {}, {}
        for c in range(plan['cameras']):
            cams[f'c{c:02d}'] = draw_camera(rng, frame, float(yaws[c]), bool(tight[i*plan['cameras']+c]), size)
            lights[f'c{c:02d}'] = draw_lights(rng, frame)
        looks.append(dict(look_id=f'{head}_{"abcd"[i % k]}', split=split, head_id=head, coefficients_sha256=heads[head]['coefficients_sha256'], eyes_from=donor,
                          frame=frame, skin=skin, makeup=draw_makeup(rng, skin_tone(*tone[i])) if has['makeup'][i] else {}, facial_hair=facial, grooms=grooms,
                          outfit=draw_outfit(rng), cameras=cams, lights=lights))
    return looks


def deal_textures(rng, items, n, per_head):
    """A deck in which the looks of one head never share a texture."""
    cards = deck(rng, items, n)
    for i in range(n):
        first = i-i % per_head
        if cards[i] in cards[first:i]:
            j = next(j for j in range(n) if j//per_head != i//per_head and cards[j] not in cards[first:first+per_head]
                     and cards[i] not in cards[j-j % per_head:j-j % per_head+per_head])
            cards[i], cards[j] = cards[j], cards[i]
    return cards


def share_hair(looks):
    """Both looks of a head get the hairstyle of the first (each keeps its own hair colour). Fitting a hairstyle to a head is the
    slowest step of a render, and UE does it once per head and hairstyle."""
    first = {}
    for l in looks:
        if 'Hair' in l['grooms']:
            l['grooms']['Hair']['asset'] = first.setdefault(l['head_id'], l['grooms']['Hair']['asset'])


def build_jobs(heads, held_out_ids, held_out_textures, ratings, *, max_stubble=MAX_STUBBLE, shared_hair=False, seed=SEED, size=SIZE, splits=SPLITS):
    """heads: load_heads() of the 499 v1 heads (or stand-ins with frame, eyes and coefficients_sha256); ratings: texture_ratings()."""
    held, held_tex = set(held_out_ids), sorted(set(int(t) for t in held_out_textures))
    if len(ratings) != N_TEXTURES:
        raise ValueError(f'{len(ratings)} texture ratings, expected {N_TEXTURES}')
    seen_tex = [t for t in range(N_TEXTURES) if t not in held_tex and ratings[t]['stubble'] <= max_stubble]
    groups = dict(train={k: v for k, v in heads.items() if k not in held}, test={k: v for k, v in heads.items() if k in held})
    looks = []
    for s, split in enumerate(('train', 'test')):
        rng = np.random.default_rng((seed, s)); plan, own = splits[split], groups[split]; n = len(own)*plan['looks']
        if split == 'train':
            textures = deal_textures(rng, seen_tex, n, plan['looks'])
        else:                                                                    # unseen heads: about 60 % with unseen textures as well
            m = int(np.ceil(.6*n)); pool = deck(rng, held_tex, m)+deck(rng, seen_tex, n-m); textures = [pool[i] for i in rng.permutation(n)]
        looks += build_looks(rng, split, own, sorted(own), textures, ratings, plan, size)
    if shared_hair:
        share_hair(looks)
    return dict(version=VERSION, seed=seed, size=size, max_stubble=max_stubble, **(dict(shared_hair=True) if shared_hair else {}), light_kinds=list(LIGHT_KINDS), sensor_mm=SENSOR_MM,
                units='vhuman metres: x subject left, y up, z facing; ue: centimetres, x left, y facing, z up', looks=looks)


def pilot(jobs):
    """Train looks that cover what can go wrong: {reason: look_id}, seven different looks."""
    looks = [l for l in jobs['looks'] if l['split'] == 'train']; used, out = set(), {}
    tests = dict(
        clean_shaven_light=lambda l: not l['facial_hair'] and l['skin']['u'] < .15 and 'Hair' in l['grooms'] and l['grooms']['Hair']['asset'] not in LONG_HAIR and not l['makeup'],
        stubble=lambda l: l['facial_hair'] == 'stubble' and 'Mustache' in l['grooms'] and .2 < l['skin']['u'] < .5,
        full_beard=lambda l: l['grooms'].get('Beard', {}).get('asset') in ('WI_Beard_S_Full', 'WI_Beard_L_Full') and 'Mustache' in l['grooms'],
        dark_skin=lambda l: l['skin']['u'] > .85 and 'Hair' in l['grooms'] and l['facial_hair'] != 'beard',
        long_hair=lambda l: l['grooms'].get('Hair', {}).get('asset') in LONG_HAIR and not l['facial_hair'],
        makeup=lambda l: {'foundation', 'eyes', 'lips'} <= set(l['makeup']) and not l['facial_hair'],
        bald_freckles=lambda l: 'Hair' not in l['grooms'] and l['skin']['freckles'] and not l['facial_hair'])
    for name, ok in tests.items():
        l = next(l for l in looks if l['look_id'] not in used and l['head_id'] not in {u[:-2] for u in used} and ok(l))
        used.add(l['look_id']); out[name] = l['look_id']
    return out


def summary(jobs):
    out = {}
    for split in SPLITS:
        ls = [l for l in jobs['looks'] if l['split'] == split]
        cams = sum(len(l['cameras']) for l in ls)
        out[split] = dict(looks=len(ls), heads=len({l['head_id'] for l in ls}), cameras=cams, lit_images=cams*len(LIGHT_KINDS), textures=len({l['skin']['face_texture_index'] for l in ls}),
                          scalp_hair=sum('Hair' in l['grooms'] for l in ls), facial=dict(Counter(str(l['facial_hair']) for l in ls)), makeup=sum(bool(l['makeup']) for l in ls),
                          freckles=sum(bool(l['skin']['freckles']) for l in ls),
                          texture_stubble=dict(sorted(Counter(l['skin']['texture_ratings']['stubble'] for l in ls).items())), blocked=dict(Counter(b['blocker']['shape'] for l in ls for c in l['lights'].values() for b in c if b['blocker'])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=OUT); ap.add_argument('--seed', type=int, default=SEED); ap.add_argument('--size', type=int, default=SIZE)
    ap.add_argument('--max-stubble', type=int, default=MAX_STUBBLE, choices=range(4), help='strongest beard shadow allowed in the skin textures of train looks (3 = all textures)')
    ap.add_argument('--share-hair', action='store_true', help='both looks of a head wear the same hairstyle: shorter render, nothing else changes')
    ap.add_argument('--pilot', action='store_true', help='also print the seven looks of the trial run')
    a = ap.parse_args()
    s = json.loads((V1 / 'sampling.json').read_text())
    jobs = build_jobs(load_heads(), s['held_out_ids'], s['held_out_texture_indices'], texture_ratings(), max_stubble=a.max_stubble, shared_hair=a.share_hair, seed=a.seed, size=a.size)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix('.tmp'); tmp.write_text(json.dumps(jobs)); tmp.replace(a.out)
    print(json.dumps(summary(jobs), indent=1)); print(f'{a.out}: {a.out.stat().st_size/1e6:.1f} MB, sha256 {hashlib.sha256(a.out.read_bytes()).hexdigest()[:16]}')
    if a.pilot:
        print(json.dumps(pilot(jobs), indent=1))


if __name__ == '__main__':
    main()
