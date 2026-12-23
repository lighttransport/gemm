"""Job list and packer of the one-light-at-a-time MetaHuman renders; needs neither Unreal nor the v1 dataset."""
import json

import numpy as np
import pytest

from server.vhuman.metahuman import estimator_jobs as ej

pytest.importorskip('cv2')
OpenEXR = pytest.importorskip('OpenEXR')
from server.vhuman.metahuman import estimator_pack as ep      # noqa: E402

SIZE = 64


def fake_heads(n=60):
    out = {}
    for i in range(n):
        h = .2+.0004*i
        frame = dict(centre=[0., 1.49+h/2, .11], axis=[0., 1.49+h/2, .02], face_height=h, chin=1.49, top=1.72)
        out[f'mh_{i:06d}'] = dict(frame=frame, eyes={}, coefficients_sha256=f'{i:064x}')
    return out


RATINGS = [dict(stubble=i % 4, wrinkles=i % 3, marks=0) for i in range(ej.N_TEXTURES)]


@pytest.fixture(scope='module')
def setup():
    heads = fake_heads(); held = sorted(heads)[::6]; held_tex = [3, 17, 52, 90, 149]
    return heads, held, held_tex, ej.build_jobs(heads, held, held_tex, RATINGS, size=SIZE)


def looks(jobs, split):
    return [l for l in jobs['looks'] if l['split'] == split]


def test_held_out_heads_and_textures_stay_out_of_train(setup):
    heads, held, held_tex, jobs = setup
    train, test = looks(jobs, 'train'), looks(jobs, 'test')
    assert {l['head_id'] for l in train} == set(heads)-set(held) and {l['head_id'] for l in test} == set(held)
    assert not {l['skin']['face_texture_index'] for l in train} & set(held_tex)
    assert not {l['eyes_from'] for l in train} & set(held)
    assert sum(l['skin']['face_texture_index'] in held_tex for l in test) >= len(test)/2
    assert len(train) == 2*(len(heads)-len(held)) and len(test) == len(held)
    for a, b in zip(train[::2], train[1::2]):
        assert a['head_id'] == b['head_id'] and a['skin']['face_texture_index'] != b['skin']['face_texture_index']


def test_same_seed_same_file(setup):
    heads, held, held_tex, jobs = setup
    assert json.dumps(ej.build_jobs(heads, held, held_tex, RATINGS, size=SIZE)) == json.dumps(jobs)
    assert json.dumps(ej.build_jobs(heads, held, held_tex, RATINGS, size=SIZE, seed=1)) != json.dumps(jobs)


def test_textures_with_beard_shadow_stay_out_of_train(setup):
    heads, held, held_tex, jobs = setup
    assert {l['skin']['texture_ratings']['stubble'] for l in looks(jobs, 'train')} == {0, 1}
    every = ej.build_jobs(heads, held, held_tex, RATINGS, size=SIZE, max_stubble=3)
    assert {l['skin']['texture_ratings']['stubble'] for l in looks(every, 'train')} == {0, 1, 2, 3}
    assert all(l['skin']['texture_ratings'] == RATINGS[l['skin']['face_texture_index']] for l in jobs['looks']+every['looks'])


def test_shared_hair_only_changes_the_hairstyle_of_second_looks(setup):
    heads, held, held_tex, jobs = setup
    shared = ej.build_jobs(heads, held, held_tex, RATINGS, size=SIZE, shared_hair=True); styles = {}
    assert shared['shared_hair'] and 'shared_hair' not in jobs
    for a, b in zip(jobs['looks'], shared['looks']):
        if 'Hair' in b['grooms']:
            styles.setdefault(b['head_id'], set()).add(b['grooms']['Hair']['asset'])
            a = json.loads(json.dumps(a)); a['grooms']['Hair']['asset'] = b['grooms']['Hair']['asset']
        assert a == b
    assert all(len(s) == 1 for s in styles.values())
    run = [(l['head_id'], l['grooms'].get('Hair', {}).get('asset')) for l in ep.order(shared['looks'])]           # and they follow each other
    pairs = [i for i, r in enumerate(run) if r[1] and run.count(r) == 2]
    assert pairs and sum(run[i+1] == run[i] for i in pairs[:-1]) >= len(pairs)/2-1


def test_shares_and_tone_range(setup):
    train = looks(setup[3], 'train'); n = len(train); share = lambda f: sum(map(bool, map(f, train)))/n
    assert share(lambda l: 'Hair' in l['grooms']) == pytest.approx(.75, abs=1/n)
    assert share(lambda l: l['facial_hair']) == pytest.approx(.35, abs=1/n)
    assert share(lambda l: l['makeup']) == pytest.approx(.25, abs=1/n) and share(lambda l: l['skin']['freckles']) == pytest.approx(.4, abs=1/n)
    assert all({'Eyebrows', 'Eyelashes'} <= set(l['grooms']) for l in train)
    for k in 'uv':                                               # every tenth of both tone sliders is used
        assert (np.histogram([l['skin'][k] for l in train], 10, (0, 1))[0] > 0).all()
    assert sum(l['facial_hair'] == 'stubble' for l in train) >= .3*sum(bool(l['facial_hair']) for l in train)


def test_cameras(setup):
    cams = [(l, c) for l in setup[3]['looks'] for c in l['cameras'].values()]
    assert all(len(l['cameras']) == (4 if l['split'] == 'train' else 2) for l in setup[3]['looks'])
    assert np.mean([c['framing'] == 'face' for _, c in cams]) == pytest.approx(.6, abs=.02)
    for l, c in cams:
        assert abs(c['yaw']) <= 60 and abs(c['pitch']) <= 20 and abs(c['roll']) <= 10 and 35 <= c['focal_mm'] <= 105
        r = np.array(c['vhuman']['rotation']); assert np.allclose(r @ r.T, np.eye(3), atol=1e-6) and np.linalg.det(r) > 0
        p = (np.array(l['frame']['centre'])-c['vhuman']['origin']) @ r.T             # the face centre is in front, near the middle
        assert p[2] < 0 and np.abs(p[:2]/-p[2]*c['vhuman']['focal_px']).max() < .25*SIZE
        ue = c['ue']; o = c['vhuman']['origin']
        assert np.allclose(ue['location_cm'], [100*o[0], 100*o[2], 100*o[1]], atol=1e-3)
        assert np.allclose(ue['forward'], [-r[2][0], -r[2][2], -r[2][1]], atol=1e-6)
        assert np.tan(np.deg2rad(ue['fov_deg']/2))*c['vhuman']['focal_px'] == pytest.approx(SIZE/2, rel=1e-4)
    yaw = np.abs([c['yaw'] for _, c in cams]); assert (yaw < 30).mean() > .5 and (yaw > 40).mean() > .08


def test_lights(setup):
    ranges = dict(soft=(2, 3.5), large=(.6, 1.2), medium=(.1, .4), small=(.01, .05)); azimuth = []
    for l in setup[3]['looks']:
        centre = np.array(l['frame']['centre'])
        assert set(l['lights']) == set(l['cameras'])
        for name, lights in l['lights'].items():
            assert [x['kind'].split('+')[0] for x in lights] == ['soft']*2+['large']*4+['medium']*5+['small']*3
            blocked = [x for x in lights if x['blocker']]
            assert len(blocked) == 4 and len({x['kind'] for x in blocked}) >= 2 and all(x['place'] != 'rim' for x in blocked)
            assert {'front', 'side', 'top', 'under', 'rim'} <= {x['place'] for x in lights}
            for x in lights:
                lo, hi = ranges[x['kind'].split('+')[0]]
                assert lo-1e-5 <= min(x['size']) and max(x['size']) <= hi+1e-5 and x['color'] == [1., 1., 1.]
                assert x['kind'].endswith('+blocker') == bool(x['blocker'])
                p, d, u = (np.array(x[k]) for k in ('position', 'direction', 'up'))
                assert np.linalg.norm(p-centre) == pytest.approx(x['distance_m'], abs=1e-4) and np.linalg.norm(d) == pytest.approx(1, abs=1e-6)
                assert abs(d @ u) < 1e-6 and d @ (centre-p)/x['distance_m'] > .99
                azimuth.append(abs(x['azimuth']))
                for part in (x['blocker'] or dict(parts=[]))['parts']:               # between light and face, clear of the nose
                    t = (np.array(part['position'])-centre) @ (p-centre)/x['distance_m']**2
                    assert 0 < t < 1 and t*x['distance_m'] > .13
    azimuth = np.array(azimuth); assert (azimuth < 90).mean() > .7 and (azimuth > 90).mean() > .05


def test_light_strength_is_the_form_factor():
    assert ej.form_factor(1e-3, 1e-3, 1.) == pytest.approx(1e-6/np.pi, rel=1e-4)       # small source: area / (pi d^2)
    assert ej.form_factor(1e4, 1e4, 1.) == pytest.approx(1, rel=1e-3)                  # fills the hemisphere


# --- the packer on a synthetic look -------------------------------------------------------------------------------------------

def smooth(rng, shape, lo, hi, n=5):
    import cv2
    g = cv2.resize(rng.random((n, n, shape[2])).astype(np.float32), shape[1::-1], interpolation=cv2.INTER_CUBIC).reshape(shape)
    return np.clip(lo+(hi-lo)*g, min(lo, 0), None)


def fake_raw(folder, look, seed=0):
    """What Unreal would write for a disc-shaped head with a brow (strands and paint), stubble paint and a scalp cap."""
    rng = np.random.default_rng(seed); truth = {}; n = SIZE
    yy, xx = np.mgrid[0:n, 0:n]/n-.5; cover = np.clip((.36-np.hypot(xx, yy))*n+.5, 0, 1).astype(np.float32)
    maps = np.zeros((4*n, 5*n, 4), np.float32); folder.mkdir(parents=True)
    write = lambda name, a: OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGBA': np.ascontiguousarray(a, np.float16)}).write(str(folder/name))
    for row, (name, cam) in enumerate(sorted(look['cameras'].items())):
        R = np.array(cam['vhuman']['rotation'], np.float32)
        albedo = smooth(rng, (n, n, 3), .15, .8)
        z = np.sqrt(np.clip(1-(xx**2+yy**2)/.42**2, .02, 1)); cam_n = np.stack([xx/.42, -yy/.42, z], -1); cam_n = (cam_n/np.linalg.norm(cam_n, axis=-1, keepdims=True)).astype(np.float32)
        world = (cam_n @ R)[..., [0, 2, 1]]
        facial = ((yy > .1) & (yy < .25) & (abs(xx) < .15))*.4*(cover > .99); scalp = (yy < -.22)*.9*(cover > .99)                   # painted
        brow = ((abs(yy+.08) < .03) & (abs(xx) < .2)).astype(np.float32)*.7; fringe = (yy < -.3)*(abs(xx) < .4)*.5                   # strands
        eye = ((abs(yy) < .02) & (abs(xx) < .1)).astype(np.float32); c = cover[..., None]
        coded = albedo*(1-facial-scalp)[..., None]; coded[..., 0] += facial; coded[..., 1] += scalp
        skin = np.stack([cover*(1-eye), cover*eye, 0*cover], -1); hair = np.stack([brow, fringe, cover*(1-brow-fringe)], -1)
        for col, img in enumerate((albedo*c, world*c-(1-c)/np.sqrt(3), coded*c, skin, hair)):
            maps[row*n:(row+1)*n, col*n:(col+1)*n, :3] = img
        alpha = hair.sum(-1); lit = np.zeros((4*n, 4*n, 4), np.float32); lit[..., 3] = 1
        images = [smooth(rng, (n, n, 3), 0, 2.)*(alpha > 0)[..., None] for _ in range(14)]
        start = images[0] if row == 0 else start
        for i, x in enumerate(images+[start]*(row == len(look['cameras'])-1)):
            lit[(i//4)*n:(i//4+1)*n, (i % 4)*n:(i % 4+1)*n, :3] = x
        write(f'{name}.exr', lit)
        rest = hair[..., 2]
        truth[name] = dict(albedo=albedo, normal=cam_n, cover=cover, lit=images, masks=np.stack([skin[..., 0], brow+rest*facial, fringe+rest*scalp, alpha], -1))
    write('maps.exr', maps); (folder/'record.json').write_text(json.dumps(dict(ok=True, seconds=dict(total=1.))))
    return truth


def the_look(jobs):
    return next(l for l in jobs['looks'] if l['split'] == 'train' and 'Hair' in l['grooms'])


def test_pack_round_trip(setup, tmp_path):
    import cv2
    look = the_look(setup[3]); raw = tmp_path/'_raw'/look['look_id']; truth = fake_raw(raw, look); (raw/'c00_add.exr').write_bytes(b'keep me')
    lid, state, size, _ = ep.pack_look(look, SIZE, tmp_path, params=dict(coefficients=[0.], eyes={}))
    assert state == 'ok' and size > 0
    d = tmp_path/'train'/lid; ep.verify_look(d, look, SIZE)
    assert [f.name for f in raw.iterdir()] == ['c00_add.exr'] and not any((tmp_path/'_tmp').iterdir())                              # only converted files are gone
    for name, t in truth.items():
        inside = t['cover'] > .99; edge = t['cover'] > .3
        for i, x in enumerate(t['lit']):
            f = OpenEXR.File(str(d/f'{name}_L{i:02d}.exr'), separate_channels=True).parts[0]; assert set(f.channels) == set('RGB')
            y = np.stack([f.channels[c].pixels for c in 'RGB'], -1); assert f.header['compression'] == OpenEXR.DWAB_COMPRESSION and y.dtype == np.float16
            lum = x.mean(-1); sel = lum > .05; assert np.median(np.abs(y-x).mean(-1)[sel]/lum[sel]) < .02
        albedo = ep.read_half(d/f'{name}_albedo.exr'); assert np.abs(albedo-t['albedo'])[edge].max() < .02
        normal = ep.read_half(d/f'{name}_normal.exr').astype(np.float32); assert (normal*t['normal']).sum(-1)[edge].min() > .999
        assert (normal[t['cover'] == 0] == 0).all() and (normal[inside][:, 2] > 0).all()
        m = cv2.imread(str(d/f'{name}_masks.png'), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0, 3]]/255.
        assert np.abs(m-t['masks'])[inside].max() < .03 and np.abs(m[..., 3]-t['masks'][..., 3]).max() < .01
    rec = json.loads((d/'look.json').read_text()); assert rec['split'] == 'train' and rec['face_texture_index'] == look['skin']['face_texture_index'] and rec['lit_error']['median'] < .02
    lights = json.loads((d/'lights.json').read_text()); assert list(lights['cameras']) == sorted(look['cameras']) and len(lights['cameras']['c00']) == 14


@pytest.mark.parametrize('damage, words', [('stray light', 'lit in the background'), ('no skin matte', 'skin covers only'), ('changed on the way', 'changed while'), ('missing file', 'c01.exr'),
                                           ('lights off', 'reach nothing')])
def test_bad_raw_looks_are_not_published(setup, tmp_path, damage, words):
    look = the_look(setup[3]); raw = tmp_path/'_raw'/look['look_id']; fake_raw(raw, look)
    if damage == 'missing file':
        (raw/'c01.exr').unlink()
    else:
        f = raw/{'stray light': 'c01.exr', 'no skin matte': 'maps.exr', 'changed on the way': 'c03.exr', 'lights off': 'c01.exr'}[damage]; a = OpenEXR.File(str(f)).parts[0].channels['RGBA'].pixels.copy()
        if damage == 'stray light':
            a[:3, :3, :3] = .5
        elif damage == 'changed on the way':
            a[3*SIZE:, 2*SIZE:3*SIZE] *= 1.1
        elif damage == 'lights off':
            a[:SIZE, :, :3] = 0                                              # lights 0 to 3
        else:
            a[:, 3*SIZE:4*SIZE] = 0
        OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGBA': a}).write(str(f))
    lid, state, *_ = ep.pack_look(look, SIZE, tmp_path, params=dict(coefficients=[0.], eyes={}))
    assert words in state and not (tmp_path/'train'/lid).exists() and not any((tmp_path/'_tmp').iterdir())
    assert json.loads((raw/'record.json').read_text())['ok'] is False and (raw/'c00.exr').exists()                                  # rendered again next time


def test_a_hair_tip_in_a_strong_light_is_not_a_stray_object(setup, tmp_path):
    look = the_look(setup[3]); raw = tmp_path/'_raw'/look['look_id']; fake_raw(raw, look); f = raw/'c01.exr'; a = OpenEXR.File(str(f)).parts[0].channels['RGBA'].pixels.copy()
    maps = OpenEXR.File(str(raw/'maps.exr')).parts[0].channels['RGBA'].pixels; some = np.maximum(maps[SIZE:2*SIZE, 3*SIZE:4*SIZE, :3].max(-1), maps[SIZE:2*SIZE, 4*SIZE:5*SIZE, :3].max(-1)) > 0
    edge = np.argwhere(~some & (np.roll(some, 2, 1) | np.roll(some, -2, 1)))[0]; a[edge[0], edge[1], :3] = .05
    OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGBA': a}).write(str(f))
    assert ep.pack_look(look, SIZE, tmp_path, params=dict(coefficients=[0.], eyes={}))[1] == 'ok'


def test_a_light_that_misses_the_picture_is_fine(setup, tmp_path):
    look = the_look(setup[3]); raw = tmp_path/'_raw'/look['look_id']; fake_raw(raw, look); f = raw/'c01.exr'; a = OpenEXR.File(str(f)).parts[0].channels['RGBA'].pixels.copy()
    a[3*SIZE:, :SIZE, :3] = 0                                                # light 12
    OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGBA': a}).write(str(f))
    lid, state, *_ = ep.pack_look(look, SIZE, tmp_path, params=dict(coefficients=[0.], eyes={}))
    assert state == 'ok' and ep.read_half(tmp_path/'train'/lid/'c01_L12.exr').max() == 0


def test_single_pixels_without_a_normal_are_fine(setup, tmp_path):
    """Two surfaces that face away from each other inside one pixel leave it without a direction; that must not cost the whole look."""
    cv2 = pytest.importorskip('cv2'); look = the_look(setup[3]); fake_raw(tmp_path/'_raw'/look['look_id'], look)
    lid, state, _, _ = ep.pack_look(look, SIZE, tmp_path, params=dict(coefficients=[0.], eyes={})); assert state == 'ok'
    d = tmp_path/'train'/lid; f = d/'c00_normal.exr'; ys, xs = np.nonzero(cv2.imread(str(d/'c00_masks.png'), cv2.IMREAD_UNCHANGED)[..., 2] > 250); good = ep.read_half(f)
    for count, value, fine in ((3, 0., True), (len(ys)//4, 0., False), (1, .5, False)):
        n = good.copy(); n[ys[:count], xs[:count]] *= value; ep.write_half(f, n)
        if fine:
            ep.verify_look(d, look, SIZE)
        else:
            with pytest.raises(ValueError, match='unit length'):
                ep.verify_look(d, look, SIZE)


def test_paint_cover_on_any_skin_colour():
    rng = np.random.default_rng(0); base = rng.uniform(.02, .85, (4000, 1, 3)).astype(np.float32); f = rng.uniform(0, 1, (4000, 1)); s = rng.uniform(0, 1, (4000, 1))*(1-f)*(rng.random((4000, 1)) < .5)
    coded = base*(1-f-s)[..., None]; coded[..., 0] += f; coded[..., 1] += s; one = np.ones((4000, 1), np.float32)
    a, b = ep.paint_cover(base, coded, one); ok = (f > .03) & ((s > .03) | (s == 0))
    assert np.percentile(np.abs(a-f)[ok], 99) < .02 and np.percentile(np.abs(b-s)[ok], 99) < .02


def test_render_order_is_mixed_and_full_render_needs_the_eula_flag(setup, tmp_path, monkeypatch):
    jobs = setup[3]; out = ep.order(jobs['looks']); assert sorted(l['look_id'] for l in out) == sorted(l['look_id'] for l in jobs['looks'])
    f = tmp_path/'jobs.json'; f.write_text(json.dumps(jobs)); monkeypatch.setattr('sys.argv', ['x', 'render', '--all', '--jobs', str(f), '--root', str(tmp_path)])
    monkeypatch.setattr(ep, 'render', lambda *a, **k: pytest.fail('must not start'))
    with pytest.raises(SystemExit) as e:
        ep.main()
    assert e.value.code == 2
