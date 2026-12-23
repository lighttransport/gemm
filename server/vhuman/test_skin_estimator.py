"""Skin estimator: data mixing, trainer resume and latent layout, on tiny random networks (CPU, no weights needed)."""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import cv2
    import OpenEXR
    import torch
except ImportError:
    cv2 = OpenEXR = torch = None
try:
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
    import peft  # noqa: F401
except Exception:
    AutoencoderKLFlux2 = None


def write_exr(path, x):
    OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage},
                 {c: np.ascontiguousarray(x[..., i]).astype(np.float32) for i, c in enumerate('RGB')}).write(str(path))


def fake_look(root, name='mh_000005_a', n=64, seed=0, split='train'):
    """A disc 'face' lit by 14 random light images."""
    rng = np.random.default_rng(seed); d = Path(root)/split/name; d.mkdir(parents=True)
    yy, xx = np.mgrid[0:n, 0:n]/n-.5; face = (xx**2+yy**2) < .16
    kinds = ['soft']*2+['large']*4+['medium']*5+['small']*3
    lights = [((.2+rng.random()*np.abs(xx+rng.uniform(-1, 1)))[..., None]*face[..., None]*rng.uniform(.3, 1, 3)).astype(np.float32) for _ in kinds]
    for i, x in enumerate(lights):
        write_exr(d/f'c00_L{i:02d}.exr', x)
    albedo = np.where(face[..., None], [.4, .25, .18], 0).astype(np.float32); write_exr(d/'c00_albedo.exr', albedo)
    normal = np.dstack([xx, -yy, np.sqrt(np.maximum(1-xx**2-yy**2, 0))]).astype(np.float32); write_exr(d/'c00_normal.exr', normal)
    m = np.zeros((n, n, 4), np.uint8); m[face] = (0, 0, 255, 255); cv2.imwrite(str(d/'c00_masks.png'), m)      # BGRA: skin in R
    (d/'lights.json').write_text(json.dumps(dict(cameras=dict(c00=[dict(kind=k) for k in kinds]))))
    (d/'look.json').write_text(json.dumps(dict(split=split)))
    (d/'cameras.json').write_text(json.dumps(dict(id=name, size=n, cameras=dict(c00=dict(vhuman=dict(origin=[0, 0, 1], focal_px=1000.), distance_m=.3)))))
    return lights, albedo, normal, face


def tiny_nets(rank=2):
    """Random-weight transformer (with LoRA), VAE and prompts with klein's layout but a few thousand parameters."""
    from server.vhuman.skin_estimator import model, train
    torch.manual_seed(0)
    t = Flux2Transformer2DModel(patch_size=1, in_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=16, num_attention_heads=2,
                                joint_attention_dim=24, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False).requires_grad_(False)
    v = AutoencoderKLFlux2(block_out_channels=(8, 8, 8, 8), layers_per_block=1, latent_channels=4, norm_num_groups=4, sample_size=32).eval().requires_grad_(False)
    params = model.add_lora(t, rank); t.enable_gradient_checkpointing(); t.train(); train.checkpoint_resnets(v.decoder)
    return (t, v, torch.randn(3, 5, 24), None), params


@unittest.skipIf(torch is None, 'needs torch, cv2 and OpenEXR')
class DataTest(unittest.TestCase):
    def test_mix_is_the_sum_of_the_single_lights(self):
        from server.vhuman.skin_estimator.data import LUM, LightMix
        with tempfile.TemporaryDirectory() as t:
            lights, _, _, face = fake_look(t)
            d = LightMix(t, 'train', 32); look = d.looks[0]
            d.recipe = lambda kinds, rng, mode=None: {0: (.5, np.ones(3)), 7: (1., np.array([1.2, 1., .8]))}
            got, _ = d.lit(look, 'c00', np.random.default_rng(0), face)
            level = lambda x: np.percentile((x @ LUM)[face], 80)
            want = lights[0]*.5/level(lights[0])+lights[7]*[1.2, 1., .8]/level(lights[7])
            want = want/np.median((want @ LUM)[face])
            self.assertLess(np.abs(got-want).max(), 1e-3*want.max())

    def test_items_repeat_and_have_the_right_targets(self):
        from server.vhuman.skin_estimator.data import LightMix, srgb
        with tempfile.TemporaryDirectory() as t:
            _, albedo, _, _ = fake_look(t)
            a, b = (LightMix(t, 'train', 48, seed=3)[17] for _ in range(2))
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in ('photo', 'target', 'weight')))
            x = LightMix(t, 'train', 48, task=0)[1]; centre = (x['target'][:, 24, 24]*.5+.5).numpy()
            np.testing.assert_allclose(centre, srgb(np.array([.4, .25, .18], np.float32)), atol=.01)
            self.assertGreater(float(x['weight'][0, 24, 24]), .9)
            masks = LightMix(t, 'train', 48, task=2)[1]['target'][:, 24, 24]*.5+.5
            np.testing.assert_allclose(masks.numpy(), [0, 0, 1], atol=.01)

    def test_mirrored_normals_point_the_mirrored_way(self):
        from server.vhuman.skin_estimator.data import LightMix
        with tempfile.TemporaryDirectory() as t:
            fake_look(t); d = LightMix(t, 'train', 64, task=1)
            for i in range(12):                                # x of the normal grows to the right in every item, flipped or not
                n = d[i]['target'][0]
                self.assertGreater(float(n[32, 44]), float(n[32, 20]))

    def test_a_room_image_is_used_as_it_is(self):
        from server.vhuman.skin_estimator.data import LUM, LightMix
        with tempfile.TemporaryDirectory() as t:
            lights, albedo, _, face = fake_look(t, 'room_00000'); d = Path(t)/'train/room_00000'
            for i in range(1, 14):
                (d/f'c00_L{i:02d}.exr').unlink()
            (d/'lights.json').write_text(json.dumps(dict(cameras=dict(c00=[dict(kind='room')]))))
            data = LightMix(t, 'train', 64); got, tint = data.lit(data.looks[0], 'c00', np.random.default_rng(0), face, albedo=albedo)
            want = lights[0]/np.median((lights[0] @ LUM)[face]); self.assertLess(float(np.abs(got-want).max()), 2e-3*float(want.max()))
            colour = np.median(lights[0][face], 0)/albedo[face][0]; np.testing.assert_allclose(tint, colour/(colour @ LUM), rtol=.01)
            self.assertEqual(data[3]['photo'].shape, (3, 64, 64))
            fake_look(t, 'mh_000005_a'); data = LightMix(t, 'train', 32); seen = []
            data.scene = lambda look, *k: (seen.append(look.name), type(data).scene(data, look, *k))[1]
            for i in range(60):
                data[i]
            self.assertTrue(3 <= seen.count('room_00000') <= 24)               # about a fifth, although half of the looks are rooms

    def test_pasted_shadows_change_the_photo_only(self):
        from server.vhuman.skin_estimator.data import Pasted
        with tempfile.TemporaryDirectory() as t:
            img = np.full((80, 80, 3), 128, np.uint8); cv2.imwrite(f'{t}/a.png', img)
            changed = 0
            for i in range(8):
                x = Pasted([f'{t}/a.png'], 48)[i]
                self.assertLess(float((x['target']*.5+.5-128/255).abs().max()), .01)
                changed += float((x['photo']-x['target']).abs().mean()) > .02
            self.assertGreaterEqual(changed, 6)


    def test_white_cloth_gives_the_skin_brightness(self):
        from server.vhuman.skin_estimator import photo_tone as P
        from server.vhuman.skin_estimator.data import LUM, srgb
        y, x = np.mgrid[0:400, 0:400]; labels = np.zeros((400, 400), np.uint8); labels[(y > 60) & (y < 250) & (abs(x-200) < 70)] = P.SKIN; sure = np.ones(labels.shape, np.float32)
        labels[(y > 270) & (abs(x-200) < 60)] = P.CLOTH; labels[130:136, 165:175] = 4; labels[130:136, 225:235] = 5
        for true in (.09, .28):
            skin = np.array([2.1*(true/.28)**-P.SLOPE, 1, .68*(true/.28)**P.SLOPE]); skin *= true/(skin @ LUM)
            scene = np.full((400, 400, 3), .05, np.float32); scene[labels == P.CLOTH] = P.WHITE; scene[labels == P.SKIN] = skin*(1+P.SHINE/true)*P.LIGHT
            rgb = np.uint8(255*np.clip(srgb(scene*np.array([1.02, 1, .97])), 0, 1)+.5); m = P.measure(rgb, labels, sure)
            self.assertTrue(P.usable(m)); self.assertLess(abs(np.log(P.from_cloth(m['skin'], m['cloth'])/true)), .25)
        grey = rgb.copy(); grey[labels == P.CLOTH] = grey[labels == P.CLOTH]*.8; self.assertFalse(P.usable(P.measure(grey, labels, sure)))
        labels[labels == P.CLOTH] = 0; m = P.measure(rgb, labels, sure); self.assertFalse(P.usable(m))
        self.assertEqual(np.isfinite(P.signs(m, .2)).tolist(), [False, True, False, True]); self.assertIsNone(P.measure(rgb, np.zeros_like(labels), sure))

    def test_signs_of_skin_tone_are_weighed_and_dark_skin_stays_dark(self):
        from server.vhuman.skin_estimator import photo_tone as P
        rng = np.random.default_rng(0); n = 500; dark = rng.random(n) < .15; t = np.where(dark, rng.normal(np.log(.10), .25, n), rng.normal(np.log(.28), .15, n))
        x = np.array([0, -.4, .9, -.5])+np.array([1, .9, .6, .3])*t[:, None]+rng.standard_t(4, (n, 4))*[.14, .1, .25, .12]
        x[rng.random(n) < .5, 0] = np.nan; x[rng.random(n) < .3, 2] = np.nan; x[0] = [np.log(.3), -.4+.9*np.log(.08), np.nan, -.5+.3*np.log(.15)]       # these three contradict each other
        q = P.fit(x, 100); m, sd = P.combine(x, q); sure = (sd < P.UNSURE) & (np.arange(n) > 0); d = m-t
        self.assertGreater(sure.mean(), .6); self.assertLess(np.median(abs(d[sure])), np.log(1.13)); self.assertGreater(sd[0], P.UNSURE)
        self.assertLess(d[sure & dark].mean()-d[sure & ~dark].mean(), .06)                     # dark skin is not pulled towards the usual one

    def test_measured_photos_bring_their_tone_and_test_photos_stay_out(self):
        from server.vhuman.skin_estimator.data import LUM, Pasted, linear
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); notes = {}
            for name, lum, test in (('a', .3, False), ('b', None, False), ('c', .2, True)):
                cv2.imwrite(str(t/f'{name}.png'), np.full((90, 90, 3), 128, np.uint8)); own = np.full((90, 90, 3), 100, np.uint8); cv2.imwrite(str(t/f'{name}_albedo.png'), own)
                m = np.zeros((90, 90, 3), np.uint8); m[20:, :, 0] = 255; m[70:, :, 1] = 255; cv2.imwrite(str(t/f'{name}_masks.png'), m)      # BGR: head, scalp hair
                notes[name] = dict(lum=lum, answer=float(linear(np.float32(100/255))), test=test)
            (t/'tone.json').write_text(json.dumps(notes)); d = Pasted([t/f'{n}.png' for n in 'abc'], 48, tones=t/'tone.json', answers=t)
            self.assertEqual([Path(p).stem for p in d.photos], ['a', 'b']); seen = []
            for i in range(40):
                x = d[i]; seen.append(float(x['tone'])); self.assertEqual(x['weight'].shape, x['skin'].shape)
                self.assertGreater(float(x['weight'].max()), .9)
            seen = np.array(seen); known = seen[np.isfinite(seen)]; self.assertTrue(15 < len(known) < 38); np.testing.assert_allclose(known, .3, rtol=.02)

    def test_even_tones_make_up_for_too_many_dark_looks(self):
        from server.vhuman.skin_estimator import data as D
        l = np.concatenate([np.linspace(30, 40, 60), np.linspace(40, 68, 20)]); p = D.balance(l, 3.)
        self.assertAlmostEqual(p.sum(), 1.); self.assertTrue(.25 < p[:60].sum() < .45); self.assertLessEqual(p.max()/p.mean(), 5.01)
        with tempfile.TemporaryDirectory() as t:
            for i in range(10):
                fake_look(t, f'mh_{i:06d}_a', seed=i)
            d = D.LightMix(t, 'train', 32, even_tones=True); self.assertEqual(len(d.shares[0]), 10); d[0]
            self.assertAlmostEqual(json.loads((Path(t)/'_tones_train.json').read_text())['mh_000003_a'], float(np.array([.4, .25, .18]) @ D.LUM), 3)


@unittest.skipIf(torch is None or AutoencoderKLFlux2 is None, 'needs diffusers with FLUX.2 and peft')
class TrainTest(unittest.TestCase):
    def test_own_answer_takes_the_measured_tone(self):
        from server.vhuman.skin_estimator import train
        from server.vhuman.skin_estimator.data import LUM, linear, srgb
        skin = np.array([.30, .17, .11], np.float32); img = np.full((2, 3, 32, 32), .5, np.float32); img[:, :, 8:24] = srgb(skin)[None, :, None, None]
        mask = torch.zeros(2, 1, 32, 32); mask[:, :, 8:24] = 1; answer = torch.from_numpy(img)*2-1
        got = train.retone(answer, torch.tensor([.30, float('nan')]), mask); new = linear((got[0, :, 16, 16].numpy()+1)/2)
        self.assertAlmostEqual(float(new @ LUM), .30, 3); self.assertLess(new[0]/new[1], skin[0]/skin[1]); self.assertGreater(new[2]/new[1], skin[2]/skin[1])
        self.assertLess(float((got[1]-answer[1]).abs().max()), 1e-4); self.assertLess(float((got[0, :, :8]-answer[0, :, :8]).abs().max()), 1e-4)

    def test_latents_follow_the_klein_pipeline(self):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as P
        from server.vhuman.skin_estimator import model
        (_, vae, _, _), _ = tiny_nets()
        vae.bn.running_mean.normal_(); vae.bn.running_var.uniform_(.5, 2)
        x = torch.rand(2, 3, 32, 48)*2-1; z = model.encode(vae, x)
        want = P._patchify_latents(vae.encode(x).latent_dist.mode()); mean = vae.bn.running_mean.view(1, -1, 1, 1)
        want = (want-mean)/torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1)+vae.config.batch_norm_eps)
        self.assertLess(float((z-want).abs().max()), 1e-5)
        back = P._unpatchify_latents(want*torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1)+vae.config.batch_norm_eps)+mean)
        self.assertLess(float((model.decode(vae, z)-vae.decode(back, return_dict=False)[0]).abs().max()), 1e-4)

    def test_split_backward_equals_one_backward(self):
        from server.vhuman.skin_estimator import model, train
        nets, params = tiny_nets(); a = train.parser().parse_args(['--out', 'x', '--perceptual', '0'])
        g = torch.Generator().manual_seed(1)
        batch = dict(photo=torch.rand(2, 3, 32, 32, generator=g)*2-1, target=torch.rand(2, 3, 32, 32, generator=g)*2-1,
                     weight=torch.rand(2, 1, 32, 32, generator=g), task=torch.tensor([0, 1]), real=torch.tensor([False, False]))
        for p in params:                                       # LoRA B starts at zero; move off it so every gradient is live
            p.data += .02*torch.randn(p.shape, generator=g)
        with mock.patch.object(model, 'amp', lambda device: contextlib.nullcontext()):       # exact comparison: float32 throughout
            train.train_step(nets, batch, params, a); split = [p.grad.clone() for p in params]
            for p in params:
                p.grad = None
            z = model.predict(nets[0], model.encode(nets[1], batch['photo']), nets[2][batch['task']])
        loss, _ = train.image_loss(model.decode(nets[1], z), batch['target'], batch['weight'], batch['task'], None, 0.)
        loss.mean().backward()
        for s, p in zip(split, params):
            self.assertLess(float((s-p.grad).abs().max()), 1e-9+1e-3*float(p.grad.abs().max()))

    def test_decode_window_covers_skin_and_lines_up(self):
        from server.vhuman.skin_estimator import model, train
        weight = torch.zeros(2, 1, 128, 128); weight[0, :, 40:120, 4:90] = 1.; weight[1, :, 60:70, 60:70] = 1.
        cell = torch.arange(64.).view(1, 1, 8, 8).expand(2, 1, 8, 8); pixels = cell.repeat_interleave(16, 2).repeat_interleave(16, 3)
        seen = set()
        for i in range(40):
            at = train.windows(weight, 3, np.random.default_rng(i)); seen.add(tuple(at[0]))
            self.assertTrue(all(0 <= q <= 5 for w in at for q in w))
            self.assertGreater(float(train.cut_window(weight, at, 3, model.GRID).amax((1, 2, 3)).min()), 0)
            z, x = train.cut_window(cell, at, 3), train.cut_window(pixels, at, 3, model.GRID)
            self.assertEqual(x.shape[-2:], (48, 48)); self.assertTrue(torch.equal(x[..., ::16, ::16], z))
        self.assertGreater(len(seen), 5)
        self.assertEqual(train.windows(torch.zeros(1, 1, 128, 128), 3, np.random.default_rng(0)), [[2, 2]])      # nothing scored: the centre

    def test_decode_window_reaches_every_trainable_weight(self):
        from server.vhuman.skin_estimator import train
        nets, params = tiny_nets(); a = train.parser().parse_args(['--out', 'x', '--perceptual', '0', '--pixel-crop', '48'])
        g = torch.Generator().manual_seed(1); weight = torch.zeros(1, 1, 96, 96); weight[..., 20:80, 20:80] = 1.
        batch = dict(photo=torch.rand(1, 3, 96, 96, generator=g)*2-1, target=torch.rand(1, 3, 96, 96, generator=g)*2-1, weight=weight,
                     task=torch.tensor([0]), real=torch.tensor([False]))
        for p in params:
            p.data += .02*torch.randn(p.shape, generator=g)
        _, _, pred = train.train_step(nets, batch, params, a, rng=np.random.default_rng(3))
        self.assertEqual(tuple(pred.shape[-2:]), (48, 48))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in params)); self.assertGreater(sum(float(p.grad.abs().max()) > 0 for p in params), .9*len(params))

    def test_stored_blocks_do_not_change_the_gradients(self):
        from server.vhuman.skin_estimator import model, train
        (t, _, prompts, _), params = tiny_nets(); z = torch.randn(1, 16, 4, 4); grads = []
        for p in params:
            torch.nn.init.normal_(p, std=.1)                                     # a fresh LoRA has zero gradients in half of its matrices
        for keep in (0, 1, 2):
            train.store_blocks(t, keep); model.predict(t, z, prompts[:1].float()).square().mean().backward()
            grads.append(torch.cat([p.grad.flatten() for p in params]).clone())
            for p in params:
                p.grad = None
        self.assertGreater(float(grads[0].abs().max()), 0)
        for g in grads[1:]:
            self.assertLess(float((g-grads[0]).abs().max()), 1e-6*float(grads[0].abs().max())+1e-9)

    def test_half_precision_coder_and_its_overflow_fallback(self):
        from server.vhuman.skin_estimator import model
        (_, v, _, _), _ = tiny_nets(); x = torch.rand(1, 3, 32, 32)*2-1
        z = model.encode(v, x); want = model.decode(v, z)
        v.encoder.half(); v.quant_conv.half()                                   # training: encoder in float16, decoder in another type
        self.assertLess(float((model.encode(v, x)-z).abs().max()), .02); self.assertLess(float((model.decode(v, z)-want).abs().max()), 1e-5)
        v.decoder.half(); v.post_quant_conv.half()
        self.assertLess(float((model.decode(v, z)-want).abs().max()), .02)
        plain = v.decoder.forward
        with mock.patch.object(v.decoder, 'forward', lambda q, *k: plain(q, *k)*(float('inf') if q.dtype == torch.float16 else 1.)):
            got = model.decode(v, z)
        self.assertLess(float((got-want).abs().max()), .01); self.assertEqual(next(v.decoder.parameters()).dtype, torch.float16)

    def test_inference_in_turns_equals_the_direct_way(self):
        from server.vhuman.skin_estimator import infer, model
        (t, v, prompts, _), _ = tiny_nets(); prompts = prompts.float()
        with mock.patch.multiple(model, load_vae=lambda d: v, load_transformer=lambda d: t, load_prompts=lambda d: prompts):
            est = infer.Estimator(device='cpu')
        photos = [np.random.default_rng(k).random((48, 64, 3)).astype(np.float32) for k in range(2)]+[np.full((50, 60, 3), .4, np.float32)]; got = {}
        est.each(3, lambda i: photos[i], got.__setitem__)
        self.assertEqual(sorted(got), [0, 1, 2]); self.assertEqual(got[2]['albedo'].shape, (50, 60, 3))        # sizes off the grid come back unchanged
        x = torch.from_numpy(photos[1].transpose(2, 0, 1))[None]*2-1
        with torch.no_grad():
            z = model.encode(v, x)
            with model.amp('cpu'):
                z = model.predict(t, z, prompts[1][None])
        want = (model.decode(v, z)[0]*.5+.5).clamp(0, 1).permute(1, 2, 0).detach().numpy()
        self.assertLess(float(np.abs(got[1]['normal']-want).max()), 1e-5)
        n = est.maps(photos[0])['normal']; np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-4)

    def test_held_out_looks_are_scored_from_the_renderers_files(self):
        from server.vhuman.skin_estimator import evaluate
        with tempfile.TemporaryDirectory() as t, mock.patch.object(evaluate, 'CACHE', Path(t)/'cache'):
            _, albedo, normal, face = fake_look(t, 'mh_000000_a', n=128, split='test'); out = Path(t)/'out'; (out/'pred').mkdir(parents=True)
            todo = [evaluate.light_item((t, 'mh_000000_a', 'c00', m)) for m in evaluate.MOODS]
            self.assertEqual(len({i['name'] for i in todo}), 4); self.assertAlmostEqual(evaluate.load(todo[0])['px_mm'], .3)
            png = lambda task, x: cv2.imwrite(str(out/'pred'/f"{todo[0]['name']}_{task}.png"), (np.clip(x[..., ::-1], 0, 1)*65535+.5).astype(np.uint16))
            png('albedo', evaluate.srgb(albedo)); png('normal', normal*.5+.5); png('masks', np.zeros_like(albedo))
            photo, right = evaluate.rows_of((todo[0], out, {}, True))
            self.assertAlmostEqual(right['lum'], 1, places=2); self.assertLess(right['soft'], .5); self.assertLess(right['normal_deg'], 1.)
            self.assertGreater(photo['soft'], 5*right['soft'])

    def test_training_looks_can_be_scored_next_to_the_held_out_ones(self):
        from concurrent.futures import ThreadPoolExecutor
        from server.vhuman.skin_estimator import evaluate
        with tempfile.TemporaryDirectory() as t, mock.patch.object(evaluate, 'CACHE', Path(t)/'cache'), mock.patch.object(evaluate, 'ProcessPoolExecutor', ThreadPoolExecutor):
            fake_look(t, 'mh_000000_a', n=64, split='test'); fake_look(t, 'mh_000001_a', n=64, split='train'); fake_look(t, 'room_00000', n=64, split='train')
            got = evaluate.items(['lights', 'seen'], t, 2)
            self.assertEqual({(i['set'], i['subject']) for i in got}, {('lights', 'mh_000000_a'), ('seen', 'mh_000001_a')})          # rooms have a light setup of their own
            self.assertEqual(sum(i['set'] == 'seen' for i in got), 4); self.assertTrue(all('mh_000001_a' in i['path'] for i in got if i['set'] == 'seen'))

    def test_pilot_gate_wants_every_tone_group(self):
        from server.vhuman.skin_estimator import evaluate
        row = lambda group, **k: dict(dict(set='lights', method='model', group=group, lum=1/1.2, soft=5., fine_r=.6), **k)
        rows = [row('dark'), row('medium'), row('light'), dict(row('dark', soft=60.), method='photo')]
        self.assertTrue(evaluate.gate(rows)[0]); self.assertFalse(evaluate.gate([])[0])
        nan = float('nan'); self.assertTrue(evaluate.gate(rows+[row('dark', fine_r=nan)])[0]); self.assertFalse(evaluate.gate(rows[1:]+[row('dark', fine_r=nan)])[0])
        for bad in (dict(lum=1.5), dict(lum=1/1.5), dict(soft=7.), dict(fine_r=.4)):
            ok, text = evaluate.gate(rows+[row('dark', **bad)]*3); self.assertFalse(ok); self.assertEqual(text.count('MISSED'), 1); self.assertIn('MISSED', text.splitlines()[0])

    def test_large_photos_are_read_in_tiles_without_seams(self):
        from server.vhuman.skin_estimator import infer
        self.assertEqual(infer.cuts(2048, infer.TILE, infer.OVERLAP), [0, 960]); self.assertEqual(infer.cuts(900, 900, 96), [0]); self.assertEqual(infer.cuts(2048, 1024, 96), [0, 512, 1024])
        yy, xx = np.mgrid[0:1500, 0:1300]; rng = np.random.default_rng(0)
        photo = (np.stack([.5+.2*np.sin(yy/300), .4+.1*np.cos(xx/250), .35+0*xx], -1)+.03*rng.normal(size=(1500, 1300, 1))).astype(np.float32)     # broad tones and pores
        class Fake(infer.Estimator):                                             # a perfect model, except that every tile is judged brighter or darker
            def __init__(self): self.sizes = []
            def each(self, count, load, save, tasks=()):
                for n in range(count):
                    x = load(n); self.sizes.append(x.shape[:2]); g = 1. if n == 0 else 1+.25*(-1)**n
                    save(n, {t: np.clip(x*(g if t == 'albedo' else 1), 0, 1) for t in tasks})
        est, got = Fake(), {}; est.large(1, lambda i: photo, got.__setitem__, ('albedo', 'normal'))
        self.assertEqual(est.sizes[0], (1088, 943)); self.assertEqual(len(est.sizes), 5); self.assertEqual(got[0]['albedo'].shape, photo.shape)
        for t, tol in (('albedo', .012), ('normal', .004)):
            self.assertLess(float(np.abs(got[0][t]-photo).mean()), tol)
        jump = lambda x, r: abs(float((x[r+1:r+30]-photo[r+1:r+30]).mean()-(x[r-30:r]-photo[r-30:r]).mean()))
        self.assertLess(max(jump(got[0]['albedo'], r) for r in (412, 508, 992, 1088)), .004)                                                               # no step where tiles start or end
        small, got = Fake(), {}; small.large(2, lambda i: photo[:600, :700], got.__setitem__, ('albedo',))
        self.assertEqual(small.sizes, [(600, 700)]*2); self.assertEqual(sorted(got), [0, 1])

    def test_crops_reach_the_photos_own_resolution(self):
        from server.vhuman.skin_estimator.data import crop_box
        skin = np.zeros((1024, 1024), np.float32); skin[300:800, 350:750] = 1; rng = np.random.default_rng(0)
        boxes = [crop_box(rng, 1024, 1024, .4, skin) for _ in range(400)]; side = np.array([b[2] for b in boxes])
        self.assertTrue((side >= 409).all() and (side <= 1024).all()); self.assertGreater((side < 560).mean(), .2); self.assertGreater((side > 900).mean(), .1)
        share = np.array([skin[y:y+s, x:x+s].mean() for y, x, s in boxes]); self.assertGreater((share > .19).mean(), .9)

    def test_pattern_loss_ignores_the_overall_tone_and_sees_a_tint_on_one_side(self):
        import torch
        from server.vhuman.skin_estimator import train
        rng = torch.Generator().manual_seed(0); target = (.5+.03*torch.randn(2, 3, 64, 64, generator=rng))*2-1; weight = torch.ones(2, 1, 64, 64); weight[:, :, :8] = .05
        code = lambda x: x*.5+.5; back = lambda x: x*2-1; gain = torch.tensor([1.1, .95, 1.05])[None, :, None, None]
        self.assertLess(float(train.pattern_loss(back(code(target)*gain), target, weight).max()), 1e-5)                     # brightness and tint of the whole
        side = torch.ones(1, 3, 64, 64); side[:, 0, :, 32:] = 1.05
        one, two = (float(train.pattern_loss(back(code(target)*side**k), target, weight)[0]) for k in (1, 2)); self.assertGreater(one, .006); self.assertAlmostEqual(two/one, 2, delta=.05)
        pred = back(code(target)*side*1.08).requires_grad_(True); task = torch.tensor([0, 1])                               # too bright as a whole, redder on the right
        plain, _ = train.image_loss(pred, target, weight, task, None, 0.); full, _ = train.image_loss(pred, target, weight, task, None, 0., torch.ones(2))
        self.assertGreater(float(full[0]-plain[0]), .006); self.assertEqual(float(full[1]), float(plain[1]))                # colour only, not normals
        g, = torch.autograd.grad(train.pattern_loss(pred, target, weight)[0], pred); self.assertGreater(float(g[0, 0, 10:, 32:].mean()), 0); self.assertLess(float(g[0, 0, 10:, :32].mean()), 0)

    def test_mask_loss_asks_for_the_likely_share_of_hair(self):
        """Hair in one image of five, impossible to tell apart: the best answer is a fifth, not nothing. Colours keep the absolute error."""
        import torch
        from server.vhuman.skin_estimator import train
        target = torch.full((5, 3, 8, 8), -1.); target[0] = 1.; weight = torch.ones(5, 1, 8, 8); grid = torch.linspace(-1, 1, 41)
        best = lambda task: float(grid[int(np.argmin([float(train.image_loss(torch.full_like(target, float(v)), target, weight, torch.full((5,), task), None, 0.)[0].mean()) for v in grid]))])*.5+.5
        self.assertAlmostEqual(best(2), .2, delta=.03); self.assertAlmostEqual(best(0), 0., delta=.01)
        loss, l1 = train.image_loss(target*0, target, weight, torch.tensor([0, 1, 2, 2, 2]), None, 0.); np.testing.assert_allclose(l1.numpy(), .5); np.testing.assert_allclose(loss.numpy(), [.5, .5, .75, .75, .75])

    def test_resumed_run_equals_an_uninterrupted_one(self):
        from server.vhuman.skin_estimator import model, train
        with tempfile.TemporaryDirectory() as t:
            fake_look(f'{t}/data')
            run = lambda out, *more: train.loop(train.parser().parse_args(
                ['--out', f'{t}/{out}', '--data', f'{t}/data', '--steps', '4', '--size', '64', '--pixel-crop', '32', '--rank', '2', '--perceptual', '0', '--warmup', '2',
                 '--lr', '.001', '--workers', '0', '--log-every', '2', '--save-every', '100', *more]), log=lambda *a, **k: None)
            old = train.build; train.build = lambda a: tiny_nets(a.rank)
            every, train.Average.EVERY = train.Average.EVERY, 1
            try:
                run('one'); run('two', '--stop-after', '2'); run('two')
                with self.assertRaises(SystemExit):            # other settings must not continue the same run
                    run('two', '--steps', '6', '--lr', '.01')
            finally:
                train.build = old; train.Average.EVERY = every
            from safetensors.torch import load_file
            from server.vhuman.skin_estimator.infer import weights_file
            a, b = (load_file(f'{t}/{k}/step_000004/lora.safetensors') for k in ('one', 'two'))
            start = model.lora_state(tiny_nets(2)[0][0])
            self.assertEqual(set(a), set(b))
            self.assertGreater(max(float((a[k]-start[k]).abs().max()) for k in a), 1e-4)       # it did train
            self.assertLess(max(float((a[k]-b[k]).abs().max()) for k in a), 1e-7)
            self.assertEqual(weights_file(f'{t}/two').name, 'average.safetensors')                # inference takes the running mean
            m, n = (load_file(weights_file(f'{t}/{k}')) for k in ('one', 'two'))
            self.assertLess(max(float((m[k]-n[k]).abs().max()) for k in m), 1e-7)
            gap = lambda x: max(float((x[k]-a[k]).abs().max()) for k in a)
            self.assertGreater(gap(m), 1e-6); self.assertLess(gap(m), gap(start))                # behind the last step, ahead of the start


class DetailTests(unittest.TestCase):
    """skin_estimator/detail.py: the estimate is softer than skin, the photo has the detail but mixed with shading."""

    @staticmethod
    def scene(n=256, px=.4, seed=0):
        rng = np.random.default_rng(seed); noise = lambda mm: (lambda x: x/x.std())(cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), mm/px))
        spots, broad, relief = noise(.4), noise(2.), noise(.45)
        pigment = .04*spots+.05*broad; truth = np.stack([.30*np.exp(.6*pigment), .19*np.exp(1.2*pigment), .13*np.exp(1.5*pigment)], -1)
        light = np.exp(.06*relief+np.linspace(-.6, .3, n)[None, :]); photo = truth*light[..., None]
        estimate = np.stack([cv2.GaussianBlur(truth[..., c].astype(np.float32), (0, 0), 1./px) for c in range(3)], -1)
        return truth.astype(np.float32), photo.astype(np.float32), estimate, px

    def fitted(self):
        from .skin_estimator import detail
        rows = []
        for seed in range(1, 4):
            truth, photo, estimate, px = self.scene(seed=seed); skin = np.ones(truth.shape[:2])
            x = [np.concatenate([t, *f], -1) for t, f in zip(detail.bands(detail.tones(truth), skin, px), detail.features(estimate, photo, skin, px))]
            rows.append(np.stack(x, 2)[20:-20:3, 20:-20:3].reshape(-1, len(detail.BANDS), 10))
        return detail.fit(np.concatenate(rows))

    def test_tones_and_back(self):
        from .skin_estimator import detail
        rgb = np.random.default_rng(0).uniform(.02, .8, (9, 7, 3)).astype(np.float32)
        np.testing.assert_allclose(detail.colour(detail.tones(rgb)), rgb, rtol=1e-4)

    def test_wide_blur_is_close_to_the_exact_one(self):
        from .skin_estimator import detail
        x = cv2.GaussianBlur(np.random.default_rng(1).standard_normal((300, 260)).astype(np.float32), (0, 0), 6)
        exact = cv2.GaussianBlur(x, (0, 0), 17.); self.assertLess(np.abs(detail._blur(x, 17.)-exact)[20:-20, 20:-20].max(), .05*np.abs(exact).max())

    def test_restored_detail_is_closer_to_the_skin_and_as_strong(self):
        from .skin_estimator import detail
        mix = json.loads(json.dumps(self.fitted())); truth, photo, estimate, px = self.scene(seed=9); skin = np.ones(truth.shape[:2])
        out = detail.restore(estimate, photo, skin, px, mix); fine = lambda x: detail.bands(detail.tones(x), skin, px)[0][24:-24, 24:-24, 0].ravel()
        t, e, o = fine(truth), fine(estimate), fine(out)
        self.assertGreater(np.corrcoef(t, o)[0, 1], np.corrcoef(t, e)[0, 1]+.05)
        self.assertLess(e.std()/t.std(), .5); self.assertAlmostEqual(o.std()/t.std(), 1., delta=.12)
        broad = lambda x: cv2.GaussianBlur(np.log(x[..., 1]), (0, 0), 14./px)[60:-60, 60:-60]
        self.assertLess(np.abs(broad(out)-broad(estimate)).max(), .02)                     # the photo's shading stays out

    def test_only_bare_skin_changes(self):
        from .skin_estimator import detail
        mix = self.fitted(); truth, photo, estimate, px = self.scene(seed=5); skin = np.ones(truth.shape[:2], np.float32); skin[:, 150:] = 0
        photo[:, 150:] = .9                                                                 # an eye or a white collar next to the skin
        out = detail.restore(estimate, photo, skin, px, mix)
        np.testing.assert_array_equal(out[:, 150:], estimate[:, 150:]); self.assertGreater(np.abs(out-estimate)[:, :100].max(), .003)
        self.assertLess(np.abs(np.log(out/estimate))[:, 130:150].max(), .4)

    def test_lips_get_the_photos_tint_and_keep_their_brightness(self):
        from .skin_estimator import detail
        h = 200; yy, xx = np.mgrid[0:h, 0:h]; lips = ((yy-110)/12.)**2+((xx-100)/45.)**2 < 1; skin = np.ones((h, h), np.float32); skin[lips] = .9
        face, natural, pink = np.float32([.42, .27, .20]), np.float32([.30, .13, .115]), np.float32([.30, .13, .16]); light = np.float32([1.3, 1., .7])
        photo = np.where(lips[..., None], natural, face)*light*np.exp(-.004*(xx-100))[..., None]; estimate = np.where(lips[..., None], pink, face).astype(np.float32)
        photo[104:108, 80:120] = 1.                                                                                                     # shine
        out, shift = detail.lip_tint(estimate, photo.astype(np.float32), lips, skin, .4); t = detail.tones(out)[110, 100]-detail.tones(np.float32([[natural]]))[0, 0]
        self.assertLess(abs(t[1]), .03); self.assertLess(abs(t[2]), .03); self.assertLess(shift[1], -.2)
        np.testing.assert_allclose(detail.tones(out)[110, 100, 0], detail.tones(estimate)[110, 100, 0], atol=1e-3); np.testing.assert_array_equal(out[:80], estimate[:80])
        beard = photo.copy(); beard[70:170, 25:175][~lips[70:170, 25:175]] *= .08                                                     # hair all around the mouth
        same, shift = detail.lip_tint(estimate, beard.astype(np.float32), lips, skin, .4); self.assertIsNone(shift); np.testing.assert_array_equal(same, estimate)
        self.assertIsNone(detail.lip_tint(estimate, photo.astype(np.float32), np.zeros((h, h)), skin, .4)[1])

    def test_shadow_borders_and_hairs_leave_the_estimate_alone(self):
        from .skin_estimator import detail
        mix = self.fitted(); truth, photo, estimate, px = self.scene(seed=3); skin = np.ones(truth.shape[:2]); photo = photo.copy()
        photo[40:110, 30:200:7] *= .25; photo[180:, :] *= np.float32([.12, .15, .2])               # hairs; the border of a hard, bluish shadow
        out = detail.restore(estimate, photo, skin, px, mix); change = np.abs(np.log(out/estimate)).max(-1)
        self.assertLess(change[50:100, 40:190].mean(), .35*change[130:165, 40:190].mean())
        self.assertLess(change[176:184, 40:-40].mean(), .5*change[130:165, 40:190].mean()); self.assertGreater(change[130:165, 40:190].mean(), .01)


if __name__ == '__main__':
    unittest.main()
