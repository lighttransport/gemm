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


@unittest.skipIf(torch is None or AutoencoderKLFlux2 is None, 'needs diffusers with FLUX.2 and peft')
class TrainTest(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
