import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from server.vhuman.agentic import eye_illumination as light, photo_light
from server.vhuman.eye import params
from server.vhuman.eye2 import portrait


class Illumination(unittest.TestCase):
    def test_curved_white(self):
        mask = np.ones((60, 100), bool)
        image = np.full((*mask.shape, 3), .39, np.float32)
        env = np.ones((128, 256, 3), np.float32)
        def estimate(env):
            return light.sample(image, mask, [50, 30, 20], env, .42)
        self.assertAlmostEqual(estimate(env)['level'], .39, places=3)
        self.assertAlmostEqual(estimate(env*2)['level'], .195, places=3)
        self.assertIsNone(estimate(env*0))
        image[:] = 1.
        self.assertIsNone(estimate(env))

    def test_pigment_gate(self):
        a, b = dict(level=.14), dict(level=.7)
        white = [.45]*3
        self.assertEqual(light.gain([a, None], white), 1.)
        self.assertEqual(light.gain([a, b], white), 1.)
        self.assertEqual(light.gain([a, a], white), .9)
        self.assertEqual(light.gain([b, b], white), 1.06)

    def test_explicit_override_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'assets/optical').mkdir(parents=True)
            (root/'placement').mkdir()
            (root/'assets/optical/eyes.json').write_text(json.dumps(dict(appearance_v2=dict(layered=True))))
            (root/'placement/report.json').write_text(json.dumps(dict(material_overrides=dict(eye_follow_light=0.))))
            overrides = photo_light.eye_options(root)['material_overrides']
            self.assertEqual(overrides['eye_model_layered2'], 1.)
            self.assertEqual(overrides['eye_follow_light'], 0.)


class Layered(unittest.TestCase):
    def test_staged_albedos_and_pupil(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = params.defaults()
            p['pupil']['dilation'] = 1.2
            for name, color in [('iris', (60, 90, 120)), ('left_iris', (100, 70, 30))]:
                Image.new('RGB', (128, 128), color).save(root/(name+'.png'))
            left, rgb = portrait.measure(root, 'left', p, [.4]*3)
            right, _ = portrait.measure(root, 'right', p, [.4]*3)
            self.assertGreater(left['inner'][0], right['inner'][0])
            self.assertAlmostEqual(left['pupil_frac'], params.pupil_ratio(p))
            base = np.full((100, 256, 3), .2)
            polar = portrait.personalize(base, rgb, left['pupil_frac'])
            np.testing.assert_allclose(polar[40, 0], left['inner'])
            np.testing.assert_equal(polar[-1], base[-1])

    def test_cache_invalidated_by_colour_or_iris(self):
        from unittest.mock import patch
        from server.vhuman.eye2.bake import ASSET_VERSION
        import hashlib
        with tempfile.TemporaryDirectory() as tmp, patch('server.vhuman.eye2.bake.build_eye') as build:
            scene, out = Path(tmp)/'scene', Path(tmp)/'render'
            white = [.4]*3
            for d in (scene, out):
                d.mkdir()
                (d/'eye_params.json').write_text('{}')
                (d/'iris.png').write_bytes(b'colour')
            for name in ('.npz', '_iris_albedo.png', '_iris_height.png', '_sclera_albedo.png', '_sclera_height.png'):
                (scene/('eye2_left'+name)).write_bytes(b'baked')
            info = dict(measured=dict(source='portrait', near=white), version=ASSET_VERSION, fast=True,
                        side='left', source_sha256=hashlib.sha256(b'colour').hexdigest())
            (scene/'eye2_left.json').write_text(json.dumps(info))
            self.assertEqual(portrait.stage(out, 'left', white, scene), info)
            self.assertEqual((out/'eye2_left.npz').read_bytes(), b'baked')
            build.assert_not_called()
            portrait.stage(out, 'left', [.5]*3, scene)
            (out/'left_iris.png').write_bytes(b'new')
            portrait.stage(out, 'left', white, scene)
            self.assertEqual(build.call_count, 2)

    def test_inward_limbus_preserves_pupil_ratio_and_root(self):
        from server.vhuman.reconstruction.portrait_optics import apply_limbus
        dims = dict(L=.006, pupil=.002)
        vertices = np.array([[0., 0., .015], [.005, 0., .014], [.006, 0., .013], [0., 0., -.015]])
        positions, opacity = apply_limbus('shell', vertices, dims, .16)
        np.testing.assert_array_equal(positions, vertices)
        np.testing.assert_array_equal(opacity, [0., 0., 1., 1.])
        iris = np.column_stack([np.linspace(.002, .007, 101), np.zeros(101), np.full(101, .012)])
        moved, _ = apply_limbus('iris', iris, dims, .16)
        self.assertTrue(np.all(np.diff(moved[:, 0]) > 0))
        np.testing.assert_array_equal(moved[80:], iris[80:])
        edge = moved[:1]*3
        _, midpoint = apply_limbus('shell', edge, dims, .16)
        self.assertAlmostEqual(midpoint[0], .5, places=3)
        cup, _ = apply_limbus('pupil_cup', iris, dims, .16)
        self.assertEqual(cup[0, 0], moved[0, 0])


class PortraitDepth(unittest.TestCase):
    def test_absorber_inside_chamber(self):
        from server.vhuman.eye2 import geometry as geom
        for ratio in (.15, .32, .55):
            dims = geom.dims_from_params(params.defaults(), ratio, anatomical=False)
            cup = geom.pupil_cup(dims, recessed=True)
            chamber = geom.chamber(dims, cup=cup)
            self.assertGreater(cup.positions[:, 2].min(), chamber.extra['z_back'])
            self.assertLess(cup.positions[:, 2].max(), dims.iris_z)
            self.assertLess(np.linalg.norm(cup.positions[:, :2], axis=1).max(), dims.L)
            np.testing.assert_array_equal(cup.positions[:, :2], geom.pupil_cup(dims).positions[:, :2])

    def test_bundles_preserve_radial_profile(self):
        albedo = np.full((96, 512, 3), [.25, .15, .08], np.float32)
        height = np.zeros(albedo.shape[:2], np.float32)
        rgb, relief = portrait.fibre_bundles(albedo, height, 71, .7)
        np.testing.assert_allclose(np.median(rgb, axis=1), albedo[:, 0], atol=1e-6)
        np.testing.assert_array_equal(rgb[[0, -1]], albedo[[0, -1]])
        self.assertGreater(np.std(relief), .02)
        self.assertGreater(np.corrcoef(relief.ravel(), rgb[..., 0].ravel())[0, 1], .95)
        self.assertGreater(np.std(np.diff(relief, axis=1)), np.std(np.diff(relief, axis=0)))
        np.testing.assert_array_equal(rgb, portrait.fibre_bundles(albedo, height, 71, .7)[0])
        np.testing.assert_array_equal(albedo, portrait.fibre_bundles(albedo, height, 71, 0.)[0])

    def test_closeups_hold_eye_and_isolate_lighting(self):
        from unittest.mock import patch
        from server.vhuman.agentic import eye_study
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'scene').mkdir()
            camera = dict(origin=[0., 0., 1.], rotation=np.eye(3).tolist(), focal=3000.)
            (root/'scene/scene.json').write_text(json.dumps(dict(camera=camera)))
            center = np.array([.03, .03, .08])
            np.savez(root/'scene/scene_assets.npz', skin_positions=np.array([[-.1]*3, [.1]*3]),
                     left_cornea_positions=center[None, :], right_cornea_positions=(-center)[None, :])
            calls = []

            def render(candidate, folder, **options):
                calls.append(options)
                folder.mkdir(parents=True)
                Image.new('RGB', (64, 64)).save(folder/'beauty.png')

            with patch('server.vhuman.reconstruction.offline_render.render', render), patch.object(
                    photo_light, 'eye_options', return_value={}):
                eye_study.closeups(root, root/'views', side='left', light=root/'light.hdr', device='cpu', samples=8)
            self.assertEqual([v['lighting'] for v in calls], ['hdri']*3+['left'])
            self.assertNotIn('hdri', calls[-1])
            self.assertEqual(calls[1]['explicit_camera'], calls[-1]['explicit_camera'])
            for view, yaw in zip(calls, [-30, 0, 30, 0]):
                c = view['explicit_camera']
                ray = np.array(c['origin'])-center
                np.testing.assert_allclose(c['rotation'][2], ray/np.linalg.norm(ray))
                self.assertAlmostEqual(np.degrees(np.arctan2(ray[0], ray[2])), yaw)

    def test_fine_fibre_energy_is_reduced(self):
        angle = np.arange(512)*2*np.pi/512
        height = np.tile(.2*np.sin(angle*180), (96, 1)).astype(np.float32)
        albedo = np.repeat(.3+height[..., None], 3, axis=2)
        rgb, relief = portrait.fibre_bundles(albedo, height, 71, .5)
        for before, after in ((albedo[..., 0], rgb[..., 0]), (height, relief)):
            def power(v):
                return np.mean(np.abs(np.fft.rfft(v[16:54], axis=1))**2, axis=0)
            a, b = power(before), power(after)
            self.assertLess(b[180], .4*a[180])
            self.assertGreater(b[24:93].sum(), .01*a[180])
