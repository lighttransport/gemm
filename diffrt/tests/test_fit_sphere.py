"""P3: recover known parameters from reference renders (Cycles and diffrt self-consistency)."""
import unittest
from pathlib import Path

import numpy as np

from diffrt.tests.common import gpu_test, has_lightusd
from diffrt import SCRATCH


def has_blender():
    from diffrt.reference.cycles import DEFAULT_BLENDER
    return Path(DEFAULT_BLENDER).is_file()


@gpu_test
@unittest.skipUnless(has_lightusd() and has_blender(), 'needs LightUSD + Blender')
class TestFitSphere(unittest.TestCase):
    HW = (64, 64)
    ORIGINS = ((0, 0.6, 3.5), (2.5, 0.8, 2.4))

    @classmethod
    def setUpClass(cls):
        import torch
        from diffrt import rt, camera
        torch.manual_seed(0)
        cls.engine = rt.Engine()
        cls.views = [camera.View(camera.make_camera(o, (0, 0, 0), 35, cls.HW), cls.HW) for o in cls.ORIGINS]
        cls.out = SCRATCH / 'test_fit_sphere'
        cls.out.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def _cycles_targets(self, sc, tag, env_strength=0.3, env_image=None, sss_method='BURLEY', samples=256):
        from diffrt import imgio
        from diffrt.reference import cycles
        targets = []
        for i, v in enumerate(self.views):
            exr = cycles.render(sc, v, self.out / tag / f'view{i}', env_strength=env_strength, env_image=env_image,
                                samples=samples, device='cpu', max_bounces=3, sss_method=sss_method)
            ref = imgio.read_exr(exr)
            targets.append((v, ref[..., :3], ref[..., 3]))
        return targets

    def _diffrt_targets(self, R, spp=128, sss=None):
        from diffrt import integrator
        targets = []
        for v in self.views:
            img, alpha = R.render(v, integrator.RenderOptions(spp=spp, max_depth=3, batch_spp=32, sss=sss, seed=99))
            targets.append((v, img, alpha))
        return targets

    def _renderer(self, sc, env):
        from diffrt import integrator
        from diffrt.shading import openpbr
        mats = openpbr.MaterialSet(sc.materials, sc.textures)
        return integrator.Renderer(sc, self.engine, mats, env), mats

    def test_a_base_color_and_roughness_from_cycles(self):
        from diffrt import scenes, fit
        from diffrt.lights import Environment
        truth = dict(base_color=(0.6, 0.3, 0.2), subsurface_weight=0.0, specular_roughness=0.3)
        sc = scenes.sphere_quad_light('cuda', sphere_material=truth)
        targets = self._cycles_targets(sc, 'a')
        sc.materials[0].params.update(dict(base_color=(0.5, 0.5, 0.5), specular_roughness=0.6))
        R, mats = self._renderer(sc, Environment(strength=0.3))
        f = fit.Fitter(R, targets, free=['base_color@0', 'specular_roughness@0'])
        res = f.run(iters=80, lr=0.1, spp=16, max_depth=3, log_every=20, out_dir=self.out / 'a')
        color = np.asarray(res.params['base_color@0'][0])
        rough = res.params['specular_roughness@0'][0][0]
        self.assertLess(res.history[-1]['loss'], res.history[0]['loss'] * 0.25)
        np.testing.assert_allclose(color, truth['base_color'], atol=0.03)
        self.assertLess(abs(rough - 0.3), 0.12, rough)
        R.rt_scene.close()

    def test_b_sss_radius_and_weight(self):
        """Self-consistency on the plane + small light scene (radius visibly controls the light's bleed). Uses the
        Christensen-Burley radius convention: under the Cycles one (d = r/4pi) this scene's bleed is too short to fit."""
        import torch
        from diffrt import scenes, fit, camera
        from diffrt.shading import sss
        truth = dict(base_weight=1.0, base_color=(0.8, 0.6, 0.4), subsurface_color=(0.8, 0.6, 0.4), subsurface_weight=0.8,
                     subsurface_radius=0.3, subsurface_radius_scale=(1.0, 0.7, 0.5), specular_weight=0.0)
        sc = scenes.plane_quad_light('cuda', material=truth)
        hw = (48, 48)
        views = [camera.View(camera.make_camera((0, 3.0, 0.001), (0, 0, 0), 50, hw), hw),
                 camera.View(camera.make_camera((-2.0, 2.0, 1.5), (0, 0, 0), 50, hw), hw)]
        R, mats = self._renderer(sc, None)
        targets = []
        for v in views:
            from diffrt import integrator
            img, alpha = R.render(v, integrator.RenderOptions(spp=256, max_depth=2, batch_spp=64, sss=sss.BurleySSS(convention="cb"), seed=99))
            targets.append((v, img, alpha))
        with torch.no_grad():
            mats.params['subsurface_radius'][0] = 0.08
            mats.params['subsurface_weight'][0] = 0.4
        f = fit.Fitter(R, targets, free=['subsurface_radius@0', 'subsurface_weight@0'])
        res = f.run(iters=50, lr=0.1, spp=32, max_depth=2, sss=sss.BurleySSS(convention="cb"), log_every=25, out_dir=self.out / 'b')
        radius = res.params['subsurface_radius@0'][0][0]
        weight = res.params['subsurface_weight@0'][0][0]
        self.assertLess(abs(radius - 0.3) / 0.3, 0.3, radius)
        self.assertLess(abs(weight - 0.8), 0.15, weight)
        R.rt_scene.close()

    def test_c_env_sh9_from_diffuse_sphere(self):
        import torch
        from diffrt import scenes, fit, imgio
        from diffrt.lights import EnvSH9, sh9_to_latlong
        coeffs = torch.tensor([[0.6, 0.6, 0.6], [0.25, 0.1, 0.0], [0.3, 0.3, 0.4], [0.0, 0.1, 0.2],
                               [0, 0, 0], [0, 0, 0], [0, 0, 0], [0.05, 0, -0.05], [0.0, 0.05, 0.0]])
        img = sh9_to_latlong(coeffs, 64, 128)
        env_path = self.out / 'c' / 'env.exr'
        env_path.parent.mkdir(parents=True, exist_ok=True)
        imgio.write_exr(env_path, img.numpy())
        sc = scenes.sphere_quad_light('cuda', light_radiance=0.0,
                                      sphere_material=dict(base_weight=1.0, base_color=(0.7, 0.7, 0.7), subsurface_weight=0.0,
                                                           specular_weight=0.0))
        # a third camera behind the sphere makes the l=0 / l=1 z coefficients identifiable (both hemispheres seen)
        from diffrt import camera
        back = camera.View(camera.make_camera((-1.0, 0.5, -3.3), (0, 0, 0), 35, self.HW), self.HW)
        self.views.append(back)
        try:
            targets = self._cycles_targets(sc, 'c', env_strength=1.0, env_image=env_path)
        finally:
            self.views.pop()
        env = EnvSH9(torch.full((9, 3), 0.0).index_fill_(0, torch.tensor([0]), 0.3), device='cuda', bands=1)
        R, mats = self._renderer(sc, env)
        f = fit.Fitter(R, targets, free=['env.coeffs'])
        res = f.run(iters=60, lr=0.05, spp=16, max_depth=2, log_every=20, out_dir=self.out / 'c')
        got = env.coeffs.detach().cpu()
        err = (got[:4] - coeffs[:4]).abs().max().item()
        self.assertLess(err, 0.1, (got[:4], coeffs[:4]))
        R.rt_scene.close()

    def test_d_albedo_texture(self):
        import torch
        from diffrt import scenes, fit
        from diffrt.lights import Environment
        sc = scenes.sphere_quad_light('cuda', sphere_material=dict(subsurface_weight=0.0, specular_roughness=0.4))
        key = sc.materials[0].textures['base_color']
        sc.textures[key] = torch.nn.functional.interpolate(sc.textures[key].permute(2, 0, 1)[None], size=(128, 128),
                                                           mode='area')[0].permute(1, 2, 0).contiguous()
        truth = sc.textures[key].clone().cuda()
        R, mats = self._renderer(sc, Environment(strength=0.4))
        targets = self._diffrt_targets(R)
        with torch.no_grad():
            mats.texture(key).fill_(0.5)
        f = fit.Fitter(R, targets, free=[f'tex:{key}'])
        res = f.run(iters=60, lr=0.05, spp=16, max_depth=2, log_every=20, out_dir=self.out / 'd')
        got = mats.texture(key).detach()
        # texels that received gradient (seen by some camera): compare there
        seen = (got - 0.5).abs().sum(-1) > 1e-3
        self.assertGreater(seen.float().mean().item(), 0.3)
        err = (got[seen] - truth[seen]).abs().mean().item()
        self.assertLess(err, 0.12, err)
        R.rt_scene.close()


if __name__ == '__main__':
    unittest.main()
