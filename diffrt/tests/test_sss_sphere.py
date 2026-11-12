"""P2: Burley subsurface lobe vs Cycles (BURLEY and RANDOM_WALK), energy and gradient checks."""
import unittest
from pathlib import Path

import numpy as np

from diffrt.tests.common import gpu_test, has_lightusd
from diffrt import SCRATCH


def has_blender():
    from diffrt.reference.cycles import DEFAULT_BLENDER
    return Path(DEFAULT_BLENDER).is_file()


class TestBurleyProfile(unittest.TestCase):
    def test_profile_normalised_and_gradcheck(self):
        import torch
        from diffrt.shading import sss
        d = torch.tensor([0.05, 0.2], dtype=torch.float64)
        r = torch.linspace(1e-5, 20, 200001, dtype=torch.float64)[:, None]
        integral = (2 * np.pi * r * sss.burley_profile(r, d)).sum(0) * (r[1] - r[0])
        np.testing.assert_allclose(integral.numpy(), 1.0, atol=2e-3)
        dd = torch.tensor([0.1, 0.3], dtype=torch.float64, requires_grad=True)
        rr = torch.tensor([[0.05], [0.4]], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda x: sss.burley_profile(rr, x), (dd,)))
        u = torch.rand(1000, dtype=torch.float64)
        rs = sss.sample_burley_radius(u, torch.full_like(u, 0.1))
        np.testing.assert_allclose(sss.burley_cdf(rs, torch.full_like(u, 0.1)).numpy(), u.numpy(), atol=1e-5)


@gpu_test
@unittest.skipUnless(has_lightusd() and has_blender(), 'needs LightUSD + Blender')
class TestSssSphere(unittest.TestCase):
    HW = (96, 96)
    MAT = dict(base_color=(0.8, 0.5, 0.3), subsurface_color=(0.8, 0.5, 0.3), subsurface_weight=1.0,
               subsurface_radius=0.1, subsurface_radius_scale=(1.0, 0.5, 0.3), specular_roughness=0.3)

    @classmethod
    def setUpClass(cls):
        from diffrt import rt, camera
        cls.engine = rt.Engine()
        cls.view = camera.View(camera.make_camera((0, 0.6, 3.5), (0, 0, 0), 35, cls.HW), cls.HW)
        cls.out = SCRATCH / 'test_sss_sphere'
        cls.out.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def _render(self, sc, env_strength, spp=256, max_depth=4):
        from diffrt import integrator
        from diffrt.shading import openpbr, sss
        from diffrt.lights import Environment
        R = integrator.Renderer(sc, self.engine, openpbr.MaterialSet(sc.materials, sc.textures), Environment(strength=env_strength))
        img, alpha = R.render(self.view, integrator.RenderOptions(spp=spp, max_depth=max_depth, batch_spp=32, sss=sss.BurleySSS()))
        R.rt_scene.close()
        return img.cpu().numpy(), alpha.cpu().numpy()

    def test_vs_cycles(self):
        from diffrt import scenes, imgio, metrics
        from diffrt.reference import cycles
        sc = scenes.sphere_quad_light('cuda', sphere_material=self.MAT)
        img, alpha = self._render(sc, 0.3)
        imgio.write_png(self.out / 'diffrt.png', img)
        for method, limit in (('BURLEY', 4.0), ('RANDOM_WALK', 7.0)):
            exr = cycles.render(sc, self.view, self.out / method, env_strength=0.3, samples=256, device='cpu',
                                max_bounces=4, sss_method=method)
            ref = imgio.read_exr(exr)
            imgio.write_png(self.out / f'cycles_{method}.png', ref[..., :3])
            m = metrics.compare(img, ref, metrics.common_mask(alpha, ref[..., 3]))
            self.assertLess(m['de_mean'], limit, (method, m))
            self.assertLess(m['rmse'], 0.03, (method, m))

    def test_white_furnace(self):
        from diffrt import scenes
        sc = scenes.load_scene(scenes.SPHERE_SCENE, device='cuda')
        sc.materials[0].params.update(dict(base_weight=1.0, base_color=(1, 1, 1), subsurface_color=(1, 1, 1),
                                           subsurface_weight=1.0, subsurface_radius=0.1, subsurface_radius_scale=(1, 1, 1),
                                           specular_weight=0.0))
        sc.materials[0].textures.clear()
        img, alpha = self._render(sc, 1.0, spp=64, max_depth=16)
        m = alpha > 0.99
        self.assertTrue(0.95 <= img[m].mean() <= 1.02, img[m].mean())

    def test_radius_gradient_matches_finite_difference(self):
        """Plane + small light: autograd d(mean radiance far from the light)/d(radius) vs finite differences."""
        import torch
        from diffrt import scenes, integrator, camera
        from diffrt.shading import openpbr, sss
        from diffrt.lights import Environment
        mat = dict(base_weight=1.0, base_color=(0.8, 0.6, 0.4), subsurface_color=(0.8, 0.6, 0.4), subsurface_weight=1.0,
                   subsurface_radius=0.3, subsurface_radius_scale=(1.0, 0.7, 0.5), specular_weight=0.0)
        sc = scenes.plane_quad_light('cuda', material=mat)
        hw = (48, 48)
        view = camera.View(camera.make_camera((0, 3.0, 0.001), (0, 0, 0), 50, hw), hw)
        mats = openpbr.MaterialSet(sc.materials, sc.textures)
        R = integrator.Renderer(sc, self.engine, mats, None)
        opt = integrator.RenderOptions(spp=256, max_depth=2, batch_spp=64, sss=sss.BurleySSS(), seed=5)
        # region: the half of the plane away from the light (x < 0 side of the image)
        region = torch.zeros(hw, dtype=torch.bool, device='cuda')
        region[:, : hw[1] // 2 - 4] = True
        mats.params['subsurface_radius'].requires_grad_(True)
        img = R.render_grad(view, opt)
        img[region].mean().backward()
        grad = float(mats.params['subsurface_radius'].grad[0, 0])
        with torch.no_grad():
            h = 0.03
            mats.params['subsurface_radius'][0, 0] += h
            up, _ = R.render(view, opt)
            mats.params['subsurface_radius'][0, 0] -= 2 * h
            dn, _ = R.render(view, opt)
            mats.params['subsurface_radius'][0, 0] += h
        fd = float((up[region].mean() - dn[region].mean()) / (2 * h))
        R.rt_scene.close()
        self.assertTrue(np.isfinite(grad))
        self.assertGreater(fd, 0, fd)
        self.assertGreater(grad, 0, (grad, fd))
        self.assertLess(abs(grad - fd), 0.35 * abs(fd), (grad, fd))

if __name__ == '__main__':
    unittest.main()
