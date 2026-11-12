"""P1: diffrt forward render of the OpenPBR sphere (no SSS) matches Blender Cycles."""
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
class TestForwardSphere(unittest.TestCase):
    HW = (96, 96)

    @classmethod
    def setUpClass(cls):
        from diffrt import rt, camera
        cls.engine = rt.Engine()
        cls.view = camera.View(camera.make_camera((0, 0.6, 3.5), (0, 0, 0), 35, cls.HW), cls.HW)
        cls.out = SCRATCH / 'test_forward_sphere'

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def _pair(self, tag, material, env_strength=0.3, spp=64, cycles_samples=128, sss_method='RANDOM_WALK'):
        import torch
        from diffrt import scenes, integrator, imgio, metrics
        from diffrt.shading import openpbr
        from diffrt.lights import Environment
        from diffrt.reference import cycles
        sc = scenes.sphere_quad_light('cuda', sphere_material=material)
        out = self.out / tag
        exr = cycles.render(sc, self.view, out, env_strength=env_strength, samples=cycles_samples, device='cpu',
                            max_bounces=4, sss_method=sss_method)
        ref = imgio.read_exr(exr)
        mats = openpbr.MaterialSet(sc.materials, sc.textures)
        R = integrator.Renderer(sc, self.engine, mats, Environment(strength=env_strength))
        img, alpha = R.render(self.view, integrator.RenderOptions(spp=spp, max_depth=4, batch_spp=16))
        img, alpha = img.cpu().numpy(), alpha.cpu().numpy()
        imgio.write_exr(out / 'diffrt.exr', img)
        imgio.write_png(out / 'diffrt.png', img)
        imgio.write_png(out / 'cycles.png', ref[..., :3])
        mask = metrics.common_mask(alpha, ref[..., 3])
        R.rt_scene.close()
        return img, ref, alpha, mask, metrics.compare(img, ref, mask)

    def test_diffuse_glossy_sphere(self):
        img, ref, alpha, mask, m = self._pair('base', dict(base_color=(0.6, 0.3, 0.2), subsurface_weight=0.0,
                                                           specular_roughness=0.3))
        self.assertGreater(m['pixels'], 2000)
        self.assertGreater(((alpha > 0.5) == (ref[..., 3] > 0.5)).mean(), 0.995)
        self.assertLess(m['rmse'], 0.02, m)
        self.assertLess(m['de_mean'], 3.0, m)

    def test_roughness_sweep_monotone(self):
        """Highlight peak brightness falls with roughness in both renderers; each pair stays close."""
        peaks_img, peaks_ref = [], []
        for r in (0.1, 0.3, 0.6):
            img, ref, alpha, mask, m = self._pair(f'rough{r}', dict(base_color=(0.2, 0.2, 0.2), subsurface_weight=0.0,
                                                                  specular_roughness=r), spp=64)
            self.assertLess(m['rmse'], 0.05, (r, m))
            peaks_img.append(np.percentile(img[mask].max(-1), 99.5))
            peaks_ref.append(np.percentile(ref[mask][:, :3].max(-1), 99.5))
        self.assertTrue(peaks_img[0] > peaks_img[1] > peaks_img[2], peaks_img)
        self.assertTrue(peaks_ref[0] > peaks_ref[1] > peaks_ref[2], peaks_ref)

    def test_textured_sphere(self):
        img, ref, alpha, mask, m = self._pair('textured', dict(subsurface_weight=0.0))
        self.assertLess(m['rmse'], 0.03, m)
        self.assertLess(m['de_mean'], 4.0, m)


if __name__ == '__main__':
    unittest.main()
