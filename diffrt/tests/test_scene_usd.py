"""LightUSD → SceneTensors for the OpenPBR subsurface sphere."""
import unittest

import numpy as np

from diffrt.tests.common import usd_test


@usd_test
class TestSceneUsd(unittest.TestCase):
    def test_sphere_scene(self):
        from diffrt.scene_usd import load_scene, SPHERE_SCENE
        s = load_scene(SPHERE_SCENE, device='cpu')
        self.assertEqual(s.verts.shape[1], 3)
        self.assertEqual(s.faces.shape, (5120, 3))
        self.assertEqual(s.normals.shape, (5120, 3, 3))
        self.assertEqual(s.uvs.shape, (5120, 3, 2))
        r = s.verts.norm(dim=-1).numpy()
        np.testing.assert_allclose(r, 1.0, atol=1e-3)
        self.assertEqual(len(s.materials), 1)
        m = s.materials[0]
        self.assertEqual(m.shader, 'openpbr')
        self.assertAlmostEqual(m.params['subsurface_weight'], 0.5)
        self.assertAlmostEqual(m.params['subsurface_radius'], 0.1, places=5)  # raw attribute, not tydra's folded value
        np.testing.assert_allclose(m.params['subsurface_radius_scale'], (1.0, 0.5, 0.3), atol=1e-6)
        self.assertAlmostEqual(m.params['specular_roughness'], 0.3, places=5)
        self.assertIn('base_color', m.textures)
        self.assertIn(m.textures['base_color'], s.textures)
        tex = s.textures[m.textures['base_color']]
        self.assertEqual(tex.shape[-1], 3)
        self.assertTrue(0 <= float(tex.min()) and float(tex.max()) <= 1)
        # shading normals agree with the sphere direction
        tv = s.tri_verts()
        c = tv.mean(1)
        cos = (s.normals.mean(1) * c).sum(-1) / (s.normals.mean(1).norm(dim=-1) * c.norm(dim=-1))
        self.assertGreater(float(cos.min()), 0.95)


if __name__ == '__main__':
    unittest.main()
