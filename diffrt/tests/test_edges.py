"""Edge-sampled primary-visibility gradients vs finite differences (self-emissive scene: no shadows)."""
import unittest

import numpy as np

from diffrt.tests.common import gpu_test, has_lightusd


@gpu_test
@unittest.skipUnless(has_lightusd(), 'needs LightUSD')
class TestEdges(unittest.TestCase):
    def test_mesh_edges(self):
        import torch
        from diffrt.edges import mesh_edges
        F = torch.tensor([[0, 1, 2], [0, 2, 3]])
        E, adj = mesh_edges(F)
        self.assertEqual(E.shape[0], 5)
        shared = (adj[:, 1] >= 0).sum().item()
        self.assertEqual(shared, 1)

    def test_translation_gradient(self):
        import torch
        from diffrt import rt, camera, scenes, integrator, edges
        from diffrt.shading import openpbr
        from diffrt.lights import Environment
        from diffrt.scenes import quad, append_mesh, emitter_material
        e = rt.Engine()
        hw = (64, 64)
        sc = scenes.load_scene(scenes.SPHERE_SCENE, device='cuda')
        sc.materials[0] = emitter_material('sph', (0.9, 0.3, 0.2), 1.0)
        ns = sc.verts.shape[0]
        V, F = quad((0.3, 0, -1.6), (0, 0, 1), 2.2)
        sc = append_mesh(sc, V, F, emitter_material('backdrop', (0.1, 0.5, 0.9), 1.0), 'backdrop')
        view = camera.View(camera.make_camera((0, 0.3, 3.5), (0, 0, 0), 40, hw), hw)
        R = integrator.Renderer(sc, e, openpbr.MaterialSet(sc.materials, sc.textures), Environment(strength=0.25))
        R.lights = None
        V0 = sc.verts.detach().clone()
        mask = torch.zeros(len(V0), 1, device='cuda')
        mask[:ns] = 1
        torch.manual_seed(0)
        a = torch.rand(hw[0], hw[1], 3, device='cuda')
        for axis in (0, 2):
            tx = torch.zeros(3, device='cuda', requires_grad=True)
            d = torch.zeros(3, device='cuda')
            d[axis] = 1
            sc.verts = V0 + mask * tx
            R.refit()
            R.lights = None
            edges.boundary_backward(R, view, a, n_samples=150000, opt=integrator.RenderOptions(max_depth=1), seed=1,
                                    retain_graph=True)
            gb = float(tx.grad[axis])
            with torch.no_grad():
                vals = []
                for sgn in (1, -1):
                    sc.verts = V0 + mask * (sgn * 0.015 * d)
                    R.refit()
                    R.lights = None
                    im, _ = R.render(view, integrator.RenderOptions(spp=1024, max_depth=1, batch_spp=128, seed=7))
                    vals.append(float((im * a).sum()))
                sc.verts = V0
            fd = (vals[0] - vals[1]) / 0.03
            self.assertLess(abs(gb - fd), 0.08 * abs(fd), (axis, gb, fd))
        R.rt_scene.close()
        e.close()


if __name__ == '__main__':
    unittest.main()
