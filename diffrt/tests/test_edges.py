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


class TestEdgeTMixture(unittest.TestCase):
    """Along-arc in-cone mixture in SecondaryEdgeSampler._edge_t (no GPU needed)."""

    def test_density_normalized(self):
        import types

        import torch

        from diffrt.edges import SecondaryEdgeSampler

        c, h = torch.tensor([0.0, 0.0, -2.0]), 0.3
        tri = torch.tensor([
            [[c[0] - h, c[1] - h, c[2]], [c[0] + h, c[1] - h, c[2]], [c[0] + h, c[1] + h, c[2]]],
            [[c[0] - h, c[1] - h, c[2]], [c[0] + h, c[1] + h, c[2]], [c[0] - h, c[1] + h, c[2]]],
        ], dtype=torch.float64)
        R = types.SimpleNamespace(lights=types.SimpleNamespace(tri=tri))
        sec = SecondaryEdgeSampler(torch.zeros((0, 3), dtype=torch.long))
        sec.in_cone_frac, sec.in_cone_grid = 0.5, 16
        n = 200000
        x = torch.zeros(n, 3, dtype=torch.float64)
        V0 = torch.tensor([-1.0, 0.0, -2.0], dtype=torch.float64).expand(n, 3).clone()
        V1 = torch.tensor([1.0, 0.0, -2.0], dtype=torch.float64).expand(n, 3).clone()
        t, q = sec._edge_t(R, x, V0, V1, torch.Generator().manual_seed(0))
        # importance sampling is unbiased iff E[1/q] == integral of 1 over [0,1] == 1
        self.assertAlmostEqual(float((1.0 / q).mean()), 1.0, places=2)
        self.assertLess(float(t.min()), 0.01)
        self.assertGreater(float(t.max()), 0.99)
        self.assertEqual(sec.last_tmix['active'], 1.0)
        self.assertGreater(sec.last_tmix['width'], 0.2)


class TestConeTier(unittest.TestCase):
    """Three-tier emitter-cone weight used by SecondaryEdgeSampler._pick_edges (no GPU needed)."""

    def test_outside_crossing_full(self):
        import torch
        from diffrt.edges import _cone_tier
        # cone half-angle 30 deg: sin^2(half-angle) = 0.25
        sin2 = torch.tensor([0.25, 0.25, 0.25])
        # endpoint angles to the emitter centre: 60 deg (sin^2 = 0.75, outside), 0 deg (sin^2 = 0, inside)
        cos0 = torch.tensor([0.5, 0.5, 1.0])
        cos1 = torch.tensor([0.5, 1.0, 1.0])
        near = torch.tensor([False, True, False])        # outside: no reach; crossing: reaches; full: dominates near
        tier = _cone_tier(cos0, cos1, sin2, near)
        self.assertAlmostEqual(float(tier[0]), 0.0)       # both endpoints outside the cone
        self.assertAlmostEqual(float(tier[1]), 0.5)       # one endpoint in, arc reaches the cone -> crossing
        self.assertAlmostEqual(float(tier[2]), 1.0)       # both endpoints inside -> full, even if near is False

    def test_boundary_is_inside(self):
        import torch
        from diffrt.edges import _cone_tier
        # endpoint exactly at the half-angle: sin^2(theta) == sin^2(half-angle) -> counted as inside (<=)
        cosb = torch.tensor([0.8660254037844386, 0.8660254037844386])
        tier = _cone_tier(cosb, cosb, torch.tensor([0.25, 0.25]), torch.tensor([True, True]))
        self.assertAlmostEqual(float(tier[0]), 1.0)

    def test_dip_is_partial(self):
        import torch
        from diffrt.edges import _cone_tier
        # the arc reaches the cone (near) but neither endpoint is inside -> partial, not outside
        tier = _cone_tier(torch.tensor([0.5]), torch.tensor([0.5]), torch.tensor([0.25]), torch.tensor([True]))
        self.assertAlmostEqual(float(tier[0]), 0.5)


if __name__ == '__main__':
    unittest.main()
