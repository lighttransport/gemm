"""P5: recover a radial bump on the sphere from images + silhouettes (diffrt self-consistency)."""
import unittest

import numpy as np

from diffrt.tests.common import gpu_test, has_lightusd


def has_pytorch3d():
    try:
        import pytorch3d  # noqa: F401
        return True
    except Exception:
        return False


@gpu_test
@unittest.skipUnless(has_lightusd() and has_pytorch3d(), 'needs LightUSD + PyTorch3D')
class TestGeometry(unittest.TestCase):
    def test_soft_silhouette_matches_alpha(self):
        import torch
        from diffrt import rt, camera, scenes, integrator, geometry
        from diffrt.shading import openpbr
        from diffrt.lights import Environment
        e = rt.Engine()
        sc = scenes.sphere_quad_light('cuda', sphere_material=dict(subsurface_weight=0.0))
        hw = (64, 64)
        view = camera.View(camera.make_camera((0, 0.6, 3.5), (0, 0, 0), 35, hw), hw)
        R = integrator.Renderer(sc, e, openpbr.MaterialSet(sc.materials, sc.textures), Environment(strength=0.3))
        _, alpha = R.render(view, integrator.RenderOptions(spp=4, max_depth=0))
        cov = geometry.soft_silhouette(sc.verts, sc.faces, view, sigma=1e-5)
        iou = ((cov > 0.5) & (alpha > 0.5)).sum() / ((cov > 0.5) | (alpha > 0.5)).sum()
        self.assertGreater(float(iou), 0.97, float(iou))
        R.rt_scene.close()
        e.close()

    def test_recover_bump(self):
        import torch
        from diffrt import rt, camera, scenes, integrator, geometry
        from diffrt.shading import openpbr
        from diffrt.lights import Environment
        torch.manual_seed(0)
        e = rt.Engine()
        hw = (96, 96)
        views = [camera.View(camera.make_camera(o, (0, 0, 0), 35, hw), hw)
                 for o in ((0, 0.6, 3.5), (2.5, 0.8, 2.4), (-2.2, -0.5, 2.6), (0.5, 3.0, 1.5))]
        mat = dict(base_weight=1.0, base_color=(0.7, 0.7, 0.7), subsurface_weight=0.0, specular_weight=0.3)
        truth_sc = scenes.sphere_quad_light('cuda', sphere_material=mat, light_radiance=12.0)
        # truth: smooth radial bump (5 %) around direction (0.3, 0.6, 0.74)
        d = torch.tensor([0.3, 0.6, 0.74], device='cuda')
        d = d / d.norm()
        V0 = truth_sc.verts.clone()
        nsphere = V0.shape[0] - 4
        r = V0[:nsphere].norm(dim=-1, keepdim=True)
        cos = (V0[:nsphere] / r * d).sum(-1, keepdim=True)
        bump = 0.08 * torch.exp(-(1 - cos) / 0.15)
        truth_sc.verts = torch.cat([V0[:nsphere] * (1 + bump), V0[nsphere:]])
        from diffrt.head import vertex_normals
        truth_sc.normals = vertex_normals(truth_sc.verts, truth_sc.faces)[truth_sc.faces]
        env = Environment(strength=0.3)
        Rt = integrator.Renderer(truth_sc, e, openpbr.MaterialSet(truth_sc.materials, {}), env)
        targets = []
        for v in views:
            img, alpha = Rt.render(v, integrator.RenderOptions(spp=64, max_depth=2, batch_spp=32, seed=7))
            targets.append((v, img, alpha))
        Rt.rt_scene.close()
        # init: plain sphere
        sc = scenes.sphere_quad_light('cuda', sphere_material=mat, light_radiance=12.0)
        sc.normals = vertex_normals(sc.verts, sc.faces)[sc.faces]
        R = integrator.Renderer(sc, e, openpbr.MaterialSet(sc.materials, {}), env)
        gf = geometry.GeometryFit(R, targets, lam_sil=0.0, lam_lap=0.0, lam_pre=20.0, mode='normal', edge_samples=50000)
        err0 = (sc.verts[:nsphere] - truth_sc.verts[:nsphere]).norm(dim=-1)
        res = gf.run(iters=90, lr_verts=1e-3, spp=16, max_depth=2, log_every=30)
        err1 = (res['verts'][:nsphere] - truth_sc.verts[:nsphere]).norm(dim=-1)
        print('bump recovery: rms error before %.4f after %.4f (max bump 0.08)' % (err0.pow(2).mean().sqrt(), err1.pow(2).mean().sqrt()))
        # differentiable interior term + edge-sampled boundary term: measured .0155 -> .0022 at 90 iterations
        self.assertLess(float(err1.pow(2).mean().sqrt()), 0.3 * float(err0.pow(2).mean().sqrt()))
        R.rt_scene.close()
        e.close()

    def test_grad_sss_false_reduces_loss(self):
        """SSS geometry fit with grad_sss=False (replay the SSS-free surface, loss still on SSS renders).

        The Burley replay gradient through the random SSS exits is ~50x noisier than the diffuse one on the head and
        diverges; the SSS-free replay is the working path. The run must stay finite and reduce the loss."""
        import torch
        from diffrt import rt, camera, scenes, integrator, geometry
        from diffrt.shading import openpbr, sss
        from diffrt.lights import Environment
        from diffrt.head import vertex_normals
        torch.manual_seed(0)
        e = rt.Engine()
        hw = (64, 64)
        view = camera.View(camera.make_camera((0, 0.6, 3.5), (0, 0, 0), 35, hw), hw)
        mat = dict(base_weight=1.0, base_color=(0.8, 0.5, 0.3), subsurface_color=(0.8, 0.5, 0.3),
                   subsurface_weight=1.0, subsurface_radius=0.05, subsurface_radius_scale=(1.0, 0.5, 0.3),
                   specular_weight=0.3)
        truth_sc = scenes.sphere_quad_light('cuda', sphere_material=mat, light_radiance=12.0)
        d = torch.tensor([0.3, 0.6, 0.74], device='cuda')
        d = d / d.norm()
        V0 = truth_sc.verts.clone()
        nsphere = V0.shape[0] - 4
        r = V0[:nsphere].norm(dim=-1, keepdim=True)
        cos = (V0[:nsphere] / r * d).sum(-1, keepdim=True)
        bump = 0.12 * torch.exp(-(1 - cos) / 0.15)
        truth_sc.verts = torch.cat([V0[:nsphere] * (1 + bump), V0[nsphere:]])
        truth_sc.normals = vertex_normals(truth_sc.verts, truth_sc.faces)[truth_sc.faces]
        env = Environment(strength=0.3)
        sssm = sss.BurleySSS()
        Rt = integrator.Renderer(truth_sc, e, openpbr.MaterialSet(truth_sc.materials, {}), env)
        img, alpha = Rt.render(view, integrator.RenderOptions(spp=32, max_depth=2, batch_spp=16, sss=sssm, seed=7))
        Rt.rt_scene.close()
        sc = scenes.sphere_quad_light('cuda', sphere_material=mat, light_radiance=12.0)
        sc.normals = vertex_normals(sc.verts, sc.faces)[sc.faces]
        R = integrator.Renderer(sc, e, openpbr.MaterialSet(sc.materials, {}), env)
        gf = geometry.GeometryFit(R, [(view, img, alpha)], lam_sil=0.0, lam_lap=0.0, lam_pre=20.0, mode='normal',
                                  loss='rel_l2')
        err0 = float((sc.verts[:nsphere] - truth_sc.verts[:nsphere]).norm(dim=-1).pow(2).mean().sqrt())
        res = gf.run(iters=20, lr_verts=2e-3, spp=8, max_depth=2, log_every=10, sss=sssm, grad_sss=False)
        err1 = float((res['verts'][:nsphere] - truth_sc.verts[:nsphere]).norm(dim=-1).pow(2).mean().sqrt())
        losses = [h['loss'] for h in res['history']]
        print('grad_sss=False: loss %.5f -> %.5f, rms vertex error %.4f -> %.4f (bump 0.12)'
              % (losses[0], losses[-1], err0, err1))
        self.assertTrue(all(np.isfinite(losses)), losses)
        self.assertLess(sum(losses[-5:]) / 5, sum(losses[:5]) / 5, losses)
        self.assertLess(err1, err0, (err0, err1))
        R.rt_scene.close()
        e.close()


if __name__ == '__main__':
    unittest.main()
