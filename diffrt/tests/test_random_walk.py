"""Differentiable random-walk SSS: half-space exactness, Cycles RANDOM_WALK_SKIN furnace, gradients;
Burley variance-reduction regression."""
import unittest

import numpy as np

from diffrt.tests.common import gpu_test, has_lightusd

MAT = dict(base_weight=1.0, base_color=(0.8, 0.6, 0.4), subsurface_color=(0.8, 0.6, 0.4), subsurface_weight=1.0,
           subsurface_radius=0.3, subsurface_radius_scale=(1.0, 0.7, 0.5), specular_weight=0.0)


class TestCoefficients(unittest.TestCase):
    def test_van_de_hulst_and_dipole(self):
        import torch
        from diffrt.shading import sss
        A = torch.tensor([0.3, 0.5, 0.8], dtype=torch.float64, requires_grad=True)
        a = sss.van_de_hulst_alpha(A)
        self.assertTrue(torch.all((a > 0.7) & (a < 1)))
        ap = sss.dipole_alpha_prime(A)
        rd = sss.dipole_rd(ap.detach(), (4 / 3) * (1 + 0.4405) / (1 - 0.4405))
        self.assertTrue(torch.all(ap > 0))
        ap.sum().backward()
        self.assertTrue(torch.all(A.grad > 0))     # brighter albedo -> larger single-scattering albedo


@gpu_test
@unittest.skipUnless(has_lightusd(), 'needs LightUSD')
class TestRandomWalk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from diffrt import rt
        cls.engine = rt.Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_half_space_exact(self):
        """Christensen-Burley mapping + diffuse entry reproduces A in a half-space (NumPy reference: .796/.502/.301)."""
        import torch
        from diffrt import scenes, integrator
        from diffrt.shading import openpbr, sss
        dev = 'cuda'
        for A in (0.8, 0.5, 0.3):
            sc = scenes.slab_scene(dev, dict(base_weight=1.0, base_color=(A,) * 3, subsurface_color=(A,) * 3, subsurface_weight=1.0,
                                             subsurface_radius=0.1, subsurface_radius_scale=(1, 1, 1), specular_weight=0.0))
            R = integrator.Renderer(sc, self.engine, openpbr.MaterialSet(sc.materials, {}), None)
            n = 100000
            g = torch.Generator(device=dev)
            g.manual_seed(1)
            P = torch.zeros(n, 3, device=dev)
            P[:, 0] = torch.rand(n, device=dev) * 2 - 1
            P[:, 2] = torch.rand(n, device=dev) * 2 - 1
            N = torch.tensor([0., 1., 0.], device=dev).expand(n, 3).contiguous()
            mid = torch.zeros(n, dtype=torch.long, device=dev)
            params = R.mats.gather(mid, torch.zeros(n, 2, device=dev))
            with torch.no_grad():
                X, Nx, w, ok = sss.RandomWalkSSS(mode='cb', max_steps=512).teleport(
                    R, P, N, N, mid, params, torch.rand(n, 4, generator=g, device=dev), g)
            self.assertAlmostEqual(float(w.mean()), A, delta=0.012)
            R.rt_scene.close()

    def test_replay_weight_matches_kernel(self):
        """_replay_weight reproduces the fused kernel's exp(logw) to fp precision (deterministic, no grad)."""
        import torch
        from diffrt import scenes, integrator
        from diffrt.shading import openpbr, sss
        if getattr(sss.rt.lib(), 'diffrt_sss_walk_device', None) is None:
            self.skipTest('libdiffrt_rt.so predates diffrt_sss_walk_device; rebuild: make -C diffrt/native')
        dev, A, n = 'cuda', 0.8, 20000
        sc = scenes.slab_scene(dev, dict(base_weight=1.0, base_color=(A,) * 3, subsurface_color=(A,) * 3,
                                         subsurface_weight=1.0, subsurface_radius=0.1, subsurface_radius_scale=(1, 1, 1),
                                         specular_weight=0.0))
        R = integrator.Renderer(sc, self.engine, openpbr.MaterialSet(sc.materials, {}), None)
        P = torch.zeros(n, 3, device=dev)
        P[:, 0] = torch.rand(n, device=dev) * 2 - 1
        P[:, 2] = torch.rand(n, device=dev) * 2 - 1
        N = torch.tensor([0., 1., 0.], device=dev).expand(n, 3).contiguous()
        mid = torch.zeros(n, dtype=torch.long, device=dev)
        params = R.mats.gather(mid, torch.zeros(n, 2, device=dev))
        m = sss.RandomWalkSSS(mode='cb', max_steps=512)
        sigma_t, alpha = m.coefficients(params)
        g = torch.Generator(device=dev).manual_seed(1)
        r4 = torch.rand(n, 4, generator=g, device=dev)
        with torch.no_grad():
            wdir = m.entry_direction(N, None, params, r4)
            pos = (P - 1e-5 * (1 + P.abs().max(-1, keepdim=True).values) * N).contiguous()
            logw, exited, hits, rays, tts, state, lps, lpe = R.rt_scene.sss_walk_forward(
                pos, wdir, sigma_t.detach().contiguous(), alpha.detach().contiguous(),
                mid.to(torch.int32).contiguous(), sc.mat_id.to(torch.int32).contiguous(), None, 512, 0.0, 123,
                store_steps=True)
            w_det = torch.exp(logw)
            w_rep = m._replay_weight(tts, state, lps, lpe, sigma_t.detach(), alpha.detach())
            msk = exited.bool()
            rel = ((w_det - w_rep).abs() / w_det.clamp_min(1e-6))[msk]
            self.assertLess(float(rel.max()), 1e-3)                       # replay == kernel logw
            w_zero = torch.where(msk[:, None], w_det, torch.zeros_like(w_det))    # zero non-exited walks
            self.assertAlmostEqual(float(w_zero.mean()), A, delta=0.02)
        R.rt_scene.close()

    def test_grad_path_fused_and_matches_torch(self):
        """render_grad uses the fused walk (sss_walk_forward) and the seed-averaged radius gradient matches the torch
        per-step path."""
        import torch
        from diffrt import scenes, integrator, camera
        from diffrt.shading import openpbr, sss
        from diffrt.scenes import quad, append_mesh, emitter_material
        if getattr(sss.rt.lib(), 'diffrt_sss_walk_device', None) is None:
            self.skipTest('libdiffrt_rt.so predates diffrt_sss_walk_device; rebuild: make -C diffrt/native')
        MAT = dict(base_weight=1.0, base_color=(0.8, 0.6, 0.4), subsurface_color=(0.8, 0.6, 0.4),
                   subsurface_weight=1.0, subsurface_radius=0.3, subsurface_radius_scale=(1.0, 0.7, 0.5),
                   specular_weight=0.0)
        sl = scenes.slab_scene('cuda', MAT, half=3.0, depth=3.0)
        V, F = quad((1.0, 0.6, 0.0), (0, -1, 0), 0.5, up=(0, 0, 1))
        sl = append_mesh(sl, V, F, emitter_material('quad_light', (1, 1, 1), 20.0), 'quad_light')
        hw = (48, 48)
        view = camera.View(camera.make_camera((0, 3.0, 0.001), (0, 0, 0), 50, hw), hw)
        mats = openpbr.MaterialSet(sl.materials, sl.textures)
        R = integrator.Renderer(sl, self.engine, mats, None)
        region = torch.zeros(hw, dtype=torch.bool, device='cuda')
        region[:, :hw[1] // 2 - 4] = True
        p = mats.params['subsurface_radius']
        p.requires_grad_(True)

        def grad(fused, seeds):
            m = sss.RandomWalkSSS()
            if not fused:
                m._fuse_ok = lambda r: False
            calls = []
            orig = R.rt_scene.sss_walk_forward
            R.rt_scene.sss_walk_forward = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
            p.grad = None
            try:
                for sd in seeds:
                    opt = integrator.RenderOptions(spp=64, max_depth=2, batch_spp=16, chunk_spp=16, sss=m, seed=sd)
                    R.render_grad(view, opt)[region].mean().backward()
            finally:
                R.rt_scene.sss_walk_forward = orig
            return float(p.grad[0, 0]) / len(seeds), len(calls)

        seeds = range(5, 13)
        gf, cf = grad(True, seeds)
        gt, ct = grad(False, seeds)
        self.assertGreater(cf, 0)               # gradient path uses the fused kernel
        self.assertEqual(ct, 0)                 # torch path does not
        self.assertGreater(gt, 0.0)
        self.assertGreater(gf, 0.0)
        self.assertLess(abs(gf - gt), 0.7 * abs(gt))   # heavy-tailed; 8 seeds each
        print('grad fused', round(gf, 6), 'torch', round(gt, 6), 'fused calls', cf)
        R.rt_scene.close()

    def test_fused_forward_matches_torch(self):
        """RandomWalkSSS.teleport uses the fused on-device walk under no_grad, and its forward mean matches the
        torch per-step walk (Has A only if the native lib was rebuilt; otherwise skip)."""
        import torch
        from diffrt import scenes, integrator
        from diffrt.shading import openpbr, sss
        if getattr(sss.rt.lib(), 'diffrt_sss_walk_device', None) is None:
            self.skipTest('libdiffrt_rt.so predates diffrt_sss_walk_device; rebuild: make -C diffrt/native')
        dev, A, n = 'cuda', 0.8, 50000
        sc = scenes.slab_scene(dev, dict(base_weight=1.0, base_color=(A,) * 3, subsurface_color=(A,) * 3,
                                         subsurface_weight=1.0, subsurface_radius=0.1,
                                         subsurface_radius_scale=(1, 1, 1), specular_weight=0.0))
        R = integrator.Renderer(sc, self.engine, openpbr.MaterialSet(sc.materials, {}), None)
        P = torch.zeros(n, 3, device=dev)
        P[:, 0] = torch.rand(n, device=dev) * 2 - 1
        P[:, 2] = torch.rand(n, device=dev) * 2 - 1
        N = torch.tensor([0., 1., 0.], device=dev).expand(n, 3).contiguous()
        mid = torch.zeros(n, dtype=torch.long, device=dev)
        params = R.mats.gather(mid, torch.zeros(n, 2, device=dev))

        def mean(fused):
            m = sss.RandomWalkSSS(mode='cb', max_steps=512)
            if not fused:
                m._fuse_ok = lambda r: False
            calls = []
            orig = R.rt_scene.sss_walk_forward
            R.rt_scene.sss_walk_forward = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
            try:
                g = torch.Generator(device=dev).manual_seed(1)
                with torch.no_grad():
                    _, _, w, _ = m.teleport(R, P, N, N, mid, params, torch.rand(n, 4, generator=g, device=dev), g)
            finally:
                R.rt_scene.sss_walk_forward = orig
            return float(w.mean()), len(calls)

        mt, ct = mean(False)
        mf, cf = mean(True)
        self.assertEqual(ct, 0)                          # torch path never calls the fused kernel
        self.assertGreater(cf, 0)                        # fused path actually ran
        self.assertAlmostEqual(mt, A, delta=0.02)
        self.assertAlmostEqual(mf, A, delta=0.02)
        self.assertAlmostEqual(mf, mt, delta=0.02)       # fused == torch forward mean
        R.rt_scene.close()

    def test_furnace_matches_cycles_skin(self):
        """Cycles 5.2.3 RANDOM_WALK_SKIN furnace on the unit sphere (radius .1): .816 (A=.8), .519 (A=.5)."""
        from diffrt import scenes, integrator, camera
        from diffrt.shading import openpbr, sss
        from diffrt.lights import Environment
        hw = (64, 64)
        view = camera.View(camera.make_camera((0, 0.6, 3.5), (0, 0, 0), 35, hw), hw)
        sc = scenes.load_scene(scenes.SPHERE_SCENE, device='cuda')
        sc.materials[0].textures.clear()
        for A, ref in ((0.8, 0.816), (0.5, 0.519)):
            sc.materials[0].params.update(dict(base_weight=1.0, base_color=(A,) * 3, subsurface_color=(A,) * 3, subsurface_weight=1.0,
                                               subsurface_radius=0.1, subsurface_radius_scale=(1, 1, 1), specular_weight=0.0))
            R = integrator.Renderer(sc, self.engine, openpbr.MaterialSet(sc.materials, {}), Environment(strength=1.0))
            img, alpha = R.render(view, integrator.RenderOptions(spp=32, max_depth=12, batch_spp=16, sss=sss.RandomWalkSSS()))
            got = float(img[alpha > 0.99].mean())
            self.assertLess(abs(got - ref) / ref, 0.03, (A, got, ref))
            R.rt_scene.close()

    def test_radius_gradient(self):
        import torch
        from diffrt import scenes, integrator, camera
        from diffrt.shading import openpbr, sss
        from diffrt.scenes import quad, append_mesh, emitter_material
        sl = scenes.slab_scene('cuda', MAT, half=3.0, depth=3.0)
        V, F = quad((1.0, 0.6, 0.0), (0, -1, 0), 0.5, up=(0, 0, 1))
        sl = append_mesh(sl, V, F, emitter_material('quad_light', (1, 1, 1), 20.0), 'quad_light')
        hw = (48, 48)
        view = camera.View(camera.make_camera((0, 3.0, 0.001), (0, 0, 0), 50, hw), hw)
        mats = openpbr.MaterialSet(sl.materials, sl.textures)
        R = integrator.Renderer(sl, self.engine, mats, None)
        region = torch.zeros(hw, dtype=torch.bool, device='cuda')
        region[:, :hw[1] // 2 - 4] = True
        opt = integrator.RenderOptions(spp=256, max_depth=2, batch_spp=32, chunk_spp=32, sss=sss.RandomWalkSSS(), seed=5)
        p = mats.params['subsurface_radius']
        p.requires_grad_(True)
        # the walk's replayed gradient is heavy-tailed: single 256-spp runs range ~.2x-1.8x of the mean (std ~40 %),
        # so average eight seeds (std ~15 %) and allow 35 %
        seeds = range(5, 13)
        for sd in seeds:
            R.render_grad(view, integrator.RenderOptions(**{**opt.__dict__, 'seed': sd}))[region].mean().backward()
        grad = float(p.grad[0, 0]) / len(seeds)
        with torch.no_grad():
            p[0, 0] += 0.03
            up, _ = R.render(view, opt)
            p[0, 0] -= 0.06
            dn, _ = R.render(view, opt)
            p[0, 0] += 0.03
        fd = float((up[region].mean() - dn[region].mean()) / 0.06)
        self.assertGreater(fd, 0)
        self.assertLess(abs(grad - fd), 0.35 * fd, (grad, fd))
        print('random-walk d(mean)/d(radius): replay', round(grad, 6), 'fd', round(fd, 6))
        R.rt_scene.close()

    def test_burley_variance_reduction(self):
        """Axis split .85/.075/.075 + deterministic SSS NEE + stratification: >= 1.8x lower variance than CB15 axes."""
        import torch
        from diffrt import scenes, integrator, camera
        from diffrt.shading import openpbr, sss
        from diffrt.lights import Environment
        hw = (64, 64)
        view = camera.View(camera.make_camera((0, 0.6, 3.5), (0, 0, 0), 35, hw), hw)
        sc = scenes.sphere_quad_light('cuda', sphere_material=dict(MAT, subsurface_radius=0.1, subsurface_radius_scale=(1.0, 0.5, 0.3)))
        R = integrator.Renderer(sc, self.engine, openpbr.MaterialSet(sc.materials, sc.textures), Environment(strength=0.3))

        def variance(model):
            imgs = [R.render(view, integrator.RenderOptions(spp=8, max_depth=3, batch_spp=8, sss=model, seed=100 + s))[0]
                    for s in range(6)]
            st = torch.stack(imgs)
            return float(st.var(0).mean()), st.mean(0)
        v_old, m_old = variance(sss.BurleySSS(p_axis=(0.5, 0.25, 0.25)))
        v_new, m_new = variance(sss.BurleySSS())
        self.assertGreater(v_old / v_new, 1.8, (v_old, v_new))
        self.assertLess(abs(float(m_old.mean() - m_new.mean())) / float(m_new.mean()), 0.02)   # same expectation
        R.rt_scene.close()


if __name__ == '__main__':
    unittest.main()
