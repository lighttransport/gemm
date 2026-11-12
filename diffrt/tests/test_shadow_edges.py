"""Secondary-visibility (shadow edge) gradients vs finite differences.

Scene: diffuse plane, diffuse sphere floating above it, quad light above the sphere. In test_shadow_only the camera
frames the penumbra but not the sphere, so d(image)/d(sphere translation) is purely the moving shadow; in
test_lit_scene_total the sphere is visible too and interior + primary-edge + shadow-edge terms must add up to the
finite difference (without the shadow term the sum overshoots by the shadow's share). Smooth normals: with flat shading every triangle
edge is a moving shading discontinuity, which no sampler covers.
"""
import unittest

import numpy as np

from diffrt.tests.common import gpu_test, has_lightusd


def _scene(wall=False):
    from diffrt import scenes
    from diffrt.scenes import append_mesh, default_material
    sph = scenes.load_scene(scenes.SPHERE_SCENE, device='cuda')
    V = sph.verts.cpu().numpy()
    SV = V * 0.4 / np.abs(V).max() + np.array([0, 1.0, 0])
    sc = scenes.plane_quad_light('cuda', size=6.0, light_pos=(0.3, 2.5, 0.0), light_size=1.0, light_radiance=20.0,
                                 material=dict(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, subsurface_weight=0.0))
    if wall:       # before the sphere: the test moves the last `ns` vertices
        WV, WF = scenes.quad((0.0, 1.2, -2.6), (0.0, 0.0, 1.0), 4.0)
        sc = append_mesh(sc, WV, WF, default_material('wall', base_color=(0.7, 0.7, 0.7), specular_weight=0.0,
                                                      subsurface_weight=0.0), 'wall')
    # smooth normals: flat shading would make every triangle edge a moving shading discontinuity (not sampled)
    sc = append_mesh(sc, SV, sph.faces.cpu().numpy(), default_material('occ', base_color=(0.5, 0.5, 0.5), specular_weight=0.0),
                     'occluder', normals=sph.normals.cpu().numpy())
    return sc, len(SV)


@gpu_test
@unittest.skipUnless(has_lightusd(), 'needs LightUSD')
class TestShadowEdges(unittest.TestCase):
    def _fd_check(self, cam, terms, axes, tol, n_points=100000, fd_h=0.01, depth=1, wall=False, fd_spp=2048, seeds=2):
        import torch
        from diffrt import rt, camera, integrator, edges
        from diffrt.shading import openpbr
        e = rt.Engine()
        hw = (64, 64)
        sc, ns = _scene(wall)
        view = camera.View(camera.make_camera(cam[0], cam[1], cam[2], hw), hw)
        R = integrator.Renderer(sc, e, openpbr.MaterialSet(sc.materials, sc.textures), None)
        V0 = sc.verts.detach().clone()
        mask = torch.zeros(len(V0), 1, device='cuda')
        mask[len(V0) - ns:] = 1
        adj = torch.ones(hw[0], hw[1], 3, device='cuda')
        sec = edges.SecondaryEdgeSampler(sc.faces)
        sec.dynamic = mask[:, 0] > 0           # only the sphere moves: skip static edges seen from static points
        prim = edges.EdgeSampler(sc.faces)
        opt = integrator.RenderOptions(spp=64, max_depth=depth, batch_spp=64, chunk_spp=64)
        out = []
        for axis in axes:
            d = torch.zeros(3, device='cuda')
            d[axis] = 1
            parts = {}
            for term in terms:                    # each term separately: they cancel strongly in lit scenes
                gs = []
                for seed in range(seeds):
                    tx = torch.zeros(3, device='cuda', requires_grad=True)
                    sc.verts = V0 + mask * tx
                    R.refit()
                    if term == 'interior':
                        R.backward(view, integrator.RenderOptions(spp=128, max_depth=depth, batch_spp=64, chunk_spp=64, seed=seed), adj, retain_graph=True)
                    elif term == 'primary':
                        edges.boundary_backward(R, view, adj, n_samples=n_points, opt=opt, seed=seed, sampler=prim, retain_graph=True)
                    elif term == 'bounce1':               # indirect shadows: (primary + vertex terms) - primary term, same seed
                        edges.secondary_backward(R, view, adj, n_points=n_points, opt=opt, seed=seed, sampler=sec, retain_graph=True,
                                                 bounces=1)
                        both = float(tx.grad[axis])
                        tx.grad = None
                        edges.secondary_backward(R, view, adj, n_points=n_points, opt=opt, seed=seed, sampler=sec, retain_graph=True)
                        gs.append(both - float(tx.grad[axis]))
                        continue
                    else:
                        edges.secondary_backward(R, view, adj, n_points=n_points, opt=opt, seed=seed, sampler=sec, retain_graph=True)
                    gs.append(float(tx.grad[axis]))
                parts[term] = float(np.mean(gs))
            with torch.no_grad():
                vals = []
                for sgn in (1, -1):
                    sc.verts = V0 + mask * (sgn * fd_h * d)
                    R.refit()
                    im, _ = R.render(view, integrator.RenderOptions(spp=fd_spp, max_depth=depth, batch_spp=256, seed=7))
                    vals.append(float((im * adj).sum()))
                sc.verts = V0
            fd = (vals[0] - vals[1]) / (2 * fd_h)
            out.append((axis, sum(parts.values()), fd, parts))
        R.rt_scene.close()
        e.close()
        for axis, g, fd, parts in out:
            scale = max(abs(fd), sum(abs(v) for v in parts.values()))   # terms cancel: judge against their magnitude
            self.assertLess(abs(g - fd), tol * scale + 1.0, (axis, g, fd, parts))
        return out

    def test_shadow_only(self):
        out = self._fd_check(((0, 0.15, 3.5), (0, -0.15, 0), 20), ('shadow',), (0, 1, 2), tol=0.08)
        print('shadow-only (axis, edge, fd):', [(a, round(g, 2), round(f, 2)) for a, g, f, _ in out])

    def test_lit_scene_total(self):
        out = self._fd_check(((0, 1.6, 3.5), (0, 0.4, 0), 40), ('interior', 'primary', 'shadow'), (0, 1), tol=0.06,
                             n_points=200000)
        print('lit scene (axis, sum, fd, terms):', [(a, round(g, 1), round(f, 1), {k: round(v, 1) for k, v in p.items()})
                                                    for a, g, f, p in out])

    def test_indirect_shadow(self):
        """Camera sees only a wall; the sphere's shadow on the floor changes the light the floor bounces to the wall.
        Without the bounce term the sum misses that part."""
        out = self._fd_check(((3.5, 1.5, -1.0), (0.0, 1.5, -2.6), 20), ('interior', 'shadow', 'bounce1'), (0, 2), tol=0.15,
                             n_points=200000, depth=2, wall=True, fd_h=0.05, fd_spp=4096, seeds=6)   # bounce term: ±20 per seed
        print('indirect (axis, sum, fd, terms):', [(a, round(g, 2), round(f, 2), {k: round(v, 2) for k, v in p.items()})
                                                   for a, g, f, p in out])

    def test_bounce_receiver_moves(self):
        """The camera sees the sphere, whose own shadow on the floor changes the light the floor bounces back to it:
        the shading point, its bounce vertex and the occluder all move together (vertices follow their predecessors, and
        a path that moves sees static light edges move relative to it)."""
        out = self._fd_check(((0.0, 1.1, 3.5), (0.0, 1.0, 0.0), 16), ('interior', 'primary', 'shadow', 'bounce1'), (2,),
                             tol=1.0, n_points=200000, depth=2, fd_h=0.05, fd_spp=8192)
        axis, g, fd, parts = out[0]
        err_with = abs(g - fd)
        err_without = abs(g - parts['bounce1'] - fd)
        print('moving receiver (z): sum', round(g, 1), 'fd', round(fd, 1), 'terms', {k: round(v, 1) for k, v in parts.items()},
              'error with / without the bounce term', round(err_with, 1), round(err_without, 1))
        self.assertLess(err_with, 0.1 * abs(fd))
        self.assertLess(err_with, 0.5 * err_without)

    def test_sss_geometry_gradient(self):
        """Geometry gradient with Burley SSS on: a translated SSS sphere (camera ray fixed, light fixed). The exit point
        distance used to be differentiated with the exit point detached, which gave interior gradients 100x the true
        total (heavy-tailed); probes now start at the differentiable entry point and the exit points / normals
        follow the moving surface."""
        import torch
        from diffrt import rt, camera, integrator, edges, scenes
        from diffrt.shading import openpbr, sss
        e = rt.Engine()
        hw = (32, 32)
        sc = scenes.sphere_quad_light('cuda', light_pos=(1.5, 2.0, 2.0), light_size=1.0, light_radiance=8.0,
                                      sphere_material=dict(subsurface_weight=1.0, specular_weight=0.0, base_color=(0.8, 0.5, 0.4)))
        nv = sc.verts.shape[0] - 4
        V0 = sc.verts.detach().clone()
        view = camera.View(camera.make_camera((0.0, 0.3, 3.5), (0.0, 0.0, 0.0), 40, hw), hw)
        R = integrator.Renderer(sc, e, openpbr.MaterialSet(sc.materials, sc.textures), None)
        mask = torch.zeros(len(V0), 1, device='cuda')
        mask[:nv] = 1
        adj = torch.ones(hw[0], hw[1], 3, device='cuda')
        sssm = sss.BurleySSS()
        prim = edges.EdgeSampler(sc.faces)
        opt = integrator.RenderOptions(spp=64, max_depth=2, batch_spp=64, chunk_spp=64, sss=sssm)

        def grad(fn):
            tx = torch.zeros(3, device='cuda', requires_grad=True)
            sc.verts = V0 + mask * tx
            R.refit()
            fn()
            return float(tx.grad[0])
        def sec():
            s_ = edges.SecondaryEdgeSampler(sc.faces)
            s_.dynamic = mask[:, 0] > 0
            return s_
        it = [grad(lambda: R.backward(view, integrator.RenderOptions(spp=256, max_depth=2, batch_spp=64, chunk_spp=64, seed=s,
                                                                      sss=sssm), adj, retain_graph=True)) for s in range(4)]
        pr = [grad(lambda: edges.boundary_backward(R, view, adj, n_samples=100000, opt=opt, seed=s, sampler=prim,
                                                   retain_graph=True)) for s in range(3)]
        se = [grad(lambda: edges.secondary_backward(R, view, adj, n_points=100000, opt=opt, seed=s, sampler=sec(),
                                                    retain_graph=True)) for s in range(3)]
        fds = []
        for s in range(2):
            vals = []
            with torch.no_grad():
                for sg in (1, -1):
                    d = torch.zeros(3, device='cuda')
                    d[0] = sg * 0.03
                    sc.verts = V0 + mask * d
                    R.refit()
                    im, _ = R.render(view, integrator.RenderOptions(spp=4096, max_depth=2, batch_spp=256, seed=100 + s, sss=sssm))
                    vals.append(float(im.sum()))
            fds.append((vals[0] - vals[1]) / 0.06)
        R.rt_scene.close()
        e.close()
        interior, total, fd = np.mean(it), np.mean(it) + np.mean(pr) + np.mean(se), np.mean(fds)
        print('SSS geometry (x): interior', round(interior, 1), 'primary', round(np.mean(pr), 1), 'secondary', round(np.mean(se), 1),
              'sum', round(total, 1), 'fd', round(fd, 1))
        scale = abs(interior) + abs(np.mean(pr)) + abs(np.mean(se))
        self.assertLess(max(abs(x) for x in it), 5 * scale)            # no heavy-tailed blow-up (was +-30000)
        self.assertLess(abs(total - fd), 0.25 * scale)


if __name__ == '__main__':
    unittest.main()
