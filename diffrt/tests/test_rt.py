"""P0: LightRT HIP trace from torch tensors matches the CPU kernel bit for bit."""
import unittest

import numpy as np

from diffrt.tests.common import gpu_test, uv_sphere


@gpu_test
class TestRt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from diffrt import rt, camera
        cls.torch, cls.rt = torch, rt
        cls.engine = rt.Engine()
        V, F = uv_sphere(48)
        cls.V, cls.F = V, F
        cls.scene = rt.Scene.from_mesh(cls.engine, V, F)
        cam = camera.make_camera((0, 0, 3), (0, 0, 0), 40, (128, 128))
        o, d = camera.pixel_rays(cam, (128, 128))
        cls.rays = rt.make_rays(o, d)

    @classmethod
    def tearDownClass(cls):
        cls.scene.close()
        cls.engine.close()

    def test_hits_match_cpu(self):
        rt, torch = self.rt, self.torch
        hits = self.scene.trace(self.rays)
        t, u, v, prim, mask = rt.unpack_hits(hits)
        cpu = self.scene.trace_cpu(self.rays.cpu().numpy())
        cmask = cpu['prim_id'] != rt.NO_HIT
        cprim = cpu['prim_id'].astype(np.int64)
        cprim[~cmask] = -1
        self.assertGreater(int(mask.sum()), 3000)
        np.testing.assert_array_equal(cprim, prim.cpu().numpy())
        np.testing.assert_array_equal(cpu['t'][cmask], t.cpu().numpy()[cmask])
        np.testing.assert_array_equal(cpu['u'][cmask], u.cpu().numpy()[cmask])
        np.testing.assert_array_equal(cpu['v'][cmask], v.cpu().numpy()[cmask])
        # the sphere has radius 1 and the camera sits at distance 3
        self.assertAlmostEqual(float(t[mask].min()), 2.0, places=2)  # 48-segment tessellation

    def test_occluded_matches_hits(self):
        _, _, _, _, mask = self.rt.unpack_hits(self.scene.trace(self.rays))
        occ = self.scene.occluded(self.rays)
        self.assertTrue(bool((occ == mask).all()))

    def test_trace_one_matches_trace(self):
        """The __device__ diffrt_trace_one traversal (fused-walk first step) is bit-identical to LightRT's trace."""
        if getattr(self.rt.lib(), 'diffrt_trace_one_device', None) is None:
            self.skipTest('libdiffrt_rt.so predates diffrt_trace_one_device; rebuild: make -C diffrt/native')
        torch = self.torch
        h = self.scene.trace(self.rays)
        h1 = self.scene.trace_one(self.rays)
        self.assertTrue(bool((h.view(torch.int32) == h1.view(torch.int32)).all()))

    def test_torch_stream_repeat(self):
        torch = self.torch
        ref = self.scene.trace(self.rays).view(torch.int32)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            self.engine.use_torch_stream()
            try:
                for _ in range(5):
                    rays = self.rays.clone() * 1.0  # torch work on the same stream right before the trace
                    hits = self.scene.trace(rays).view(torch.int32)
                    self.assertTrue(torch.equal(hits, ref))
            finally:
                self.engine.restore_stream()

    def test_refit_scales_distance(self):
        torch, rt = self.torch, self.rt
        tv = torch.from_numpy(self.V[self.F.astype(np.int64)].reshape(-1, 9) * 0.5).cuda()
        try:
            t, _, _, _, mask = rt.unpack_hits(self.scene.trace(self.rays))
            self.scene.refit(tv)
            t2, _, _, _, mask2 = rt.unpack_hits(self.scene.trace(self.rays))
            self.assertLess(int(mask2.sum()), int(mask.sum()))
            self.assertAlmostEqual(float(t2[mask2].min()), 2.5, places=2)
        finally:
            self.scene.refit(torch.from_numpy(self.V[self.F.astype(np.int64)].reshape(-1, 9)).cuda())


if __name__ == '__main__':
    unittest.main()
