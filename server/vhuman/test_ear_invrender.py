import unittest

import numpy as np
import torch

from server.vhuman.agentic import ear_invrender as IR


class OcclusionTest(unittest.TestCase):
    def test_roof_blocks_upward_rays_only(self):
        dirs = IR.sphere_dirs(64)
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1)
        roof = np.array([[[-1, -1, .01], [1, -1, .01], [0, 2, .01]]])
        V = IR.occlusion(np.zeros((1, 3)), np.array([[0, 0, 1.]]), roof, dirs)[0]
        up = dirs[:, 2] > 0
        self.assertFalse(V[up & (dirs[:, 2] > .2)].any())   # roof covers the steep upward directions
        self.assertFalse(V[~up].any())                       # below the horizon counts as blocked

    def test_open_sky_shading_matches_plain_sh(self):
        dirs = IR.sphere_dirs(4000)
        n = torch.tensor([[0, 0, 1.]], dtype=torch.float64)
        L = torch.zeros(9, dtype=torch.float64); L[0] = 1/.282095   # constant radiance 1
        V = torch.tensor(n.numpy()@dirs.T > 0, dtype=torch.float64)
        s = IR.shade(n, L, (V, torch.tensor(dirs), 4*np.pi/len(dirs)), torch)
        self.assertAlmostEqual(float(s), np.pi, delta=.02)       # cosine-weighted hemisphere integral


if __name__ == '__main__':
    unittest.main()
