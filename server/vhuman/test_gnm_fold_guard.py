import unittest

import numpy as np


class FoldGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from server.vhuman.rig.gnm_model import GNMModel
            cls.model = GNMModel(device='cpu')
        except Exception as e:   # GNM assets are local-only
            raise unittest.SkipTest(f'GNM model unavailable: {e}')

    def test_only_lip_seam_excluded(self):
        from server.vhuman.reconstruction.gnm_fit import fold_guard_triangles
        m = self.model
        tri = m.data['triangles']; skin = m.group('skin_exterior'); tri = tri[skin[tri].all(1)]
        kept = fold_guard_triangles(m)
        self.assertGreater(len(kept), len(tri)-100)          # a thin seam, not a region
        excluded = {tuple(t) for t in tri} - {tuple(t) for t in kept}
        self.assertTrue(excluded)
        upper, lower = m.group('upper_lip') > .5, m.group('lower_lip') > .5
        for t in excluded:
            t = np.asarray(t)
            self.assertTrue(upper[t].any() and lower[t].any())


if __name__ == '__main__':
    unittest.main()
