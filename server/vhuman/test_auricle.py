import unittest
import numpy as np

from .agentic.auricle import colour, refine, sculpt
from .test_agentic_ear import head


class EarDetailTests(unittest.TestCase):
    def test_shared_edge_split_and_uv_seam(self):
        p = np.array([[0.,0,0],[1.,0,0],[0.,1,0],[1.,1,0]])
        t = np.array([[0,1,2],[2,1,3]])
        uv = p[t,:2].copy()
        uv[1] += 2
        ear = np.array([True,True,True,False])
        q, tri, new_uv, mask, profile = refine(p, t, uv, ear, p[:,0])
        self.assertEqual((len(q),len(tri)), (7,6))
        np.testing.assert_allclose(profile, q[:,0])
        self.assertEqual(mask.sum(), 6)
        np.testing.assert_allclose(new_uv % 2, q[tri,:2])
        self.assertEqual(np.sum((new_uv[:,:,0] > 1).all(1)), 2)
        self.assertTrue(np.all(np.cross(q[tri[:,1]]-q[tri[:,0]],q[tri[:,2]]-q[tri[:,0]])[:,2] > 0))

    def test_colour(self):
        rgb = np.full((12,12,3), [164,107,81], np.uint8)
        rgb[1:3] = [86,99,115]
        ear = np.zeros((12,12), bool)
        ear[2:4] = True
        output, changed = colour(rgb, ear, np.ones_like(ear), ~ear)
        np.testing.assert_array_equal(output[~ear], rgb[~ear])
        self.assertTrue(changed[2].all())
        self.assertFalse(changed[3].any())
        self.assertTrue((output[2,:,0] > output[2,:,2]).all())
        self.assertFalse(colour(rgb, ear, ear, ~ear)[1].any())

    def test_root(self):
        p, t, ear = head(10)
        q, report = sculpt(p, t, ear)
        mixed = ear[t].any(1) & ~ear[t].all(1)
        np.testing.assert_array_equal(q[t[mixed]], p[t[mixed]])
        np.testing.assert_array_equal(q[~ear], p[~ear])
        self.assertEqual(len(report), 2)

    def test_fairing_and_relief(self):
        from .agentic.auricle import fair, cartilage
        from .reconstruction.ear_mesh import oriented_area_ratio
        p, t, ear = head(10)
        q = fair(p, t, ear)
        np.testing.assert_array_equal(q[t[~ear[t].all(1)]], p[t[~ear[t].all(1)]])
        self.assertGreater(oriented_area_ratio(p, q, t[ear[t].all(1)]).min(), 0)
        grid = np.mgrid[0:1:101j, 0:1:101j].reshape(2,-1).T
        local = np.column_stack((grid, np.zeros(len(grid))))
        height = cartilage(local).reshape(101,101)
        self.assertGreater(height[37,64], 2)
        self.assertLess(height[55,43], -1)
        # Both global translation and ear size cancel in the local coordinates.
        np.testing.assert_allclose(cartilage(local*2+3), height.ravel(), atol=1e-10)
