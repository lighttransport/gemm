"""Geometry and lid binding of the layered portrait tear film."""
import unittest

import numpy as np

from server.vhuman.reconstruction.offline_assets import attachment_frames, bound_meniscus, lid_spline


class Meniscus(unittest.TestCase):
    @staticmethod
    def strip(upper, reverse):
        x = np.linspace(-.013, .013, 9)
        y = (.004 if upper else -.004)*(1-(x/.013)**2)
        centers = np.column_stack([x, y, np.full_like(x, .01)])
        triangles = centers[:, None]+np.eye(3)*.001
        ids = np.arange(27).reshape(-1, 3)
        full = triangles.reshape(-1, 3)
        if reverse:
            ids = ids[::-1]
        return full, bound_meniscus(ids, np.full(ids.shape, 1/3), full, .00012, upper=upper)

    def test_closed_outward_tapered(self):
        for reverse in (False, True):
            for upper in (False, True):
                _, (v, t, binding) = self.strip(upper, reverse)
                edges = np.concatenate([t[:, [i, (i+1)%3]] for i in range(3)])
                self.assertEqual(len(set(map(tuple, edges))), len(edges))
                self.assertEqual(set(map(tuple, edges)), set(map(tuple, edges[:, ::-1])))
                a, b, c = v[t].transpose(1, 0, 2)
                self.assertGreater(np.sum(a*np.cross(b, c)), 0.)
                self.assertGreater(np.linalg.norm(np.cross(b-a, c-a), axis=1).min(), 1e-12)
                rings = v.reshape(-1, 8, 3)
                self.assertEqual(len(rings), 33)
                self.assertLess(np.ptp(rings[0], axis=0).max(), np.ptp(rings[16], axis=0).max()/3)
                self.assertGreaterEqual(binding['weights'].min(), 0.)
                np.testing.assert_allclose(binding['weights'].sum(1), 1.)

    def test_follows_closing_lid(self):
        full, (v, _, binding) = self.strip(True, False)
        def pose(points):
            tri = points[binding['ids']]
            root = (tri*binding['weights'][..., None]).sum(1)
            offset = np.einsum('vij,vj->vi', attachment_frames(tri[:, :3]), binding['offsets'])
            return root+offset
        np.testing.assert_allclose(pose(full), v, atol=1e-10)
        moved = full.copy()
        moved[:, 1] -= .004*np.repeat(np.sin(np.linspace(0, np.pi, 9)), 3)
        dy = (pose(moved)-v).reshape(-1, 8, 3)[:, :, 1]
        np.testing.assert_allclose(dy[[0, -1]], 0., atol=1e-10)
        self.assertTrue(np.all(dy[16] < -.0038))

    def test_lid_spline_tracks_corners_and_reverses(self):
        full, _ = self.strip(False, False)
        ids = np.arange(27).reshape(-1, 3)
        weights = np.full(ids.shape, 1/3)
        arc, indices, bary = lid_spline(ids, weights, full)
        reverse = lid_spline(ids[::-1], weights[::-1], full)[0]
        np.testing.assert_allclose(arc, reverse[::-1], atol=1e-12)
        np.testing.assert_allclose(arc[[0, -1]], full[ids[[0, -1]]].mean(1))
        np.testing.assert_allclose((full[indices]*bary[..., None]).sum(1), arc)
        self.assertTrue(np.all(np.diff(arc[:, 0]) > 0))
