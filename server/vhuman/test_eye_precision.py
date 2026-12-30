import unittest

import numpy as np

from .agentic.eye_precision import decompose, recover
from .agentic.eye_cpu import direction
from .reconstruction.eye_clearance import Sweep
from .reconstruction.eye_delivery_finish import key_direction
from .reconstruction.eye_dynamics import gestures, relax, row_contact
from .reconstruction.eye_layers import glint, sag, vascular
from .reconstruction.eye_fibers import regional


class Evidence(unittest.TestCase):
    def test_mask(self):
        image = np.full((80, 80), .28)
        mask = np.zeros_like(image, bool)
        self.assertIsNone(recover(image, mask, (40, 40, 22)))
        for a in decompose(image, mask, (40, 40, 22)):
            self.assertFalse(a.any())
        diff, confidence = decompose(image, ~mask, (40, 40, 22))
        self.assertTrue(confidence.any())
        self.assertLess(abs(diff).max(), 1e-5)

    def test_glint(self):
        image = np.zeros((51, 51, 3))
        self.assertIsNone(glint(image, (25.5, 25.5, 19)))
        image[25, 25] = 1.
        np.testing.assert_allclose(glint(image, (25.5, 25.5, 19)), [0, 0, 1])

    def test_light(self):
        n = np.random.default_rng(48).normal(size=(300, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        y = .4+n@[.1, .05, .2]
        y[::12] = 1.
        fit, err = direction(n, y)
        np.testing.assert_allclose(fit, [.4, .1, .05, .2], atol=.001)
        self.assertLess(err, .001)
        self.assertIsNone(key_direction(dict(key=[0, 0, 0]), {}))

    def test_tissue(self):
        np.testing.assert_allclose(sag(np.array([0., 5.8, 7.])), 0.)
        self.assertLess(sag(4.), 0.)
        data = np.zeros((128, 512, 4), 'f')
        out = vascular(data, 52)
        self.assertGreater(out.max(), 0)
        np.testing.assert_array_equal(out, vascular(data, 52))
        np.testing.assert_array_equal(data[..., 1], out[..., 1])

    def test_relief(self):
        p = np.array([[0., .03, -.02], [.06, .03, -.02], [0., .03, -.12]])
        camera = dict(origin=[0, 0, 1], rotation=np.eye(3), focal=30., cx=16., cy=16.)
        a = regional(p, np.zeros((32, 32, 3)), camera)
        self.assertGreater(a[0, 0], a[1, 0])
        self.assertEqual(a[2, 0], 1)


class Dynamics(unittest.TestCase):
    def test_motion(self):
        for t in np.arange(0, 9, 1/24):
            pos, row = gestures(t)
            self.assertLess(np.linalg.norm(pos), .08)
            self.assertTrue(0 <= row['blink']+row['right_blink'] <= 1)
        np.testing.assert_allclose(gestures(9)[0], 0)
        self.assertLess(relax(1., 0., .1), 1.)
        self.assertGreater(relax(1., 0., .1), 1-relax(0., 1., .1))

    def test_lash(self):
        points = np.zeros((2, 10, 3))
        d = row_contact(points, np.array([True, False]), np.full((2, 10), .00004))
        self.assertFalse(d[:, :2].any())
        self.assertGreater(d[0, -1, 1], 0)
        np.testing.assert_allclose(d[0], -d[1])

    def test_triangle_interior(self):
        shell = Sweep(np.array([0., np.pi]), np.ones(2))
        tri = np.array([[[-2., -2., .95], [2., -2., .95], [0., 2., .95]]])
        self.assertGreater(shell.triangles(tri, tri, 7), 0)
        tri[..., 2] = 1.1
        self.assertEqual(shell.triangles(tri, tri), 0)
        other = tri.copy()
        other[..., 2] *= -1
        self.assertGreater(shell.triangles(tri, other, 7), 0)


class SoftDetail(unittest.TestCase):
    def test_lower_rows(self):
        from .reconstruction.eye_soft_detail import lower_fan
        p = np.zeros((12, 10, 3))
        p[:, :, 0] = np.linspace(-.02, .02, len(p))[:, None]
        p[::2, :, 1] = .007
        p[:, :, 2] = np.linspace(.01, .014, 10)
        q = lower_fan(p, 16)
        np.testing.assert_array_equal(p[::2], q[::2])
        np.testing.assert_array_equal(p[:, :2], q[:, :2])
        self.assertGreater(np.max(abs(q-p)), .0001)
        np.testing.assert_allclose(np.linalg.norm(np.diff(q, axis=1), axis=2),
                                   np.linalg.norm(np.diff(p, axis=1), axis=2))

    def test_vessels(self):
        from .reconstruction.eye_soft_detail import soften
        p = np.full((20, 60, 4), .7, 'f')
        p[:, 0, 1:3] = .2
        q = soften(p, True)
        self.assertGreater(q[0, 0, 1], .2)
        self.assertLess(q[0, -1, 1], .7)
        np.testing.assert_allclose(p[:, 15:-15], q[:, 15:-15], atol=1e-6)
        np.testing.assert_array_equal(p[..., 3], q[..., 3])

    def test_profile(self):
        from .agentic.eye_cohort_motion import fit_profile, head_basis
        from .eye2.geometry import Dims
        profile = Dims(.0146, .006, .0085, .0035, .0025)
        r, new = fit_profile(profile, .016, 13.)
        self.assertAlmostEqual(r, .013)
        for k in ('L', 'Rc', 'depth', 'pupil'):
            self.assertAlmostEqual(getattr(new, k)*r/new.R, getattr(profile, k)*.016/profile.R)
        joints = np.zeros((4, 3))
        with self.assertRaises(ValueError):
            head_basis(joints)
        joints[2] = [.058, .005, .028]
        basis = head_basis(joints)
        np.testing.assert_allclose(basis.T@basis, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(basis), 1.)


class Attachments(unittest.TestCase):
    def test_collar_basis_and_translation(self):
        from .reconstruction.eye_attachment import collars
        paths = np.zeros((3, 10, 3))
        paths[:, 1] = np.eye(3)*.0005
        rings = collars(paths)
        np.testing.assert_allclose(rings[:, :4].mean(1), -.12*paths[:, 1], atol=1e-10)
        np.testing.assert_allclose(rings[:, 4:].mean(1), .48*paths[:, 1], atol=1e-10)
        np.testing.assert_allclose(collars(paths+.04), rings+.04)
        np.testing.assert_allclose(np.linalg.norm(rings[:, 4:]-rings[:, 4:].mean(1, keepdims=True),
                                                 axis=2), .000044)

    def test_crease_support(self):
        from .reconstruction.eye_attachment import crease
        upper = np.array([[16, 6], [32, 9], [48, 6]])
        data = crease(upper, np.array([[32., 9., 0.]]), width=1024)
        self.assertFalse(data[:, :512, :3].any())
        self.assertGreater(data[..., 0].max(), .9)
        self.assertGreater(data[..., 2].max(), .6)
        self.assertFalse(data[:100, :, :3].any())
        self.assertTrue(np.isfinite(data).all())


class Microfinish(unittest.TestCase):
    def test_grain_support(self):
        from .reconstruction.eye_microfinish import lid_grain
        rims = [(np.array([[15., 5.], [30., 10.], [45., 5.]]), 1)]
        field = lid_grain(rims, 512)
        np.testing.assert_array_equal(field, lid_grain(rims, 512))
        np.testing.assert_array_equal(field[:, :256, 0], .5)
        np.testing.assert_array_equal(field[:128, :, 0], .5)
        self.assertGreater(field[..., 0].std(), .001)
        self.assertTrue(np.isfinite(field).all())

    def test_tear_attachment(self):
        from .reconstruction.eye_microfinish import meniscus
        p = np.random.default_rng(184).normal(size=(33, 8, 3))
        for upper in (True, False):
            q = meniscus(p, upper).reshape(p.shape)
            np.testing.assert_allclose(q[[0, -1]], p[[0, -1]])
            np.testing.assert_allclose(q.mean(1), p.mean(1), atol=1e-10)
            self.assertGreater(np.linalg.norm(q-q.mean(1, keepdims=True)),
                               np.linalg.norm(p-p.mean(1, keepdims=True)))

    def test_coverage_centers(self):
        from .reconstruction.eye_microfinish import density_delta
        base = np.random.default_rng(18).normal(size=(3, 6, 4, 3))
        center = base.mean(2, keepdims=True)
        full = center+2*(base-center)
        delta = density_delta(base, full, np.array([0., .5, 1.]), True)
        np.testing.assert_allclose((base+delta).mean(2, keepdims=True), center, atol=1e-12)
        ratio = np.linalg.norm(delta.reshape(3, -1), axis=1)/np.linalg.norm((full-base).reshape(3, -1), axis=1)
        self.assertTrue((np.diff(ratio) > 0).all())
        self.assertLess(ratio.max(), 1.)


class ShaftFit(unittest.TestCase):
    def test_separation_preserves_roots(self):
        from .agentic.eye_separate import solve
        p = np.zeros((2, 10, 3))
        p[:, :, 2] = np.arange(10)*.0004
        upper = np.array([True,False])
        r = np.full((2,10,1), .000032)
        delta = solve(p,r,upper)
        np.testing.assert_array_equal(delta[:, :2], 0.)
        self.assertGreater(delta[0, -1, 1], 0.)
        np.testing.assert_array_equal(solve(p+delta, r, upper), 0.)

    def test_partial_rejects_blank(self):
        from .agentic.eye_precision import recover_partial
        self.assertIsNone(recover_partial(np.ones((40,40)), np.ones((40,40),bool), (20,20,12)))
