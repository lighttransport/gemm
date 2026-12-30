"""Medial lid attachments and optional lash stroke guidance."""
import unittest

import numpy as np

from server.vhuman.agentic.eye_region import lash_segments, upper_lash_guides
from server.vhuman.hair import lash, strands
from server.vhuman.reconstruction.offline_assets import attachment_frames, corner_fold, punctum_margin
from server.vhuman.test_hair_strands import eyes


def pose(full, binding):
    points = full[binding['ids']]
    roots = (points*binding['weights'][..., None]).sum(1)
    return roots+np.einsum('vij,vj->vi', attachment_frames(points[:, :3]), binding['offsets'])


class MedialCorner(unittest.TestCase):
    def test_fold_weights_and_blink(self):
        ids = np.arange(9).reshape(3, 3)
        full = np.tile(np.eye(3)*.001, (3, 1))
        unit = np.array([[-1., 0., 0.], [0., -1., 0.], [0., 1., 0.], [.6, 0., .8]])
        v, b = corner_fold(unit, np.full(3, .001), np.zeros(3), np.eye(3),
                           ids, np.full((3, 3), 1/3), full)
        # The ridge rises above the flattened base. The recessed edge loses its coat.
        self.assertGreater(v[3, 2], .0006)
        self.assertLess(v[:3, 2].max(), -.0004)
        self.assertLess(v[0, 0], -.0012)
        np.testing.assert_array_equal(b['crest'][:3], 0.)
        self.assertGreater(b['crest'][3], .95)
        np.testing.assert_allclose(b['weights'].sum(1), 1.)
        np.testing.assert_allclose(pose(full, b), v, atol=1e-12)
        full[6:, 1] -= .003
        moved = pose(full, b)-v
        np.testing.assert_allclose(moved[:2], 0., atol=1e-12)
        self.assertLess(moved[2, 1], -.0003)

    def test_recessed_opening_and_attachment(self):
        path = np.zeros((25, 3))
        path[:, 0] = np.linspace(0, .02, 25)
        ids = np.arange(75).reshape(-1, 3)
        full = (path[:, None]+.001*np.eye(3)).reshape(-1, 3)
        v, t, b = punctum_margin(path, ids, np.full(ids.shape, 1/3), full, np.full(25, .0003))
        np.testing.assert_allclose(pose(full, b), v, atol=1e-12)
        a, c, d = v[t].transpose(1, 0, 2)
        self.assertGreater(np.linalg.norm(np.cross(c-a, d-a), axis=1).min(), 1e-12)
        r = np.linalg.norm(v[:, 1:], axis=1)
        self.assertAlmostEqual(v[r.argmin(), 0], .0174)
        self.assertLess(r.min(), .00024)
        self.assertGreater(r.max(), .00034)


class StrokeGuidance(unittest.TestCase):
    def test_mirrored_observation_and_rejection(self):
        y, x = np.indices((160, 240))+.5
        ring = np.column_stack([np.linspace(220, 20, 9), np.full(9, 100)])
        im = np.float32(.6-.5*np.exp(-((x-120-.32*(100-y))/1.6)**2))
        for gray, path in ((im, ring), (im[:, ::-1], ring[::-1])):
            root, = lash_segments(gray, path, True)[2]['roots']
            self.assertAlmostEqual(root['at'], .5, delta=.005)
            self.assertAlmostEqual(root['angle'], 18., delta=2.)
        self.assertFalse(any(lash_segments(im, ring, True, reject=np.ones_like(im))))
        self.assertFalse(any(lash_segments(np.float32(y > 80), ring, True)))

    def test_interrupted_upper_lash(self):
        y, x = np.indices((160, 240))+.5
        ring = np.column_stack([np.linspace(220, 20, 9), np.full(9, 100)])
        contrast = .16*(.7+.3*np.cos((100-y)*np.pi/3))
        im = np.float32(.6-contrast*np.exp(-((x-120-.28*(100-y))/1.6)**2))
        for gray, path in ((im, ring), (im[:, ::-1], ring[::-1])):
            root, = lash_segments(gray, path, True)[2]['roots']
            self.assertAlmostEqual(root['at'], .5, delta=.006)
            self.assertAlmostEqual(root['angle'], 16., delta=5.)
            self.assertLessEqual(root['confidence'], .45)
        self.assertFalse(any(lash_segments(im, ring, True, reject=np.ones_like(im))))

    def test_upper_guide_requires_both_flanks_and_support_near_lid(self):
        y, x = np.indices((20, 24))
        for dark in (x > 10, y < 4, (x == 10) & (y > 6), (x == 10) & (y < 4)):
            self.assertFalse(upper_lash_guides(np.float32(~dark), 0, 1.))

    def test_local_concentration_and_blink(self):
        seg = [None, None, dict(angle=0., roots=[dict(at=.5, angle=16., confidence=.9)]), None, None]
        s = np.linspace(.08, .995, 1000)
        guided, lean = lash.guide_roots(s, seg)
        self.assertTrue(np.all(np.diff(guided) > 0))
        self.assertGreater(np.sum(abs(guided-.5) < .01), np.sum(abs(s-.5) < .01))
        np.testing.assert_array_equal(guided[s > .65], s[s > .65])
        self.assertGreater(lean.max(), 8.)
        v, t = eyes()
        evidence = {'left': {'upper': seg}}
        hair = lash.lashes(v, t, evidence=evidence)
        np.testing.assert_array_equal(hair.local, lash.lashes(v, t, evidence=evidence).local)
        moving = v.copy()
        moving[lash.openings(v, t)[1, 'upper'], 1] -= .003
        before = strands.pose(hair, v)
        after = lash.pose(hair, moving, v, t)
        self.assertTrue(np.isfinite(after).all())
        self.assertLess(np.min(after[:, 0, 1]-before[:, 0, 1]), -.002)
