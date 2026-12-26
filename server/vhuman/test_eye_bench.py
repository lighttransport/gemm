import unittest

import numpy as np

from server.vhuman.agentic import eye_bench as eb

CAMERA = dict(origin=[0, 0, 0], rotation=np.eye(3).tolist(), focal=3000., cx=512., cy=512.)


def almond(x, y, w, h):
    a = np.r_[np.linspace(np.pi, 0, 9), -np.linspace(0, np.pi, 9)[1:-1]]
    return np.stack([x+w/2*np.cos(a), y-h/2*np.sin(a)], -1)


class EyeBenchTest(unittest.TestCase):
    def test_closeup_keeps_every_ray(self):
        """There and back again gives the same pixel; the eyes fill the picture and up stays up."""
        eyes = np.array([[400., 380.], [600., 390.]]); close = eb.closeup(CAMERA, eyes, margin=2.); there = eb.move(eyes, CAMERA, close)
        np.testing.assert_allclose(eb.move(there, close, CAMERA), eyes, atol=1e-6); np.testing.assert_allclose(there.mean(0), 512, atol=2); self.assertAlmostEqual(np.ptp(there[:, 0]), 512, delta=4)
        self.assertLess(eb.move([[500., 380.]], CAMERA, close)[0, 1], eb.move([[500., 390.]], CAMERA, close)[0, 1])
        r = np.array(close['rotation']); np.testing.assert_allclose(r@r.T, np.eye(3), atol=1e-9); self.assertGreater(np.linalg.det(r), 0)

    def test_view_shows_the_right_place(self):
        """A dot in the photo lands where move() says, also from a photo at twice the size."""
        close = eb.closeup(CAMERA, [[400., 380.], [600., 390.]])
        for k in (1, 2):
            photo = np.zeros((1024*k, 1024*k), np.float32); photo[380*k-2*k:380*k+2*k, 450*k-2*k:450*k+2*k] = 1
            v = eb.view(photo, CAMERA, close); y, x = np.mgrid[:1024, :1024]+.5; np.testing.assert_allclose([(v*x).sum()/v.sum(), (v*y).sum()/v.sum()], eb.move([450., 380.], CAMERA, close), atol=.3)

    def test_scores_of_a_known_mistake(self):
        """An opening 20 px too low at its upper lid and an iris 10 px off, with another colour, are reported as such."""
        ring = almond(512, 512, 400, 160); lower = almond(512, 512, 400, 160); lower[:, 1] = np.where(lower[:, 1] < 512, 512+(lower[:, 1]-512)*.75, lower[:, 1]); skin = 1.-eb.fill(lower); y, x = np.mgrid[:1024, :1024]+.5
        def picture(cx, iris):
            im = np.full((1024, 1024, 3), .5, np.float32); im[np.hypot(x-cx, y-512) < 80] = iris; return im
        r = eb.measure(picture(512, [.05, .03, .02]), picture(522, [.05, .05, .05]), skin, dict(left=ring), dict(left=dict(want=(512, 512, 80), got=(522, 512, 80))))['left']
        self.assertAlmostEqual(r['upper'], -20*.97/4, delta=.6); self.assertAlmostEqual(r['lower'], 0, delta=.3); self.assertAlmostEqual(r['iris_off'], 2.5, places=2); self.assertAlmostEqual(r['iris_size'], 1.)
        self.assertLess(r['overlap'], .92); self.assertGreater(r['iris']['difference'], 4); self.assertLess(r['white']['difference'], .5); np.testing.assert_allclose(r['iris']['photo'], [.05, .03, .02], atol=1e-5)

    def test_true_opening_lands_in_the_closeup(self):
        """A true opening stored at 8 mask pixels per photo pixel covers the same place as its ring, and measure() prefers it."""
        import tempfile
        from pathlib import Path
        rings = dict(left=almond(560, 385, 60, 24), right=almond(440, 385, 60, 24)); close = eb.closeup(CAMERA, np.concatenate(list(rings.values()))); z = {}
        for s, r in rings.items():
            o = r.min(0)-12; z[s] = eb.fill((r-o)*8, 700); z[s+'_origin'] = o
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d)/'t.npz', **z); true = eb.true_openings(Path(d)/'t.npz', CAMERA, close)
        moved = {s: eb.move(r, CAMERA, close) for s, r in rings.items()}
        for s in rings:
            self.assertGreater(eb.compare(eb.fill(moved[s]), true[s], 1.)['overlap'], .98)
        blank = np.zeros((1024, 1024, 3), np.float32); wrong = {s: r+[0, 15] for s, r in moved.items()}; r = eb.measure(blank, blank, 1.-(true['left'] | true['right']), wrong, {}, true); self.assertGreater(min(v['overlap'] for v in r.values()), .97)

    def test_closed_eye(self):
        """A head without an opening scores zero instead of failing."""
        r = eb.compare(eb.fill(almond(512, 512, 400, 160)), eb.opening(np.ones((1024, 1024)), almond(512, 512, 400, 160)), 400.); self.assertEqual(r['overlap'], 0); self.assertNotIn('upper', r)

    def test_photo_camera_is_the_fitted_one(self):
        """The camera that the head fit started from counts only when there is no fitted one."""
        import json, tempfile
        from pathlib import Path
        from server.vhuman.reconstruction.reference import photo_camera
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d/'observations.json').write_text(json.dumps(dict(views=[dict(camera=dict(focal=1.))]))); self.assertEqual(photo_camera(d), dict(focal=1.))
            (d/'manifest.json').write_text(json.dumps(dict(geometry=dict(fitted_cameras=[dict(focal=2.)])))); self.assertEqual(photo_camera(d), dict(focal=2.))


if __name__ == '__main__':
    unittest.main()
