import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from server.vhuman.agentic import eye_bench, pupil
from server.vhuman.eye import params as P
from server.vhuman.test_eye_bench import almond


def eye(ratio, iris=.35, radius=17., shift=(.04, -.03), highlight=True):
    """uint8 photo of one eye, drawn 8 times larger and averaged, and its lid points."""
    z = 8; y, x = (np.mgrid[:80*z, :120*z]+.5)/z; r = np.hypot(x-60, y-40); im = np.full(r.shape, .75); im[r < radius] = iris; im[np.hypot(x-60-shift[0]*radius, y-40-shift[1]*radius) < ratio*radius] = .04
    if highlight:
        im[np.hypot(x-60-.3*radius, y-40+.3*radius) < 2] = 1.
    im = cv2.resize(im, (120, 80), interpolation=cv2.INTER_AREA); return np.uint8(np.repeat(im[..., None], 3, -1)*255+.5), almond(60, 40, 76, 30)


class PupilTest(unittest.TestCase):
    def test_size_is_found(self):
        """Small to wide pupils, light to dark irises, a highlight on the edge, 17 px and 10 px irises."""
        for ratio in (.25, .35, .5, .62):
            for iris, radius in ((.5, 17.), (.2, 17.), (.4, 10.)):
                photo, ring = eye(ratio, iris, radius); self.assertAlmostEqual(pupil.measure(photo, ring, (60, 40, radius))['ratio'], ratio, delta=.05, msg=str((ratio, iris, radius)))

    def test_no_pupil_seen(self):
        """An iris as dark as its pupil gives the usual size."""
        photo, ring = eye(.5, .05, highlight=False); self.assertEqual(pupil.combine([pupil.measure(photo, ring, (60, 40, 17.))]), pupil.USUAL)

    def test_eyes_together(self):
        """Two eyes that agree win; one of them alone cannot go far from the usual size."""
        v = lambda ratio, step=.2: dict(ratio=ratio, step=step)
        self.assertEqual(pupil.combine([v(.5), v(.54)]), .5); self.assertEqual(pupil.combine([v(.7), v(.21)]), pupil.USUAL); self.assertAlmostEqual(pupil.combine([v(.2), None]), (.2+pupil.USUAL)/2); self.assertEqual(pupil.combine([v(.7, .02), None]), pupil.USUAL)

    def test_apply_writes_the_overrides(self):
        photo, ring = eye(.5)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(eye_bench, 'rings_of', return_value=dict(left=ring, right=ring)):
            f = Path(d)/'eyes.json'; f.write_text(json.dumps(dict(eye_param_overrides=dict(iris=dict(rotation=.1))))); base = P.validate({}); got = pupil.apply(d, photo, [dict(side=s, center=[60, 40], radius=17.) for s in ('left', 'right')], base); o = json.loads(f.read_text())['eye_param_overrides']
            self.assertEqual(o['iris'], dict(rotation=.1)); base['pupil'].update(o['pupil']); self.assertAlmostEqual(P.pupil_ratio(P.validate(base)), got['ratio']/pupil.MAGNIFIED, places=6); self.assertAlmostEqual(got['ratio'], .5, delta=.05)


if __name__ == '__main__':
    unittest.main()
