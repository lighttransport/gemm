"""The rig step must use the eyes the head was fitted to, not a match in a photo's background."""
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from .head import landmarks as L
from .head.camera import PixalCamera
from .rig import features
from .rig.common import Frame


class PhotoEyesTest(unittest.TestCase):
    def setUp(self):
        self.cam = PixalCamera(.35, 1., 0., 0., 800.)
        frame = Frame(np.zeros(3), 2.)
        eyes = [dict(side="right", center=np.array([-.032, 0., 0.])), dict(side="left", center=np.array([.032, 0., 0.]))]
        self.subject = SimpleNamespace(portrait="portrait.png", frame=frame, eyes=eyes)
        self.px = {e["side"]: self.cam.project(frame.to_glb(e["center"][None]))[0] for e in eyes}

    def eyes(self, dx=0.):
        return [SimpleNamespace(side=s, cx=self.px[s][0] + dx, cy=self.px[s][1]) for s in ("right", "left")]

    def pick(self, found):
        with mock.patch.object(L, "find_eyes", side_effect=[found]), \
             mock.patch.object(L, "tracked_eyes", return_value="tracked") as tracker:
            return features._portrait_eyes(self.subject, self.cam), tracker.call_count

    def test_agreeing_eyes_are_kept(self):
        self.assertLess(self.px["right"][0], self.px["left"][0])
        found = self.eyes(2.)
        self.assertEqual(self.pick(found), (found, 0))

    def test_background_match_or_error_uses_tracker(self):
        ipd = self.px["left"][0] - self.px["right"][0]
        self.assertEqual(self.pick(self.eyes(.6 * ipd)), ("tracked", 1))
        self.assertEqual(self.pick(L.LandmarkError("none")), ("tracked", 1))


if __name__ == "__main__":
    unittest.main()
