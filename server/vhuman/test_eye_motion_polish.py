from pathlib import Path
import tempfile
import unittest

import cv2

import numpy as np

from .agentic.eye_temporal import process, stabilize
from .reconstruction.eye_clearance import sample, tube
from .reconstruction.eye_motion_polish import refine


class EyeMotionTests(unittest.TestCase):
    def test_response(self):
        for fps in (24, 60):
            t = np.arange(4*fps)/fps
            channels = dict.fromkeys(('blink', 'left_blink', 'right_blink', 'pupil'), t*0)
            channels['blink'] = ((t > 1.4) & (t < 1.5)).astype(float)
            baseline = refine(channels, t*0, fps)
            data = refine(channels, -.09*(t >= 2), fps)
            difference = data['pupil']-baseline['pupil']
            self.assertTrue((difference[t < 2.15] == 0).all())
            self.assertLess(difference[fps*3], -.045)
            self.assertEqual(difference[-1], 0.)
            np.testing.assert_array_equal(channels['blink'][t < 3], data['blink'][t < 3])
            for side in ('left', 'right'):
                closure = data['blink']+data[side+'_blink']
                self.assertTrue(.25 < closure[t > 3].max() < .33)
                self.assertTrue((data[side+'_film_refresh'] >= closure).all())
                self.assertGreater(data[side+'_film_refresh'][-1], closure[-1])

    def test_motion_gates(self):
        frame = np.full((24, 32, 3), 108, np.uint8)
        frame[8, 8] = 245
        other = np.full_like(frame, 100)
        other[12:, :10] = 30
        confidence = np.ones(frame.shape[:2])
        confidence[:, 24:] = 0
        uv = np.indices(frame.shape[:2], dtype=np.float32)[::-1].transpose(1, 2, 0)
        result = stabilize(frame, [(other, (uv, confidence))]*2)
        self.assertLess(result[15, 15, 0], 108)
        for region in (np.s_[7:10, 7:10], np.s_[12:, :10], np.s_[:, 24:]):
            np.testing.assert_array_equal(result[region], frame[region])

    def test_cut_isolation(self):
        with tempfile.TemporaryDirectory(dir='.') as name:
            folder = Path(name)
            (folder/'raw').mkdir()
            for i, value in enumerate([96, 96, 106, 106], 1):
                frame = np.full((64, 80, 3), value, np.uint8)
                cv2.imwrite(str(folder/'raw'/f'{i:04d}.png'), frame)
            report = process(folder, cuts=(3,), count=4)
            self.assertEqual(len(report), 2)
            for path in (folder/'raw').glob('*.png'):
                np.testing.assert_array_equal(cv2.imread(str(path)),
                                              cv2.imread(str(folder/'render'/path.name)))

    def test_tube_width(self):
        xyz = np.arange(30).reshape(10, 3)
        points, widths = tube(xyz, np.arange(10, 0, -1))
        self.assertEqual(len(points), 37)
        np.testing.assert_allclose(points[:, 0]/3+widths, 10)

    def test_height_texels(self):
        class Image:
            size = (2, 2)

            def foreach_get(self, data):
                data[:] = np.repeat([-1., 0., 1., 2.], 4)

        image = Image()
        image.pixels = image
        uv = np.array([[.25, .25], [.75, .75], [.5, .5], [1.25, .25]])
        np.testing.assert_allclose(sample(image, uv), [-1., 2., .5, -1.])
