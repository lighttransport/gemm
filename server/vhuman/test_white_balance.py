import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from server.vhuman.agentic import white_balance as W


def srgb(c):
    return np.where(c <= .0031308, c*12.92, 1.055*np.power(np.maximum(c, 0), 1/2.4)-.055)


class WhiteBalanceTest(unittest.TestCase):
    def make(self, d, rgb_linear):
        rng = np.random.default_rng(0)
        img = rgb_linear[None, None]*np.exp(rng.normal(0, .05, (64, 64, 1)))
        Image.fromarray(np.rint(srgb(img)*255).astype(np.uint8)).save(Path(d)/'skin_basecolor.png')
        Image.fromarray(np.full((64, 64), 255, np.uint8)).save(Path(d)/'skin_coverage.png')

    def test_green_cast_removed_luminance_and_red_blue_kept(self):
        skin = np.array([.45, .22, .13])
        cast = skin*np.exp(.5*W.GREEN_AXIS)                  # strong green cast
        with tempfile.TemporaryDirectory() as d:
            self.make(d, cast)
            r = W.estimate(d)
        g = np.array(r['gain'])
        self.assertTrue(r['outside_population'])
        self.assertLess(g[1], 1); self.assertGreater(g[0], 1)
        self.assertAlmostEqual(g[0], g[2], places=9)          # red-blue balance untouched
        Y = np.array([.2126, .7152, .0722])
        self.assertAlmostEqual(float((cast*g)@Y), float(cast@Y), delta=.01*float(cast@Y))
        self.assertAlmostEqual(float(W.log_chroma((cast*g)[None])@W.GREEN_AXIS), W.MH_TARGET['median'], delta=.03)

    def test_neutral_subject_barely_changes(self):
        c = np.exp(np.array([.8, -.1, -.7]))
        c = c*np.exp((W.MH_TARGET['median']-float(W.log_chroma(c[None])@W.GREEN_AXIS))*W.GREEN_AXIS)
        with tempfile.TemporaryDirectory() as d:
            self.make(d, c/c.max()*.5)
            g = np.array(W.estimate(d)['gain'])
        self.assertTrue(np.allclose(g, 1, atol=.03))


class RequestTest(unittest.TestCase):
    def test_flag_choices(self):
        import contextlib, io
        from server.vhuman.agentic import reconstruct
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                reconstruct.main(['--front', 'x.png', '--out', d, '--white-balance', 'grey-world'])


if __name__ == '__main__':
    unittest.main()
