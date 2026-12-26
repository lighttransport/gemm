import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.vhuman.agentic import iris_plate as ip
from server.vhuman.eye.optics import linear_to_srgb

N, PUPIL = 256, .3


def picture(*, lid=False, window=False):
    """Brown iris with fine fibres; a lid over the top; a blue reflection from the left edge that touches the pupil and reaches below it."""
    y, x = np.mgrid[:N, :N]+.5; x, y = x/N*2-1, 1-y/N*2; r, a = np.hypot(x, y), np.arctan2(y, x); im = np.array([.12, .055, .02])*(1+.15*np.sin(40*a))[..., None]*(1.2-.4*r)[..., None]
    if window:
        im[(x < -.1) & (x > -.8) & (np.abs(y+.05) < .4)] = [.12, .2, .28]
    if lid:
        im[y > .45] = [.45, .22, .16]
    im[r < PUPIL] = .001; return np.float32(linear_to_srgb(im)), (r > PUPIL+.03) & (r < .85), (x, y)


class IrisPlateTest(unittest.TestCase):
    def test_foreign_parts_go(self):
        """Lid and reflection are replaced by iris; no texel is far from the true picture any more."""
        true, zone, _ = picture(); masks = np.zeros((N, N, 4), np.float32)
        for kind in (dict(lid=True), dict(window=True), dict(lid=True, window=True)):
            seen = picture(**kind)[0]; got, _, share = ip.clean(seen, masks, pupil=PUPIL); self.assertGreater(np.abs(seen-true)[zone].max(), .25); self.assertLess(np.quantile(np.abs(got-true)[zone], .99), .08, kind); self.assertGreater(share, .1)

    def test_clean_iris_stays(self):
        """Fibres are no foreign parts; the pupil and clean parts keep every value."""
        true, zone, (x, y) = picture(); masks = np.random.default_rng(0).random((N, N, 4)).astype(np.float32); got, layers, share = ip.clean(true, masks, pupil=PUPIL)
        self.assertLess(share, .02); np.testing.assert_allclose(got[zone], true[zone], atol=.01); half = picture(lid=True)[0]; got = ip.clean(half, masks, pupil=PUPIL)[0]; below = zone & (y < -.2); np.testing.assert_allclose(got[below], half[below], atol=1e-6)
        inside = np.hypot(x, y) < PUPIL-.01; np.testing.assert_array_equal(got[inside], half[inside])

    def test_apply_keeps_the_raw_picture(self):
        photo = picture(lid=True)[0]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d/'eyes.json').write_text('{}'); self.assertIsNone(ip.apply(d)); np.savez(d/'iris_plate.npz', photo=photo, masks=np.zeros((N, N, 4), np.float32)); (d/'eyes.json').write_text(json.dumps(dict(plate='iris_plate.npz')))
            share = ip.apply(d); self.assertEqual(json.loads((d/'eyes.json').read_text())['plate_replaced'], share); np.testing.assert_array_equal(np.load(d/'iris_plate_raw.npz')['photo'], photo); self.assertGreater(np.abs(np.load(d/'iris_plate.npz')['photo']-photo).max(), .2)


if __name__ == '__main__':
    unittest.main()
