import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from server.vhuman.agentic import white_colour as wc
from server.vhuman.eye import params as schema


class WhiteColourTest(unittest.TestCase):
    def test_baked_white_has_the_wanted_colour(self):
        """Whatever tint and veins the eye had before; other settings stay."""
        params = schema.validate({})
        for tint, veins in (([1., 1., 1.], .2), ([.8, .7, .6], .6)):
            with tempfile.TemporaryDirectory() as d:
                (Path(d)/'eyes.json').write_text(json.dumps(dict(eye_param_overrides=dict(sclera=dict(use_custom_tint=True, tint=tint, vascularity_intensity=veins), iris=dict(global_saturation=.5)))))
                wc.apply(d, params); kept = json.loads((Path(d)/'eyes.json').read_text())['eye_param_overrides']
            self.assertEqual(kept['iris'], dict(global_saturation=.5)); self.assertEqual(kept['sclera']['vascularity_intensity'], veins)
            new = json.loads(json.dumps(params)); new['sclera'].update(kept['sclera']); np.testing.assert_allclose(wc.visible(new), wc.USUAL, rtol=.05)

    def test_white_is_less_red_than_skin(self):
        self.assertLess(wc.USUAL[0]/wc.USUAL[1], 1.3); self.assertGreater(wc.USUAL.min(), .3)


if __name__ == '__main__':
    unittest.main()
