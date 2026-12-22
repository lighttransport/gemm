"""Estimator hook of the bake: view swap, weight lookup. No GPU: the estimator call is replaced."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from server.vhuman.reconstruction import learned_colour


class LearnedColourTest(unittest.TestCase):
    def test_view_gets_the_estimate_and_keeps_its_masks(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); photo = np.full((32, 32, 4), 255, np.uint8); photo[:8, :, 3] = 0; Image.fromarray(photo).save(t/'photo.png')
            def fake(image, out, weights, **kw):
                out = Path(out); out.mkdir(parents=True)
                colour = np.zeros((32, 32, 3), np.uint8); colour[:] = (150, 100, 80); normal = np.zeros((32, 32, 3), np.uint8); normal[:] = (128, 128, 255)
                files = {}
                for k, a in dict(albedo=colour, normal=normal, masks=np.zeros((32, 32, 3), np.uint8)).items():
                    files[k] = out/f'photo_{k}.png'; Image.fromarray(a).save(files[k])
                return files
            view = dict(size=[32, 32], image_path=str(t/'photo.png'), exclusion_mask_path='x.png', flat_gain_path='g.npy', relight_path='r.png', flat_max_gain=4.)
            other = dict(size=[32, 32], image_path='side.png')
            with mock.patch.object(learned_colour, 'estimate', fake):
                views, report = learned_colour.learned_views([view, other], t, 'w')
            new = views[0]; im = np.asarray(Image.open(new['image_path']))
            self.assertEqual(im.shape, (32, 32, 4)); np.testing.assert_array_equal(im[20, 20], (150, 100, 80, 255)); self.assertEqual(im[0, 0, 3], 0)
            self.assertEqual(new['exclusion_mask_path'], 'x.png'); self.assertFalse({'flat_gain_path', 'relight_path', 'flat_max_gain'} & set(new))
            n = np.load(new['normals_path'])['normals']; self.assertEqual(n.shape, (32, 32, 3)); self.assertGreater(n[..., 2].min(), .99)
            self.assertIs(views[1], other); self.assertIn('flat_gain_path', view); self.assertEqual(report['status'], 'applied')

    def test_weight_lookup(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); run = t/'run/step_000500'; run.mkdir(parents=True); (run/'lora.safetensors').write_bytes(b'x')
            self.assertIsNone(learned_colour.weights_path('none')); self.assertEqual(learned_colour.weights_path(str(t/'run')), (t/'run').resolve())
            self.assertEqual(learned_colour.weights_path(str(run)), run.resolve())
            with self.assertRaises(ValueError):
                learned_colour.weights_path(str(t/'missing'))
            with mock.patch('server.vhuman.skin_estimator.MODELS', t/'none_installed'):
                self.assertIsNone(learned_colour.weights_path('auto'))


if __name__ == '__main__':
    unittest.main()
