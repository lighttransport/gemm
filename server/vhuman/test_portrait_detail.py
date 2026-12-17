import unittest
from unittest.mock import Mock

import numpy as np

from .agentic.portrait_detail import grooves, lid_curves, refracted_plate
from .agentic.vram import guarded_worker
from .eye.extract import Plate, Circle


class PortraitTests(unittest.TestCase):
    def test_refraction(self):
        radial = np.linspace(0, 1, 64)[:, None, None]
        p = Plate(None, None, Circle(0, 0, 20), Circle(0, 0, 6), {}, {},
                  radial, np.ones((64, 1), bool))
        corrected = refracted_plate(p)
        self.assertTrue(np.all(np.diff(corrected.strip.ravel()) > 0))
        np.testing.assert_allclose(corrected.strip[[0, -1]], radial[[0, -1]])
        self.assertGreater(np.max(abs(corrected.strip-radial)), .01)

    def test_lids(self):
        y, x = np.indices((64, 64))
        mask = (x-32)**2 + 6*(y-32)**2 < 600
        self.assertIsNone(lid_curves(~np.ones_like(mask)))
        curves = np.array(lid_curves(mask))
        self.assertTrue(np.all(curves[:, 1] < curves[:, 2]))
        self.assertAlmostEqual(curves[16, 1], 23, delta=1)

    def test_grooves(self):
        rgb = np.full((48, 48, 3), .5)
        weight = np.ones((48, 48))
        rgb[:, 24] = .2
        self.assertGreater(grooves(rgb, weight)[0][:, 24].mean(), .5)
        self.assertFalse(grooves(rgb, weight*0)[0].any())
        rgb[:, 24] = [.5, .1, .5]
        self.assertFalse(grooves(rgb, weight)[0][:, 24].any())

    def test_vram(self):
        proc = Mock()
        proc.poll.return_value = None
        launch = Mock(return_value=proc)
        for reading in (None, 7.3):
            self.assertFalse(guarded_worker([], sampler=lambda: reading, launch=launch)['accepted'])
        launch.assert_not_called()
        result = guarded_worker([], sampler=iter([1., 7.5]).__next__, launch=launch)
        proc.terminate.assert_called_once()
        self.assertFalse(result['accepted'])
        self.assertEqual(result['peak_vram_gb'], 7.5)

    def test_placement(self):
        from .agentic.portrait_detail import fit_depth
        target = np.indices((16, 16))[0] < 6
        skin = np.where(target, np.inf, .502)
        shell = np.full_like(skin, .5)
        result = fit_depth(skin, shell, target)
        self.assertEqual(result['after'], 1.)
        self.assertEqual(result['recession_mm'], 2.)
        self.assertEqual(fit_depth(skin, shell, target & False)['recession_mm'], 0.)

    def test_strict_mask(self):
        from pathlib import Path
        import tempfile
        from PIL import Image
        from .reconstruction.occlusion import parsing_masks
        labels = np.ones((24, 24), int)
        labels[:, :4] = 0
        labels[:, 4:7] = 7
        parser = Mock()
        parser.predict.return_value = labels, np.ones_like(labels)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'photo.png'
            Image.new('RGB', (24, 24)).save(path)
            for strict in (True, False):
                view = dict(image_path=path)
                parsing_masks(view, Path(tmp)/'mask', parser, strict_skin=strict)
                with Image.open(view['exclusion_mask_path']) as mask:
                    self.assertEqual(bool(mask.getpixel((2, 10))), strict)
                    self.assertFalse(mask.getpixel((4, 10)))

    def test_ear_occlusion_cache(self):
        from .test_agentic_ear import head
        from .agentic.stages import ear_shape as es
        points, tri, ears = head(10)
        objective = es.EarObjective(points, tri, ears, 1, [], res=80)
        params = {name: default for name, _, _, default in es.PARAMS}
        for shift in (-2., 0., 2.):
            params['shift_n'] = shift
            deformed = es.deform(points, objective.setup, params)
            for view in ('right', 'front'):
                expected = es.ear_silhouette(deformed, tri, objective.ear_tri, objective.frame,
                                             objective.cams[view], 80)
                np.testing.assert_array_equal(objective.silhouette(deformed, view), expected)

    def test_portrait_alignment(self):
        import json
        from pathlib import Path
        import tempfile
        from PIL import Image
        from .agentic.render_detail import compare_eyes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'eyes').mkdir()
            (root/'assets/candidate').mkdir(parents=True)
            image = np.random.default_rng(0).integers(0, 256, (80, 80, 3), dtype=np.uint8)
            Image.fromarray(image[:, 10:70]).save(root/'assets/candidate/portrait.png')
            Image.fromarray(image).save(root/'render.png')
            doc = dict(left=dict(box=[4, 10, 20]), right={})
            (root/'eyes/report.json').write_text(json.dumps(doc))
            scores = compare_eyes(root, root, root/'render.png')
            self.assertEqual(scores['left']['mae_rgb8'], 0)
            self.assertEqual(scores['left']['edge_mae'], 0)
