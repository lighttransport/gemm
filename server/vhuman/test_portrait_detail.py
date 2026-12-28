import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from .agentic import portrait_detail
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

    def test_skin_adds_fold_height_only_when_opted_in(self):
        from .reconstruction import skin_detail
        with tempfile.TemporaryDirectory() as d:
            cand, out = Path(d)/'candidate', Path(d)/'skin'
            cand.mkdir(); out.mkdir()
            Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(cand/'skin_basecolor.png')
            Image.fromarray(np.full((16, 16), 255, np.uint8)).save(cand/'skin_confidence.png')
            fold = np.zeros((16, 16), np.float32); fold[4, 4] = -1.2e-3
            np.save(cand/'skin_fold_height.npy', fold)
            masks = np.ones((len(skin_detail.REGIONS), 16, 16), np.float32)
            def fake_build(candidate, out, preset='source'):
                np.savez_compressed(Path(out)/'skin_detail.npz', height_m=np.zeros((16, 16), np.float32),
                                    dynamic_height_m=np.zeros_like(masks), region_masks=masks)
                return dict(provenance={})
            with patch.object(skin_detail, 'build', fake_build), \
                 patch.object(portrait_detail.wrinkle_library, 'augment'):
                with patch.dict(os.environ, {'VHUMAN_FOLD_HEIGHT': '0'}):
                    portrait_detail.skin(cand, out)
                with np.load(out/'skin_detail.npz') as z:
                    np.testing.assert_allclose(z['height_m'], 0.)
                self.assertNotIn('fold_height', json.loads((out/'skin_detail.json').read_text())['provenance'])
                with patch.dict(os.environ, {'VHUMAN_FOLD_HEIGHT': '1'}):
                    portrait_detail.skin(cand, out)
                with np.load(out/'skin_detail.npz') as z:
                    np.testing.assert_allclose(z['height_m'], fold)
                self.assertIn('fold_height', json.loads((out/'skin_detail.json').read_text())['provenance'])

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
        result = fit_depth((skin, shell, target))
        self.assertEqual(result['after'], 1.)
        self.assertEqual(result['recession_mm'], 2.)
        self.assertEqual(fit_depth((skin, shell, target & False))['recession_mm'], 0.)
        self.assertEqual(fit_depth()['recession_mm'], 0.)

    def test_both_eyes_share_one_depth_that_must_pay(self):
        from .agentic.portrait_detail import fit_depth
        rows = np.indices((40, 40))[0]; shell = np.full((40, 40), .5)
        eye = lambda shown, wanted: (np.where(rows < wanted, np.inf, np.where(rows < shown, .502, .4)), shell, rows < wanted)
        self.assertEqual(fit_depth(eye(30, 20), eye(30, 20))['recession_mm'], 2.)
        self.assertEqual(fit_depth(eye(21, 20), eye(21, 20))['recession_mm'], 0.)      # a sliver less is not worth deeper eyes
        self.assertEqual(fit_depth(eye(20, 20), eye(22, 20))['recession_mm'], 0.)      # one eye alone does not push both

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


class SideDetailTests(unittest.TestCase):
    def test_a_bake_with_its_own_detail_stays_unchanged(self):
        """The bake copies pores onto filled skin itself. This older pass on top of it drew streaks on the ears (2026-12-23)."""
        import json
        from pathlib import Path
        import tempfile
        from PIL import Image
        from .agentic.portrait_detail import sides
        from .rig.gnm_model import GNMModel
        d = (model := GNMModel()).data; skin = model.group('skin_exterior'); keep = skin[d['triangles']].all(1); n = 256
        remap = np.cumsum(skin) - 1; tri = remap[d['triangles'][keep]]; rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            c = Path(tmp)/'candidate'; detail = Path(tmp)/'skin'; c.mkdir(); detail.mkdir()
            np.savez(c/'geometry.npz', neutral=d['template_vertex_positions'][skin], triangles=tri, triangle_uvs=d['triangle_uvs'][keep])
            base = np.uint8(np.clip(rng.normal(150, 12, (n, n, 3)), 0, 255)); Image.fromarray(base).save(c/'skin_basecolor.png')
            seen = np.zeros((n, n), np.uint8); seen[:, 80:176] = 255; masks = np.zeros((10, n, n), np.float32); masks[8:, :, 60:196] = 1
            for name in ('coverage', 'confidence'): Image.fromarray(seen).save(c/f'skin_{name}.png')
            np.savez(detail/'skin_detail.npz', region_masks=masks)
            for status, same in (('applied', True), ('skipped', False)):
                (c/'skin_material.json').write_text(json.dumps(dict(completion=dict(fill_detail=dict(status=status)))))
                out = Path(tmp)/status; out.mkdir(); report = sides(c, detail, out)
                self.assertEqual(np.array_equal(np.asarray(Image.open(out/'skin_basecolor.png')), base), same)
                self.assertGreater(report['synthetic_texels'], 500)                         # still marked as not photographed


class FaceFramingTests(unittest.TestCase):
    """A small face in a wide photo gets a second look at the size the parser was trained on."""
    def parser(self):
        from types import SimpleNamespace
        p = SimpleNamespace(seen=[])
        def predict(rgb):                                      # first answer: all background; the closer look: all skin, with the crop's red channel as confidence
            p.seen.append(rgb.shape); first = len(p.seen) == 1
            return np.full(rgb.shape[:2], 0 if first else 1, np.uint8), np.full(rgb.shape[:2], .5) if first else rgb[..., 0]/255.
        p.predict = predict; return p

    def test_the_face_is_parsed_again_where_it_is_and_only_there(self):
        from server.vhuman.face_parsing import parse_face
        rgb = np.zeros((400, 600, 3), np.uint8); rgb[..., 0] = np.arange(600)*255//600; a = {'eye_right': dict(xy=[280, 150]), 'eye_left': dict(xy=[330, 150])}
        p = self.parser(); labels, sure = parse_face(p, rgb, a); self.assertEqual(p.seen, [(400, 600, 3), (200, 200, 3)])
        ys, xs = np.nonzero(labels); top, left = 150+.45*50-100, 305-100
        self.assertLess(abs(ys.min()-top-8), 2); self.assertLess(abs(xs.min()-left-8), 2); self.assertEqual(np.ptp(ys), 200-16-1); self.assertEqual(np.ptp(xs), 200-16-1)
        inside = labels == 1; np.testing.assert_allclose(sure[inside], rgb[..., 0][inside]/255.); self.assertTrue((sure[~inside] == .5).all())

    def test_a_crop_at_the_photos_border_goes_right_up_to_it(self):
        from server.vhuman.face_parsing import parse_face
        rgb = np.zeros((400, 600, 3), np.uint8); a = {'eye_right': dict(xy=[10, 40]), 'eye_left': dict(xy=[60, 40])}
        labels, _ = parse_face(self.parser(), rgb, a); self.assertEqual(labels[0, 0], 1); self.assertEqual(labels[191, 191], 1); self.assertEqual(labels[193, 193], 0)

    def test_turned_heads_large_faces_and_missing_eyes(self):
        from server.vhuman.face_parsing import face_box, parse_face
        eyes = {'eye_right': dict(xy=[300, 300]), 'eye_left': dict(xy=[320, 300])}
        self.assertEqual(face_box(eyes, (1000, 1000))[2], 80)
        self.assertEqual(face_box({**eyes, 'upper_lip': dict(xy=[300, 405]), 'lower_lip': dict(xy=[300, 415])}, (1000, 1000))[2], 402)      # as wide as the eyes are above the mouth
        self.assertIsNone(face_box(eyes, (80, 80))); self.assertIsNone(face_box({'eye_right': dict(xy=[1, 1])}, (1000, 1000))); self.assertIsNone(face_box(None, (9, 9)))
        p = self.parser(); parse_face(p, np.zeros((90, 90, 3), np.uint8), None); self.assertEqual(len(p.seen), 1)
        import os; from unittest import mock
        with mock.patch.dict(os.environ, VHUMAN_PARSE_FACE='0'):
            p = self.parser(); parse_face(p, np.zeros((400, 600, 3), np.uint8), {'eye_right': dict(xy=[280, 150]), 'eye_left': dict(xy=[330, 150])}); self.assertEqual(len(p.seen), 1)
