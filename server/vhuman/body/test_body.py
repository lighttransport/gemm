"""Small checks for the body/face attachment and sparse morph import."""
from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..eye.glb import GLB
from ..rig.gltf import RigGLB
from ..service import ROOT
from . import assemble
from .assemble import _joint_entry, _similarity, is_greyscale, without_colour
from .garments import _drop_colour
from . import job


class BodyGeometryTest(unittest.TestCase):
    def test_similarity_preserves_landmarks(self):
        source = np.array([[0., 0., 0.], [.04, 0., 0.], [-.04, 0., 0.],
                           [0., -.05, .03], [0., .08, -.02]])
        turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        target = source @ turn.T * 1.14 + [0., 1.58, .05]
        matrix, err = _similarity(source, target)
        self.assertLess(err, 1e-10)
        np.testing.assert_allclose(source @ matrix[:3, :3].T + matrix[:3, 3], target, atol=1e-10)

    def test_scaled_joint_hierarchy_reproduces_bind(self):
        parent = np.eye(4)
        parent[:3, 3] = [0., .94, 0.]
        child = parent.copy()
        child[:3, :3] *= 1.08
        child[:3, 3] = [0., 1.48, .02]
        entry = _joint_entry("mhr_c_head", "mhr_root", child, parent)
        local = np.eye(4)
        local[:3, :3] = np.asarray(entry["rest_rotation"]) * entry["rest_scale"]
        local[:3, 3] = entry["rest_translation"]
        np.testing.assert_allclose(parent @ local, child, atol=1e-10)

    def test_sparse_face_target_roundtrip(self):
        writer = RigGLB("sparse test")
        ids = np.array([1, 4], np.int64)
        values = np.array([[.1, .2, .3], [-.1, 0., .05]], np.float32)
        acc = writer.sparse_vec3(6, ids, values)
        reader = GLB(writer.to_bytes())
        got_ids, got_values = reader.sparse_accessor(acc)
        np.testing.assert_array_equal(got_ids, ids)
        np.testing.assert_allclose(got_values, values)
        dense = reader.accessor(acc)
        np.testing.assert_allclose(dense[ids], values)
        self.assertEqual(int(np.count_nonzero(dense)), 5)

    def test_greyscale_photo_drops_only_invented_base_colour(self):
        photo = np.zeros((20, 20, 4), np.uint8)
        photo[..., :3] = (0, 200, 0)  # background colour must not count
        photo[5:15, 5:15] = (90, 90, 90, 255)
        self.assertTrue(is_greyscale(photo))
        photo[5:8, 5:15, 0] = 120
        self.assertFalse(is_greyscale(photo))
        green = np.full((4, 4, 4), (40, 160, 60, 77), np.uint8)
        grey = without_colour(green)
        self.assertEqual(int(np.ptp(grey[..., :3])), 0)
        self.assertTrue((grey[..., 3] == 77).all())
        buffer = io.BytesIO()
        Image.fromarray(green).save(buffer, "PNG")
        images = {0: buffer.getvalue(), 1: b"normal map"}
        result = _drop_colour({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}, images)
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(result[0]))), grey)
        self.assertEqual(result[1], images[1])


class GarmentJobTest(unittest.TestCase):
    def test_thin_holes_in_the_cutout_are_filled(self):
        from . import job
        alpha = np.zeros((1000, 500), np.uint8)
        alpha[50:950, 100:400] = 255
        alpha[300:310, 150:350] = 0         # a strap
        alpha[500:600, 150:250] = 0         # between arm and body
        alpha[700:705, 300:400] = 0         # open to the background
        filled = job._fill_slits(alpha)
        self.assertTrue((filled[300:310, 150:350] == 255).all())
        self.assertTrue((filled[500:600, 150:250] == 0).all())
        self.assertTrue((filled[700:705, 300:400] == 0).all())

    def test_mask_gaps_close_but_hands_and_background_stay_out(self):
        alpha = np.zeros((500, 300), bool)
        alpha[50:450, 50:250] = True
        mask = alpha.copy()
        mask[200:212] = mask[300:312] = False   # belt, and a strip crossed by a hand
        mask[380:440] = False                   # too wide to be a strap
        mask[50:90, 100:104] = False            # open collar
        alpha[50:120, 148:152] = mask[50:120, 148:152] = False   # background showing through
        closed = job._close_gaps(mask, alpha, [[(140, 295), (170, 295), (170, 317), (140, 317)]])
        self.assertTrue(closed[205, 60:240].all())
        self.assertTrue(closed[305, 60:130].all())
        self.assertFalse(closed[305, 145:165].any())
        self.assertFalse(closed[390:430].any())
        self.assertFalse(closed[50:88, 101].any())
        self.assertFalse((closed & ~alpha).any())

    def test_distinct_garment_outputs_and_configured_assets(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            out = Path(directory)
            Image.new("RGBA", (64, 64), (100, 80, 60, 255)).save(out / "body_image.png")
            model = out / "assets" / "sam3.safetensors"
            model.parent.mkdir()
            model.touch()
            bpe = out / "tokenizer"
            bpe.mkdir()
            (bpe / "vocab.json").touch()
            (bpe / "merges.txt").touch()
            commands = []

            def segment(cmd, cancel):
                commands.append(cmd)
                np.save(cmd[cmd.index("-o") + 1], np.ones((1, 64, 64), dtype=bool))

            def reconstruct(folder, image, name, quality, mock, cancel):
                (folder / name).touch()
                return {"status": "ok"}

            names = ["コート", "シャツ", "shirt", "shirt"]
            with patch.object(job.gpu, "gpu_status", return_value=None), \
                 patch.object(job, "_binary", return_value=Path("sam3")), \
                 patch.object(job, "_run", side_effect=segment), \
                 patch.object(job, "_pixal", side_effect=reconstruct):
                records = job._garments(out, names, False, threading.Event(), lambda *_: None,
                                        model, bpe)

            self.assertEqual([entry["prompt"] for entry in records], names)
            self.assertTrue(all(entry["status"] == "reconstructed" for entry in records))
            self.assertEqual(len({entry["name"] for entry in records}), len(names))
            self.assertEqual(len({entry["glb"] for entry in records}), len(names))
            self.assertEqual(len({entry["mask"] for entry in records}), len(names))
            self.assertEqual(len({cmd[cmd.index("-o") + 1] for cmd in commands}), len(names))
            for cmd, entry in zip(commands, records):
                self.assertEqual(cmd[1], str(model))
                self.assertEqual(cmd[cmd.index("--vocab") + 1], str(bpe / "vocab.json"))
                self.assertEqual(cmd[cmd.index("--merges") + 1], str(bpe / "merges.txt"))
                self.assertTrue((out / entry["glb"]).is_file())
                self.assertTrue((out / entry["mask"]).is_file())
                self.assertTrue((out / f"garment_{entry['name']}_input.png").is_file())

    def test_paired_garment_keeps_both_instances(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            out = Path(directory)
            Image.new("RGBA", (64, 64), (100, 80, 60, 255)).save(out / "body_image.png")
            masks = np.zeros((2, 64, 64), bool)
            masks[0, 50:60, 5:20] = masks[1, 50:60, 40:60] = True
            with patch.object(job.gpu, "gpu_status", return_value=None), \
                 patch.object(job, "_sam3_missing", return_value=[]), \
                 patch.object(job, "_sam3_masks", return_value=masks), \
                 patch.object(job, "_pixal"):
                records = job._garments(out, ["leather shoes", "shirt"], False, threading.Event(), lambda *_: None)
            self.assertEqual([r["pixels"] for r in records], [350, 200])

    def test_trousers_skip_pixal3d(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            out = Path(directory)
            Image.new("RGBA", (64, 64), (100, 80, 60, 255)).save(out / "body_image.png")
            with patch.object(job.gpu, "gpu_status", return_value=None), \
                 patch.object(job, "_sam3_missing", return_value=[]), \
                 patch.object(job, "_sam3_masks", return_value=np.ones((1, 64, 64), bool)), \
                 patch.object(job, "_pixal") as pixal:
                records = job._garments(out, ["coat", "wool trousers"], False, threading.Event(), lambda *_: None)
            self.assertEqual(pixal.call_count, 1)
            self.assertEqual([r["status"] for r in records], ["reconstructed"] * 2)
            self.assertEqual(["glb" in r for r in records], [True, False])


class PhotoInputTest(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)

    def photo(self, box, size=(400, 700), alpha=True, name="photo.png", **save):
        rgba = np.zeros((size[1], size[0], 4), np.uint8)
        rgba[..., :3] = (0, 255, 0)
        rgba[..., 3] = 0 if alpha else 255
        x0, y0, x1, y1 = box
        rgba[y0:y1, x0:x1] = (200, 100, 50, 255)
        path = self.out / name
        Image.fromarray(rgba).convert("RGBA" if alpha else "RGB").save(path, **save)
        return path

    def run_photo(self, path, mock=False, sam3=None):
        sam3 = sam3 or self.out / "missing"
        return job._photo_image(path, self.out, mock, threading.Event(), sam3, sam3.parent)

    def test_transparent_photo_fills_canvas_without_background_bleed(self):
        info = self.run_photo(self.photo((150, 50, 250, 650)), mock=True)
        image = np.asarray(Image.open(self.out / "body_image.png"))
        self.assertEqual(image.shape, (1280, 768, 4))
        self.assertEqual(info["extraction"], "alpha")
        x0, y0, x1, y1 = info["bbox"]
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 1 / 6, delta=.01)
        self.assertGreater(y1 - y0, 1150)
        self.assertLess(int(image[image[..., 3] > 8][:, 1].max()), 130)

    def test_rejects_cropped_small_and_opaque_mock_photos(self):
        for box, message in (((150, 100, 250, 700), "cut off"), ((150, 100, 200, 300), "pixels tall")):
            with self.assertRaisesRegex(ValueError, message):
                self.run_photo(self.photo(box), mock=True)
        with self.assertRaisesRegex(ValueError, "transparent"):
            self.run_photo(self.photo((150, 50, 250, 650), alpha=False), mock=True)

    def test_opaque_photo_keeps_largest_person_and_exif_rotation(self):
        assets = self.out / "assets"
        assets.mkdir()
        for name in ("sam3", "vocab.json", "merges.txt"):
            (assets / name).touch()
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways
        upright = Image.open(self.photo((150, 50, 250, 650), alpha=False))
        path = self.out / "sideways.png"
        upright.transpose(Image.Transpose.ROTATE_90).save(path, exif=exif)

        def segment(cmd, cancel):
            rgb = np.asarray(Image.open(cmd[cmd.index("--image") + 1] if "--image" in cmd else cmd[2]).convert("RGB"))
            small = np.zeros(rgb.shape[:2], bool)
            small[60:90, 20:40] = True
            np.save(cmd[cmd.index("-o") + 1], np.stack([small, rgb[..., 0] > 150]))

        with patch.object(job.gpu, "gpu_status", return_value=None), \
             patch.object(job, "_binary", return_value=Path("sam3")), \
             patch.object(job, "_run", side_effect=segment) as runner:
            info = self.run_photo(path, sam3=assets / "sam3")
        self.assertEqual((info["extraction"], info["people"], info["refined"]), ("sam3", 2, True))
        self.assertIs(info["refined"], True)  # must stay a JSON boolean
        self.assertEqual(info["person_pixels"], [100, 600])
        self.assertEqual(runner.call_count, 2)
        self.assertFalse((self.out / "body_photo.png").exists())

    def test_head_is_enlarged_from_the_photo_and_lines_up_with_the_body_image(self):
        y, x = np.mgrid[:2600, :1200]
        rgb = np.full((2600, 1200, 3), 20, np.uint8)
        rgb[100:2500, 400:800] = (200, 100, 50)
        rgb[(y // 20 + x // 20) % 2 * (y > 100) * (y < 2500) * (x >= 400) * (x < 800) == 1] = (220, 40, 200)
        path = self.out / "large.png"
        Image.fromarray(rgb).save(path)
        cut = lambda im, *a, **k: Image.fromarray(np.where(np.asarray(im)[..., 0] > 150, 255, 0).astype(np.uint8))
        with patch.object(job.gpu, "gpu_status", return_value=None), \
             patch.object(job.native_models, "rmbg_alpha", side_effect=cut):
            self.run_photo(path)
        assets = self.out / "assets"
        assets.mkdir()
        for name in ("sam3", "vocab.json", "merges.txt"):
            (assets / name).touch()

        def segment(image, phrase, *rest):
            pixels = np.asarray(Image.open(image).convert("RGB")).astype(int)
            mask = pixels[..., 0] > 160
            if phrase == "hair":
                self.assertTrue((pixels[0, 0] == 128).all())      # the background is gone
                mask[300:] = False
            return mask[None]
        with patch.object(job, "_sam3_masks", side_effect=segment), patch.object(job.gpu, "gpu_status", return_value=None):
            record = job._hair(self.out, threading.Event(), assets / "sam3", assets)
        self.assertEqual(record["status"], "segmented", record)
        self.assertFalse((self.out / "head_photo.png").exists())
        head = np.asarray(Image.open(self.out / "hair_head.png")).astype(float)
        self.assertEqual(head.shape, (job.HEAD_SIZE, job.HEAD_SIZE, 4))
        left, top, side = record["box"]
        body = Image.open(self.out / "body_image.png")
        small = np.asarray(job._enlarge(body, left, top, side)).astype(float)
        inside = (small[..., 3] > 250) & (head[..., 3] > 250)
        self.assertGreater(inside.mean(), .4)
        near = lambda dx: np.abs(np.roll(head, dx, 1) - small)[..., 1][inside].mean()
        self.assertLess(near(0), min(near(-6), near(6)) * .6)      # the pattern is in the same place

    def test_opaque_photo_uses_rmbg_without_sam3(self):
        path = self.photo((150, 50, 250, 650), alpha=False)
        cut = lambda rgb, *a, **k: Image.fromarray(np.where(np.asarray(rgb)[..., 0] > 150, 255, 0).astype(np.uint8))
        with patch.object(job.gpu, "gpu_status", return_value=None), \
             patch.object(job.native_models, "rmbg_alpha", side_effect=cut):
            self.assertEqual(self.run_photo(path)["extraction"], "rmbg")

    def test_missing_photo_and_request_field_are_not_opened(self):
        with self.assertRaisesRegex(ValueError, "existing local image"):
            job.body_job(None, {}, None, None, body_image=self.out / "none.png")
        self.assertNotIn('request.get("body_image"', Path(job.__file__).read_text())

    def test_shape_photos_are_estimated_and_listed(self):
        photos = [self.photo((150, 50, 250, 650), name=f"p{n}.png") for n in range(2)]
        report = job._shape_photos(photos, self.out, self.out, True, lambda *_: None, threading.Event(),
                                   self.out, self.out, None)
        found = json.loads((self.out / "shape_photos.json").read_text())
        self.assertEqual([len(f["shape"]) for f in found], [45, 45])
        self.assertEqual([r["file"] for r in report], ["p0.png", "p1.png"])
        self.assertFalse(list(self.out.glob("shape_[0-9]")))      # their work folders are removed

    def test_shape_photos_need_the_main_photo(self):
        photo = self.photo((150, 50, 250, 650))
        with self.assertRaisesRegex(ValueError, "body image is needed"):
            job.body_job(None, {}, None, None, shape_images=[photo])
        with self.assertRaisesRegex(ValueError, "existing local images"):
            job.body_job(None, {}, None, None, body_image=photo, shape_images=[self.out / "none.png"])
        self.assertNotIn('request.get("shape_image', Path(job.__file__).read_text())


class NeckJoinTest(unittest.TestCase):
    """A head template whose neck ends above the usual cut: two open tubes, the head's narrower."""

    @staticmethod
    def tube(radius, bottom, top, around=48, rows=12):
        angle, y = np.meshgrid(np.linspace(0, 2 * np.pi, around, endpoint=False), np.linspace(bottom, top, rows))
        v = np.stack([radius * np.cos(angle), y, radius * np.sin(angle)], -1).reshape(-1, 3)
        i = np.arange(rows * around).reshape(rows, around)
        a, b, c, d = i[:-1], np.roll(i, -1, 1)[:-1], i[1:], np.roll(i, -1, 1)[1:]
        return v, np.concatenate([np.stack([a, c, b], -1), np.stack([b, c, d], -1)]).reshape(-1, 3)

    def setUp(self):
        self.head, self.tris = self.tube(.049, 1.46, 1.56)
        self.body, _ = self.tube(.05, 1.30, 1.55, rows=60)
        self.normals = self.body * [1, 0, 1] / .05
        self.neck_y = 1.44          # the body is cut at neck_y + .025

    def test_the_opening_is_the_lower_edge(self):
        loop = assemble._neck_opening(self.head, self.tris)
        self.assertEqual(len(loop), 48)
        np.testing.assert_allclose(loop[:, 1], 1.46)

    def test_rim_lies_just_outside_the_body_that_remains(self):
        loop = assemble._neck_opening(self.head, self.tris)
        out = assemble._over_the_neck(self.head, self.body, self.neck_y, loop, self.normals)
        rim = self.head[:, 1] < 1.4601
        np.testing.assert_allclose(np.hypot(out[rim, 0], out[rim, 2]), .0515, atol=2e-4)
        self.assertTrue((out[rim, 1] <= self.neck_y + .0251).all())
        np.testing.assert_array_equal(out[self.head[:, 1] > 1.49], self.head[self.head[:, 1] > 1.49])

    def test_rim_moves_with_the_body_and_the_head_takes_over(self):
        loop = assemble._neck_opening(self.head, self.tris)
        head_joints, head_weights = np.full((len(self.head), 4), 2, np.uint16), np.tile([1., 0, 0, 0], (len(self.head), 1))
        body_joints, body_weights = np.full((len(self.body), 4), 1, np.uint16), np.tile([1., 0, 0, 0], (len(self.body), 1))
        joints, weights = assemble._follow_the_neck(self.head, head_joints, head_weights.astype(np.float32),
                                                    self.body, loop, body_joints, body_weights)
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)
        share = np.where(joints == 1, weights, 0).sum(1)
        np.testing.assert_allclose(share[self.head[:, 1] < 1.4601], 1)
        np.testing.assert_allclose(share[self.head[:, 1] > 1.4901], 0)

    def test_head_is_fitted_by_its_surface(self):
        rng = np.random.default_rng(1)
        points = rng.normal(size=(4000, 3))
        points = points / np.linalg.norm(points, axis=1, keepdims=True) * [.08, .11, .09]
        truth = np.eye(4)
        truth[:3, :3], truth[:3, 3] = 1.1 * np.eye(3), [0, 1.6, .01]
        start = np.eye(4)
        start[:3, 3] = [0, 1.605, .0]
        out = assemble._fit_head(points, start, points @ truth[:3, :3].T + truth[:3, 3])
        np.testing.assert_allclose(out, truth, atol=4e-3)


if __name__ == "__main__":
    unittest.main()
