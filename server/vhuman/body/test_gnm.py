"""GNM Body backend: model equations, head map, and (with torch) the MHR fit."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..face_assets import asset_path
from . import gnm_backend, model

HAVE_BODY = asset_path("gnm_body").is_file()
HAVE_HEAD = asset_path("gnm").is_file()
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class BodyHeightTest(unittest.TestCase):
    def test_heights_outside_the_range_are_rejected(self):
        from .assemble import assemble
        for height in (0.5, 3.0, 180.0, float("nan")):
            with self.assertRaisesRegex(ValueError, "body height"):
                assemble(Path("none"), Path("none"), body_height=height)

    @unittest.skipUnless(HAVE_BODY, "GNM Body weights are not installed")
    def test_standing_height_of_the_average_body(self):
        from .assemble import _standing_height
        rig = {"gnm": {"identity": np.zeros((1, 352), np.float32)}}
        tall = _standing_height(model.get("gnm"), None, np.zeros(204, np.float32), np.zeros(45), rig)
        self.assertAlmostEqual(tall, 1.708, delta=.01)


@unittest.skipUnless(HAVE_BODY and HAVE_TORCH, "needs GNM Body weights and torch")
class OutlineTest(unittest.TestCase):
    def test_outline_brings_back_a_turned_arm(self):
        try:
            from . import gnm_outline as outline
        except ImportError as exc:
            self.skipTest(str(exc))
        from .gnm_runner import Fitter
        fit = Fitter("cpu")
        g = fit.g
        arm = list(g.joint_names).index("left_arm")
        camera = {"focal_px": 1800.0, "cam_t": [0.0, 0.9, 4.0], "size": (512, 960)}
        identity, translation = np.zeros(352), np.zeros(3)
        evaluate = g.evaluator(identity_ids=fit.ids)

        def body(rotations):
            v = evaluate(fit.shape(g.array(np.zeros(len(fit.ids)))), g.array(rotations)[None], g.array(translation)[None])[0]
            return v[0].numpy().astype(np.float64)
        truth, start = np.zeros((64, 3)), np.zeros((64, 3))
        start[arm] = (.15, 0, 0)     # raises the arm; z would only twist it
        alpha = outline.silhouette(outline.project(body(truth), camera), g.data["triangles"], camera["size"])
        _, rot, _, report = outline.fit_outline(fit, identity, start, translation, alpha, camera)
        self.assertGreater(report["outline_iou_after"], report["outline_iou_before"] + .02)
        error = lambda r: np.linalg.norm(body(r) - body(truth), axis=1).mean()
        self.assertLess(error(rot), .6 * error(start))
        with self.assertRaisesRegex(ValueError, "picture sizes"):
            outline.fit_outline(fit, identity, start, translation, alpha[:-1], camera)


class GNMBackendTest(unittest.TestCase):
    def test_registered(self):
        bm = model.get("gnm")
        self.assertEqual((bm.unit_to_m, bm.root_joint, bm.head_joint, bm.neck_joint), (1.0, "gnm_hips", "gnm_head", "gnm_neck"))
        self.assertIs(model.from_avatar({"body": {"model": "GNM Body"}}), bm)

    def test_landmarks_one_hot(self):
        m = model.get("gnm").landmark_mapping()
        self.assertEqual(m.shape, (5, 37105 + 88))
        np.testing.assert_array_equal(m.sum(1), np.ones(5))
        self.assertEqual(len(set(m.argmax(1))), 5)

    def test_face_coefficients_rejected(self):
        with self.assertRaisesRegex(ValueError, "facial coefficients"):
            gnm_backend.decode(None, np.zeros((1, 204)), np.zeros(45), face=np.zeros((1, 72)))

    def test_missing_interpreter_message(self):
        with patch.dict("os.environ", {"VHUMAN_GNM_PYTHON": "/nonexistent/python"}):
            with self.assertRaisesRegex(RuntimeError, "VHUMAN_GNM_PYTHON"):
                gnm_backend.python()

    def test_non_gnm_rig_uses_neck_cut(self):
        from .gnm_head_link import uses_gnm_head
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "rig.json").write_text(json.dumps({"face_model": "procedural"}))
            (folder / "viz.json").write_text("{}")
            self.assertFalse(uses_gnm_head(folder))


@unittest.skipUnless(HAVE_BODY, "GNM Body weights are not installed")
class GNMBodyModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .gnm_body import GNMBody
        cls.g = GNMBody()

    def test_template_and_hierarchy(self):
        g = self.g
        v, (r, p) = g.evaluator()(np.zeros(352), np.zeros((1, 64, 3)), np.zeros((1, 3)))
        np.testing.assert_allclose(v[0], g.data["template_vertex_positions"], atol=1e-5)
        parents = g.rig_parents()
        self.assertEqual((parents.shape, parents[0]), ((88,), -1))
        self.assertTrue(np.all(parents[1:] < np.arange(1, 88)))
        self.assertAlmostEqual(np.ptp(v[0][:, 1]), 1.708, places=2)

    def test_twist_is_spread_along_the_forearm(self):
        g = self.g
        rot = np.zeros((1, 64, 3))
        rot[0, g.joint_names.index("left_hand")] = g.data["bone_aligned_template_joint_orientations"][
            g.joint_names.index("left_hand")].T @ g.data["bone_aligned_template_joint_orientations"][
            g.joint_names.index("left_elbow")][:, 2]  # 1 rad about the forearm axis
        _, (r, _) = g.evaluator(np.arange(1))(np.zeros(352), rot, np.zeros((1, 3)))
        angle = lambda n: np.arccos(np.clip((np.trace(r[0, g.rig_names.index(n)]) - 1) / 2, -1, 1))
        for i, want in ((1, .25), (2, .5), (3, .75)):
            self.assertAlmostEqual(angle(f"left_elbow_twist_{i}"), want, places=4)
        self.assertAlmostEqual(angle("left_elbow"), 0, places=4)

    def test_correctives_act_on_bends_and_leave_the_head_alone(self):
        from .gnm_body import CORRECTIVES, GNMBody
        self.assertTrue(CORRECTIVES.is_file())
        g, plain = self.g, GNMBody(correctives=False)
        rot = np.zeros((1, 64, 3))
        rot[0, [g.joint_names.index(n) for n in ("left_leg", "neck")], 0] = 1.2, .4
        args = (np.zeros(352), rot, np.zeros((1, 3)))
        moved = np.linalg.norm(g.evaluator()(*args)[0][0] - plain.evaluator()(*args)[0][0], axis=1)
        self.assertGreater(moved.max(), .003)
        self.assertLess(moved.max(), .1)
        # Neighbouring offsets must agree: per-vertex noise shows up as a sawtooth in creases.
        q, basis = g.data["quads"], g.correctives[2]
        step = np.linalg.norm(basis[:, q] - basis[:, np.roll(q, -1, 1)], axis=-1)
        self.assertLess((step ** 2).sum() / (np.linalg.norm(basis[:, q], axis=-1) ** 2).sum(), .028)   # unsmoothed: .038
        w = plain.data["deformation_rig/skinning_weights"][g.joint_names.index("head")]
        self.assertLess(moved[w > .999].max(), 1e-6)

    def test_surface_points_ignore_vertex_density(self):
        from .assemble import _surface_points
        v, f = self.g.data["template_vertex_positions"], self.g.data["triangles"]
        dense, even = np.median(v[:, 1]), np.median(_surface_points(v, f)[:, 1])
        self.assertGreater(dense - even, .1)     # head vertices drag the plain median up
        self.assertLess(abs(even - .5 * (v[:, 1].min() + v[:, 1].max())), .15)

    def test_four_weights_keep_almost_everything(self):
        w = np.sort(self.g.data["deformation_rig/skinning_weights"], 0)
        self.assertLess(float((1 - w[-4:].sum(0)).max()), .03)

    @unittest.skipUnless(HAVE_HEAD, "GNM Head weights are not installed")
    def test_stored_head_map(self):
        from .gnm_head_link import load
        m, d = load(), self.g.data
        with np.load(asset_path("gnm"), allow_pickle=False) as h:
            inside = self.g.group("head")
            body = {tuple(sorted(q)) for q in d["quads"][inside[d["quads"]].all(1)].tolist()}
            mapped = m[h["quads"]]
            self.assertEqual({tuple(sorted(q)) for q in mapped.tolist()}, body)
            np.testing.assert_allclose(d["expression_basis"][:, m], h["expression_basis"], atol=1e-6)
            np.testing.assert_array_equal(d["mirror_indices"][m], m[h["mirror_indices"]])


@unittest.skipUnless(HAVE_BODY and HAVE_TORCH, "needs GNM Body weights and torch")
class GNMFitTest(unittest.TestCase):
    def test_recovers_a_synthetic_body(self):
        import torch
        from .gnm_runner import CONTROL, Fitter, sample_ids
        fit = Fitter()
        g, rng = fit.g, np.random.default_rng(3)
        skin = g.group("skin_exterior")
        ids = sample_ids(g, skin, 1200)
        fixed = np.setdiff1d(np.arange(CONTROL), fit.free)
        z, rot = .8 * rng.standard_normal(len(fit.ids)), .25 * rng.standard_normal((CONTROL, 3))
        start = rot + .15 * rng.standard_normal(rot.shape)
        rot[fixed] = start[fixed] = 0
        ev = g.evaluator(ids, identity_ids=fit.ids)
        mesh = lambda z, r, t: ev(fit.shape(g.array(z)), g.array(r)[None], g.array(t)[None])[0][0].detach().numpy()
        with torch.no_grad():
            target = mesh(z, rot, np.array([.1, .2, .3]))
        z2, rot2, t2, _ = fit.solve(ev, target, np.ones(len(ids)), 0 * z, start, np.zeros(3), fit_shape=True, steps=10)
        with torch.no_grad():
            error = np.linalg.norm(mesh(z2, rot2, t2) - target, axis=1)
        self.assertLess(error.mean(), .002)

    def test_joint_map_covers_every_control_joint(self):
        from .gnm_runner import Fitter, joint_map
        self.assertEqual(set(joint_map()), set(Fitter().g.joint_names))


if __name__ == "__main__":
    unittest.main()
