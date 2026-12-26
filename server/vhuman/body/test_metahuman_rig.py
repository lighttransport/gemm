"""MetaHuman skeleton conversion."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import metahuman_rig as mr
from ..eye.glb import FLOAT, GLB, GLBBuilder
from ..face_assets import asset_path


def global_matrices(doc, over=None):
    """World matrix per node; ``over`` = {node: {path: value}}."""
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
    done = {}

    def get(i):
        if i not in done:
            change = (over or {}).get(i, {})
            m = mr._trs(doc["nodes"][i], change.get("translation"), change.get("rotation"))
            done[i] = get(parent[i]) @ m if i in parent else m
        return done[i]
    return [get(i) for i in range(len(doc["nodes"]))]


def skinned(glb, prim, over=None, targets=()):
    world, skin = global_matrices(glb.doc, over), glb.doc["skins"][0]
    inverse = glb.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    m = np.stack([world[j] for j in skin["joints"]]) @ inverse
    v = glb.accessor(prim["attributes"]["POSITION"]).astype(float)
    for t in targets:
        v = v + glb.accessor(prim["targets"][t]["POSITION"])
    j, w = glb.accessor(prim["attributes"]["JOINTS_0"]).astype(int), glb.accessor(prim["attributes"]["WEIGHTS_0"])
    s = np.einsum("vk,vkab->vab", w, m[j])
    return np.einsum("vab,vb->va", s[:, :3, :3], v) + s[:, :3, 3]


def keys(glb, frame):
    over = {}
    a = glb.doc["animations"][0]
    for ch in a["channels"]:
        over.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = glb.accessor(a["samplers"][ch["sampler"]]["output"])[frame]
    return over


class SkeletonTest(unittest.TestCase):
    def test_hierarchy(self):
        seen = set()
        for bone, parent in mr.hierarchy():
            self.assertTrue(parent is None or parent in seen, bone)
            self.assertNotIn(bone, seen)
            seen.add(bone)
        self.assertEqual(len(seen), 91)

    def test_every_arkit_shape_has_curves(self):
        from ..rig.rigdef import control_table
        shapes = [c["name"] for c in control_table()][:52]
        self.assertEqual(sorted(shapes), sorted(mr.ARKIT_CURVES))
        self.assertEqual(mr.ARKIT_CURVES["eyeLookInLeft"], ["CTRL_expressions_eyeLookRightL"])
        self.assertEqual(mr.ARKIT_CURVES["eyeLookInRight"], ["CTRL_expressions_eyeLookLeftR"])

    def test_twist_shares(self):
        self.assertEqual([mr._share(b) for b in ("upperarm_l", "thigh_r", "lowerarm_l", "calf_r")], [1, 1, 0, 0])
        self.assertGreater(mr._share("lowerarm_twist_01_l"), mr._share("lowerarm_twist_02_l"))
        self.assertLess(mr._share("upperarm_twist_01_l"), mr._share("upperarm_twist_02_l"))


class ConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from .gnm_body import GNMBody
            cls.body = GNMBody(asset_path("gnm_body"), correctives=False)
        except (OSError, ValueError) as exc:
            raise unittest.SkipTest(f"GNM Body model missing: {exc}")
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        cls._avatar(cls.root)
        cls.report = mr.convert_folder(cls.root, body=cls.body)
        cls.old, cls.new = GLB.load(cls.root / "avatar.glb"), GLB.load(cls.root / "avatar_metahuman.glb")

    @classmethod
    def _avatar(cls, root, scale=1.0):
        """A sampled GNM body in a bent pose, with jaw morph and a two-key animation."""
        g, rng = cls.body, np.random.default_rng(3)
        identity = np.zeros(352)
        identity[g.groups["body"][:10]] = rng.normal(0, .5, 10)
        ids = np.sort(rng.choice(37105, 3000, replace=False))
        poses = rng.normal(0, .2, (3, 64, 3))
        poses[:, 0] = 0
        v, (R, P) = g.evaluator(ids)(identity, poses, np.zeros((3, 3)))
        cls.expected = v
        v, P = v * scale, P * scale
        names = ["gnm_" + n for n in g.rig_names] + list(mr.FACE)
        head = g.rig_names.index("head")

        def world(k):
            m = np.stack([np.eye(4)] * len(names))
            m[:88, :3, :3], m[:88, :3, 3] = R[k], P[k]
            m[88:] = m[head]
            return m
        joints = [{"name": n, "parent": "gnm_head" if i >= 88 else None, "bind": m.tolist(),
                   "rest_translation": [0, 0, 0], "rest_rotation": np.eye(3).tolist()}
                  for i, (n, m) in enumerate(zip(names, world(0)))]
        definition = {"body": {"model": "GNM Body"} | ({"height_scale": scale} if scale != 1 else {}), "joints": joints,
                      "joint_matrix": [{"input": "jawOpen", "joint": "jaw", "attr": "rx", "value": .3}]}
        weights = g.data["deformation_rig/skinning_weights"][:, ids].T
        top = np.argsort(-weights, 1)[:, :4]
        w = np.take_along_axis(weights, top, 1)
        w = (w / w.sum(1, keepdims=True)).astype(np.float32)
        b = GLBBuilder("test")
        normal = np.tile(np.float32([0, 0, 1]), (len(ids), 1))
        jaw = np.zeros((300, 4), np.uint16)
        jaw[:, 0] = names.index("jaw")
        only = np.zeros((300, 4), np.float32)
        only[:, 0] = 1
        tris = np.arange(300).reshape(-1, 3)
        delta = np.tile(np.float32([0, -.001, 0]), (300, 1))

        def prim(position, j, weight):
            return {"attributes": {"POSITION": b.accessor(position.astype(np.float32)), "NORMAL": b.accessor(normal[:len(position)]),
                                   "JOINTS_0": _uint16(b, j), "WEIGHTS_0": b.accessor(weight)},
                    "indices": b.accessor(tris.astype(np.uint32), indices=True), "material": 0}
        face = prim(v[0][:300], jaw, only)
        face["targets"] = [{"POSITION": b.accessor(delta), "NORMAL": b.accessor(np.zeros_like(delta))}]
        b.doc["materials"] = [{"name": "m"}, {"name": "m"}]
        b.doc["meshes"] = [{"name": "body_skin", "primitives": [prim(v[0], top.astype(np.uint16), w)]},
                           {"name": "teeth_lower", "primitives": [face], "extras": {"targetNames": ["jawOpen"]}},
                           {"name": "tongue", "primitives": [prim(v[0][:300], jaw, only)]}]
        b.doc["meshes"][2]["primitives"][0]["material"] = 1
        from scipy.spatial.transform import Rotation
        b.doc["nodes"] = [{"name": n, "translation": m[:3, 3].tolist(), "rotation": Rotation.from_matrix(m[:3, :3]).as_quat().tolist()}
                          for n, m in zip(names, world(0))] + [{"name": x["name"], "mesh": i, "skin": 0} for i, x in enumerate(b.doc["meshes"])]
        inverse = np.linalg.inv(world(0)).transpose(0, 2, 1).reshape(-1, 16).astype(np.float32)
        b.doc["accessors"].append({"bufferView": b._view(inverse.tobytes()), "componentType": FLOAT, "count": len(names), "type": "MAT4"})
        b.doc["skins"] = [{"joints": list(range(len(names))), "inverseBindMatrices": len(b.doc["accessors"]) - 1}]
        b.doc["scenes"], b.doc["scene"] = [{"nodes": list(range(len(b.doc["nodes"])))}], 0
        b.doc["accessors"].append({"bufferView": b._view(np.float32([0, 1]).tobytes()), "componentType": FLOAT, "count": 2, "type": "SCALAR"})
        clock = len(b.doc["accessors"]) - 1
        a = {"name": "move", "samplers": [], "channels": []}
        for i in range(len(names)):
            w1, w2 = world(1)[i], world(2)[i]
            for path, value in (("translation", np.stack([w1[:3, 3], w2[:3, 3]])),
                                ("rotation", Rotation.from_matrix(np.stack([w1[:3, :3], w2[:3, :3]])).as_quat())):
                a["channels"].append({"sampler": len(a["samplers"]), "target": {"node": i, "path": path}})
                a["samplers"].append({"input": clock, "output": b.accessor(value.astype(np.float32))})
        b.doc["animations"] = [a]
        b.write(root / "avatar.glb")
        (root / "avatar.json").write_text(json.dumps(definition))
        np.savez(root / "gnm_body.npz", identity=identity)

    def test_avatar_scaled_to_a_known_height(self):
        with tempfile.TemporaryDirectory() as folder:
            self._avatar(Path(folder), 1.1)
            mr.convert_folder(Path(folder), body=self.body)
            scaled = GLB.load(Path(folder) / "avatar_metahuman.glb")
            at = lambda g: g.accessor(g.doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            np.testing.assert_allclose(at(scaled), at(self.new) * 1.1, atol=1e-4)

    def test_skeleton_in_the_file(self):
        doc = self.new.doc
        names = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
        self.assertEqual(names, [b for b, _ in mr.hierarchy()])
        parent = {c: n["name"] for n in doc["nodes"] for c in n.get("children", [])}
        self.assertEqual([(n, parent.get(i)) for i, n in enumerate(names)], mr.hierarchy())
        world = global_matrices(doc)
        np.testing.assert_allclose(world[0], np.eye(4), atol=1e-6)
        at = {n: world[i] for i, n in enumerate(names)}
        for m in at.values():
            self.assertAlmostEqual(np.linalg.det(m[:3, :3]), 1, places=5)
        # X runs along the left arm, and against the right one.
        for side, sign in (("l", 1), ("r", -1)):
            along = at[f"lowerarm_{side}"][:3, 3] - at[f"upperarm_{side}"][:3, 3]
            self.assertAlmostEqual(at[f"upperarm_{side}"][:3, 0] @ along / np.linalg.norm(along), sign, places=5)
        self.assertGreater(at["hand_l"][0, 3], 0)

    def test_bind_pose_is_neutral_and_on_the_ground(self):
        prim = self.new.doc["meshes"][0]["primitives"][0]
        rest = self.new.accessor(prim["attributes"]["POSITION"])
        np.testing.assert_allclose(skinned(self.new, prim), rest, atol=1e-5)
        self.assertAlmostEqual(float(rest[:, 1].min()), 0, places=3)

    def test_animation_moves_the_body_as_before(self):
        prims = [g.doc["meshes"][0]["primitives"][0] for g in (self.old, self.new)]
        for frame in (0, 1):
            a = skinned(self.old, prims[0], keys(self.old, frame))
            b = skinned(self.new, prims[1], keys(self.new, frame))
            offset = np.median(a - b, axis=0)
            self.assertLess(np.abs(offset[[0, 2]]).max(), 1e-3)
            error = np.linalg.norm(a - b - offset, axis=1)
            self.assertLess(error.mean(), .001)
            self.assertLess(np.quantile(error, .99), .01)

    def test_face_is_one_mesh_and_jaw_motion_is_baked(self):
        self.assertEqual([m["name"] for m in self.new.doc["meshes"]], ["body", "face"])
        face = self.new.doc["meshes"][1]
        self.assertEqual(face["extras"]["targetNames"], ["jawOpen"])
        self.assertEqual([len(p["targets"]) for p in face["primitives"]], [1, 1])
        for p in face["primitives"]:  # Unreal drops a primitive with an accessor that has no data
            for i in p["targets"][0].values():
                self.assertTrue({"sparse", "bufferView"} & set(self.new.doc["accessors"][i]))
        teeth, tongue = face["primitives"]
        moved = self.new.accessor(teeth["targets"][0]["POSITION"])
        self.assertGreater(np.linalg.norm(moved, axis=1).max(), .02)
        # The teeth also have a shape of their own, 1 mm.
        extra = np.linalg.norm(moved - self.new.accessor(tongue["targets"][0]["POSITION"]), axis=1)
        np.testing.assert_allclose(extra, .001, atol=1e-5)

    def test_material_names_are_unique(self):
        self.assertEqual([m["name"] for m in self.new.doc["materials"]], ["m", "tongue"])

    def test_other_body_models_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "gnm"):
            mr.convert(self.root / "avatar.glb", {"body": {"model": "MHR"}, "joints": []}, None, self.root)


def _uint16(b, values):
    b.doc["accessors"].append({"bufferView": b._view(values.astype("<u2").tobytes()), "componentType": 5123,
                               "count": len(values), "type": "VEC4"})
    return len(b.doc["accessors"]) - 1


class FaceCurveTest(unittest.TestCase):
    """Face control curves to ARKit weights; the functions live in a script that otherwise needs Unreal."""

    @classmethod
    def setUpClass(cls):
        import ast
        from server.vhuman.body.metahuman_rig import ARKIT_CURVES
        path = Path(__file__).resolve().parents[1] / "metahuman/ue_scripts/retarget_avatar.py"
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("shape_weights", "resample")]
        cls.ue = {}
        exec(compile(tree, str(path), "exec"), cls.ue)
        cls.shapes = {s: [c.lower() for c in v] for s, v in ARKIT_CURVES.items()}

    def solve(self, targets):
        return self.ue["shape_weights"](targets, self.shapes, dict.fromkeys(self.shapes, 0.))

    def test_each_shape_alone_comes_back(self):
        for name, curves in self.shapes.items():
            w, left = self.solve(dict.fromkeys(curves, .6))
            total = {}
            for s, v in w.items():
                for c in self.shapes[s]:
                    total[c] = total.get(c, 0.) + v
            for c in curves:
                self.assertAlmostEqual(total[c], .6, delta=.01, msg=name)
            self.assertLess(max(map(abs, left.values())), .01, name)

    def test_weights_stay_in_range(self):
        every = {c for v in self.shapes.values() for c in v}
        w, _ = self.solve(dict.fromkeys(every, 1.))
        self.assertTrue(all(0. <= v <= 1. for v in w.values()))

    def test_no_expression_gives_no_weights(self):
        self.assertEqual(set(self.solve({})[0].values()), {0.})

    def test_resample(self):
        self.assertEqual(self.ue["resample"]([0., 1.], [0., 2.], [-1., 0., .25, 1., 3.]), [0., 0., .5, 2., 2.])


if __name__ == "__main__":
    unittest.main()
