"""Convert a GNM Body avatar to a MetaHuman-compatible skeleton.

Writes ``avatar_metahuman.glb`` (MetaHuman bone names, hierarchy and bone axes, bound in
the body's neutral A-pose, face morph targets with ARKit names) and ``metahuman_map.json``
(which GNM joint drives which bone, and ARKit -> MetaHuman control curves). Animations in
the source GLB are converted too. Nothing from Epic is included: bone positions come from
the avatar, names and axis conventions are written out below.

Only the bones that carry motion are made: MetaHuman's corrective helper bones, toes and
the several hundred skin bones of its face (driven by RigLogic from a DNA file) are not.
"""
from __future__ import annotations

import argparse
import copy
import json
import struct
from pathlib import Path

import numpy as np

from ..eye.glb import ARRAY_BUFFER, FLOAT, GLB
from ..rig.common import quat_from_matrix

SIDES = {"l": "left", "r": "right"}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# ARKit shape -> MetaHuman control curves (CTRL_expressions_*), all at weight 1.
_BOTH = ("UL", "UR", "DL", "DR")


def _curves() -> dict:
    out = {"browInnerUp": ["browRaiseInL", "browRaiseInR"], "cheekPuff": ["mouthCheekBlowL", "mouthCheekBlowR"],
           "jawForward": ["jawFwd"], "jawLeft": ["jawLeft"], "jawRight": ["jawRight"], "jawOpen": ["jawOpen"],
           "mouthClose": ["mouthLipsTogether" + s for s in _BOTH], "mouthFunnel": ["mouthFunnel" + s for s in _BOTH],
           "mouthPucker": ["mouthLipsPurse" + s for s in _BOTH], "mouthLeft": ["mouthLeft"], "mouthRight": ["mouthRight"],
           "mouthRollLower": ["mouthLowerLipRollInL", "mouthLowerLipRollInR"],
           "mouthRollUpper": ["mouthUpperLipRollInL", "mouthUpperLipRollInR"],
           "mouthShrugLower": ["jawChinRaiseDL", "jawChinRaiseDR"], "mouthShrugUpper": ["jawChinRaiseUL", "jawChinRaiseUR"],
           "tongueOut": ["tongueOut"]}
    for side, s, inward, outward in (("Left", "L", "Right", "Left"), ("Right", "R", "Left", "Right")):
        for arkit, curves in {"browDown": ["browDown", "browLateral"], "browOuterUp": ["browRaiseOuter"],
                              "cheekSquint": ["eyeCheekRaise"], "eyeBlink": ["eyeBlink"], "eyeSquint": ["eyeSquintInner"],
                              "eyeWide": ["eyeWiden"], "eyeLookUp": ["eyeLookUp"], "eyeLookDown": ["eyeLookDown"],
                              "eyeLookIn": ["eyeLook" + inward], "eyeLookOut": ["eyeLook" + outward],
                              "mouthDimple": ["mouthDimple"], "mouthFrown": ["mouthCornerDepress"],
                              "mouthLowerDown": ["mouthLowerLipDepress"], "mouthPress": ["mouthPressU", "mouthPressD"],
                              "mouthSmile": ["mouthCornerPull"], "mouthStretch": ["mouthStretch"],
                              "mouthUpperUp": ["mouthUpperLipRaise"], "noseSneer": ["noseWrinkle"]}.items():
            out[arkit + side] = [c + s for c in curves]
    return {k: ["CTRL_expressions_" + c for c in v] for k, v in sorted(out.items())}


ARKIT_CURVES = _curves()


def hierarchy() -> list[tuple[str, str | None]]:
    """(bone, parent), parents first."""
    out = [("root", None), ("pelvis", "root"), ("spine_01", "pelvis")]
    out += [(f"spine_0{i}", f"spine_0{i - 1}") for i in range(2, 6)]
    out += [("neck_01", "spine_05"), ("neck_02", "neck_01"), ("head", "neck_02")]
    for s in SIDES:
        out += [(f"clavicle_{s}", "spine_05"), (f"upperarm_{s}", f"clavicle_{s}"), (f"lowerarm_{s}", f"upperarm_{s}"),
                (f"hand_{s}", f"lowerarm_{s}")]
        for f in FINGERS:
            first = f"hand_{s}"
            if f != "thumb":
                out.append((f"{f}_metacarpal_{s}", first))
                first = f"{f}_metacarpal_{s}"
            out += [(f"{f}_01_{s}", first), (f"{f}_02_{s}", f"{f}_01_{s}"), (f"{f}_03_{s}", f"{f}_02_{s}")]
        out += [(f"thigh_{s}", "pelvis"), (f"calf_{s}", f"thigh_{s}"), (f"foot_{s}", f"calf_{s}"), (f"ball_{s}", f"foot_{s}")]
        out += [(f"{b}_twist_0{i}_{s}", f"{b}_{s}") for b in ("upperarm", "lowerarm", "thigh", "calf") for i in (1, 2)]
    root = "FACIAL_C_FacialRoot"
    out += [(root, "head"), ("FACIAL_L_Eye", root), ("FACIAL_R_Eye", root), ("FACIAL_C_TeethUpper", root),
            ("FACIAL_C_Jaw", root), ("FACIAL_C_LowerLipRotation", root), ("FACIAL_C_TeethLower", "FACIAL_C_LowerLipRotation"),
            ("FACIAL_C_Tongue1", "FACIAL_C_TeethLower")]
    return out + [(f"FACIAL_C_Tongue{i}", f"FACIAL_C_Tongue{i - 1}") for i in (2, 3, 4)]


# Position of the twist bones along their limb.
TWIST_AT = {"upperarm": (1 / 3, 2 / 3), "lowerarm": (2 / 3, 1 / 3), "thigh": (1 / 3, 2 / 3), "calf": (2 / 3, 1 / 3)}
LIMB = {"upperarm": ("arm", "elbow"), "lowerarm": ("elbow", "hand"), "thigh": ("leg", "knee"), "calf": ("knee", "foot")}
FACE = {"root": "head", "neck": "head", "head": "head", "jaw": "FACIAL_C_Jaw", "teeth_lower": "FACIAL_C_TeethLower",
        "teeth_upper": "FACIAL_C_TeethUpper", "eye_L": "FACIAL_L_Eye", "eye_R": "FACIAL_R_Eye",
        **{f"tongue_0{i}": f"FACIAL_C_Tongue{i}" for i in range(1, 5)}}


def drivers() -> dict:
    """MetaHuman bone -> GNM joint whose rotation it follows; a helper between two joints follows the lower one."""
    out = {"pelvis": "hips", "spine_01": "spine_1", "spine_02": "spine_1", "spine_03": "spine_2", "spine_04": "spine_2",
           "spine_05": "spine_3", "neck_01": "neck", "neck_02": "neck", "head": "head"}
    for s, side in SIDES.items():
        out |= {f"clavicle_{s}": f"{side}_shoulder", f"upperarm_{s}": f"{side}_arm", f"lowerarm_{s}": f"{side}_elbow",
                f"hand_{s}": f"{side}_hand", f"thigh_{s}": f"{side}_leg", f"calf_{s}": f"{side}_knee",
                f"foot_{s}": f"{side}_foot", f"ball_{s}": f"{side}_toe_base"}
        for f in FINGERS:
            if f != "thumb":
                out[f"{f}_metacarpal_{s}"] = f"{side}_hand"
            out |= {f"{f}_0{i}_{s}": f"{side}_hand_{f}_{i}" for i in (1, 2, 3)}
    return {k: "gnm_" + v for k, v in out.items()}


def _frame(x, y):
    """Bone axes [3,3] (columns) in Unreal-style components: x exact, y as close as possible, z = x cross y."""
    x = x / np.linalg.norm(x)
    y = y - x * (x @ y)
    y = y / np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


SWAP = np.eye(3)[[0, 2, 1]]  # glTF (x right-to-left, y up, z forward) <-> Unreal (x, y forward, z up)


def rest_frames(position: dict) -> dict:
    """World rotation [3,3] in glTF space per bone, following MetaHuman's axis conventions.

    Left side and centre: X along the bone (legs: against it), Y forward or to the back of the
    hand. The right side is the mirror image with all axes reversed. Built in Unreal space,
    where these conventions are stated, then converted the way glTF importers do.
    """
    p = {k: SWAP @ np.asarray(v, np.float64) for k, v in position.items()}
    forward, up = np.array([0., 1, 0]), np.array([0., 0, 1])
    out = {"root": np.eye(3)}
    chain = ["pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head"]
    for a, b in zip(chain, chain[1:] + [None]):
        out[a] = _frame(p[b] - p[a] if b and a != "pelvis" else up, forward)
    mirror = np.diag([-1., 1, 1])
    for s in SIDES:
        q = p if s == "l" else {k[:-2] + "_l": mirror @ v for k, v in p.items() if k.endswith("_r")}
        f = {}
        for a, b in (("clavicle", "upperarm"), ("upperarm", "lowerarm"), ("lowerarm", "hand")):
            f[a] = _frame(q[b + "_l"] - q[a + "_l"], forward)
        fingers = q["middle_01_l"] - q["hand_l"]
        fingers /= np.linalg.norm(fingers)
        across = q["index_01_l"] - q["pinky_01_l"]
        dorsal = np.cross(fingers, across)  # left hand: away from the palm
        dorsal /= np.linalg.norm(dorsal)
        f["hand"] = _frame(fingers, dorsal)
        for name in FINGERS:
            bones = ([] if name == "thumb" else [name + "_metacarpal"]) + [f"{name}_0{i}" for i in (1, 2, 3)]
            for i, a in enumerate(bones):
                b = bones[min(i + 1, len(bones) - 1)]
                start = bones[i] if i + 1 < len(bones) else bones[i - 1]
                f[a] = _frame(q[b + "_l"] - q[start + "_l"], across if name == "thumb" else dorsal)
        for a, b in (("thigh", "calf"), ("calf", "foot")):
            f[a] = _frame(q[a + "_l"] - q[b + "_l"], forward)
        toes = (q["ball_l"] - q["foot_l"]) * [1, 1, 0]
        f["foot"] = _frame(up, toes)
        f["ball"] = np.stack([toes / np.linalg.norm(toes), -up, np.cross(toes / np.linalg.norm(toes), -up)], 1)
        for limb in LIMB:
            f[limb + "_twist_01"] = f[limb + "_twist_02"] = f[limb]
        for a, r in f.items():
            out[f"{a}_{s}"] = r if s == "l" else -mirror @ r
    for bone, _ in hierarchy():
        if bone.startswith("FACIAL"):
            out[bone] = np.stack([[1., 0, 0], -up, forward], 1)
    return {k: SWAP @ r @ SWAP for k, r in out.items()}


def _share(bone):
    """Share of its limb's twist a limb or twist bone carries: all of it for a MetaHuman upper arm or thigh."""
    limb = bone.split("_")[0]
    if "twist" not in bone:
        return 1. if limb in ("upperarm", "thigh") else 0.
    return TWIST_AT[limb][int(bone.split("_")[2]) - 1]


def _between(points, a, b):
    d = b - a
    return (points - a) @ d / (d @ d)


def _spread(t, knots):
    """Share per knot [V,K] of a piecewise-linear blend over positions ``knots`` (increasing)."""
    out = np.zeros((len(t), len(knots)))
    for k in range(len(knots)):
        values = np.zeros(len(knots))
        values[k] = 1
        out[:, k] = np.interp(t, knots, values)
    return out


class Conversion:
    """Everything that depends on the skeleton: rest pose, new bones and weight transfer."""

    def __init__(self, definition: dict, identity: np.ndarray, body=None):
        if (definition.get("body") or {}).get("model") != "GNM Body":
            raise ValueError("the MetaHuman rig needs an avatar built with --body-model gnm")
        from .gnm_body import CONTROL, GNMBody
        g = body or GNMBody(correctives=False)
        _, (R, P) = g.evaluator(np.arange(1))(np.asarray(identity, np.float64), np.zeros((1, CONTROL, 3)), np.zeros((1, 3)))
        self.model, self.identity = g, np.asarray(identity, np.float64)
        # A known body height scales the avatar away from its GNM parameters.
        self.scale = float(definition["body"].get("height_scale", 1.0))
        P = P * self.scale
        self.combinations = {k["name"]: k["inputs"] for k in definition.get("correctives", [])}  # weight: their product
        self.names = [j["name"] for j in definition["joints"]]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.bind = np.array([j["bind"] for j in definition["joints"]], np.float64)
        self.rest = self.bind.copy()
        for i, n in enumerate(g.rig_names):
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = R[0, i], P[0, i]
            self.rest[self.index["gnm_" + n]] = m
        head = self.index["gnm_head"]
        for i, n in enumerate(self.names):
            if not n.startswith("gnm_"):
                self.rest[i] = self.rest[head] @ np.linalg.inv(self.bind[head]) @ self.bind[i]
        self.bones = [b for b, _ in hierarchy()]
        self.parent = dict(hierarchy())
        self.bone_index = {b: i for i, b in enumerate(self.bones)}
        self.driver = drivers() | {v: k for k, v in FACE.items() if v != "head"}
        self.driver |= {"FACIAL_C_FacialRoot": "gnm_head", "FACIAL_C_LowerLipRotation": "jaw"}
        self.floor = 0.
        self._place()

    def _place(self):
        at = lambda n: self.rest[self.index[n], :3, 3]
        p = {b: at(d) for b, d in self.driver.items()}
        p["root"] = np.zeros(3)
        p["spine_02"], p["spine_04"] = (p["spine_01"] + p["spine_03"]) / 2, (p["spine_03"] + p["spine_05"]) / 2
        p["neck_02"] = (p["neck_01"] + p["head"]) / 2
        for s, side in SIDES.items():
            for f in FINGERS[1:]:
                p[f"{f}_metacarpal_{s}"] = p[f"hand_{s}"] * .7 + p[f"{f}_01_{s}"] * .3
            for limb, (a, b) in LIMB.items():
                a, b = at(f"gnm_{side}_{a}"), at(f"gnm_{side}_{b}")
                for i, t in enumerate(TWIST_AT[limb], 1):
                    p[f"{limb}_twist_0{i}_{s}"] = a + t * (b - a)
        self.position = p
        frames = rest_frames(p)
        self.new_rest = np.stack([np.eye(4)] * len(self.bones))
        for b, i in self.bone_index.items():
            self.new_rest[i, :3, :3], self.new_rest[i, :3, 3] = frames[b], p[b]

    def set_floor(self, height):
        """Move the origin to the ground, where MetaHuman's root bone is."""
        self.floor = height
        for m in (self.rest, self.new_rest):
            m[:, 1, 3] -= height
        self.new_rest[self.bone_index["root"], 1, 3] = 0
        self.position = {b: self.new_rest[i, :3, 3] for b, i in self.bone_index.items()}

    def blend(self, joints, weights):
        """Per-vertex matrices [V,4,4] from the photographed pose to the A-pose."""
        move = self.rest @ np.linalg.inv(self.bind)
        return np.einsum("vk,vkab->vab", weights, move[joints])

    def transfer(self, points, joints, weights):
        """(bone ids [V,4], weights [V,4]) for vertices in the A-pose, and the largest weight sum dropped."""
        old = np.zeros((len(points), len(self.names)))
        np.add.at(old, (np.arange(len(points))[:, None], joints), weights)
        new = np.zeros((len(points), len(self.bones)))
        used = np.zeros(len(self.names), bool)

        def give(sources, bones, share):
            ids = [self.index[n] for n in sources]
            used[ids] = True
            total = old[:, ids].sum(1)
            for b, s in zip(bones, np.broadcast_to(share, (len(points), len(bones))).T):
                new[:, self.bone_index[b]] += total * s
        at = lambda b: self.position[b]
        give(["gnm_hips"], ["pelvis"], 1.)
        for source, a, b, end in (("gnm_spine_1", "spine_01", "spine_02", "spine_03"),
                                  ("gnm_spine_2", "spine_03", "spine_04", "spine_05"), ("gnm_neck", "neck_01", "neck_02", "head")):
            give([source], [a, b], _spread(_between(points, at(a), at(end)), [.25, .75]))
        give(["gnm_spine_3"], ["spine_05"], 1.)
        give(["gnm_head", "gnm_left_eye", "gnm_right_eye"], ["head"], 1.)
        for s, side in SIDES.items():
            j = f"gnm_{side}_"
            give([j + "shoulder"], [f"clavicle_{s}"], 1.)
            for limb, (a, _) in LIMB.items():
                # Each GNM helper goes to the bones whose shares of the limb's twist average to its own.
                bones = sorted((f"{limb}_{s}", f"{limb}_twist_01_{s}", f"{limb}_twist_02_{s}"), key=_share)
                shares = [_share(x) for x in bones]
                for source, twist in ((j + a, 0.), *((f"{j}{a}_twist_{i}", i / 4) for i in (1, 2, 3))):
                    give([source], bones, _spread(np.array([twist]), shares))
            give([j + "hand"], [f"hand_{s}"], 1.)
            for f in FINGERS:
                for i in (1, 2, 3):
                    give([f"{j}hand_{f}_{i}"] + ([f"{j}hand_{f}_4"] if i == 3 else []), [f"{f}_0{i}_{s}"], 1.)
            give([j + "foot"], [f"foot_{s}"], 1.)
            give([j + "toe_base"], [f"ball_{s}"], 1.)
        for source, bone in FACE.items():
            if source in self.index:
                give([source], [bone], 1.)
        if not used.all():
            raise ValueError("unmapped joints: " + ", ".join(np.array(self.names)[~used]))
        ids = np.argsort(-new, axis=1)[:, :4]
        top = np.take_along_axis(new, ids, 1)
        total = top.sum(1, keepdims=True)
        dropped = float((1 - total / np.maximum(new.sum(1, keepdims=True), 1e-9)).max())
        return ids.astype(np.uint16), (top / np.maximum(total, 1e-9)).astype(np.float32), dropped

    def pose(self, world):
        """GNM joint world matrices [J,4,4] in any pose -> MetaHuman bone world matrices [B,4,4]."""
        out = np.empty_like(self.new_rest)
        relative = world @ np.linalg.inv(self.rest)
        for b, i in self.bone_index.items():
            if b == "root":
                out[i] = self.new_rest[i]
                continue
            limb = b.split("_")[0]
            if limb in LIMB:
                own = self.index[f"gnm_{SIDES[b[-1]]}_{LIMB[limb][0]}"]
                out[i] = relative[own] @ self._twist(relative, own, _share(b)) @ self.new_rest[i]
            else:
                out[i] = relative[self.index[self.driver[b]]] @ self.new_rest[i]
        return out

    def _twist(self, relative, own, share):
        """Rotation about the limb joint by ``share`` of the limb's twist.

        GNM keeps a limb's own bone free of twist and gives its third helper 3/4 of it.
        """
        from scipy.spatial.transform import Rotation
        third = self.index[self.names[own] + "_twist_3"]
        turn = np.linalg.inv(relative[own])[:3, :3] @ relative[third][:3, :3]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(turn).as_rotvec() * share / .75).as_matrix()
        m[:3, 3] = self.rest[own, :3, 3] - m[:3, :3] @ self.rest[own, :3, 3]
        return m


def locals_of(world, bones, parent):
    index = {b: i for i, b in enumerate(bones)}
    return np.stack([world[i] if parent[b] is None else np.linalg.inv(world[index[parent[b]]]) @ world[i]
                     for i, b in enumerate(bones)])


class _Editor:
    """Appends arrays to a GLB document and drops whatever is no longer used."""

    def __init__(self, glb: GLB):
        self.doc, self.data, self.source = copy.deepcopy(glb.doc), bytearray(glb.bin), glb

    def view(self, data: bytes, target=None) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.data += data
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"]) - 1

    def array(self, values, kind, component=FLOAT, target=ARRAY_BUFFER) -> int:
        values = np.ascontiguousarray(values, {FLOAT: "<f4", 5123: "<u2"}[component])
        flat = values.reshape(len(values), -1)
        self.doc["accessors"].append({"bufferView": self.view(values.tobytes(), target), "componentType": component,
                                      "count": len(values), "type": kind, "min": flat.min(0).tolist(), "max": flat.max(0).tolist()})
        return len(self.doc["accessors"]) - 1

    def sparse(self, count, ids, values) -> int:
        acc = {"componentType": FLOAT, "count": int(count), "type": "VEC3", "min": [0.] * 3, "max": [0.] * 3}
        if not len(ids):  # Unreal rejects the whole primitive if an accessor has no data at all
            ids, values = [0], np.zeros((1, 3))
        values = np.ascontiguousarray(values, "<f4")
        acc["sparse"] = {"count": len(ids), "indices": {"bufferView": self.view(np.asarray(ids, "<u4").tobytes()),
                                                         "componentType": 5125},
                         "values": {"bufferView": self.view(values.tobytes())}}
        low, high = values.min(0), values.max(0)
        if len(ids) < count:
            low, high = np.minimum(low, 0), np.maximum(high, 0)
        acc["min"], acc["max"] = low.tolist(), high.tolist()
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def write(self, path: Path):
        doc = self.doc
        slots = []  # (holder, key) of every accessor reference
        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                slots += [(prim, "indices")] + [(d, k) for d in [prim["attributes"], *prim.get("targets", [])] for k in d]
        slots += [(s, "inverseBindMatrices") for s in doc["skins"]]
        slots += [(s, k) for a in doc.get("animations", []) for s in a["samplers"] for k in ("input", "output")]
        used = sorted({h[k] for h, k in slots})
        remap = {o: n for n, o in enumerate(used)}
        for h, k in slots:
            h[k] = remap[h[k]]
        doc["accessors"] = [doc["accessors"][i] for i in used]
        holders = [h for a in doc["accessors"] for h in ([a] if "bufferView" in a else []) +
                   ([a["sparse"]["indices"], a["sparse"]["values"]] if "sparse" in a else [])]
        holders += [i for i in doc.get("images", []) if "bufferView" in i]
        views, data, order = [], bytearray(), {}
        for h in holders:
            old = h["bufferView"]
            if old not in order:
                v = dict(doc["bufferViews"][old])
                start = v.get("byteOffset", 0)
                data += b"\0" * (-len(data) % 4)
                blob = self.data[start:start + v["byteLength"]]
                v["byteOffset"] = len(data)
                data += blob
                order[old] = len(views)
                views.append(v)
            h["bufferView"] = order[old]
        data += b"\0" * (-len(data) % 4)
        doc["bufferViews"], doc["buffers"] = views, [{"byteLength": len(data)}]
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        partial = path.with_suffix(".partial")
        with partial.open("wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(data)))
            f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
            f.write(struct.pack("<II", len(data), 0x004E4942) + data)
        partial.replace(path)


def _node_world(nodes, locals_, order, parent):
    world = {}
    for i in order:
        world[i] = locals_[i] if parent.get(i) is None else world[parent[i]] @ locals_[i]
    return world


def _trs(node, translation=None, rotation=None):
    from scipy.spatial.transform import Rotation
    m = np.eye(4)
    q = node.get("rotation", [0, 0, 0, 1]) if rotation is None else rotation
    m[:3, :3] = Rotation.from_quat(q).as_matrix() * np.asarray(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0]) if translation is None else translation
    return m


def convert(avatar_glb: Path, definition: dict, identity, out_dir: Path, *, bake_face=True, body=None) -> dict:
    glb = GLB.load(avatar_glb)
    if len(glb.doc.get("skins", [])) != 1:
        raise ValueError("the avatar must have one skin")
    c = Conversion(definition, identity, body)
    ed = _Editor(glb)
    doc, old_nodes = ed.doc, glb.doc["nodes"]
    joint_nodes = glb.doc["skins"][0]["joints"]
    node_names = [old_nodes[i]["name"] for i in joint_nodes]
    if node_names != c.names:
        raise ValueError("avatar.glb and avatar.json have different joints")

    parts = []
    for node in old_nodes:
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        for prim in mesh["primitives"]:
            a = glb.accessor
            attrs = prim["attributes"]
            joints, weights = a(attrs["JOINTS_0"]).astype(np.int64), a(attrs["WEIGHTS_0"]).astype(np.float64)
            weights /= np.maximum(weights.sum(1, keepdims=True), 1e-9)
            blend = c.blend(joints, weights)
            v = a(attrs["POSITION"]).astype(np.float64)
            parts.append({"mesh": mesh, "prim": prim, "joints": joints, "weights": weights, "blend": blend, "old": v,
                          "new": np.einsum("vab,vb->va", blend[:, :3, :3], v) + blend[:, :3, 3]})
    if not parts:
        raise ValueError("the avatar has no skinned mesh")
    floor = min(p["new"][:, 1].min() for p in parts)
    c.set_floor(floor)
    face = _face_motion(definition, c) if bake_face else {}
    dropped, baked = 0., set()
    for p in parts:
        p["new"][:, 1] -= floor
        prim, n, turn = p["prim"], len(p["new"]), p["blend"][:, :3, :3]
        rotate = lambda x, ids=slice(None): np.einsum("vab,vb->va", turn[ids], x)
        unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        attrs = prim["attributes"]
        ids, weights, lost = c.transfer(p["new"], p["joints"], p["weights"])
        p["bones"], p["bone_weights"], dropped = ids, weights, max(dropped, lost)
        normals = unit(rotate(glb.accessor(attrs["NORMAL"]).astype(np.float64)))
        attrs["POSITION"], attrs["NORMAL"] = ed.array(p["new"], "VEC3"), ed.array(normals, "VEC3")
        attrs["JOINTS_0"], attrs["WEIGHTS_0"] = ed.array(ids, "VEC4", 5123), ed.array(weights, "VEC4")
        if "TANGENT" in attrs:
            t = glb.accessor(attrs["TANGENT"]).astype(np.float64)
            attrs["TANGENT"] = ed.array(np.column_stack([unit(rotate(t[:, :3])), t[:, 3]]), "VEC4")
        names = list(p["mesh"].get("extras", {}).get("targetNames", []))
        targets = []
        for t in prim.get("targets", []):
            targets.append({k: glb.sparse_accessor(t[k]) for k in t})
        for control, skin in face.items():
            moved = np.isin(p["joints"], skin["joints"]) & (p["weights"] > 0)
            if not moved.any():
                continue
            offset = np.zeros((n, 3))
            if control in names:
                i, d = targets[names.index(control)]["POSITION"]
                offset[i] = d
            s = np.einsum("vk,vkab->vab", p["weights"], skin["matrices"][p["joints"]])
            delta = np.einsum("vab,vb->va", s[:, :3, :3], p["old"] + offset) + s[:, :3, 3] - p["old"]
            where = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-6)
            if not len(where):
                continue
            entry = {"POSITION": (where, delta[where])}
            if targets and "NORMAL" in targets[0]:
                old = targets[names.index(control)]["NORMAL"] if control in names else (np.zeros(0, int), np.zeros((0, 3)))
                entry["NORMAL"] = old
            if control in names:
                targets[names.index(control)] = entry
            else:
                names.append(control)
                targets.append(entry)
            baked.add(control)
        if targets:
            prim["targets"] = [{k: ed.sparse(n, i, rotate(np.asarray(d, np.float64), i) if len(i) else d)
                                for k, (i, d) in t.items()} for t in targets]
        p["shapes"] = names if targets else []

    doc["meshes"] = _merge(parts, ed)
    # Unreal turns materials of the same name into one, texture included.
    taken = set()
    for i, m in enumerate(doc["materials"]):
        if m.get("name", "") in taken | {""}:
            user = next((n["name"] for n in old_nodes if "mesh" in n and any(
                p["material"] == i for p in glb.doc["meshes"][n["mesh"]]["primitives"])), "material")
            m["name"] = user if user not in taken else f"{user}_{i}"
        taken.add(m["name"])
    # Nodes: bones first, then the mesh nodes.
    nodes = []
    for b, m in zip(c.bones, locals_of(c.new_rest, c.bones, c.parent)):
        nodes.append({"name": b, "translation": m[:3, 3].tolist(), "rotation": quat_from_matrix(m[:3, :3]).tolist()})
        if c.parent[b] is not None:
            nodes[c.bone_index[c.parent[b]]].setdefault("children", []).append(len(nodes) - 1)
    roots = [0]
    for i, mesh in enumerate(doc["meshes"]):
        roots.append(len(nodes))
        nodes.append({"name": mesh["name"], "mesh": i, "skin": 0})
    doc["nodes"], doc["scenes"], doc["scene"] = nodes, [{"nodes": roots}], 0
    inverse = np.linalg.inv(c.new_rest).transpose(0, 2, 1).reshape(-1, 16)
    inverse[:, [3, 7, 11]], inverse[:, 15] = 0, 1
    doc["skins"] = [{"name": "metahuman", "joints": list(range(len(c.bones))), "skeleton": 0,
                     "inverseBindMatrices": ed.array(inverse, "MAT4", target=None)}]
    doc["animations"] = [_animation(glb, a, c, ed) for a in glb.doc.get("animations", [])]
    if not doc["animations"]:
        del doc["animations"]
    doc["asset"].setdefault("extras", {}).update(rig="metahuman_map.json", skeleton="MetaHuman body, vhuman positions")
    out_dir.mkdir(parents=True, exist_ok=True)
    ed.write(out_dir / "avatar_metahuman.glb")
    report = {"bones": len(c.bones), "height_m": round(max(p["new"][:, 1].max() for p in parts), 4),
              "largest_weight_dropped": round(dropped, 4), "pose_error": parity(c, parts),
              "joint_motion_baked_into_morphs": sorted(baked)}
    (out_dir / "metahuman_map.json").write_text(json.dumps(mapping(c) | {"report": report}, indent=1))
    return report


def _merge(parts, ed) -> list[dict]:
    """One body and one face mesh, as MetaHuman has.

    Unreal's importer discards all morph target names if two meshes share one, so everything
    that carries face shapes has to be in the same mesh. glTF then wants the same list of
    targets on each of its primitives; missing ones are empty.
    """
    face = [p for p in parts if not p["mesh"]["name"].startswith(("body", "garment", "hair"))]
    body = [p for p in parts if p["mesh"]["name"].startswith(("body", "garment", "hair"))]
    if any(p["shapes"] for p in body):
        raise ValueError("body, garment and hair meshes must not have morph targets")
    names = list(dict.fromkeys(n for p in face for n in p["shapes"]))
    for p in face:
        prim, have = p["prim"], dict(zip(p["shapes"], p["prim"].get("targets", [])))
        empty = {}
        targets = []
        for n in names:
            t = dict(have.get(n, {}))
            for k in ("POSITION", "NORMAL"):
                if k not in t:
                    if k not in empty:
                        empty[k] = ed.sparse(len(p["new"]), [], [])
                    t[k] = empty[k]
            targets.append({k: t[k] for k in ("POSITION", "NORMAL")})
        if targets:
            prim["targets"] = targets
    out = [{"name": "body", "primitives": [p["prim"] for p in body]}] if body else []
    if face:
        out.append({"name": "face", "primitives": [p["prim"] for p in face]})
        if names:
            out[-1] |= {"weights": [0.] * len(names), "extras": {"targetNames": names}}
    return out


def _face_motion(definition, c) -> dict:
    """Skin matrices in the original pose for each face control that moves joints (jaw, eyes, tongue)."""
    from ..rig.rigdef import euler_matrix
    moves = {}
    for e in definition["joint_matrix"]:
        if e["input"].startswith(("head", "corr_")) or e["joint"] in ("neck", "head"):
            continue
        moves.setdefault(e["input"], {}).setdefault(e["joint"], {})[e["attr"]] = e["value"]
    joints = definition["joints"]
    out = {}
    for control, change in moves.items():
        world, touched = {}, set()
        for i, j in enumerate(joints):
            if j["name"].startswith("gnm_"):
                world[j["name"]] = c.bind[i]
                continue
            d = change.get(j["name"], {})
            local = np.eye(4)
            local[:3, :3] = np.asarray(j["rest_rotation"]) @ euler_matrix(*[d.get(k, 0.) for k in ("rx", "ry", "rz")])
            local[:3, :3] *= j.get("rest_scale", 1.)
            local[:3, 3] = np.asarray(j["rest_translation"]) + [d.get(k, 0.) for k in ("tx", "ty", "tz")]
            world[j["name"]] = world[j["parent"]] @ local
            if d or j["parent"] in touched:
                touched.add(j["name"])
        matrices = np.stack([world[j["name"]] for j in joints]) @ np.linalg.inv(c.bind)
        still = [i for i, j in enumerate(joints) if j["name"] not in touched]
        matrices[still] = np.eye(4)
        out[control] = {"matrices": matrices, "joints": [c.index[n] for n in touched]}
    return out


def _animation(glb, animation, c, ed) -> dict:
    """Bake one GNM joint animation onto the new bones at its own key times."""
    nodes = glb.doc["nodes"]
    joint_nodes = glb.doc["skins"][0]["joints"]
    parent = {k: i for i, n in enumerate(nodes) for k in n.get("children", [])}
    tracks = {}
    for ch in animation["channels"]:
        s = animation["samplers"][ch["sampler"]]
        if ch["target"]["path"] in ("rotation", "translation"):
            tracks[ch["target"]["node"], ch["target"]["path"]] = (glb.accessor(s["input"]).ravel(), glb.accessor(s["output"]))
    if not tracks:
        raise ValueError("the avatar's animation moves no joints")
    times = np.unique(np.concatenate([t for t, _ in tracks.values()]))
    from scipy.spatial.transform import Rotation, Slerp

    def sample(node, path):
        if (node, path) not in tracks:
            return None
        t, v = tracks[node, path]
        at = np.clip(times, t[0], t[-1])
        if path == "translation":
            return np.stack([np.interp(at, t, v[:, k]) for k in range(3)], 1)
        return np.repeat(v[:1], len(at), 0) if len(t) == 1 else Slerp(t, Rotation.from_quat(v))(at).as_quat()
    chain, seen = [], set()
    for i in joint_nodes:
        line = []
        while i is not None and i not in seen:
            line.append(i)
            seen.add(i)
            i = parent.get(i)
        chain += line[::-1]
    sampled = {i: (sample(i, "translation"), sample(i, "rotation")) for i in chain}
    lift = np.eye(4)
    lift[1, 3] = -c.floor
    locals_ = []
    for k in range(len(times)):
        world = _node_world(nodes, {i: _trs(nodes[i], *[None if x is None else x[k] for x in sampled[i]]) for i in chain},
                            chain, parent)
        locals_.append(locals_of(c.pose(lift @ np.stack([world[i] for i in joint_nodes])), c.bones, c.parent))
    locals_ = np.stack(locals_)
    clock = ed.array(times[:, None], "SCALAR", target=None)
    out = {"name": animation.get("name", "motion"), "samplers": [], "channels": []}

    def add(bone, path, values, kind):
        out["channels"].append({"sampler": len(out["samplers"]), "target": {"node": bone, "path": path}})
        out["samplers"].append({"input": clock, "output": ed.array(values, kind, target=None), "interpolation": "LINEAR"})
    for b, i in c.bone_index.items():
        if b == "root":
            continue
        q = np.stack([quat_from_matrix(m[:3, :3]) for m in locals_[:, i]])
        flip = np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])
        add(i, "rotation", q * flip[:, None], "VEC4")
        if b == "pelvis":
            add(i, "translation", locals_[:, i, :3, 3], "VEC3")
    return out


def parity(c: Conversion, parts, poses=12, seed=0) -> dict:
    """Vertex distance between the GNM-skinned and the converted avatar over random body poses, in millimetres."""
    from .gnm_body import CONTROL
    rng = np.random.default_rng(seed)
    pick = [rng.choice(len(p["new"]), min(len(p["new"]), 3000), replace=False) for p in parts]
    turns = rng.normal(0, .25, (poses, CONTROL, 3))
    straight = turns.copy()
    straight[..., 2] = 0  # bone-aligned Z is the twist axis
    inverse = np.linalg.inv(c.rest)
    head = c.index["gnm_head"]
    out = {}
    for label, pose in (("bend", straight), ("bend_and_twist", turns)):
        _, (R, P) = c.model.evaluator(np.arange(1))(c.identity, pose, np.zeros((poses, 3)))
        errors = []
        for k in range(poses):
            world = c.rest.copy()
            for i, n in enumerate(c.model.rig_names):
                world[c.index["gnm_" + n], :3, :3], world[c.index["gnm_" + n], :3, 3] = R[k, i], P[k, i] * c.scale - [0, c.floor, 0]
            for i, n in enumerate(c.names):
                if not n.startswith("gnm_"):
                    world[i] = world[head] @ inverse[head] @ c.rest[i]
            old, new = world @ inverse, c.pose(world) @ np.linalg.inv(c.new_rest)
            for p, ids in zip(parts, pick):
                v = np.column_stack([p["new"][ids], np.ones(len(ids))])
                a = np.einsum("vk,vkab,vb->va", p["weights"][ids], old[p["joints"][ids]], v)
                b = np.einsum("vk,vkab,vb->va", p["bone_weights"][ids], new[p["bones"][ids].astype(int)], v)
                errors.append(np.linalg.norm((a - b)[:, :3], axis=1) * 1000)
        e = np.concatenate(errors)
        out[label] = {"mean_mm": round(float(e.mean()), 3), "p99_mm": round(float(np.quantile(e, .99)), 3),
                      "max_mm": round(float(e.max()), 2)}
    return out


def mapping(c: Conversion) -> dict:
    bones = []
    for b, i in c.bone_index.items():
        limb = b.split("_")[0]
        source = f"gnm_{SIDES[b[-1]]}_{LIMB[limb][0]}" if limb in LIMB else c.driver.get(b)
        entry = {"metahuman": b, "parent": c.parent[b], "source": source}
        if limb in LIMB:
            entry["twist_share"] = round(_share(b), 3)
        if source:
            # bone world rotation = source world rotation @ this
            r = c.rest[c.index[source], :3, :3]
            r = r / np.cbrt(np.linalg.det(r))
            entry["offset_rotation_xyzw"] = quat_from_matrix(r.T @ c.new_rest[i, :3, :3]).tolist()
        bones.append(entry)
    return {"format": "vhuman-metahuman-map", "version": 1,
            "units": "metres, +Y up, face +Z (glTF); Unreal's glTF importer converts to cm, Z up",
            "rest_pose": "neutral A-pose of the fitted body", "bones": bones, "arkit_to_metahuman_curves": ARKIT_CURVES,
            "combination_shapes": c.combinations,
            "face": "Morph targets have ARKit names and include the jaw, eye and tongue motion. Drive either the "
                    "morph targets or the FACIAL_* bones, not both.",
            "not_included": ["corrective helper bones", "toe bones", "RigLogic face bones and DNA"]}


def convert_folder(folder: Path, **kw) -> dict:
    """Convert the finished avatar in ``heads/ID/body``."""
    folder = Path(folder)
    for name in ("avatar.glb", "avatar.json"):
        if not (folder / name).is_file():
            raise ValueError(f"no finished body avatar in {folder}; run the body command first")
    definition = json.loads((folder / "avatar.json").read_text())
    if (definition.get("body") or {}).get("model") != "GNM Body":
        raise ValueError("the MetaHuman rig needs an avatar built with --body-model gnm")
    with np.load(folder / "gnm_body.npz", allow_pickle=False) as z:
        identity = z["identity"]
    return convert(folder / "avatar.glb", definition, identity, folder, **kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="body folder of a head built with --body-model gnm")
    ap.add_argument("--bones-only-face", action="store_true", help="leave jaw, eye and tongue motion out of the morph targets")
    a = ap.parse_args(argv)
    print(json.dumps(convert_folder(a.folder, bake_face=not a.bones_only_face)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
