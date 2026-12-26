"""How far is SAM 3D Body plus the GNM fit from a body that is known exactly?

GNM bodies of random shape and pose are rendered from cameras at known distances, prepared like a photo, run through
SAM 3D Body and fitted with GNM Body, then compared with the truth. Needs PyTorch and Blender.

  make DIR      truth.npz and one mesh per subject
  render DIR    Blender pictures, then images/ and runs.tsv for SAM 3D Body
  score DIR     reads DIR/sam/{variant}_{n}.glb.json, writes report.json

Renders are not photos: skin and clothes are flat colours, and the clothes are tight.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .gnm_body import CONTROL, GNMBody

FLIP = np.array([1., -1., -1.])   # y-up world to SAM 3D Body camera axes
SIZE = (1536, 2048)               # render width, height
DISTANCES = (2.5, 8.)             # camera distance range in metres


def rotvec_matrix(v):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(v).as_matrix()


def similarity(source, target):
    """``source`` moved, turned and scaled onto ``target`` (both [N,3])."""
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= sign
    s[-1] *= sign
    return s.sum() / max((a ** 2).sum(), 1e-12) * a @ u @ vt + target.mean(0)


def distance(a, b) -> float:
    return float(np.linalg.norm(a - b, axis=-1).mean())


class Bodies:
    def __init__(self):
        from .gnm_runner import Fitter
        self.fit = Fitter("cpu")
        self.g = GNMBody()
        self.names = list(self.g.joint_names)
        self.evaluate = self.g.evaluator()

    def joint(self, name):
        return self.names.index(name)

    def pose(self, identity, rotations):
        v, (_, p) = self.evaluate(identity, rotations[None], np.zeros((1, 3)))
        return v[0], p[0, :CONTROL]

    def identity(self, rng, spread=1.):
        fit = self.fit
        z = np.clip(rng.standard_normal(len(fit.ids)), -2, 2) * spread
        z[fit.skel + len(self.g.groups["body"]):] *= .5   # hands and face vary less
        return fit.identity(z)

    def hinge(self, identity, rotations, joint, end, direction, angle):
        """Bend ``joint`` by ``angle`` about whichever local axis moves ``end`` furthest along ``direction``."""
        best = None
        for axis in range(3):
            for sign in (1, -1):
                trial = rotations.copy()
                trial[self.joint(joint), axis] += sign * angle
                gain = float(self.pose(identity, trial)[1][self.joint(end)] @ direction)
                if best is None or gain > best[0]:
                    best = gain, trial
        return best[1]

    def random_pose(self, rng, identity, posed: bool):
        r = rng.standard_normal((CONTROL, 3)) * .03
        r[[i for i, n in enumerate(self.names) if "_hand_" in n or n.endswith("_eye")]] *= 0
        for side in ("left", "right"):
            for name, spread in (("arm", .45 if posed else .1), ("shoulder", .08), ("leg", .2 if posed else .04)):
                r[self.joint(f"{side}_{name}")] += rng.standard_normal(3) * spread
            r = self.hinge(identity, r, f"{side}_elbow", f"{side}_hand", np.array([0., 0., 1.]),
                           rng.uniform(0, 1.6 if posed else .3))
            r = self.hinge(identity, r, f"{side}_knee", f"{side}_foot", np.array([0., 0., -1.]),
                           rng.uniform(0, .7 if posed else .05))
        return r


def colours(g: GNMBody, vertices, rng) -> np.ndarray:
    """Flat skin, hair, eyes, shirt, trousers and shoes by the joint each vertex follows most."""
    weights = g.data["deformation_rig/skinning_weights"]
    names = np.array(g.rig_names)[weights.argmax(0)]
    skin = np.array([(.55, .36, .27), (.72, .52, .40), (.38, .23, .16), (.80, .62, .50)][rng.integers(4)])
    hair = np.array([(.05, .035, .025), (.18, .10, .05), (.35, .33, .31)][rng.integers(3)])
    shirt, trousers, shoes = rng.uniform(.04, .6, 3), rng.uniform(.02, .35, 3), rng.uniform(.01, .15, 3)
    out = np.tile(skin, (len(vertices), 1))
    has = lambda *words: np.array([any(w in n for w in words) for n in names])
    out[has("hips", "spine", "shoulder", "_arm") & ~has("forearm")] = shirt
    if rng.random() < .7:   # long sleeves
        out[has("elbow", "forearm")] = shirt
    out[has("_leg", "knee")] = trousers
    out[has("_foot", "toe")] = shoes
    eyes = has("_eye")
    head = has("head") | eyes
    if eyes.any():
        level, front = vertices[eyes, 1].mean(), vertices[eyes, 2].mean()
        above = head & (vertices[:, 1] > level + .055)
        behind = head & (vertices[:, 2] < front - .075) & (vertices[:, 1] > level - .04)
        out[above | behind] = hair
        out[eyes] = (.75, .73, .70)
        iris = np.zeros_like(eyes)
        for side in (vertices[:, 0] > 0, vertices[:, 0] <= 0):
            ball = eyes & side
            if ball.any():
                tip = vertices[ball][vertices[ball, 2].argmax()]
                iris |= ball & (np.linalg.norm(vertices - tip, axis=1) < .0065)
        out[iris] = (.04, .025, .02)
    return out.astype(np.float32)


def make(out: Path, count: int, seed: int, photos: int = 1) -> None:
    """``count`` subjects with ``photos`` pictures each: one shape, a new pose, camera and clothes per picture."""
    b, rng = Bodies(), np.random.default_rng(seed)
    (out / "mesh").mkdir(parents=True, exist_ok=True)
    truth = {k: [] for k in ("identity", "rotations", "vertices", "joints", "cam_t", "focal", "yaw", "posed", "subject")}
    for n in range(count * photos):
        posed = n % 3 == 2
        if n % photos == 0:
            identity = b.identity(rng)
        rotations = b.random_pose(rng, identity, posed)
        vertices, joints = b.pose(identity, rotations)
        yaw = rng.uniform(-.6, .6)
        turn = rotvec_matrix([0, yaw, 0])
        vertices, joints = vertices @ turn.T, joints @ turn.T
        floor = vertices[:, 1].min()
        height = vertices[:, 1].max() - floor
        lift = np.array([-vertices[:, 0].mean(), -floor, -vertices[:, 2].mean()])
        vertices, joints = vertices + lift, joints + lift
        away = float(np.exp(rng.uniform(*np.log(DISTANCES))))
        camera = np.array([rng.uniform(-.15, .15), height * rng.uniform(.45, .85), away])
        # The person fills most of the picture's height.
        pixels = .72 * SIZE[1] * away / max(height, 1.)
        # Lens shift, so that the middle of the person is in the middle of the picture.
        shift = (height / 2 - camera[1]) * pixels / away / max(SIZE)
        sun = rng.uniform((-.9, -.2), (.2, .9))
        np.savez(out / "mesh" / f"{n:03d}.npz", vertices=vertices.astype(np.float32),
                 faces=b.g.data["triangles"].astype(np.int32), colours=colours(b.g, vertices, rng),
                 camera=camera, shift=shift, focal=pixels, size=SIZE, sun=sun, strength=rng.uniform(2., 4.))
        for key, value in (("identity", identity), ("rotations", rotations), ("vertices", vertices.astype(np.float32)),
                           ("joints", joints), ("cam_t", camera * (-1, 1, 1)), ("focal", pixels), ("yaw", yaw),
                           ("posed", posed), ("subject", n // photos)):
            truth[key].append(value)
    np.savez_compressed(out / "truth.npz", **{k: np.stack(v) for k, v in truth.items()})
    heights = [float(v[:, 1].max() - v[:, 1].min()) for v in truth["vertices"]]
    print(f"{count} subjects, {photos} picture(s) each, standing height {min(heights):.2f} to {max(heights):.2f} m")


def canvas(render: Image.Image):
    """The picture as job.py gives it to SAM 3D Body: (768x1280 RGBA, bounding box, scale)."""
    from .job import _bounds
    rgba = render.convert("RGBA")
    person = rgba.crop(_bounds(np.asarray(rgba)[..., 3] > 127))
    scale = min(704 / person.width, 1176 / person.height)
    size = (max(1, round(person.width * scale)), max(1, round(person.height * scale)))
    person = person.convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
    page = Image.new("RGBA", (768, 1280), (0, 0, 0, 0))
    page.paste(person, ((768 - size[0]) // 2, (1280 - size[1]) // 2))
    return page, _bounds(np.asarray(page)[..., 3] > 127), scale


def render(out: Path, blender: str) -> None:
    from .posture import focal
    subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                    str(Path(__file__).with_name("estimation_render.py")), "--", str(out)], check=True,
                   stdout=subprocess.DEVNULL)
    truth = np.load(out / "truth.npz")
    (out / "images").mkdir(exist_ok=True)
    rows = []
    for n, pixels in enumerate(truth["focal"]):
        picture = Image.open(out / "render" / f"{n:03d}.png")
        alpha = np.asarray(picture)[..., 3] > 127
        if alpha[[0, -1]].any() or alpha[:, [0, -1]].any():
            print(f"warning: subject {n} touches the edge of its picture")
        page, bbox, scale = canvas(picture)
        page.save(out / "images" / f"{n:03d}.png")
        # With several pictures per subject only the focal length the pipeline assumes is run.
        single = "subject" not in truth or len(set(truth["subject"].tolist())) == len(truth["focal"])
        for variant, value in (("assumed", focal(*page.size)), ("true", float(pixels) * scale))[:2 if single else 1]:
            rows.append([variant, f"{n:03d}", f"{value:.1f}", *map(str, bbox)])
    (out / "runs.tsv").write_text("".join(" ".join(r) + "\n" for r in rows))
    print(f"{len(truth['focal'])} pictures, {len(rows)} SAM 3D Body runs listed in {out / 'runs.tsv'}")


def score_one(b: Bodies, truth, n, vertices, joints, identity, rest_cache) -> dict:
    """Errors in metres of one estimate against subject ``n``."""
    body = [i for i, name in enumerate(b.names) if "_hand_" not in name and not name.endswith("_eye")]
    hips = b.joint("hips")
    tv, tj = truth["vertices"][n].astype(np.float64), truth["joints"][n]
    v, j = vertices - joints[hips], joints - joints[hips]
    tv, tj = tv - tj[hips], tj - tj[hips]

    def rest(ident):
        r = b.pose(ident, np.zeros((CONTROL, 3)))[0]
        return r - r.mean(0)
    if n not in rest_cache:
        rest_cache[n] = rest(truth["identity"][n]), rest(np.zeros(b.g.identity_dim))
    true_rest, mean_rest = rest_cache[n]
    est_rest = rest(identity)
    tall = lambda r: float(r[:, 1].max() - r[:, 1].min())
    fingers = []
    for side in ("left", "right"):
        wrist = b.joint(f"{side}_hand")
        ids = [i for i, name in enumerate(b.names) if name.startswith(f"{side}_hand_")]
        fingers.append(distance(j[ids] - j[wrist], tj[ids] - tj[wrist]))
    limbs = lambda *words: [i for i, name in enumerate(b.names) if name.split("_", 1)[-1] in words]
    return {"joint": distance(j[body], tj[body]), "joint_aligned": distance(similarity(j[body], tj[body]), tj[body]),
            "vertex": distance(v, tv), "vertex_aligned": distance(similarity(v, tv), tv),
            "hands": distance(j[limbs("hand")], tj[limbs("hand")]),
            "feet": distance(j[limbs("foot")], tj[limbs("foot")]),
            "fingers": float(np.mean(fingers)),
            "shape": distance(est_rest, true_rest),
            "shape_scaled": distance(similarity(est_rest, true_rest), true_rest),
            "shape_of_average_body": distance(mean_rest, true_rest),
            "height": abs(tall(est_rest) - tall(true_rest)),
            "height_of_average_body": abs(tall(mean_rest) - tall(true_rest))}


def score(out: Path) -> None:
    from . import mhr
    from .gnm_backend import decode
    from .model import GNM
    from .posture import straighten
    b = Bodies()
    truth = np.load(out / "truth.npz")
    assets = GNM.resolve_assets()
    hips, report, rest_cache = b.joint("hips"), {}, {}
    metas = {}
    for variant in ("assumed", "true"):
        for n in range(len(truth["focal"])):
            path = out / "sam" / f"{variant}_{n:03d}.glb.json"
            if path.is_file():
                metas[variant, n] = json.loads(path.read_text())
    if not metas:
        raise SystemExit(f"no SAM 3D Body results in {out / 'sam'}")
    keys, params, shapes = [], [], []
    for (variant, n), meta in metas.items():
        p, shape = np.asarray(meta["model_params"], np.float32), np.asarray(meta["shape"], np.float32)
        keys.append((variant, n, "as estimated")), params.append(p), shapes.append(shape)

        def small(batch, shape=shape):
            _, states, rig, _ = mhr.decode(assets, batch, shape, backend="cpu", threads=8, skeleton_only=True)
            return states, list(rig["names"])
        diagonal = float(np.hypot(meta["image"]["width"], meta["image"]["height"]))
        fixed, _ = straighten(p, small, "auto", float(meta["focal_px"]) / diagonal)
        keys.append((variant, n, "posture corrected")), params.append(fixed), shapes.append(shape)
    print(f"fitting GNM Body to {len(keys)} estimates", flush=True)
    vertices, state, rig, fit_report = decode(assets, np.stack(params), np.stack(shapes), backend="cpu")
    np.savez_compressed(out / "estimates.npz", keys=np.array([" ".join(map(str, k)) for k in keys]),
                        vertices=vertices.astype(np.float32), joints=state[:, :CONTROL, :3].astype(np.float32),
                        identity=rig["gnm"]["identity"])
    scores = {}
    for i, (variant, n, posture) in enumerate(keys):
        scores.setdefault(f"{variant} focal, {posture}", {})[n] = score_one(
            b, truth, n, vertices[i].astype(np.float64), state[i, :CONTROL, :3].astype(np.float64),
            rig["gnm"]["identity"][i], rest_cache)
    for name, rows in scores.items():
        groups = {"all": list(rows), "standing": [n for n in rows if not truth["posed"][n]],
                  "posed": [n for n in rows if truth["posed"][n]]}
        report[name] = {g: {k: round(1000 * float(np.mean([rows[n][k] for n in ids])), 1) for k in rows[ids[0]]}
                        | {"subjects": len(ids)} for g, ids in groups.items() if ids}
    result = {"unit": "mm, mean over subjects", "gnm_fit_to_mhr_mm": round(1000 * fit_report["conversion_error_m"]["mean"], 1),
              "results": report, "per_subject": {k: {str(n): r for n, r in v.items()} for k, v in scores.items()}}
    (out / "report.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"gnm_fit_to_mhr_mm": result["gnm_fit_to_mhr_mm"], "results": report}, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("make", "render", "score"))
    ap.add_argument("directory", type=Path)
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--photos", type=int, default=1, help="pictures per subject (make)")
    ap.add_argument("--blender", default=os.environ.get("VHUMAN_BLENDER",
                                                          str(Path.home() / "local/blender-5.2.2-linux-x64/blender")))
    args = ap.parse_args(argv)
    out = args.directory.resolve()
    if args.command == "make":
        make(out, args.count, args.seed, args.photos)
    elif args.command == "render":
        render(out, args.blender)
    else:
        score(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
