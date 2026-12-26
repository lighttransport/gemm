# vhuman full-body avatar

`body` extends an existing **rigged** vhuman head into one skinned avatar:

1. Qwen-Image 2.1 makes a 768 × 1280 transparent, full-length A-pose image,
   conditioned on that head's portrait. A silhouette gate rejects tiny or
   cropped people before reconstruction.
2. The local SAM 3D Body runner extracts a full-body MHR mesh with an explicit
   alpha-derived bounding box. Its JSON sidecar includes the decoded 204 pose
   and 45 identity parameters needed to reproduce the *same* MHR bind pose.
3. Pixal3D reconstructs a textured full-body reference. The source photograph
   supplies visible texels; Pixal3D supplies colour for unseen body surfaces.
4. The existing facial skin, facial controls, expression morphs, ML deformer and
   wrinkle maps attach to MHR's head joint using facial landmarks. The MHR
   head surface is trimmed at the neck; the fitted facial neck blends toward
   the body surface.
5. Optional SAM 3 masks isolate garments for separate Pixal3D meshes. Each
   mesh is shaped to the body (see [Garment fit](#garment-fit)), inherits nearby
   skin weights, and is rejected if its outline does not match the picture. The
   textured body remains usable.

The [MHR native rig](https://github.com/facebookresearch/MHR) is the body
template because [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)
predicts that rig directly. A second automatic rig fit would discard its
joint hierarchy and weights. [Pixal3D](https://github.com/TencentARC/Pixal3D)
provides appearance and extra geometry; its meshes do not carry a body skin.

## Rigging decision

Use the MHR template predicted by SAM 3D Body as the animation skeleton. The
local MHR model exposes the same 127-joint hierarchy, per-vertex skin weights,
identity shape and predicted pose. Re-evaluating those parameters yields bind
transforms matching the extracted mesh (the CPU sample differed by at most
1.07 micrometres). The facial rig can therefore attach below `mhr_c_head`
without fitting a second body skeleton. The exporter retains the MHR joint
scales; omitting them changes the bind pose.

For separate clothes, project the image mask onto the MHR surface, align the
Pixal3D reconstruction to that region, then transfer nearby MHR skin weights.
This makes clothes follow the body in the same GLB and USD skeleton. Registration
is gated by surface distance and falls back to the painted body mesh when it is
poor. A general auto-rigger remains useful for characters with no MHR estimate,
but adds a second skeleton fit and an uncertain animation retarget for this
pipeline. For high quality body animation, the next step is runtime MHR pose
correctives and garment collision handling; interchange exports currently bake
the predicted pose correctives into the bind mesh.

Run from the repository root:

```sh
python3 -m server.vhuman.cli body --head HEAD_ID --quality standard \
  --outfit "blue shirt, dark trousers and shoes" --garments shirt,pants,shoes
```

To use an existing head-to-toe photo instead of a generated image, pass
`--body-image`; Qwen is then not needed:

```sh
python3 -m server.vhuman.cli body --head HEAD_ID --body-image photo.jpg \
  --garments jacket,pants,shoes
```

A transparent background is kept. Otherwise SAM 3 cuts out the largest person,
or RMBG if the SAM 3 files are missing (RMBG keeps every foreground object). The
person must not touch the photo's edge and must be at least 256 pixels tall.
`--outfit`, `--seed`, `--steps` and `--qwen-preset` have no effect with a photo.
If the photo has no colour, the Pixal3D body and garment colours are made neutral
too, because Pixal3D otherwise invents hues. Shoes, gloves and other pairs keep
every SAM 3 instance, since left and right can be returned separately.
A head made by `portrait-reconstruct` can be used directly.
This is a command-line option only: the HTTP API does not accept it, so web
clients cannot make the server open local files.

`--qwen-preset auto` is the default: it selects `low8` when less than 15,000 MiB
of GPU memory is free, or `fast12` otherwise. The CLI, job request and rig page
also accept an explicit `low8` or `fast12` choice.

The server accepts `POST /v1/jobs` with `{"kind":"body","head_id":"..."}`
and optional `outfit`, `quality`, `seed`, `steps`, `qwen_preset`, and `garments`
fields. The rig page has the same controls and can preview body poses with
facial speech.
The local body checkpoint directory defaults to `/mnt/disk1/models/sam3d-body`;
override it with `--sam3d-body-model` on the CLI or server. Optional garment
segmentation uses a separate SAM 3 checkpoint (`--sam3-model`, default
`/mnt/disk1/models/sam3/sam3.model.safetensors`) and CLIP tokenizer directory
(`--clip-bpe`, default `/mnt/disk1/models/clip-bpe`, containing `vocab.json`
and `merges.txt`). Pass these options before `body` for the CLI, or when
starting the server. Missing garment assets are recorded as a body-texture
fallback. The model files remain outside the repository and are not copied
into avatar exports.

The published `heads/<id>/body/` directory contains `avatar.glb`,
`avatar.usda`, `avatar_usd.zip`, `avatar.json`, `body_report.json`, the body
image, and intermediate SAM/Pixal outputs. The combined GLB and USD retain
the 127 MHR body joints and the 12 facial joints. MHR pose correctives are
baked at the generated bind pose; body playback in interchange formats uses
linear skinning. Single-view images cannot determine hidden garment geometry,
so the build report records each garment's fit or fallback.

GPU-free export smoke test (requires a previously rigged head and the local
MHR model):

```sh
python3 -m server.vhuman.cli --mock body --head HEAD_ID --quality preview
```


### Garment fit

Pixal3D follows a garment's outline closely, but guesses its depth: coats lean back, trouser legs splay and open coats
become thin sheets. `garment_fit.py` keeps the outline and takes the depth from the body. Pixal3D's own
camera tells which pixel a vertex belongs to (matching bounding boxes instead was up to 0.13 worse in outline overlap).
Each vertex is put on the camera ray of its pixel, between the front and back of the body plus clearance (22 mm for coats, 12 mm for other
clothes, 8 mm for shoes). Sides are widened by up to 10 cm where the estimated body is wider than the clothes. Belts
and straps that split a SAM 3 mask are filled before reconstruction; hands and background are not.
Straps that the cut-out itself dropped are put back from the photo when the hole is enclosed and at most 2% of the
person's height wide.

Trousers and shorts are not taken from Pixal3D: where the legs overlap in the photo it joins them with a sheet of
cloth. `garment_shell.py` moves the body's own legs outward to the outline in the photo instead, up to 5 cm, and colours
them from the photo in front and with plain cloth behind. A hem that ends within 12 cm of the ankle reaches the shoe.
Their front starts at the hem of the coat, so that they do not poke through it in a stride.

The body under clothes is painted in the cloth's colour, including the inside of the arms and legs under a coat. Hands
that the photo does not show get the colour of the visible hand, or else of the face (`hidden_hands` under `pixal3d` in
`body_report.json`). The photo is never painted onto a part that something else covers. Where a garment ends, such as the edges of an open
coat over a shirt, the body just under the edge keeps the
photo, so the border follows the picture, not the triangles.

Coats and jackets hang: their back falls from the shoulders and the seat instead of following the small of the back and
each leg, and below the hips the cloth follows both legs, weighted by how near each one is.

`body_report.json` gives each garment's `outline_iou` (`outline_covered` for trousers); below 0.6 it stays painted on the
body. `exposed` is the share of the body under the garment, seen from all sides, with no cloth in front of it; above
0.25 the garment is rejected too. Loose folds, coat tails and the unseen back are approximate. It needs OpenCV and SciPy in the rig
Python.

A photo from the front does not show the back, and Pixal3D often repeats the front there, lapels and buttons included,
or leaves it open. `garment_back.py` replaces the back of coats and jackets with plain cloth over the body's back, in the
garment's own colour. `--coat-back auto` keeps Pixal3D's back when it passes the checks that all other garments get: it is
replaced only when at least 15% of the back repeats the front (`back_copied`), its brightness is very uneven
(`back_uneven` 0.45 or more), or at least 12% of it is missing (`back_hole`). `back` says which one was used:
`pixal3d` or `plain cloth`. Seams, vents and folds of the real back are not guessed. Faces outside the garment's mask
are dropped, teeth left by the cut are removed and open edges, such as collars and lapels, are straightened
together with the two rings of cloth behind them. Where placing the cloth on the body has folded triangles over, which
shows as dark polygons, those spots are relaxed.

Pixal3D's collars look torn once trimmed, so `--collar-band` has `garment_collar.py` replace them on coats and jackets with a plain
band that stands where the body's neck begins, in the coat's colour. It is left open where the coat has nothing at the neck.
The collar's own shape and anything within 6 cm of the neck, such as a top button, are lost. It is off by default: walking in Unreal, the band reads as a loose ring and stand-up
collars disappear.

Pixal3D joins sleeves to the side of a coat wherever they touch in the photo. Such faces are cut
(`faces_cut_between_limbs`), so that raising an arm does not stretch cloth. The body shows there, painted in the
garment's colour.

### Cloth that the photo does not show

An arm or a hand in front of a coat leaves a hole in its Pixal3D mesh, which opens as soon as the arm moves.
`garment_lining.py` closes such holes in tops with a lining: the body's own surface moved outward to 80% of the coat's
clearance, down to the coat's hem or to the trousers. It is made only where the photo does not contradict it, so an open
coat still shows the shirt. Trousers well inside the coat are removed, because they would poke through in a stride.
`lining_vertices` in the report gives its size. The check that at most 25% of the body may be bare is made before the
lining is added.

Plain backs, trouser backs and linings continue the brightness of the photographed cloth beside them and settle to the
garment's usual colour over about 7 cm, measured along the body. A shadow in the photo therefore runs on around the
side instead of ending in a line; it stays painted into the texture.

### Clothes that are no garment of their own

A shirt in an open coat, a tie, an apron or a sash is usually in no garment mask. `garment_extra.py` finds the pixels of
the person that belong to no garment, skin or arm, and lays them on the front of the body as a thin sheet with the photo
mapped onto it. The sheet goes on a little below the coat and is cut along the photo's edge at trousers and skin. It is
listed as `extra` in the report, and is only made when at least one top was accepted.

The sheet is off by default (`--clothes-sheet` turns it on). Under Unreal's lights a white apron came out as a flat
slab with streaked sides, which looked worse than leaving it out.

The plain back of a coat hangs level with the coat's lowest photographed point, sleeves excluded, because a front that
is cut away or partly hidden ends higher.

Garments other than footwear get a roughness of at least 0.65, because Pixal3D sometimes makes a coat shine.

### Face texture

The face rig's colour comes from one portrait. While assembling, `face_tone.py` gives skin the portrait did not show the
subject's own tone, lifts the shadowed side of the face towards the other side, and treats the neck below the chin and
jaw as unseen, where a collar is usually painted. Only broad brightness changes, so brows, lips and beard stay. The head
folder is not changed. The result is a guess wherever the portrait showed nothing, and a long beard is cut at the chin.

### Hair (`--hair`)

With `--body-model gnm` the avatar gets its scalp hair from the photo (`--hair none` switches it off). SAM 3 marks the
hair in a crop of the head that is enlarged from the original photo (`hair_head.png`), and `hair_shell.py` takes its shape
from the whole-body Pixal3D mesh. That mesh is seen through Pixal3D's own camera and laid onto the bare part of the fitted
face; the shell's outline then follows the photo. A separate Pixal3D run on the head crop was tried on three portraits: it
matched the photo no better and took minutes, so it is not used. The hair is stored as a height above the scalp on a map around the crown. The shell is therefore closed, starts at the skin and
leaves the ears free. It follows the head and neck joints only.

Where the photo shows the head it decides the hairline, read on the scalp, and the colour. Elsewhere the hairline is a usual one around the
ears and the nape, and the texture is a strand pattern in the colour of the visible hair; the back is a guess. The shell
is one mesh with cut-out transparency (`alphaMode` MASK).

`hair_strands.py` then grows about 8,700 locks, each a ribbon 1 mm wide with 8 points, from the scalp to just below the
shell's surface. In the photographed part they follow the lines that `hair_orient.py` finds in the picture; elsewhere they
follow a usual combed flow, which also decides which end of a photographed line is the root. The shell stays below them as
the dense layer. In glTF and USD the ribbons are the mesh `hair_strands`; their centre lines are saved as USD
`BasisCurves` in `hair_strands.usda`, in the avatar's bind pose. They add about 140,000 vertices and 10 MB to the GLB.
Each lock moves rigidly with the scalp at its root; there is no hair simulation. `--hair shell` leaves the strands out.

`hair` in `body_report.json` gives `outline_iou` against the photo's hair mask; below 0.6 no hair is added. Limits: hair
that reaches more than 6 cm below the ears is refused, up-dos and hats are untested, curls become
smooth locks, and raised brows do not move the hairline. Beards and brows stay part of the skin texture.

### Posture (`--posture`)

SAM 3D Body gives people photographed from the front a stoop: chest, neck and head pitched forward by about 15, 18
and 18 degrees. `--posture auto`, the default for `gnm`, removes it from standing people in two steps:

1. SAM 3D Body is told the camera is about 6 m away (`--focal`, 2.68 image diagonals) instead of its default 2.4 m.
   This takes the average pitch to 11, 11 and 8 degrees with the same outline overlap (0.841).
2. The average remaining pitch is subtracted, and the arms are solved so that the hands stay in place.

Textures and garments are still matched to the photo in SAM 3D Body's pose, then carried to the upright pose. Poses
outside the usual range (such as `dancing.jpg`) are left alone; `body_report.json` gives the reason under `posture`.
`upright` always applies step 2, and `estimated` turns both steps off (the default for `mhr` and `soma`).

An upright chest and neck are an assumption: one front view cannot confirm them, and someone who really stoops by the
average amount is straightened too. On five photos the outline overlap fell by up to 0.03. `body-motion` clips are not
corrected.

### Neck join

A head on the GNM Head topology is joined to the GNM body at its mesh seam. Any other face rig is cut at the neck:
with `--body-model gnm` it is first fitted to the body's own head by its surface, the body ends at the face rig's neck
opening, and the rim moves with the body. The skin colour can step at that line.

### Height (`--body-height`) and outline (`--fit-outline`)

One picture does not show how tall somebody is, and SAM 3D Body's estimates stay close to 1.75 m. `--body-height 1.83`
scales the body and the camera distance together, so the picture still lines up. It works with every body model. The
MetaHuman rig follows the scale; the `terra` and `musclemimic` motion backends refuse such an avatar.

`--fit-outline` (`--body-model gnm` only, off by default) moves the pose and shape until the body's outline matches
the picture's. Use it for tight clothes or bare skin: a coat or loose clothes would make the body larger. Depth is not
visible in a front picture. Measurements are in [ESTIMATION_PLAN.md](ESTIMATION_PLAN.md).

### More photos (`--shape-image`)

`--shape-image other.jpg` (repeatable, up to 8, together with `--body-image`) estimates further head-to-toe photos of
the same person and averages body shape and bone lengths over all of them. Pose, colours, clothes and face still come
from `--body-image`, and the camera is moved so that the reshaped body covers that picture as before.

Expect little from it: on 32 rendered bodies, four photos in different poses lowered the shape error from 26.8 to
26.0 mm, because SAM 3D Body errs the same way on every picture. `--body-height` helps far more. Each photo adds one
SAM 3D Body run. See [ESTIMATION_PLAN.md](ESTIMATION_PLAN.md).

## Body model: MHR (default) or SOMA-X

`body --body-model {mhr,soma,gnm}` (or `"body_model"` in the `/v1/jobs` request)
chooses the body mesh and skeleton. SAM 3D Body always predicts MHR
parameters; with `soma` they are converted to
[SOMA-X](https://github.com/NVlabs/SOMA-X) (Apache-2.0): the MHR identity and
scale carry over directly and the pose is recovered by SOMA's analytic pose
inversion. The result is the 18,056-vertex SOMA mesh with 78 joints
(`soma_Root`, `soma_Hips`, ..., metres, Y-up), the facial rig attaches to
`soma_Head`, and the neck cut uses `soma_Neck1`. SOMA has no facial
blendshapes, so faces still use the vhuman rig.

Setup (torch and Warp stay out of the framework-free rig interpreter):

```sh
server/vhuman/body/setup_soma.sh tmp/vhuman-soma-venv
export VHUMAN_SOMA_PYTHON=$PWD/tmp/vhuman-soma-venv/bin/python
python3 -m server.vhuman.cli body --head HEAD_ID --body-model soma
```

`VHUMAN_SOMA_ASSETS` points at a local SOMA-X asset directory (default: the
Hugging Face cache); `VHUMAN_SOMA_DEVICE=cuda` runs the converter on a GPU.
`body-motion` reads the model from the avatar's `avatar.json` and supports the
`sam3d` backend only; `terra` and `musclemimic` need MHR avatars.

Quality notes (measured on one real SAM 3D Body subject with the same head
rig for both models):

- The MHR to SOMA fit is gated on its mean vertex residual (at most 1 cm); the
  maximum is reported as `mhr_parity_max_m`. The subject gave 6.7 mm mean,
  3.0 cm at the 99th percentile and 5.6 cm maximum. The maximum is inside the
  head (mouth and eye bags, which SOMA excludes from pose inversion and the
  vhuman face rig replaces anyway); hips, spine and legs sit 1.5 to 3 cm off
  the MHR surface because SOMA's MHR identity reproduces the body shape only
  approximately. SOMA's `autograd_iters` refinement does not reduce this (mean
  8.7 mm with 30 iterations), so the default stays at 0.
- Face landmarks use fixed SOMA vertices (`soma_landmarks.json`, regenerated
  with `soma_runner.py --landmarks-from`). They add about 2 mm to the face/body
  alignment error over MHR's own keypoints (27.5 mm vs 25.8 mm here); the
  error itself reflects how well the head matches the body (the gate is 35 mm).
- Garment fitting is topology-agnostic. Shirt and pants were accepted with fit
  scales within 2% of the MHR run, but SOMA garment fitting has been checked on
  this one subject only.
- The MHR path produces identical body joints (bind transforms within 2e-7) and
  mesh (within 1 micrometre) before and after the body-model refactor.

Tests: `python3 -m server.vhuman.test_all` includes `body/test_*.py` (except
the Terra tests, which need mujoco in the Terra interpreter); the SOMA runner
tests additionally need `VHUMAN_SOMA_PYTHON`.

## Body model: GNM Body

`--body-model gnm` uses [GNM Body](https://google.github.io/GNM/body/) v4 (preview, Apache-2.0): one 37,105-vertex
mesh for body, hands and the GNM head, 64 control joints plus 24 twist helpers (`gnm_hips`, ..., metres, Y-up).
SAM 3D Body still predicts MHR; `gnm_runner.py` fits GNM Body to the decoded MHR surface, solving bone lengths,
body, hand and face shape, and pose. The shared surface points are stored in `gnm_mhr_map.npz`.

```sh
python3 -m server.vhuman.face_assets        # fetches gnm-v4/gnm_body.npz (79 MB) with the other face assets
export VHUMAN_GNM_PYTHON=/path/to/python    # torch + scipy; default tmp/vhuman-cpu-venv/bin/python
python3 -m server.vhuman.cli body --head HEAD_ID --body-model gnm
```

`VHUMAN_GNM_DEVICE=cuda` runs the fit on a GPU; the default is the CPU (10 to 20 s for one image). `body-motion`
supports the `sam3d` backend and solves the shape once, on the first frame.

**Head join.** A `gnm_v3` face rig has the same topology as the body's head (the v4 head data is identical).
`gnm_head_body_map.npz` maps all 17,821 vertices, so the body's head faces are removed and the face rig meets the
body at the 110-vertex neck ring with equal positions and skin weights. The fitted face turns into the body's neck
over 6 cm above the ring; the face above that band is unchanged. Other face rigs use the height-based neck cut, and
`head_connection` in `body_report.json` says which was used. `gnm_body.npz` stores the joined body as GNM parameters
plus a bind-space head offset.

Measured distance from the MHR surface (same gate as SOMA-X, mean at most 1 cm):

| Input | mean | p99 | max |
|---|---|---|---|
| Studio A-pose photo | 2.6 mm | 8.2 mm | 18.1 mm |
| Outdoor dancing photo | 4.5 mm | 17.8 mm | 36.1 mm |
| 60 unseen MHR poses, neutral body | 4.6 mm | 19.4 mm | 106.5 mm |
| 30 unseen MHR poses, random bodies | 3.6 mm | 13.8 mm | 66.7 mm |

These numbers compare GNM with SAM 3D Body's own mesh, not with the real person. The largest skin weight dropped by
the four-influence limit is 2%.

**Pose correctives.** This GNM release ships none, so bent hips and raised shoulders lose shape. `gnm_correctives.npz`
adds linear ones learned from 480 random MHR poses (21 joints, 64 components; the head itself is never changed),
smoothed over the mesh because unsmoothed ones left a sawtooth in the hip crease.
Without them the four rows above read 2.6, 5.9, 7.0 and 4.3 mm mean, and 8.1, 27.6, 34.9 and 18.5 mm p99. Feet get up
to 1 mm worse. Exports bake the correctives at the bind pose; animated GLB/USD playback is plain linear skinning.
Retrain with `python -m server.vhuman.body.gnm_correctives` (about 5 minutes on an RTX 5060 Ti).

**Uneven vertices.** Almost half of GNM's vertices are in the head. Pixal3D colour is therefore
sized from evenly spread surface points, not from raw vertices, which had put trouser colour on the back.

**End-to-end run.** The `body` command ran on an RTX 5060 Ti (`low8`, standard quality) with a synthetic MetaHuman
portrait: 2.3 mm mean fit, no neck gap, 0.905 silhouette overlap with the generated photo, and shirt, trousers and
shoes accepted. It took 8.3 minutes without garment meshes; the three
garments, rerun separately, took 8.7 minutes. One subject only.
This was before the current garment fit.

Rebuild the stored maps with `python -m server.vhuman.body.gnm_head_link` and `gnm_runner.py --map` (neutral MHR input).

## MetaHuman rig (`--metahuman`)

For avatars built with `--body-model gnm`, add `--metahuman` to `body`, or convert a finished avatar without a GPU:

```sh
python3 -m server.vhuman.cli body-metahuman --head HEAD_ID
```

This writes two more files next to `avatar.glb`, which stays unchanged:

- `avatar_metahuman.glb`: the same avatar on 91 bones with MetaHuman's names, hierarchy and bone axes (root, pelvis,
  five spine and two neck bones, arms, legs, twist bones, all fingers with metacarpals, and jaw, eyes, teeth and tongue
  as `FACIAL_*`). Bone positions are the avatar's own. It is bound in the body's neutral A-pose, with the feet on the
  ground. Animations in `avatar.glb` are converted too.
- `metahuman_map.json`: which GNM joint drives each bone, with its rotation offset and share of limb twist, and the
  MetaHuman control curves (`CTRL_expressions_*`) for each ARKit shape. `combination_shapes` lists the `corr_*` morphs:
  each one's weight is the product of the shapes named there, and Unreal does not compute it by itself.

The face keeps its ARKit morph targets, and jaw, eye and tongue motion is baked into them, so curves alone animate it.
To drive the `FACIAL_*` bones instead, use `--bones-only-face`; do not use both. The lower teeth and tongue hang off
`FACIAL_C_LowerLipRotation`, as in MetaHuman, so rotate it together with `FACIAL_C_Jaw`.

Limits:

- The rest pose is not MetaHuman's, so use an IK Retargeter (align the retarget pose first) rather than assigning
  MetaHuman animations directly.
- Unreal does not move the twist bones by itself; without a twist setup they follow their limb.
- MetaHuman's corrective helper bones, toes and RigLogic face (DNA) are not included. This is not a MetaHuman asset
  and cannot be opened in MetaHuman Creator.
- GNM pose correctives are not exported, as in `avatar.glb`.

### Retargeting MetaHuman animations

`metahuman/ue_scripts/retarget_avatar.py` does this in headless Unreal (5.8, no GPU): it imports the GLB, reuses
MetaHuman's IK rig on it, aligns the retarget pose and converts the given clips. Its header describes the job file.
When setting up a retargeter by hand, set the source and target root of the "Root Motion" step to `root`. MetaHuman's
IK rig does not name a root bone, so Unreal picks the pelvis and gives the avatar the MetaHuman's hip height.

Automatic alignment also pitches the feet, because the avatar's ankles are not at MetaHuman's height, and lowers the
body a little. The script turns the feet flat again in the retarget pose and puts the ankle back at its height.

Walk, run and idle clips on five avatars: thighs within 1 degree of the source on average, shins 2, feet 5, arms 7,
spine 5 and fingers 8. The lowest point of the soles stays within 1 cm of the floor in the idle and walk clips, up to
1.7 cm above it in one walk, and at most 1 cm below it in the run.

**Faces.** List `"faces"` pairs in the job (a face clip and the body clip recorded with it) to add the expression to the
retargeted body clip as morph target curves, so one clip drives both meshes. MetaHuman's control curves are converted to
ARKit weights by a bounded least-squares fit per frame, and the `corr_*` weights are filled in. On two expression loops
and the face range-of-motion clip, the weights reproduce the controls that ARKit covers with 4 to 9% error. Controls
without an ARKit counterpart are listed under `curves_without_shape` and are lost: sticky, thin or tightened lips,
nostrils, pupils, neck, chin compression and lid pressing.

## Fit uploaded pose or motion

For floor/step/ramp reconstruction and offline policy refinement with native
MHR sources, see [Terra setup and motion validation](TERRA.md). The optional
`terra` backend does not require SMPL body assets and keeps its Python stack
separate from the existing MuscleMimic backend.

Open `/rig`, select a head with a full body avatar, and choose a full-body
PNG/JPEG/WebP image or MP4/WebM/MOV video in **Fit pose or motion**. The server
stores at most 64 MiB per upload. For video it samples at 4 fps, up to 32
frames from the first 8 seconds. A single visible person should occupy most
of the frame. Transparent images use the alpha bounds; opaque images use an
OpenCV HOG person box when found, and otherwise use the whole frame.

The job evaluates SAM 3D Body per frame and decodes its MHR pose using the
avatar's original identity shape. It retargets 127 local body-joint rotations;
the facial rig and its speech controls stay attached to `mhr_c_head`. The
viewer offers playback, scrubbing, and simultaneous facial animation. It also
exports `motion.json` and a posed or animated `motion.glb` in
`heads/<id>/body/motions/<take>/`. The GLB preserves the existing skin and
textures. Root translation stays at the avatar bind location; moving-camera
depth estimates are not interpreted as world motion. Per-frame pose estimates
receive mild quaternion smoothing, but large occlusions or multiple people can
still produce poor motion. The GLB uses linear skinning and the bind-pose body
correctives; dynamic pose correctives and cloth simulation are not included.

CLI equivalent:

```sh
python3 -m server.vhuman.cli body-motion --head HEAD_ID --media clip.mp4
```

API: upload raw bytes to `POST /v1/body/uploads` with the media `Content-Type`,
then submit `POST /v1/jobs` with
`{"kind":"body_motion","head_id":"HEAD_ID","upload_id":"UPLOAD_ID"}`.
List results at `GET /v1/heads/HEAD_ID/body/motions`.
