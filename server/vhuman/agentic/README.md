# CPU portrait reconstruction and bounded Cycles review

Run from the repository root with the vhuman CPU environment, pinned face
assets and Blender 5.2.2. This opt-in Linux runner keeps the original
reconstruction defaults intact. Use one output directory per subject and
quality level.

```sh
export TMPDIR="$PWD/tmp"
export OPENBLAS_NUM_THREADS=1
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.reconstruct \
    --front portrait.png --out tmp/portrait-review --quality preview \
    --render portrait --render eye_left --render ear_left
```

Add repeated `--view` arguments for real photographs of the same subject in
the same expression. Registration tries five yaw seeds and retains the
lowest median landmark error among accepted camera fits. Use a single
cropped iris for each `--eye-closeup`. The first passing macro plate takes
priority in the shared Cycles iris shader. Separate accepted left and
right plates are also exported. Optical correction uses a fixed spherical
cornea and axial rays. Eye placement offsets apply only to these Cycles
renders. The fitted eye opening is a mask estimate, with no blink guarantee.

Use `--stage geometry|eyes|skin|sides|scene` to stop after an intermediate
result. The default scene stage includes optical placement and an HTML
review. Add `--resume` with the same input paths, hashes and quality to
continue or request more cameras. Start a new directory after changing
code. Keep the directory in place because scene assets use absolute paths.

* Preview uses a 256 atlas, 20 solver iterations and 512 px 8-sample renders.
  High (default) uses a 2048 atlas, 400 iterations and 1024 px 64-sample renders.
* Review `review/index.html`, `placement/report.json`, `assets/candidate`
  and `render_*/beauty.png`. Each stage has its own report. CPU peak is
  process high-water RSS in KiB, excluding Blender subprocesses.
* Only the optional render worker uses GPU acceleration. Request
  `--device hip` or `--device cuda` with `--vram-budget-gib 7.2`.
  Use a single GPU. The guard checks total device use, reserves 2 GiB
  before starting, polls at 50 ms and retries on CPU if telemetry is
  missing, the budget is exceeded or the GPU process fails. Sampling
  cannot prevent transient overshoot. Blender can hang on audio shutdown
  in headless mode. The runner reaps the worker five seconds after its
  final render receipt and checks for both image files.
* Wrinkle amplitudes and driver fields are priors. The separate normal
  preview assumes a 240 mm atlas span. Ear and cheek synthesis transfers
  bounded high-frequency texture to unobserved texels. The synthetic
  support mask records this pass. Hidden ear geometry remains GNM-derived.

## Eye appearance and periocular detail

The following options are independent and off by default. Include the same
options on every invocation of `--resume`. Start with a fresh output directory
when changing them.

* `--eye-appearance-v2` fits each visible iris from opposing arcs, measures
  pupil size through the spherical cornea, adjusts radial contrast and
  stages individual iris textures for the refractive Cycles scene. An
  accepted macro still has priority. Insufficient evidence falls back to
  the shared estimate. See `assets/optical/eyes.json` under `appearance_v2`.
  Pupil size is shared and estimated for the source lighting. There is
  no simulated adaptation when relighting.
* `--periocular-detail` adds a separate signed bump texture in metres.
  It combines image ridges and available learned normals, fades near lid
  contact and uses the captured surface to reject hidden texels. See
  `assets/candidate/periocular_height.npy` and `periocular_confidence.png`.
  This leaves the facial mesh and existing displacement controls unchanged.
* `--eye-hair-v2` fits groups of eyelashes and local brow density. When
  learned coverage is missing, only contrast inside confidently parsed
  brows contributes. The scene records strand counts and the evidence
  source. The candidate's `eye_region.json` records the per-lid estimates.
  Individual lash locations and curl are inferred.

Run the paired study on one completed portrait with unshifted lids.
Use the framed front photo, the HDR of that portrait, and a new output path.
The source reconstruction is read-only.

```sh
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_study \
    tmp/portrait-review --photo tmp/portrait-review/assets/candidate/portrait.png \
    --light tmp/portrait-review/light_v1/light.hdr --out tmp/eye-study
```

The default study rebuilds baseline, appearance, relief, hair and combined
assets, recomputes placement, and renders each at 1024 px and 32 samples.
Use `--variant combined` for just the paired comparison. `--confirm` uses
128 samples and adds a studio view and two side-lit views at ±30°.
Add `--motion DIR --frame N` for a compatible motion track, repeating
`--frame` for blink and gaze checks. `--truth` accepts a known opening
fixture for evaluation only. Keep validation subjects separate from tuning.

Inspect `metrics.json`, each variant's `bench/eyes.json`, and the labelled
`comparison.png` and `native.png` in that bench directory. In `eye_bench`,
`--remeasure` explicitly reuses completed passes and `--baseline DIR`
takes the other bench directory. The visible metrics fit edges in both
images with the same search seed. The older `iris_off` and `iris_size`
fields describe projection fits. The study reports paired coverage and
skips missing observations. Brow and lash scores are contrast proxies.
Crease distances assume a 30 mm canthus span. Check images alongside them.

### Initial CPU checks

Clean candidate assembly on 12 portraits and five MetaHuman fixtures
produced relief on 17 heads. Eight heads had usable pupil measurements,
ten had a brightness estimate and nine had at least one supported lash
segment. Of 34 eyes, 17 retained the shared iris, 16 used individual
colour and one used an individual cleaned plate. These counts measure
coverage only.

Paired 1024 px, 32-sample Cycles checks used the same camera and light
within each pair. The baseline and combined mean errors per head were

| Head | Iris Lab | Sclera Lab | Opening IoU |
|---|---|---|---|
| s6_blond, checked trace | 9.68 → 9.35 | 9.25 → 8.75 | .810 → .809 |
| mh_000001, known opening | 10.77 → 8.85 | 12.34 → 12.55 | .795 → .796 |

The right pupil error on s6_blond improved from .079 to .049. Its left
limbus lacked sufficient evidence. Pupil errors on mh_000001 increased
from .016/.042 to .039/.068. The small paired sample, mixed sclera results
and remaining pupil errors do not support changing defaults. Full
128-sample confirmation across the cohort and motion renders remain open.

## Preview smoke test

One local frontal portrait, CPU GNM fit and Cycles. The visibility search
selected 3.75 and 3.25 mm of globe recession. Approximate aperture IoU
increased from .303 to .677 and .352 to .660 against the fitted source
mask. The completion pass marked 1,670 texels and preserved all 12,235
observed texels. One iris passed extraction. The 30 sclera pixels were
insufficient for the vascularity search. These are in-sample diagnostics.
Independent identity, profile, wrinkle depth and relighting validation
remain open.

The initial A/B used automatic parsing. On the same 512 px Cycles view,
moving the globes along the viewing rays reduced mean RGB8 crop error from
22.18 to 14.48 on the left and from 19.43 to 15.50 on the right.
The optional `--mask strict_skin` excludes more background and eye pixels.
On this portrait it reduced neck contamination but left a blue patch on
the ear and degraded one eye. The default remains `--mask auto`.
Open `renders.html` after requesting renders. Portrait comparisons show
the source crop, matched render and three times absolute RGB residual.
The errors include illumination and exposure differences.

Run the focused regression tests from the repository root.

```sh
TMPDIR="$PWD/tmp" OPENBLAS_NUM_THREADS=1 tmp/vhuman-cpu-venv/bin/python -m unittest \
    server.vhuman.test_portrait_detail server.vhuman.test_reconstruction \
    server.vhuman.test_agentic server.vhuman.test_agentic_eyeball \
    server.vhuman.test_agentic_ear server.vhuman.test_agentic_face_texture \
    server.vhuman.test_agentic_lighting
```

## Contour-relative ear detail

Add `--ear-detail --render ear_left --render ear_right` to a scene run.
Use `--resume` with the same inputs to compare with a previous standard
render. The gallery keeps the new renders under an `_auricle` suffix.

The static Cycles variant in `auricle/` splits ear edges twice, preserving
per-corner UVs and the head attachment. It measures the posterior contour
by elevation in each ear's own frame. A branching antihelix, scapha,
conchal bowl, tragus and lobule transition follow this contour. Surface
normals and distance from the root limit deformation to the outward sheet.
The solver attenuates excessive stretches locally before smoothing and
rechecking signed triangle area. These tests do not guarantee absence of
self-intersection.

The separate colour overlay uses the subject's cheek chromaticity to
correct abnormally cool ear regions. It can change the rendered appearance
of photographed pixels, including real cool lighting or jewellery. Check
`auricle/correction.png` and `auricle/report.json` for the affected area.
The original candidate, confidence maps and rig stay unchanged. Short-range
ambient occlusion is confined to the ear and evaluated in Cycles. The
folds and tint are anatomical priors. This variant has no motion bindings.

## Experimental multiview ear bake

Use this additional stage on a static scene with the CPU PyTorch, SciPy and
OpenCV environment. Add the following options to the reconstruction command.

```sh
--ear-views views.json --ear-method splat --ear-resolution 1024 \
--render ear_left --render ear_right --render yaw_p90 --render yaw_m90
```

The manifest takes paths relative to itself. Supply approximate yaw and
elevation in degrees. Positive yaw shows the subject's left ear with the
nose pointing to image left. An optional white-on-black ear mask at source
resolution bypasses face parsing for tightly cropped images.

```json
{"views":[
  {"image":"profile.png","yaw":90,"pitch":0,"kind":"photo"},
  {"image":"above.png","mask":"ear.png","yaw":90,"pitch":30,"kind":"photo"},
  {"image":"rear.png","yaw":135,"pitch":0,"kind":"generated"}
]}
```

Use neutral expressions, diffuse light and three or more distinct directions
per ear when possible. Do not label synthetic images as photos. The runner
uses bounding boxes and bounded affine camera refinement. Manually check
yaw, orientation, identity and occlusion. Images rejected for a missing or
ambiguous mask are listed in the fusion report. A single view can supply
texture. Geometry requires overlapping observations at least 18 degrees
apart with consistent normalized colour. Synthetic-only offsets are reduced
to 35 percent. Fully unsupported ears retain the contour-based result.

Alternatively use `--generate-sides qwen2511` with a GPU PyTorch environment,
the local Edit-2511 GGUF pack and fal Multiple-Angles LoRA. This requests
twelve poses with CPU prompt encoding and one-block offloading in a separate
process. The memory guard reserves 3 GiB and can skip the entire job.
Generation is experimental and its fit on an 8 GiB card is unverified.
Use a new output directory to retry a cached failed generation.
The separate `--view` inputs remain real full-face photographs used by GNM.

The CPU fitter assigns one local Gaussian per ear vertex. It optimizes
normal offsets, projected radius, log colour, directional lighting and
camera corrections. `--ear-method fixed` freezes radius for comparison.
Sparse truncated signed-distance samples along the original vertex normals
preserve mesh connectivity. This cannot discover a new disconnected surface.
The bake uses bounded bidirectional UV flow, soft low-frequency colour fusion
and single-view detail selection. Diffuse appearance still contains residual
lighting. The dedicated RGBA atlas blends into the original Cycles shader.
The original head and photographic atlas are retained.

Inspect `fusion_*/report.json`, the fitted arrays and `support_{side}.png`.
Support codes are 0 for fallback, 1 for photo, 2 for synthetic and 3 for
mixed. The training residual is in log colour and is not a held-out score.
The output retains the static-only limitation of the auricle pass.

Automatic parsing retries failed ear detections on an exposure-adjusted
reflection. The report flags these views with `mirrored_parse`. Inspect
partial ears near image borders, since the bounding box determines scale.
Fitting always samples the original photograph.

When a parsed profile includes skin around the ear, the fitter also writes
`side_left.png` or `side_right.png`. Each is a separate UV layer covering
up to 45 mm around the ear. RGB encodes a linear colour multiplier with
128 neutral and alpha controls the blend. Mask-normalized local filtering
suppresses broad illumination. The most front-facing usable sample supplies
detail, with generated alpha limited to 18 percent. Hand-supplied ear-only
masks skip this layer. Check `side_texels` for coverage above 5 percent
opacity. This layer estimates local variation, including possible stubble
or residual shadows, and does not measure pore depth.

## Calibrated ear placement with the MetaHuman-derived prior

`--ear-calibrated FIXTURE` fits each ear through real calibrated cameras instead of the yaw/pitch box fit. The fixture
lists views with full cameras (`ear_fixture.py` builds one from Multiface KRT; views with `role: holdout` are scored,
never fitted). The stage:

1. registers the reconstruction into the camera frame by a trimmed similarity between MediaPipe landmarks triangulated
   over near-frontal views and the same landmarks on the GNM surface (`ear_eval.register`; photos only);
2. subdivides the GNM ear with a 12 mm moving skin band and replaces its shape by the dense-ear prior
   (`ear_prior_band12.npz`, rebuilt from local MetaHuman heads; see `metahuman/README.md`) under a fitted similarity and
   8 prior modes, low-passed (alpha 30). Loss: ear silhouettes (SAM 3 masks via `--ear-masks`, else the face parser)
   with depth-tested visibility against the fixed head only, a head keep-out term, band-on-surface and a mesh-quality
   barrier (`ear_place.py`, settings `BV2`);
3. writes a static scene with the dense ear (`apply_dense`) and, with `--ear-bake`, colour atlases from the calibrated
   photos (`bake_calibrated`).

```bash
P=tmp/vhuman-cpu-venv/bin/python
$P -m server.vhuman.agentic.ear_fixture --out tmp/earfx                     # Multiface fixture + holdout split
tmp/sam3-venv/bin/python server/vhuman/agentic/sam3_ears.py --fixture tmp/earfx/fixture.json --out tmp/earfx/sam3
$P -m server.vhuman.agentic.reconstruct --front FRONT --out OUT --quality preview --resume \
  --ear-calibrated tmp/earfx/fixture.json --ear-masks tmp/earfx/sam3 --ear-bake --render ear_left --render ear_right
```

`sam3_ears.py` runs in its own venv (transformers >= 5, torchvision, CPU torch; ~40 s per 2048 px image) with the
local SAM 3 weights (SAM License). Multiface E057 frame 021897, held-out cameras 400018/400042: ear silhouette IoU
0.38/0.64 -> 0.55/0.80, 8 flipped triangles per side, 81 s CPU, 1.5 GB peak RSS.

`--ear-normals DIR` adds a Sapiens surface-normal term (settings `P1A`, weight 0.5) to the same low-dimensional fit:
the blurred network normals, rotated from the network's OpenGL camera frame to world, are compared with mesh normals
at visible ear vertices. Build the cache with the CPU venv (TorchScript needs torch.jit; ~1.5 min per view):

```bash
tmp/vhuman-cpu-venv/bin/python server/vhuman/agentic/sapiens_normals.py --fixture tmp/earfx/fixture.json \
  --masks tmp/earfx/sam3 --out tmp/earfx/normals    # weights: Sapiens normal 1B, CC BY-NC 4.0, local file
```

Held-out 400018/400042: IoU 0.556/0.794, ear-centre offset 43.8/11.7 -> 40.1/7.2 px, right-ear median angle to the
held-out Sapiens normals 36.8 -> 30.5 deg, 17 flipped triangles per side, 61 s CPU. Rejected: per-vertex normal
offsets (`ear_normals.py`; held-out angle flat, rippled renders) and freeing 20 prior modes (coefficients hit the
clamp, left ear drifts, flips 77-120).

`--ear-bake` removes fold-scale shading from the baked ear colour (`_delight`, on by default via `delight=1`): in the
atlas (~17 px/mm) the log-luminance band between a 4 px and a 150 px Gaussian (crevice/fold shadow, ~1-8 mm) is
replaced by the coarse level, while pore-scale detail, overall tone and chroma are kept. The band/root ring stays
matched to the head map. This removes the doubled, painted-on folds; the green source cast is unchanged.

Placement experiments after `--ear-normals` (root motion, free/anisotropic scale, a protrusion hinge, trimmed mask
edges) all changed held-out numbers by ~1 px/1 deg: the fitted ear is almost never self-occluded and its outline is
72-95% of the SAM 3 mask, which includes pre-tragus/sideburn skin, so the remaining left-ear gap is mostly mask
definition and image-border clipping at 400018 rather than fit freedom.

`--ear-prior` (single portrait, no calibrated views) replaces the GNM ear with the prior-mean dense ear on the same
12 mm moving band (`ear_place.prior_only`, the bv2 recipe with all fitted parameters at zero). Renders show clean
helix/antihelix/concha/lobe instead of the template's muddled folds; on Multiface held-out views the silhouette IoU is
slightly lower than the GNM ear (0.32/0.59 vs 0.38/0.64) because nothing places it against a photo. Opt-in only.

With `--ear-masks DIR` (SAM 3 on the front portrait, cached as `DIR/front.npz`), each ear visible in the front photo
is fitted through the reconstruction's own front camera (similarity + 8 prior modes, silhouettes only, `bv2`
regularisation); an ear that cannot be fitted (e.g. cropped by the frame) gets the fitted side's motion mirrored across
x=0. The front-view fit uses a stiff translation prior (`PRIOR_SINGLE`, tr_w 0.5): free translation (~3 mm) sheared
the 12 mm band into comb-like shading ridges behind the helix (not colour and not the tiled pore normals: both were
ruled out with flat-albedo and faded-micro-normal renders). Multiface E057 front 400030: held-out IoU 0.42/0.65
(free translation 0.43/0.68; GNM ear 0.38/0.64), 0 flipped triangles. A wider band (18 mm) made the fit fail.

Bake seam notes: `bake_calibrated(feather_px=, border_px=)` (default off) feather each camera's weight at its own
occlusion boundaries and toward the image border; ear membership is barycentric. A residual straight-edged patch on the
left helix survives all of these and appears inside single-camera bakes, i.e. it is placement-driven photo content.

```bash
python - <<'PY'   # one-view fixture for sam3_ears.py from the reconstruction's front camera
import json; r='OUT/geometry/reconstruction/front'; m=json.load(open(r+'/manifest.json'))
json.dump(dict(views=[dict(camera_id='front', image=r+'/view_0.png', yaw=0., pitch=0., role='train',
          camera=m['geometry']['fitted_cameras'][0])]), open('front_fixture.json', 'w'))
PY
tmp/sam3-venv/bin/python server/vhuman/agentic/sam3_ears.py --fixture front_fixture.json --out MASKS --min-yaw 0
```

Known limits: the left ear stays oversized/posterior; folds come from the smoothed prior and are shallow; the bake copies
photo fold shading onto prior folds (double folds on the left) and keeps the source green cast. Rejected experiments:
prior mean relief (`--relief`, crumpled folds) and multi-view photo-consistency fold fits (`ear_mvs.py`; held-out colour
deviation improves but renders crumple, i.e. that metric rewards texture sliding and must not be used alone).

## Skin white balance (`--white-balance skin-prior`)

Some sources (Multiface) carry a strong green camera cast that the head map and every ear bake inherit.
`white_balance.py` measures the subject's median linear log-chroma over observed skin, and moves only its
green/magenta component to the median of 100 local MetaHuman basecolor textures (skin tone across people varies mainly
along red-blue, which is kept). The gain is renormalised to keep the median skin luminance, written to the
`white_balance_v1` stage, and applied in Cycles as one multiply on the skin material's final Base Color, so the head
map, ear colour, ear atlases and cavity shading change together with no seam. Render stage names gain `_wb`.
Multiface E057: green axis +0.45 (population p10..p90 -0.31..+0.02) -> -0.15, gain (1.65, 0.79, 1.65).
Textures on disk are unchanged; regenerate the population target with
`python -m server.vhuman.agentic.white_balance --mh /mnt/nvme01/data/vhuman-mh/v1/samples`.

## Border-aware silhouettes and a second capture

Most +-29..74 deg Multiface cameras crop the ear at the frame (450-1190 mask pixels on the border). The silhouette loss
now ignores mask edge points on the frame and vertices projecting beyond it (`border_aware`, default in `BV2`), since
there the ear is unobserved rather than outside the mask. Held-out IoU: E057 0.551/0.797 -> 0.558/0.802, E061
(frame 023389, same subject) 0.451/0.710 -> 0.463/0.737. E061 end to end (`tmp/mf-demo2`): existing ears 0.28/0.58 ->
calibrated 0.45/0.71, white-balance gain 1.64/0.79/1.64 (E057: 1.65/0.79/1.65). The left ear's centre offset stays
the largest error on both captures (44 and 61 px), so it is systematic and not explained by frame clipping.
Stage keys: ear_calibrated_v3, ear_prior_v4_sam3.

Different-person check (synthetic, MetaHuman `mh_000000`, held out from the ear prior): renders front/+-40/ear
close-ups for fitting, +-90 held out; fixture `landmark_max_yaw: 45` lets registration triangulate from the +-40 views.
Held-out ear IoU 0.51/0.50 -> 0.77/0.75, centre offset 28/29 -> 11/13 px, registration median 3.0 mm. Both sides
improve equally, so the Multiface left-ear offset is specific to that subject/rig, not a left/right bias of the method.

## Experimental: joint inverse rendering (`ear_invrender.py`, plan Stage 3) — paused

Per-vertex albedo, one world-space SH lighting shared by all views (fixed rig lights), per-camera log gains and a
bounded normal displacement; image colours are sampled at detached projections so the surface cannot slide to align
texture. `--shadows N` adds per-vertex visibility over N sphere directions (ambient occlusion + cast shadows; torch
Moller-Trumbore, ~110 s/ear on CPU). Not wired into `reconstruct.py`.

E057 held-out shading correlation (left/right): placed ear 0.593/0.423; geometry at smooth 6 0.594/0.483 (26 flips,
clean); smooth 2 0.611/0.496 but lumpy (39 flips); with shadows 0.573/0.429. Baking the fitted albedo was worse than
the `_delight` bake: without shadows the albedo absorbs crevice shadows (corr with sky visibility +0.25), with shadows
it over-compensates (-0.23, no interreflection). Albedo log-luminance std stays 0.55-0.70 either way: after fitting,
training views still disagree ~35% in colour at the same surface point. The bottleneck is per-view ear registration
(ear centres 10-40 px off in held-out views), not the shading model; resume Stage 3 after sub-mm ear alignment.

## 3D ground-truth ear benchmark (`ear_bench.py`, plan Stage A)

`python -m server.vhuman.agentic.ear_bench --ids ...` (env `VHUMAN_MH_MODELS`): MetaHuman subjects held out from the
ear prior that have studio renders (11 of 49). Fit on front/+-40/ear close-ups, hold out +-90; truth = MH head surface
within 3 mm of the dense-ear binding. Metrics per ear in mm: acc = ours->truth, comp = truth->ours, normal = median
angle at the closest truth point, shape_* = after per-ear rigid ICP (placement removed); IoU on the +-90 views; flips
over the whole head. Renders are synthetic; `mh_000085` fails in the GNM head fit (unsafe deformation) and is excluded.

Baseline, mean over mh_000000/001/002/031/258 and both ears:

| method | acc | acc95 | comp | normal deg | shape acc | shape comp | IoU | flips |
|---|---|---|---|---|---|---|---|---|
| GNM ear | 3.45 | 8.78 | 4.53 | 48.0 | 1.52 | 1.98 | 0.566 | 0 |
| `--ear-prior` (front only) | 2.89 | 7.02 | 4.38 | 41.1 | 0.97 | 1.56 | 0.576 | 1.2 |
| `--ear-calibrated` | 2.62 | 5.59 | 3.77 | 35.4 | 1.01 | 1.63 | 0.765 | 34.4 |

The calibrated fit wins on placement (acc, normals, IoU) but its shape after ICP is no better than the unfitted prior
mean: the 8 fitted modes move placement, not ear shape. mh_000002's left ear gets worse (4.19 -> 4.68 mm).

## GNM v4 and GMR v4 (2026-12-18)

`google/gnm-v4` (rev `e79c1933`, `/mnt/nvme02/models/vhuman-rig-models/gnm-v4/gnm_head.npz`) is byte-identical to the
pinned v3 data in every array (template, identity/expression bases, joints, skinning, pose correctives, topology, UVs,
groups); only `version` changes 3.0 -> 4.0. No version switch or derived-asset rebuild is needed: GMR v4 parameters
apply to the existing model directly.

`google/gmr-v4` (rev `d035e287`, TFLite ViT-L, `/mnt/nvme01/models/gmr-v4/`) predicts GNM identity/expression/
rotations/camera translation from one face crop. Runner: `reconstruction/gmr_predict.py` in `tmp/gmr-venv`
(`google-gnm[predict]` at GitHub `78458582`); ~8 s/image on CPU. Face box from our MediaPipe anchors, intrinsics from
the calibrated camera (`inference_with_camera_to_image`).

MetaHuman held-out subjects (same 5 as the ear benchmark), shape after similarity alignment to the truth (GMR is
pre-aligned to the registered reconstruction by vertex correspondence, then ICP on the face), mean mm:

| | face mean | face p95 | whole skin | GNM ears L / R |
|---|---|---|---|---|
| current pipeline (Pixal3D + landmark fit) | 1.27 | 3.16 | 3.50 | 2.88 / 2.79 |
| GMR v4 alone (front image, no fitting) | 0.87 | 1.81 | 4.05 | 1.98 / 1.80 |

GMR is better on the face and ears, worse on the unseen back of the head; its raw camera depth is ~4-5 cm too far
(single-image scale ambiguity), so it needs registration like the pipeline output. Next: use it to initialise the fit.

### GMR as the head-fit initialiser (`--head-init gmr`)

`pipeline.run(head_init='gmr')` runs GMR on the front view (MediaPipe box, observation camera intrinsics; cached in
`reconstruction/<run>/gmr/`) and `fitting.fit_staged` starts the full GNM solve from GMR identity/expression instead
of the linear surface fit's; pose still comes from the linear fit and every quality gate is unchanged. Opt-in.

MetaHuman benchmark, same 5 subjects (`ear_bench --head-init gmr`, out `tmp/ear_bench_gmr`):

| ear method | head init | acc | acc95 | comp | normal | shape acc/comp | IoU | flips |
|---|---|---|---|---|---|---|---|---|
| GNM ear | surface | 3.45 | 8.78 | 4.53 | 48.0 | 1.52/1.98 | 0.566 | 0 |
| GNM ear | gmr | 2.55 | 5.64 | 3.62 | 36.1 | 1.36/1.93 | 0.756 | 0 |
| prior ear | surface | 2.89 | 7.02 | 4.38 | 41.1 | 0.97/1.56 | 0.576 | 1.2 |
| prior ear | gmr | **2.47** | 5.68 | **3.00** | 37.8 | **0.76/0.97** | 0.763 | 0 |
| calibrated | surface | 2.62 | 5.59 | 3.77 | 35.4 | 1.01/1.63 | 0.765 | 34.4 |
| calibrated | gmr | 2.74 | 5.94 | 3.39 | 36.2 | 1.07/1.41 | **0.841** | 11.2 |

Head shape after similarity alignment: face 1.27 -> 0.87 mm (p95 3.16 -> 1.89), whole skin 3.50 -> 3.52 mm.
Multiface E057 held-out ears (calibrated): IoU 0.558/0.802 -> 0.528/0.823; the GNM ear before placement improves
0.38/0.64 -> 0.45/0.76. Default (2026-12-18): portrait runs without side views use `--head-init gmr` plus the prior ear (`--ear-prior`
is now on unless side views are given; `--no-ear-prior` turns it off). `--ear-calibrated` runs keep the surface
init. Without `tmp/gmr-venv` or the GMR weights, `auto` falls back to the surface init.

## 2026-12-18 · UIKA portrait experiment

See [UIKA setup, reproduction commands and HeadEngine follow-up](UIKA.md).
The five held-out subjects used the same front PNGs and cached SAM 3 masks as
the GMR benchmark. The UIKA run used the full harness. The FLAME control and
hybrid used the geometry-only harness. These scores use the prior-only ear,
without calibrated fitting. No flipped triangles were observed.

| Head initializer | Error mm | Shape mm | Ear IoU | Front mm | Temple mm | Orbital mm |
|---|---:|---:|---:|---:|---:|---:|
| GMR | 2.47 | 0.76 | .763 | 2.54 | 4.27 | 1.96 |
| UIKA | 3.00 | 0.84 | .615 | 3.14 | 4.29 | 2.30 |
| Shared FLAME control | 2.93 | 0.81 | .644 | 2.78 | 3.77 | 2.23 |
| GMR + UIKA | 2.73 | 0.80 | .678 | 2.99 | 3.68 | 2.23 |

Front, temple and orbital numbers are mean registered vertex distances against
the fixed MH binding on the captured GNM skin before ear replacement. Front
uses the GNM hockey_mask group. Ear error uses the original sampled surface
metric. Keep GMR as default. The hybrid improved temple distance at a cost to
frontal fit and ear placement. The control also improved temple distance, so
this result alone does not establish a benefit from learned offsets.

On the RX 9070 XT the five FP32 predictions took 87.6–126.8 s each inside the
worker (including model construction and checkpoint loading, excluding imports).
The first subject used 3.83 GiB peak PyTorch allocation and 133,541 Gaussians.
CPU took 179.5 s on that subject with eight OMP threads. Mean absolute coordinate
difference was 0.0031 mm, max 0.429 mm. Opacity differences reached 0.336 on
individual splats. These are concurrent-workload measurements. The native
profile previews show floating colour near the lips and rear-head streaks.
No photometric ranking or animation validation was performed.

### UIKA appearance and motion follow-up

[Commands and scoring conventions](UIKA.md). All 125 projections were
scored on the same reference-defined skin and nose masks. Input PNG hashes
matched across all four GNM runs. These are the ten held-out ±90° views
of the five subjects at 256². Lower is better for all three columns.

| Rendering | LPIPS | DISTS | CIE76 |
|---|---:|---:|---:|
| GMR GNM base color | .1720 | .2559 | 21.35 |
| UIKA GNM base color | .1594 | .2408 | 20.21 |
| FLAME control GNM base color | .1499 | .2355 | 19.59 |
| GMR + UIKA GNM base color | .1531 | .2382 | 20.10 |
| Native UIKA Gaussians | .0889 | .1688 | 11.12 |

Native UIKA improved all three profile scores over GMR on all ten views.
The native avatar contains baked lighting and a learned appearance model,
while GNM uses the unlit 256² preview bake. Registration of native UIKA
uses the UIKA-initialized GNM fit. The table does not establish a better
mesh, albedo, ear fit or final Cycles result. The shared template control
beat the learned offset transfer on all three mean profile scores. Leave
GMR as the geometry default. A useful next experiment is to fill unobserved
side texels from the native Gaussians while locking observed front texels.

The motion adapter uses upstream FLAME skinning on cached avatar points.
CPU and ROCm deformation agreed within one RGBA8 level on the first two
frames of example 0000 using the CPU compositor. The MP4 is a visual
smoke test. No temporal quality metric was computed.

### UIKA without FLAME at runtime (2026-12-18)

[Setup and dependency boundary](UIKA_GEOMETRY.md) · [Permissive texture sources](TEXTURE_SOURCES.md)

The `uika-gnm` route uses GMR to locate visible skin and maps UIKA's
predicted offsets to GNM without the original renderer or template. An
openat trace of a cold ROCm worker on mh_000000 showed the filtered model,
no full UIKA checkout or original checkpoint, and no FLAME, VGGHead or
StyleMatte file access. The offline setup and full vhuman application
were outside this trace. CPU and ROCm accepted 4,084 vertices for the
first subject. Their mean GNM identity-update vertex difference was
0.00004 mm (maximum 0.00024 mm). Raw opacity can differ near quantized
UV boundaries. Peak ROCm allocation was about 3.83 GiB across five subjects.

| Head initializer | GNM ear mm | Prior ear mm | Prior shape mm | Prior IoU | Front mm | Temple mm |
|---|---:|---:|---:|---:|---:|---:|
| GMR | 2.55 | 2.47 | .76 | .763 | 2.54 | 4.27 |
| UIKA → GMR residual | 3.26 | 3.08 | .76 | .721 | 2.69 | 4.90 |

Same five subjects and metrics as above. Both have zero flipped triangles.
Reject promotion. The estimated offsets have an unknown origin relative
to GMR and the visible region provides little direct constraint on the
back of the ears. Retain the mapper as an opt-in experiment. Avoid
interpreting the UV offset as an absolute displacement from a GMR head.

## 2026-12-18 · Frozen GMR expression (FLAME-free temple fix)

Full report with render sheets: `tmp/flamefree_report/README.md` (local). The diagnosis used raw GNM coefficients aligned on the face:
- GMR identity with GMR expression: temple 2.22 mm
- fitted identity with fitted expression: 2.75 mm
- fitted identity with GMR expression: 2.24 mm

So the portrait fit's expression change, not its identity, bent the temples and ears that the front view can't see. `fitting.prior_anchor` now holds the expression at the learned head prior's value by default: `expression_anchor=inf` freezes it in `gnm_fit.solve`. Override with `VHUMAN_PRIOR_EXPRESSION_ANCHOR`; a finite value applies a soft penalty on off-face (non-`hockey_mask`) expression displacement. `uika` and `uika-flame` have no learned expression, so they keep anchor 0.

Five held-out subjects, prior ear, portrait only (mm, lower is better):

| head start | prior ear | front | temple | ear region | whole skin | face | IoU | ±90° LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GMR, before | 2.47 | 2.54 | 4.27 | 6.51 | 3.52 | 0.87 | .763 | .172 |
| uika-flame control | 2.93 | 2.78 | 3.77 | 7.93 | 3.81 | 1.22 | .644 | .150 |
| **GMR, frozen expression (default)** | 2.49 | 2.53 | 3.81 | 6.02 | 3.21 | 0.91 | .767 | .174 |

Costs: cheek +0.23 mm and face +0.04 mm. A soft anchor (weights 1–1000 on mh_000000) landed between the unanchored and frozen fits. Profile LPIPS did not move with any geometry change: the uika-flame advantage is the coverage of the side texture, so filling the side texels is the next lever. `VHUMAN_UIKA_MAP=diff` fits edge differences of the UIKA offsets, which cancels their unknown origin. It is safe but small: at gain 1 the update is 0.01 mm, and on one subject gain 300 moved temple 3.83 → 3.76 mm. It is opt-in, and its 5-subject result is pending in `tmp/ear_bench_uika-gnm3`. `uika_compare.py --ref/--ids` and `uika_appearance.py --modes` support this comparison.
