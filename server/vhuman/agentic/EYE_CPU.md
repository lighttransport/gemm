# CPU eye reviews from P10

Use the CPU environment and model locations from the P10 workflow. Run from
the pixal3d directory with Blender 5.2, ffmpeg, NumPy, SciPy, OpenCV, the
face landmarker, lid line weights and the USD Python bindings available.
The input is a P10 review folder with a packed portrait, render settings,
and matched PNGs. Use its own staging folder and exterior mask. The
performance assumes the standard 144-frame, 24 fps take with cuts at 25
and 57.

```bash
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export VHUMAN_MH_MODELS="${VHUMAN_MH_MODELS:?Set the local model directory first}"
export VHUMAN_BLENDER="$HOME/local/blender-5.2.2-linux-x64/blender"
PY=tmp/vhuman-cpu-venv/bin/python
$PY -m server.vhuman.agentic.eye_cpu_rounds --p10 tmp/eye33/P10 \
    --staged tmp/eye27/fullrig/scene --exterior tmp/eye27/fullrig/exterior.npy \
    --out tmp/eye_cpu_review --width 512 --samples 5
```

Use a fresh output folder after changing code or models. Interrupted runs
can reuse saved rigs and complete PNGs with the same inputs and settings.
The output includes an index, matched galleries, movies, Blender scenes,
checksums and a final USDZ. Pass `--no-usd` to omit USD. Rendering uses
CPU Cycles. The low-sample movies show motion at 12 fps, with a temporal
filter reset at camera cuts. Use the packed rigs for high-resolution review.

## What changes

- P11 recovers corroborated arcs from tracker seeds and removes broad
  angular lighting from polar iris contrast. A missing or occluded annulus
  keeps the prior. The joint fit stores radius and center as metadata to
  preserve the contact-tested shell. The neutral optical axis and lower
  rim thickness can change. Opening fraction is a measurement.
- P12 adds a tapered aspheric sag adjustment, iris motion and subsurface
  scattering, sliding superficial vessels, tear reservoir redistribution
  and margin indentations. Catchlight directions approximate reflection
  from a distant source. These are priors, not measurements of tissue depth.
- P13 attenuates coarse relief using projected contrast and anatomical
  regions. It adds expression compression, lash follicles, vellus shafts,
  and adjusts brow direction, density and hair opacity. The fine shafts
  follow nearby control vertices. Pore positions are synthesized.
- P14 extends the take to 360 frames with changing fixation distance,
  pupil response, eyelid tension and opposing lash corrections calibrated
  at closure. The surface test bounds linearly interpolated triangles in
  rotating eye coordinates, using displaced vertex samples at subdivision
  level one. It cannot certify arbitrary nonlinear motion or finer render
  tessellation. Lash tubes use quarter-segment sampling.
- P15 estimates a broad diffuse fill from cheek and forehead normals and
  conditionally combines it with binocular glints. The existing environment
  provides specular reflections. USD carries seven skin blend shapes in
  addition to the residual animation and three skeleton joints. Edit weights
  relative to the exported take. USD Preview Surface approximates wetness,
  hair and color without reproducing the Cycles shader graphs.

- P16 softens narrow vessel traces in the packed scleral color and
  vascular maps. It changes lower lash curl and spread by follicle group
  while retaining the first segment and relative motion keys. New eye2
  bakes additionally smooth vessel paths with pinned branch attachments.
  The original P15 textures remain the input to the P16 packed pass.
  Use `--through 15` to stop before this pass.

- P17 regenerates scleral color, height and vascular depth maps from a
  shared tree per eye. It needs the matching eye2_left.json, eye2_right.json
  and referenced parameter files in the staging directory. The upper lid
  shading uses the rest-space tearline and fades with blink and brow lift.
  Tapered follicle collars follow the first segment of each main lash.
  The attachment audit measures both ring centers against that segment
  and rejects collapsed cross sections. It does not measure skin contact.
  USD carries the collar geometry and scleral color. The animated crease
  and layered vascular shaders remain Blender features.

- P18 adds rest-space grain and short microfolds aligned with the upper
  and lower eyelid rims. The tear strips gain a variable cross section
  and subdivision before reflection visibility is evaluated. Brow coverage
  blends shaft widths toward the full-density key using evidence.npz,
  holding strand centers fixed. The texture is a procedural prior. USD
  carries the smooth tear meshes and brow widths, while Blender also
  includes the skin bump and roughness variation.

## Continue directly from P17

Use the environment above and keep the original evidence.npz in the
parent directory. Check the reflection rays on the saved rig before
starting the full take.

```bash
D=tmp/eye34/P18
R=server/vhuman/reconstruction
"$VHUMAN_BLENDER" -b --factory-startup -noaudio tmp/eye34/P17/portrait.blend \
  --disable-autoexec --python-exit-code 1 --python "$R/eye_round.py" -- P18 "$D" 0
"$VHUMAN_BLENDER" -b --factory-startup -noaudio "$D/portrait.blend" \
  --disable-autoexec --python-exit-code 1 --python "$R/check_eye_optics.py"
"$VHUMAN_BLENDER" -b --factory-startup -noaudio "$D/portrait.blend" \
  --disable-autoexec --python-exit-code 1 --python "$R/eye_round.py" -- P18 "$D" 2 512 5 CPU
$PY -m server.vhuman.agentic.eye_round_review "$D" tmp/eye34/P17 18 180 --step 2 --previous-step 2
```

## Continue directly from P16

Use the environment above. Keep P16 and P17 under the same review root.
Skip the first command to resume a partially rendered P17 take and use
P17/portrait.blend as the Blender input in that case.

```bash
D=tmp/eye34/P17
R=server/vhuman/reconstruction
$PY -m server.vhuman.agentic.eye_rebake tmp/eye27/fullrig/scene "$D"
"$VHUMAN_BLENDER" -b --factory-startup -noaudio tmp/eye34/P16/portrait.blend \
  --disable-autoexec --python-exit-code 1 --python "$R/eye_round.py" -- P17 "$D" 2 512 5 CPU
$PY -m server.vhuman.agentic.eye_round_review "$D" tmp/eye34/P16 17 180 --step 2 --previous-step 2
$PY -m pytest --import-mode=importlib -q server/vhuman/test_eye*.py server/vhuman/test_portrait_eye2.py
```

## Numeric cohort checks

```bash
$PY -m server.vhuman.agentic.eye_cpu tmp/fold_val/hi tmp/eye_cpu_batch --workers 2
$PY -m server.vhuman.agentic.eye_cohort_motion tmp/fold_val/hi \
    tmp/eye_cpu_review/controls.json tmp/eye_cpu_batch
$PY -m unittest server.vhuman.test_eye_rounds server.vhuman.test_eye_precision
```

The batch uses Linux MemAvailable to cap worker count and hashes staged
assets, model files and fit code. Motion checks replay per-eye yaw, pitch
and closure on each native geometry. Each subject retries posterior offsets
of 0.2, 0.4 and 0.6 mm if needed. After those trials fail, the fallback
uses the interocular baseline for horizontal alignment and tests globe
radius caps from 14 to 12 mm in 0.5 mm increments. It preserves physical
limbus and pupil radius, corneal curvature and chamber depth. The cap is
an explicit geometry prior. It may move the projected iris and requires
a separate likeness review. The 3 mm contact correction limit still
applies. Each trial records vertex, edge midpoint and triangle centroid
clearance and minimum area ratio. Inspect motion.json for rejected frames.
For a successful fallback, fit.json and both *_fit.npz files contain
the placement and reconstructed neutral geometry in captured metres.
This does not overwrite the subject's staged assets or change unrelated rigs.
No cohort portrait renders are required. The CPU rig review uses the single
synthetic MH_000001 example. A supported arc measures coverage and does
not establish the accuracy of the inferred identity.

## P19–P24 milestone review

Start with the packed P18 scene and its sibling P11 identity, P12 reflection,
evidence and exterior files. Use the same staged source as P18.

```bash
export TMPDIR="$PWD/tmp"
$PY -m server.vhuman.agentic.eye_cohort_review tmp/fold_val/hi tmp/new-review/cohort tmp/eye34/P16/checked
$PY -m server.vhuman.agentic.eye_cpu_rounds --p18 tmp/eye34/P18 \
    --staged tmp/eye27/fullrig/scene --out tmp/new-review --through 24
```

Open tmp/new-review/index.html. Stop at 20 for ocular materials and skin,
22 for grooming and motion, or 24 for placement, fold controls and export.
Each preview samples odd frames of the 360-frame take. The final stress
clip uses every frame from 241 through 312 at 1920×1080. The 4K still and
paired source, macro and side views use the saved scene. The cohort overlay
pass is optional and measures image evidence separately from rendering.

Resume with the same inputs and settings. Use a fresh output directory
after code or input changes. P22 caches a draft take to fit blink correctives.
P24 audits the exported take with quarter-segment shaft samples from node
index 2 through the tips. This checks opposing rows within each layer at
integer frames only. Recheck after retiming or editing the rig. Use Blender
for Cycles material review. USDZ carries animated geometry and preview shading.

## P24 handoff and remaining work (2026-12-31)

The local MH_000001 review is in `tmp/eye35/index.html`. Media, inputs,
model data and intermediate caches stay local. P20, P22 and P24 each
passed 434 pose checks and 39,150 mirror rays. P24 passed usdchecker and
all 360 cache comparisons with maximum position error below 0.0001 mm.
The corrected take had zero sampled opposing lash overlaps.

| Stage | Left masked MAE | Right masked MAE | Left / right visible pixels |
| --- | ---: | ---: | ---: |
| P18 | 30.94 | 32.39 | 1468 / 1434 |
| P20 | 29.74 | 31.20 | 1467 / 1434 |
| P22 | 30.06 | 31.64 | 1467 / 1434 |
| P24 | 30.06 | 31.64 | 1467 / 1434 |

Follow up in this order.

1. Recover P20 source agreement while retaining P22 motion. Isolate grooming,
   pose and lighting changes with matched renders. Check the one-pixel left
   opening loss against the P18 mask before adjusting the lid.
2. Improve partial iris fitting from 16/26 supported eyes to at least 20/26.
   Keep weak arcs marked as inferred. On Filippetti, fallback placement moved
   projected center errors from 0.20/0.16 to 1.87/1.47 px. Require both
   projection and swept clearance checks when choosing a replacement.
3. Render matched source and relit oblique views for the other cohort heads.
   The 13-head review currently covers measurements and overlays. Inspect
   source-specific crease placement, vessel branching, corneal reflections
   and scleral shading under changing light.
4. Review brow and lash strand density against the photo, including newly
   generated strands where existing guides leave gaps. Extend collision
   tests across layers, between frames and along continuous segments.
5. Benchmark the 1.5× CPU speed target with fixed hardware, samples, threads
   and resolution. Record wall time and image error. Check the compact
   USDZ in target viewers for independent pupil motion and material differences.
