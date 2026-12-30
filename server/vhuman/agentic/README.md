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
* `--portrait-eye2` includes the appearance fit and stages two layered
  Cycles eyes. Each uses its own gated albedo when available, a polar
  displaced iris, a pupil cup, a refracting shell and a vascular sclera.
  Vessel paths and fine fibres are procedural. The first bake can take
  several minutes per eye. Later views can reuse the matching scene bake.
  The analytic template still drives placement and mobile export.
* `--eye-illumination` includes the appearance fit. It estimates scleral
  brightness from visible sectors and approximate spherical normals under
  the portrait HDR. Inconsistent or one-sided readings keep the standard
  brightness. Both new options rotate sharp reflections with the HDR
  and respect lid occlusion. During motion the layered eye recomputes
  sharp HDR reflections per requested frame. The analytic eye keeps
  physical lighting alone for motion. Studio lights use the normal
  Cycles reflection path.
* `--periocular-detail` adds a separate signed bump texture in metres.
  It combines image ridges and available learned normals, fades near lid
  contact and uses the captured surface to reject hidden texels. See
  `assets/candidate/periocular_height.npy` and `periocular_confidence.png`.
  This leaves the facial mesh and existing displacement controls unchanged.
* `--eye-hair-v2` fits groups of eyelashes and local brow density. When
  learned coverage is missing, only contrast inside confidently parsed
  brows contributes. The scene records strand counts and the evidence
  source. The candidate's `eye_region.json` records the per-lid estimates.
  Rebuild this file to pick up optional stroke guides. Within accepted
  segments, isolated dark ridges spanning at least four consecutive strip
  samples can guide nearby roots and lean. The builder extrapolates each
  ridge to the lid and stores its fractional distance from the inner corner,
  tilt in degrees toward the temple and confidence. The guides preserve
  strand counts and clump membership. Individual hairs and curl are inferred.
  Older files use the existing segment estimates.

  On upper lids, a dark lash band can interrupt the detected ridge.
  If the segment passes the same exclusion and contrast checks but has
  no continuous ridge, the fallback searches directions from −20° to
  +20° in 5° increments. A line must be darker than both flanks in at
  least six rows, including two near the rim. Confidence is capped at .45.
  Lower lids keep the continuous ridge detector.

  Rechecking previously accepted segments from five portraits yielded
  one guide each on the lower lids of mh_000001 and s6_blond. The largest
  root shifts were .133 mm and .070 mm respectively. Posed strands were
  identical on glover, s4_bald and mh_000031. This checks the fallback
  and magnitude of the change. This initial check used continuous ridges.

  Repeating the check on 17 heads with the original segment exclusions
  yielded 8 upper guides in 7 of 12 accepted segments, up from 5 in 5.
  The three additional guides affected filippetti and glover. In the
  posed geometry, maximum root displacement was .164 mm and .144 mm
  respectively. These are inferred group directions. Neither crop gives
  a reliable count of individual lashes.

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
Use `--variant combined` for just the paired comparison. Additional
opt-in variants are `illumination` and `layered`. To hold the hair and relief
settings fixed, use the following arguments with the same command.

```sh
--reference combined --variant combined_illumination --variant combined_layered \
    --variant optical --samples 128 --device hip
```

Here `optical` includes both changes. Each comparison uses the specified
reference, which defaults to `baseline`. Supply the same `--reference` and
one `--variant` to `eye_cohort` when pooling subjects. Use `--samples 128`
for a source-only confirmation.
CPU is the default. Select a supported backend with `--device`. `--confirm` uses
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

For a cohort, give each subject a directory under one study root.
Report the same variant for each subject, listing held-out names both
in the full list and after `--held-out`. The report checks paired render
settings, reference rings and opening provenance before pooling.

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_cohort \
    tmp/eye-study subject_a subject_b subject_c --held-out subject_c
```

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
and remaining pupil errors do not support changing defaults. The following study extends those checks.

### Paired 128-sample checks

Cycles HIP on a Radeon RX 9070 XT rendered 17 subjects at 1024 px.
Each pair on revision `2660491e` compares the default against
`--variant combined` with the same source, light and camera. The five
held-out heads were s2_beard, s5_south_asian, salda, mh_000001 and
mh_000031. Values are medians over the eyes measurable in both renders.

| Measure | Development, 12 heads | Held out, 5 heads |
|---|---|---|
| Opening IoU | .7786 → .7772 | .7968 → .7960 |
| Iris Lab error | 5.40 → 5.14 | 7.77 → 7.22 |
| Sclera Lab error | 10.16 → 10.15 | 8.95 → 9.02 |
| Pupil ratio error | .139 → .045 (8 eyes) | .030 → .055 (2 eyes) |
| Brow profile MAE | .156 → .109 | .146 → .145 |
| Lash contrast MAE | .0205 → .0209 | .0236 → .0235 |

### Layered portrait checks after the tint fix

The preceding 17-head results are historical. In the original appearance
fit, saving the final document could overwrite the renderer's sclera tint
while leaving the reported colour adjusted. Rebuild the optical assets and
placement to pick up the fix. The following comparisons supersede the first
two layered pilots. Each uses the same photo, HDR, camera, 1024 px resolution,
128 Cycles HIP samples and identical brow and lash strand arrays within a
subject. The reference is `combined`. Lower Lab error is better.

| Head | Iris Lab, reference → optical | Sclera Lab, reference → optical |
|---|---|---|
| s6_blond | 9.67 → 5.89 | 8.36 → 8.50 |
| mh_000001 | 8.84 → 7.08 | 12.55 → 13.97 |
| s4_bald | 3.75 → 5.49 | 10.61 → 10.49 |
| glover | 3.47 → 5.96 | 15.51 → 14.99 |
| mh_000031 (held out) | 19.07 → 9.58 | 6.17 → 6.82 |

The first two heads also have separate checks for each option. On
mh_000001, illumination alone gave 12.47 sclera error and the layered
model alone gave 14.07. On s6_blond these values were 8.80 and 8.03.
Only one eye supported the directional estimate on s6_blond, so the
bilateral gate left gain at 1 instead of the reference fit's .952.
Both options also enable light-following reflections.

Across ten eyes the median paired change in iris error was −1.76 and
in sclera error was +.15. Median opening IoU stayed at .801. Pupil ratio
error fell from .045 to .025 on four paired eyes, but measurable eyes
fell from seven to four. The five heads include development cases, and
the single held-out head lacks a paired pupil measurement.

A separate test lowering the sclera coat IOR from 1.376 to 1.336 on
the optical variant moved sclera error from 13.97 to 13.91 on mh_000001
and 8.50 to 8.41 on s6_blond. The small changes at a single sampling
seed do not explain the regression. The shader remains unchanged.

Vessel generation and crossing checks for the two pilot left eyes took
198 → 8 s and 262 → 10 s on local CPU runs. Hashes of all points and
widths matched the previous algorithm. Crossing counts stayed at zero
and two respectively. These timings exclude rasterization and rendering.

The s6_blond preview at 640 px and 8 samples showed coherent synthetic gaze
and lid closure and no obvious gap at ±30° yaw under side lighting. These
are visual checks only. Overall exposure, eye-white colour and missing
catchlights remain visible limitations. Keep all options off by default.

### Pupil and reflection follow-up

Rebuild placement to save the measured extent, orientation and energy
of catchlights that agree across the two fitted corneas. With light
following enabled, if the HDR metadata lacks eye lamp shapes, a bilateral
pair can supply a shape when its direction is within 22° of a lamp
estimated from eyes in the same HDR. This replaces the generic sharp
reflections for that image. Diffuse lighting is unchanged. Unpaired
detections can only refine existing eye lamp directions. For layered
motion see the blink checks below.

The visible pupil fit excludes rays through compact glare. If the
narrow edge fit fails, an iris of radius at least 12 pixels also gets
a wider search for a sustained transition. It requires at least 48
supporting rays and opposing arcs. Look for `pupil_soft_edge` in the
observations. Remeasure both sides of any comparison after updating
the detector.

On the five optical heads above, paired pupil coverage increased from
4 to 7 of 10 eyes. The other three lack usable photo measurements.
This is a measurement change. It does not establish that the underlying
pupil geometry improved. Only s4_bald and mh_000001 triggered lamp
recovery. At 1024 px and 128 samples, s4_bald gained a matching glint
in each eye with two smaller detections still missed. On mh_000001
the matched offsets fell from .123/.195 to .097/.098 iris radii.
The peak brightness ratios relative to the source fell from 4.26/7.25
to .75/.99. One extra reflection remained. The paired renders kept
the previous optical geometry and changed only the reflection inputs
and shader logic.

### Portrait iris relief and chamber depth

Layered asset version 21 moves the back of the chamber behind the
recessed pupil cup. The previous rear surface intersected the cup.
Portrait bakes filter fine angular noise and add seeded radial bundles
to both colour and height. These fibres are synthesized from the
measured colour profile. Their exact pattern cannot be inferred from a
small iris in the photo. For layered HDR reflections the lid
visibility test follows the mirror ray from each shell vertex to the
environment using the final camera position.

Add `--closeups left` or `--closeups right` to `eye_study` to render
the same eye at −30°, 0° and +30° under the source HDR and repeat
the 0° camera with light from the left. The labelled sheet is in
`VARIANT/closeups/SIDE_closeups.png`. This adds four renders per variant.

On two 1024 px, 128-sample HIP comparisons, the mean absolute error
in apparent pupil ratio fell from .0137 to .0106 on mh_000001 and
from .0186 to .0098 on glover. Median linear luminance in the central
14% of the iris radius fell by 18–35% across the four eyes. Iris
Lab error rose from 7.08 to 7.16 and 5.96 to 6.05 respectively.
Texture contrast error was mixed, and missed and extra reflection
counts stayed the same. The 640 px, 32-sample left-eye close-ups of
mh_000001 showed no visible chamber seam. The outer sclera showed
strong surface relief in grazing light at −30°. These are visual
checks on one head. The layered model remains opt-in.

### Layered tear film and lid contact

For layered portraits the wet coat uses 15% of the sclera height amplitude.
The underlying tissue bump and vessel textures stay unchanged. The upper
and lower tear menisci use closed, tapered cross-sections on a quadratic
spline through the lid region. The pink lower margin follows that same
curve. Interpolation of the skin attachment weights carries the strips
through lid motion. They stay attached to the lids even where the
reconstruction leaves a gap to the globe. Rebuild prepared meshes to
update these attachments. The standard eye path retains its original tubes.

A matched 640 px, 32-sample check used the left eye of mh_000001 at
−30°, 0° and +30° with the source HDR and a frontal studio side light.
At −30° the outer white showed fewer bright ripples. In a fixed crop
(x 394–424, y 300–350, more than 5 px inside both eye masks), the RMS
of linear luminance minus a 2.5 px Gaussian blur fell from .0471 to
.0280 across 891 pixels. Mean luminance went from .2654 to .2588.
This measures local smoothness on a single view. No reference photo
exists at this angle. The lower wet line still has uneven highlights.
A separate synthetic s6_blond blink checked the attachment geometry
on three poses without rendering.

### Inner lid lining and upper shadow

In Cycles, a layered portrait with bound tear strips gets a narrow inner
surface between each strip and the fitted globe. The inner row retreats
along the head axis and projects just inside the scleral sphere. The
corneal bulge hides the return where the lid crosses it. Each motion
frame uses the moving lid and the shifted eye centre. Set the material
override `peri_lid_lining` to 0 to disable the added geometry.

The layered shade uses fractional coverage to locate the upper lid and
smooths the falloff across columns within the aperture. The stronger
of the directional shadow and contact band wins where they overlap.
The source-view render fit uses the same falloff. Within 2.5 mm of
the eye on opaque skin, the profile pass restores the native pixel
when luminance falls below half both its native value and the local
3 × 3 median. The profile records the count in `lid_native_restored`.

A 640 px, 32-sample frontal check on mh_000001 under the source HDR
and a studio side light lost 40 of 36,866 eye pixels at half coverage.
The studio baseline also predates the medial fold. Restoring native
skin affected 19 and 34 pixels respectively. The upper rim stayed
darker than before. Shorter shadow widths brightened the iris further
down, so the 5 mm width remains. Three synthetic poses kept all four
inner rows at least .05 mm inside the sphere. The pose check used
geometry only.

With the upper lining enabled, the directional shadow now eases over
its first 1.5 mm at the default width. The radial contact fade still
limits light at the edge. The change affects the render and the
source-view shade fit. The table shows the median per-pixel ratio of
linear luminance to the unlined baseline in rows 1–15 below the upper
edge (columns 206–439, eye coverage above .95 in both images). The two
lined columns use the same Cycles passes.

| Left eye, mh_000001 | Prior shadow | Revised shadow |
|---|---:|---:|
| Frontal HDR | .967 | 1.002 |
| +30° HDR | .954 | .977 |
| −30° HDR | .990 | 1.021 |
| Frontal studio | .968 | 1.001 |

The lining reduced visible area by .68% at +30° and .86% at −30°.
The −30° and studio baselines use the earlier inner corner. The
−30° rim is now slightly brighter than that baseline. The median
ratios in rows 31–45 changed by less than .001 in all four views.
These checks measure continuity with an earlier render. There is no
photographic ground truth for these views.

### Synthetic blink check

Generate three poses for a prepared portrait in a new directory.
Pass that directory to the motion review with frames 2 and 3.

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_blink_probe \
    tmp/portrait-review tmp/blink-probe --strength .95
```

Frame 1 is the captured head. Frames 2 and 3 apply half and all of
the requested strength. To test horizontal gaze with a slight blink,
add `--strength .15 --gaze-degrees 9.1673`. Both eye joints turn by half
the requested yaw on frame 2 and by the full amount on frame 3.
The probe projects small triangle inversions
back to a minimum signed area ratio of .06 on exterior skin and rejects
corrections over .25 mm. The resulting motion file records the maximum
correction and the smallest area ratio per pose. This check cannot rule
out self-intersections or contact errors. Of 17 heads, 16 passed at .95.
The remaining head, mh_000002, passed at .80.

At 640 px and 32 samples, the rendered left eye of mh_000001 covered
36,826 pixels in the static reference, 18,301 halfway through the blink,
and 392 at .95 strength (eye mask above .5). This includes occlusion
by lashes. The near-closed pose retained a thin slit and showed some
stretch in the upper-lid texture. These initial motion renders omitted the static
catchlight enhancement.

### Interactive Blender gaze controls

For a prepared layered portrait, create a new rig directory with

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_rig \
    tmp/portrait-review tmp/eye-rig
```

Open `tmp/eye-rig/scene/head.blend` in Blender 5.2. Select **Eye Controls**
above the eyes and expand **Object Properties → Custom Properties**.
Adjust `yaw` (±20°), `pitch` (±16°, positive up), and `blink` (0 to .95).
The anatomical `left_` and `right_` properties add offsets before clamping.
For a wink, leave the shared blink at zero and raise `left_blink`. Hover
over a property and press **I** to key it. All zeros restore the captured
gaze and expression with the contact adjustment applied. The rig uses native drivers and needs no add-on or script permission.

The optical parts rotate about their fitted centers. The skin, lid margins,
lining and lashes interpolate a grid of 27 poses. The same triangle
checks as the blink probe run on each sample during export. If a portrait
fails near closure, try `--max-blink .8` with a fresh output directory.
The rig supports a fixed portrait head pose. Use the motion workflow
below for a moving head. Lid strain updates during playback.

By default the rig uses studio lights. To use a fitted portrait light,
append `--light PATH` to the export command, where PATH contains
`light.hdr` and `light.json`. The HDR is packed in the scene. In
**Eye Controls**, key `light_yaw` in degrees to turn the environment
and `light_gain` from 0 to 4 to scale its intensity. The initial values
are 0 and 1. The same controls drive the recovered highlights. Keep
the original scene camera and move it to change the viewpoint. Use
Cycles rendered view with scene lights and world enabled.

To verify a saved rig against its pose files, run from the project root

```sh
blender -b --factory-startup tmp/eye-rig/scene/head.blend --disable-autoexec \
    --python-exit-code 1 --python server/vhuman/reconstruction/validate_eye_controls.py
```

### Pupil size and iris response

Use **Eye Controls → Custom Properties** in a newly exported rig.
With `light_gain` at 1 and the pupil offsets at zero, each eye uses
its fitted aperture. The rig deforms the textured iris rings around
the optical axis. The outer iris, cornea, texture coordinates and cup
depth stay fixed. The dark cup changes width to cover the opening.

| Control | Range | Effect |
| --- | --- | --- |
| `pupil` | −1 to 1 | Negative constricts both eyes and positive dilates them |
| `left_pupil`, `right_pupil` | −1 to 1 | Add to the shared setting on the anatomical side |
| `pupil_auto` | 0 to 1 | Scale the light response, default 1 |
| `light_gain` | 0 to 4 | Scale studio lights and background, or the fitted HDR and its highlights |

At full response, halving the light adds .25 to the dilation control.
Doubling subtracts .25. The combined control is clamped to ±1.
Contraction reaches 55% of the fitted radius. Expansion adds up to
65% of the fitted radius, limited to 48% of the remaining iris width.
The response is an instantaneous animation prior tied to the gain
slider. Camera exposure, individual lamp edits and gaze direction
do not drive it. For delayed adaptation, key `pupil_auto` to zero
and animate the pupil controls directly.

### World-space gaze target

Start from an unanimated eye rig. Write the result to a new file.

```sh
blender -b --factory-startup tmp/eye-rig/scene/head.blend --disable-autoexec \
    --python-exit-code 1 --python server/vhuman/reconstruction/eye_target.py \
    -- tmp/target.blend
```

Move the selected **Gaze Target** sphere in front of the face and key
its location. The head pivots as a rigid unit. Each eye solves the
remaining rotation from its own fitted axis. The target's custom
`head_follow` property sets how much the head turns. Zero keeps it
still. Set `fixation` to zero to release both head and eyes. Shared
yaw and pitch on **Eye Controls** remain additive offsets. The target
drives the four side-specific angle controls. Stay within the existing
±20° yaw and ±16° pitch limits or the eyes will stop short.

### Coordinated head turn

Use the fresh target rig before adding keyframes.

```sh
blender -b --factory-startup tmp/target.blend --disable-autoexec \
    --python-exit-code 1 --python server/vhuman/reconstruction/head_turn.py \
    -- tmp/turn.blend
```

The four-second example keys the gaze target first and a separate
**Head aim** object 105 ms later. The head accelerates and decelerates
over 460 ms while the eyes compensate. A weighted Hook modifier holds
the lower neck at its starting position and releases the skin gradually
toward the jaw. These weights assume the portrait rig's Y-up coordinates
in metres. Check eye limits and neck contours on other portraits.

### Expression pass for a head turn

For a GNM turn with animated lashes and missing brows, use the matching
scene archive from the portrait build. Keep the original turn for comparison.

```sh
blender -b --factory-startup tmp/turn.blend --disable-autoexec \
    --python-exit-code 1 --python server/vhuman/reconstruction/eye_expression.py \
    -- tmp/rig/scene/scene_assets.npz tmp/expression.blend
```

The four-second action keys **brow_lift** and **soft_smile** on **Eye Controls**.
The skin and brow fibers share displacement fields. The brow arcs follow GNM
landmarks. Fiber color, density and lash curl are artistic estimates.
The pass assumes the portrait's Y-up scale and ten points per animated lash.
It curls each keyed pose while retaining the roots and segment lengths.
The controls also drive the existing forehead, central brow, orbital,
under-eye and cheek wrinkle maps. The nose stays independent.

### Three-stage portrait review

For a layered GNM portrait with the fitted HDR, camera, native skin IDs,
animated lashes and **no pre-existing brow groom**, run the following on
CPU with Blender 5.2 and FFmpeg available locally. Use a fresh output folder.

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_delivery \
    tmp/portrait-review tmp/eye-delivery --light tmp/portrait-review/light_v1 \
    --blender "$VHUMAN_BLENDER"
```

The default demo runs four seconds at 24 fps. The three stage folders
contain `eyes.mp4`, `final.blend`, `render/` and `video.json`. The driver
uses a full-closure sample grid. A failed contact or orientation check stops
the build. Keep portrait files, captures, derived textures and rigs local.

* **P0** adds tapered iris depth variation, a softened shell blend, wet lid
  and tear materials, regional color correction and an allowance for
  subdivision shrinkage. Build relative expression keys against the neutral
  contact-corrected basis. Raw mesh coordinates can differ by millimetres.
* **P1** binds each brow root to a skin triangle. `brow_density` blends
  from portrait-conditioned thickness to the full procedural groom.
  `left_brow_offset` and `right_brow_offset` add independent movement.
  The animated light response is baked into `pupil`. Turn `pupil_auto` back
  on for live exposure control after removing that channel's animation.
  The review action uses a small asymmetric closure delay, an overshoot,
  changes in fixation depth and local skin folds. Recovery of actual
  individual hairs and precise skin microgeometry from one photo is uncertain.
* **P2** measures the source camera crop with gaze tracking temporarily
  disabled. Where at least 40% of angular samples support the iris edge,
  each iris or sclera color adjustment must reduce the error of the median
  RGB triplet by at least 2%. See `calibration.json`. This is a same-photo fit.
  The review includes nine camera angles and three more HDR orientations.
  The final camera moves between a portrait, paired eyes and a single eye.
  A rectangular softbox lights the last shot. The camera assumes Y-up.

The per-frame reports cover exterior skin **vertices after one subdivision**
and eight distal samples per lash against the moving shell. The reports
exclude shader displacement, strand thickness and unsampled points. The
separate grid test covers the exterior control mesh including edge midpoints
and triangle centers. Neither check proves continuous separation.

To repeat the image evidence check on other staged portraits, use
`python -m server.vhuman.agentic.eye_recheck OUTPUT ROOT [ROOT ...]`.
It writes separate proposals for grossly truncated openings where the
network and tracker agree. It leaves the original reports unchanged.

To transfer a single-camera sequence, provide sorted PNG frames of one
face and choose the desired number of target frames.

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_capture \
    tmp/camera-frames tmp/controls.json
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-delivery/P1/final.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_take.py \
    -- bake tmp/take.blend tmp/controls.json 96
```

Use `-- check tmp/transfer.json tmp/controls.json` to compare normalized
tracked aperture with animated central tear-strip separation instead.
This correlation measures timing. It cannot certify absolute geometry.

### P3.1–3.3 macro detail

Start from the packed P2 review scene. Keep its camera, timing and softbox
for a matched comparison. Use a fresh folder because the renderer skips
existing frame files.

```sh
mkdir -p tmp/eye-detail
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-delivery/P2/final.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_periocular.py \
    -- tmp/eye-detail/portrait.blend
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-detail/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_stage_check.py \
    -- tmp/eye-detail/report.json tmp/eye-delivery/exterior.npy
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-detail/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_camera.py \
    -- movie tmp/eye-detail/render
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_movie tmp/eye-detail 25 57
```

The macro pass softens existing displacement and normals near the lid,
adds a single nonrepeating grain map in rest coordinates and fits the
crease channels to the neutral tear curves. The lower margin expands about
its ring centers. The finer lash layer uses interpolated anchors on each
lid and follows the same pose weights. The controls assume the portrait
rig's Y-up orientation, 8-point tear rings, 24-point margin rings and
10 samples per lash. The seeded hair and pore pattern are estimates.

### P3.4–3.6 iris, cornea and sclera

Use the staged scene from the same portrait as the P3.3 rig. The
generator uses each original eye's dimensions and seed and checks that
vessel counts match. It creates separate maps for stromal contrast, pigment,
surface relief and three vascular components. The iris maps follow the
existing pupil deformations in polar UVs. The fine structure is synthetic.

```sh
mkdir -p tmp/eye-optics
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_tissue \
    tmp/eye-delivery/scene tmp/eye-optics/tissue.npz
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-detail/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_optical_detail.py \
    -- tmp/eye-optics/tissue.npz tmp/eye-optics/portrait.blend
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-optics/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/check_eye_optics.py
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-optics/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_camera.py \
    -- movie tmp/eye-optics/render
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_movie tmp/eye-optics 25 57
```

The visibility nodes now query the scene's active camera, including when
switching from the fitted camera to the moving review camera. The check
compares those nodes with independent world-space rays against the same
lid cage, lining, margin and tear geometry. It excludes shader displacement.
The surface highlight uses a tear-film IOR of 1.336. The refractive
chamber keeps its fitted bulk IOR. The keyed `left_film_refresh` and
`right_film_refresh` controls on **Eye Controls** lower the roughness
after each blink. Their decay is an animation prior. Rebuild or rekey
them if the underlying blink timing changes.

### P3.7–3.9 focus, temporal filtering and contact checks

Start with the four-second P3.6 take. Use a new directory for each take.
The editable pupil track combines light adaptation, a delayed response
to the depth of the gaze target and low-amplitude fluctuations. A partial
blink accompanies the final gaze return. Both tear-film tracks are rebaked.
These timings are artistic estimates from a single still portrait.

```sh
out=tmp/eye-motion
mkdir -p "$out"
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-optics/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_motion_polish.py -- "$out/portrait.blend"
"$VHUMAN_BLENDER" -b --factory-startup "$out/portrait.blend" \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/check_eye_optics.py
"$VHUMAN_BLENDER" -b --factory-startup "$out/portrait.blend" \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_stage_check.py \
    -- "$out/report.json" tmp/eye-delivery/exterior.npy --detailed
"$VHUMAN_BLENDER" -b --factory-startup "$out/portrait.blend" \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_camera.py -- movie "$out/raw"
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_temporal "$out"
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_movie "$out" 25 57
```

The detailed check uses one subdivision level and the matching exterior
mask. It samples corners, triangle centers and edge midpoints with signed
EXR heights, animated wrinkle weights and orbital attenuation. Lash samples
include roots and quarter segments with interpolated radii. A nonpositive
sampled radial gap fails the check. This estimates clearance against the
rotated eye profile. Cycles tessellation, curved hair interpolation and
motion between frames can differ.

The offline filter blends only adjacent raw frames in each shot and rejects
inconsistent optical flow, large color differences, highlights and strong
edges. The original PNGs remain in `raw/`. Compare `temporal.json` errors
in 8-bit channel units using the same raw flow for both sequences. Real
lighting changes and optical flow errors also contribute to the metric.

### P4 brow density, lash variation and skin under grazing light

Use the P3.9 packed take. The secondary brow mesh interpolates neighboring
guides with the same weights in each expression. It follows **Eye Controls**
→ **brow_density**. Leave the source setting unchanged for the sparse
portrait. For a denser variant, raise it to 0.69. The hair directions,
fine strands and pore positions are estimates. Both lash layers retain
their first segment while the free tips vary. Skin shading uses the same
rest coordinates as the orbital attenuation mask and keeps displacement
unchanged.

```sh
out=tmp/eye-portrait
mkdir -p "$out"
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-motion/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_portrait_detail.py -- "$out/portrait.blend"
for take in tmp/eye-motion "$out"; do
    "$VHUMAN_BLENDER" -b --factory-startup "$take/portrait.blend" \
        --disable-autoexec --python-exit-code 1 \
        --python server/vhuman/reconstruction/eye_camera.py -- review "$take/review"
done
```

With `out` still set to the new folder, repeat the P3.9 commands starting
at `check_eye_optics.py` through encoding. The detailed check also compares
the secondary brow drivers with the guide channels on every frame.
The review renders nine fixed-pose views through both profiles and three
rotations of the lighting. They test appearance outside the source view
without providing ground truth for hidden surfaces.

### P5 lower eyelid, tear response and temple relief

Use a fresh output folder and the packed four-second P4 portrait.

```sh
out=tmp/eye-waterline
mkdir -p "$out"
"$VHUMAN_BLENDER" -b --factory-startup tmp/eye-portrait/portrait.blend \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_waterline.py -- "$out/portrait.blend"
"$VHUMAN_BLENDER" -b --factory-startup "$out/portrait.blend" \
    --disable-autoexec --python-exit-code 1 \
    --python server/vhuman/reconstruction/eye_camera.py -- review "$out/review"
```

Repeat the P3.9 validation, movie and encoding commands with this new
`out`. The movie uses 864 × 540 pixels. Review stills remain at 480 × 300
for a direct comparison. The new margin assumes 24 vertices per ring and
a temple-to-nose path. Each pose retains its ring centers and medial
punctum. The tear strips and margin coat use the existing per-eye refresh
channels. Rebuild these channels if you retime the blinks.

The temple and cheek attenuation is a hand-tuned adjustment to the packed
rest atlas. The clearance check reads the same green channel as the shader.
The roughness response models the visible effect of tear redistribution.
It does not simulate fluid transport or infer tear volume from a portrait.

### P6–P10 portrait delivery

For the subsequent CPU workflow, see [P11–P24 eye reviews and outstanding work](EYE_CPU.md).

Use the local CPU environment with the GNM, face tracker, lid detector
and portrait assets installed. Use Blender 5.2 and OpenUSD Python bindings
for the portable export. Use a new output directory per portrait or take.
The default build reconstructs a single frontal face, stages a layered
eye rig, bakes a six-second performance, checks clearance, exports USDC,
renders and filters the movie, and decodes the result. Local input,
intermediate caches and texture maps can contain identity information.

```sh
PY=tmp/vhuman-cpu-venv/bin/python
export TMPDIR="$PWD/tmp"
"$PY" -m server.vhuman.agentic.eye_pipeline --front portrait.png \
    --blender "$VHUMAN_BLENDER" --out tmp/eye-delivery-final
```

An existing layered reconstruction can replace `--front` with
`--root RECONSTRUCTION --light LIGHT_DIRECTORY`. The directory must
contain the matching fitted light.hdr and light.json when explicitly supplied.
Without a light directory or an automatic light fit, the CLI uses the
bundled interior HDR, omits lamp-specific refinement and skips photo-color
calibration. If the interactive grid fails its collision check, the
pipeline tries 0.2, 0.4 and 0.6 mm of additional recession. The original
portrait data stay unchanged. Inspect `work/contact_fit.json` and `report.json`.
The current
calibration crop expects a centered frontal portrait with square pixels.
For a P9 checkpoint, use the following command. To start from P5 instead,
also pass `--staged` with its original scene directory.

```sh
"$PY" -m server.vhuman.agentic.eye_pipeline \
    --checkpoint tmp/eye33/P9/portrait.blend --exterior tmp/eye27/fullrig/exterior.npy \
    --out tmp/eye-delivery-final --width 640 --samples 6 --blender "$VHUMAN_BLENDER"
```

Use `--track controls.json` with a fresh destination for a capture from
`eye_capture`. The input is resampled to 144 frames. The shared blink,
per-eye offsets, gaze, smile, brows and tear refresh keys stay editable.
The original action is saved in the file. A 0.5% smile dead zone removes neutral tracker noise. `--step 2` renders a 12 fps
review of the 24 fps action. Widths 1920 and 3840 use 16:9, other
presets use 16:10. Cycles defaults to CPU. `--backend OPTIX`, CUDA,
HIP, ONEAPI or METAL selects an installed backend explicitly and fails
if it has no matching device. Only CPU was exercised here.

For an interrupted movie, pass `--resume --out DIR` with the original
settings, exterior array or `--no-validate`, and optionally `--no-usd`.
Resume requires the completed portrait.blend. The render manifest checks
the packed scene digest and sampling settings. Complete PNGs are reused.
Use `--no-movie` for a rig and export only. The companion USDZ bundles the maps. The USDC needs the adjacent
`maps/` directory. It uses a Y-up metre stage, head and binocular joints,
sampled mesh deformation, animated linear BasisCurves for lashes, and
UsdPreviewSurface. Blender is authoritative for displacement, wet refraction,
procedural shading and groom interpolation. The exporter checks skinned
positions against the Blender cache at the first, blink, macro and last
frames. It exports the portrait skin and eye assembly, excluding unrelated
mouth internals, lighting and scene helpers.

#### What the passes measure

* P6 changes polar stroma and vascular detail, skin normal and height gain,
  hair roots, limbal coverage and wet corner shading. The existing fitted
  corneal chamber and bulk IOR are preserved.
* P7 adds shape correctives and a second fixation. The clearance audit
  samples half-frames around blinks and bounds straight segments in
  eye-local coordinates against the angular shell profile. Reported
  unresolved intervals require inspection. These checks do not cover
  continuous Cycles tessellation or strand-to-strand dynamics.
* P8 refits spheres to the staged sclera and estimates neutral aim from
  the visible iris. It stores fitted center and radius as metadata and
  preserves the calibrated rig dimensions. It applies the aim offset at
  zero fixation. Unsupported sectors retain procedural detail. The
  narrow-opening check combines consistent masks under a second exposure.
* P9 compares matched source crops, estimates render convergence in unseen
  views, and reports temporal warp error and image Laplacian variance.
  Neither convergence nor same-photo fit measures held-out identity accuracy.
* P10 packages the editable and sampled representations. Re-run the small
  deterministic tests with `"$PY" -m unittest server.vhuman.test_eye_rounds`.

### Eight-second eye performance

Bake editable Blender keys from a fresh interactive rig. Supply a new
output file and leave the original rig unanimated.

```sh
blender -b --factory-startup tmp/eye-rig/scene/head.blend --disable-autoexec \
    --python-exit-code 1 --python server/vhuman/reconstruction/eye_performance.py \
    -- tmp/eye-performance.blend
```

This preset targets a point 32 cm ahead of the eye midpoint, 2.5 cm
toward positive X and 3.5 cm down. It solves each fitted optical axis
separately and adds shared small gaze shifts and two asymmetric blink
cycles. A fixed seed makes timing repeatable. The preset keys pupil
response after a 0.2 s delay with slower dilation than constriction,
and disables the immediate driver contribution via `pupil_auto`.
Light edits after baking require updating the pupil keys. The timing
is an animation estimate. The last frame still has residual adaptation,
so this clip is intended for one-shot playback.

### Cornea and lid contact

Interactive export includes shell contact. To enable it on an authored
or existing motion clip, add `--contact` to either `eye_blink_probe`
command below. It requires both staged `scene/eye2_<side>.json` files
and the fitted placement report. Use the same placement and optical
assets when rendering. Rebuild the track after changing either.

The solver uses the renderer's sclera sphere fit, optical axis and
placement offsets. It evaluates the smooth cornea and sclera union
at each eye rotation. Near the socket, it advances exterior skin along
head-local Z toward a radial clearance of 0.12 mm. A 3 mm spatial falloff
moves adjacent vertices together. The subsequent triangle correction
can also adjust X and Y. The neutral frame can change where the original
fit intersects the shell. A bake fails if a checked vertex remains inside
the eye or the forward correction would exceed 3 mm.

The interactive rig also compensates for the difference between rigid eye
rotation and linearly blended skin. After projection, export checks a
9 × 9 × 9 slider grid against the shell at skin vertices, edge midpoints
and triangle centroids. See `poses/motion.json` under `contact_grid` and
the per-pose `contact` records. A negative gap or a sampled signed area
ratio below .06 rejects the rig. The test covers the exterior control
mesh. It cannot guarantee continuous separation between samples, after
subdivision or displacement, or for tear strips and the inner lining.

Five layered portraits passed at .80 maximum blink. On mh_000001 with
.95 maximum blink, the worst grid key had 1.691 mm of initial vertex
penetration. Over 729 slider combinations, the smallest sampled clearance
was .026 mm at an edge midpoint. The minimum signed area ratio was .06036.

### Animate the portrait from eye rotations

Use the 24-frame example to look up, blink, look down and return to the
captured expression. Supply a fresh output directory for each bake.

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_blink_probe \
    tmp/portrait-review tmp/eye-loop --fps 24 \
    --controls server/vhuman/agentic/examples/eye_motion.json
```

Each JSON object is one frame. Yaw ranges from −35° to +35° toward
positive head X. Pitch ranges from −26° to +22° with positive up.
Blink runs from 0 to 1. Layered portraits accept `pupil` from −1 to 1.
A frame such as `{"pupil": 0.4, "left": {"pupil": 0.2}}` sets the right
eye to .4 and the left to .2. These baked values override the shared
setting per side and use no automatic light response. Missing controls
default to zero on each frame.
Use anatomical side overrides to animate a wink or convergence, for
example `{"pitch": 6, "left": {"yaw": -3, "blink": 0.6}, "right": {"yaw": 3}}`.
For a three-frame gaze-only check use `--strength 0 --pitch-degrees 16`
without a controls file.

To drive the same skin from an existing native GNM clip, run

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_blink_probe \
    tmp/portrait-review tmp/eye-follow --motion tmp/native-motion
```

Use this option on clips that lack lid follow. Clips already marked
`gaze_skin` are rejected. The rig estimates blink from the central lid
gap for each eye, removes the rigid head transform, then applies the
local eye rotations to the expressed skin. It tapers motion at the
corners and during closure. The upper lid travels farther than the
lower one. A small depth change shapes the upper crease and lower
fold. These weights and folds are anatomical estimates from one pose.
The new render track preserves the input joint, rotation and expression
arrays and frame rate. Keep the original clip for fitting data and
camera metadata.

Pass the resulting directory as `--motion` with a one-based `--frame`
to the portrait renderer. With face hair and Blender saving enabled,
the scene bakes the mesh and lash positions for scrubbing. A hidden
mesh transfers animation to the lash curves through Geometry Nodes.
The lash tips flex on downward motion. Baking every lash pose adds
work proportional to clip length, so disable Blender saving for bulk
frame renders. Edit the controls and rebake to change the motion.
Other hair remains specific to the selected frame.

Across 17 heads the neutral, +16° pitch/+10° yaw, −18° pitch/−12° yaw
and first upward pose with a half blink passed the area check. Only
varas required correction (0.167 mm on the upward pose). This tests
mesh orientation. It cannot establish physical lid contact.

### Motion reflections and upper-lid texture

Layered motion scenes with fitted HDR lamp shapes use live Geometry
Nodes for the additional camera-only reflections. The visibility
graph follows the mirror direction from each shell vertex using the
scene camera position and the current optical pivot. It raycasts against
the posed skin cage, lid margins, lining and tear strips. Each tear strip
also reflects the fitted lamps, with a water IOR of 1.336 and the
`peri_tear_glint` multiplier (default .65). The strips exclude each
other and themselves from this extra pass. Set the multiplier to zero
to keep only their ordinary Cycles reflections.

The visibility test samples vertices before subdivision and skin
displacement. It assumes a perspective camera. Free viewport navigation
does not move the scene camera. The rig uses the fitted lamp shapes
available at export. Rebuild it when substituting another HDR.
Studio lighting uses native Cycles reflections.

In layered motion scenes with both tear strips on each eye, the
**Eyelid strain** Geometry Nodes modifier measures the mean area of the
triangles meeting each vertex. It runs after shape keys and before
subdivision, so it follows gaze, blinks and other expressions while
scrubbing. The ratio to the captured area is independent of rigid
head movement. The contact adjustment can change this ratio even
at zero gaze and blink.

Within 10 mm of an upper tear strip, expansion above 12% gradually
activates a four-sample albedo filter. At 97% expansion the filter
reaches full strength. Full-quality renders with a normal map also
blend in a denser pore layer along the vertical texture coordinate.
Both patterns stay attached to the skin atlas.

In full quality, local compression from 3% to 32% gradually brings
out an upper crease and two shallower lower folds. Their spacing
follows the captured lid arches and scales with the eye width.
These are estimated bump normals. They leave the collision mesh
unchanged. Set material override `peri_lid_folds` to 0 to disable
the folds alone. Set `peri_lid_strain` to 0 for the earlier fixed
stretch mask with no live compression. A missing lower strip also
selects that fallback.

The Blender validator compares live area ratios and stretch weights
with independent mesh measurements at the 27 rig poses and a wink.
Use material preview or Cycles to see bump detail.

At 640 px and 32 samples on mh_000001, the open motion frame and static
reference had catchlight peaks of .841 and .840 in linear luminance.
Their bright region centroids differed by .66 px. The halfway and
near-closed frames had no eye pixels above .65 in the central crop
(x 190–394, y 242–368). Visible eye area was unchanged in all three
pairs. The near-closed lid showed fewer vertical streaks, with some
remaining toward the temple. Across 21,230 shared skin pixels in
x 217–409, y 235–344, more than 5 px inside the opaque skin masks,
RMS luminance residual after a 3 px Gaussian fell from .00616 to .00541.
Mean luminance also fell from .160 to .154. This measures smoothing
and a slight darkening on one synthetic pose.

With 9.17° of eye yaw and .15 blink strength, the lid partly covered
the reflection. Its centroid moved 15.1 px horizontally at a .50
luminance threshold (x 266–333, y 249–317). Only 16 pixels exceeded
.65, so that higher threshold tracks just the brightest edge.

### Medial corner and lower punctum

Layered portraits with the caruncle enabled use a tapered mound and a
curved lateral fold. The shared inner corner and adjacent upper and lower
lid triangles carry the tissue during blinks. The nasal base spreads under
the lids. A per-vertex weight fades the wet coat toward the recessed
edge and darkens the base relative to the exposed crest. With the margin
enabled, a raised lip around a shallow depression suggests the lower tear
opening.
The dimensions are anatomical estimates. The single view cannot resolve
the opening accurately. There is no internal duct. Rebuild the prepared
scene to get the new surface bindings and material.

Matched 640 px, 32-sample left-eye views of mh_000001 at 0° and +30°
under the same HDR used identical eye texture and facial hair arrays.
Both views show a pink fold in place of the pale oval. Its outline still
stands out against the lid. The lower opening is difficult to see at this
scale. A separate test applied synthetic gaze and blink displacements
to the captured head. Both folds retained positive signed volume.

Relative to the first pink fold, the recessed perimeter and graded coat
reduced local contrast in both views. In 41 × 21 px crops centred at
(145, 355) and (200, 353), RMS gradient magnitude of display luma after
a 1 px Gaussian blur fell from .0231 to .0213 and .0302 to .0267.
This includes the crest and nearby lid. It measures softening on one
head and does not establish a better match to the source.

### Source-view lid shade fit

For a completed full-quality optical render from the photo camera or
`eye_study` close-up, try an independent strength for each upper lid
and surrounding rim. This CPU pass reads the original source image,
camera, fitted iris circles, native beauty and skin profile passes from
the render folder. Supply a new output directory.

```sh
tmp/vhuman-cpu-venv/bin/python -m server.vhuman.agentic.eye_shade \
    tmp/eye-study/optical/bench/render --out tmp/eye-shade
```

The fit uses the shared visible sclera and limits each change to .20.
After recomposition it requires a decrease of more than .10 in sclera
Lab error and allows at most .20 additional iris error. Missing evidence
keeps the prior strength. Inspect `shade.json`, `comparison.png` and
`beauty.exr`. Only the new output folder changes. The fit requires the
original HDR hash, intensity and orientation and a static view at the
original camera position. Do not reuse these controls for other lights.

At 1024 px and 128 samples, mean sclera error over the two eyes fell
from 8.50 to 7.85 on s6_blond, 10.49 to 8.32 on s4_bald and 14.99 to
14.03 on glover. Both MetaHuman images stayed unchanged. The fitter
uses tracker masks and receives no evaluation openings. These scores
measure agreement with the same source used for fitting. They provide
no evidence of improvement under relighting.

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
