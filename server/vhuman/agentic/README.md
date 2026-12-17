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
