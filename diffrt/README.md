# diffrt — differentiable rendering + fitting on LightRT (HIP) / PyTorch / LightUSD, Cycles as reference

Inverse-rendering toolkit for pixal3d: LightRT answers "which triangle, where" on the GPU
(HIP, RX 9070 XT), PyTorch autograd does everything photometric (OpenPBR shading, Burley
subsurface, lights, textures), LightUSD loads USD + MaterialX OpenPBR scenes, and Blender
Cycles renders the reference images the fits are checked against.

## Environment

```sh
cd /mnt/nvme02/work/gemm/pixal3d
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib          # torch 2.11+rocm7.2.2 and Cycles HIP need it
P=tmp/vhuman-rocm-venv/bin/python                       # Python 3.12, torch, PyTorch3D 0.7.9
make -C diffrt/native                                   # builds diffrt/native/libdiffrt_rt.so from ~/work/lightrt
$P -m diffrt.tests.test_all                             # 34 tests, ~35 min (fits included)
```

Recommended head fit (materials against Cycles BURLEY references; ~16 min on the RX 9070 XT including the references):

```sh
$P -m diffrt.head_fit --rough-grid --crop-portraits --targets-per-iter 4 --macro-zoom 67 --macro-hw 64 --freeze-radius-stage2 \
   --key-light 25 --key-light2 25 --texture 64 --lr .15 --lr-tex .03 --tex-smooth .02 --loss rel_l2 \
   --stage1 60 --iters 150 --hw 160 --cycles-samples 256 --radius-bounds 1e-3,3e-3 --out tmp/diffrt/head_fit
```

(two light-stage key lights, 64² albedo, a zoom-67 macro patch on a shadow edge for the SSS radius, radius frozen after
stage 1, a roughness x albedo-scale grid restart before stage 2; see "Head fits", "Joint portrait + macro-patch fit" and
"Other candidate heads" below.) The `--radius-bounds 1e-3,3e-3` prior (1–3 mm; also the built-in default since 2026-11-12)
is used because the SSS radius this recipe returns is NOT a validated measurement (the macro patch usually lands on the
mouth slit, where Cycles and diffrt differ; broad-step patches carry no radius information, see "Why three heads were
low"). Roughness, albedo and the held-out error are unaffected; the radius is pinned inside 1–3 mm and should be read as
a prior-constrained value. To instead fix the radius at a population value (~1.8–2 mm), use e.g. `--radius-bounds 1.5e-3,2.2e-3`.

LightUSD Python is picked up from `/home/syoyo/work/tinyusdz/large-scene/python`
(`DIFFRT_LIGHTUSD_PY` overrides). Blender: `VHUMAN_BLENDER`, default
`/mnt/nvme02/tmp/blender-5.2.3-linux-x64/blender`; Cycles HIP works with the ROCm path above,
CPU is the default for small reference renders. Scratch output goes to `tmp/diffrt/`.

## Layout

| file | role |
|---|---|
| `native/diffrt_rt.hip`, `native/lightrt_c_hip_device.h`, `native/Makefile` | shared library = LightRT C kernel + HIP trace, plus `lrt_hip_dbuffer_wrap` (torch pointers) and `lrt_hip_engine_set_stream` |
| `rt.py` | ctypes binding: `Engine`, `Scene.from_mesh`, `trace`/`occluded`/`refit` on torch tensors (bit-identical to the CPU kernel) |
| `scene_usd.py` | LightUSD → `SceneTensors` (world-space verts/faces, per-corner normals/UVs, OpenPBR params read from raw shader inputs, textures) |
| `scenes.py` | test scenes: sphere + emissive quad, plane + small light, `append_mesh`, emitter materials |
| `camera.py` | `reference.Camera` convention → ray tensors; Cycles camera mapping (`cycles_scene.py` block) |
| `interp.py` | barycentric interpolation; with ray origins, barycentrics are recomputed by a differentiable Möller–Trumbore on the hit triangle (ray held fixed: the correct interior derivative) |
| `shading/openpbr.py` | `MaterialSet` (stacked params + textures), lobes, `eval_bsdf`, `sample_bsdf` (Lambert + dielectric GGX + coat, albedo-scaled layering) |
| `shading/sss.py` | `BurleySSS` (probe-ray exits, CB15 combined pdf, weighted candidate pick) and `RandomWalkSSS` (differentiable volumetric walk; modes `cycles_skin` / `cycles` / `cb`) |
| `lights.py` | `Environment` (constant / lat-long, Blender equirect convention), `EnvSH9`, `EmissiveTriangles` |
| `integrator.py` | wavefront path tracer with NEE+MIS, SSS lobe (deterministic exit NEE, stochastic continuation), per-pixel Latin-hypercube sampling, `trace_paths(rays)`, decorrelated replay `backward()` |
| `edges.py` | edge sampling of primary-visibility silhouettes (incl. interior silhouettes): `boundary_backward()`; secondary visibility (shadow / occlusion / light edges seen from primary shading points): `SecondaryEdgeSampler`, `secondary_backward()` |
| `geometry.py` | `GeometryFit`: Laplacian-preconditioned normal displacements, interior + edge (or soft-silhouette) terms, `shadow_samples` for the secondary term |
| `head.py`, `head_fit.py`, `macro.py` | vhuman head candidate loader and the P4 fit driver (`--key-light`, `--key-light2`, `--extra-keys`, `--sss burley|rw`, `--macro-zoom`, `--crop-portraits`, `--targets-per-iter`, `--freeze-radius-stage2`); `macro.py` aims close-up cameras at the strongest shadow edge |
| `fit.py` | `Fitter`: reparameterised free params, Huber loss on tone-mapped radiance, Adam, chunked path replay |
| `reference/cycles.py`, `reference/cycles_openpbr.py` | Blender launcher + bpy script (npz scene → Principled BSDF mapping, same camera, EXR) |
| `metrics.py`, `imgio.py` | RMSE / Lab ΔE (via `ab_metrics`), EXR/PNG helpers |

## Results (2026-11-08, Cycles CPU 128–256 spp; `tmp/diffrt/` holds the images)

| stage | test | result |
|---|---|---|
| P0 | `test_rt` hit parity CPU vs HIP | identical prim ids, t/u/v bit-exact; 65k rays in 0.4 ms; refit works; torch-stream launches reproduce |
| P1 | `test_forward_sphere` sphere, base colour + GGX .3, 96² | RMSE 0.0068 linear, ΔE 1.4 textured; roughness sweep .1/.3/.6 monotone, each RMSE < .05 |
| P2 | `test_sss_sphere` Burley SSS vs Cycles BURLEY / RANDOM_WALK (round 1, before the Cycles radius convention) | ΔE 3.2 / 3.5, RMSE 0.021; white furnace 0.974; estimator exact on a plane; d(image)/d(radius) matches finite differences |
| P3 | `test_fit_sphere` (64², 2–3 views, Cycles targets unless noted) | (a) base colour .602/.302/.200 vs .6/.3/.2, roughness .283 vs .3 (80 it; .19 before the sampler and background fixes); (b) SSS radius .23 vs .30, weight .91 vs .80 (self-consistency); (c) SH9 l≤1 coefficients within .1 with a third (back) camera; (d) 128² albedo texture MAE < .12 |
| P4 | `head_fit.py` mh_000100 skin, 160², 3 fit views + 1 hold-out, Cycles BURLEY targets, env fixed | forward match without SSS ΔE 1.1; with SSS ΔE 3.0 at 256 spp (noise-dominated; Cycles' own BURLEY vs RANDOM_WALK_SKIN differ by ΔE 1.7). Fit from grey albedo / roughness .7 / radius ×2: hold-out ΔE 21.4 → 9.7, RMSE .112 → .063; SSS radius 2.4 mm vs 1.8 mm truth; albedo MAE .10; roughness not identifiable under this lighting (.87 vs .55) |
| P5 | `test_geometry` 8 % radial bump, 4 views, 96² | soft-silhouette IoU vs alpha > .97; vertex fit (Laplacian-preconditioned normal displacement, interior + silhouette terms) cuts RMS vertex error 0.0155 → 0.0101; no edge sampling yet |

Lessons that changed the code: the adjoint pass must use samples independent of the primal image
(same seeds bias every fit: the texture brightened, SSS radius ran to 10 cm, vertex fits
diverged); gathers through `F.embedding` instead of index_put (75 % of GPU time was atomic
scatter backward); per-corner exit normals for SSS must be the authored outward normals; a
coarse mesh loses 2–4 % SSS energy through shading-normal/facet mismatch (Cycles shares this).

Known deviations from Cycles: Cycles has no OpenPBR node (mapping in `cycles_openpbr.py`:
`specular_weight` → IOR Level ×0.5, `subsurface_color` ignored by Cycles, `base_weight`
scales base and SSS albedo in both); multiscatter GGX energy is not modelled.

## Performance

Fit iteration (render spp 16 + path-replay backward) at 192²: 2.6 s, 4.2 GB peak
(chunk_spp 8 halves memory); the head fit (160², 3 views, spp 16, SSS) takes ~11 s per
iteration. The cost is per-path GPU work in fine-grained autograd, so prefer larger wavefronts
(`batch_spp`) and lower resolution during early iterations. A fused HIPRTC shade kernel
(rdna4/rocew.c pattern) is the next lever if needed.

## Round 2 (2026-11-08 evening): boundary gradients, SSS variance, random walk, roughness

| item | result |
|---|---|
| SSS variance reduction | Burley probe axes .85/.075/.075 instead of CB15's .5/.25/.25 (4x lower weight variance on convex skin: half the tangent probes miss), subsurface NEE on every SSS hit with only the continuation stochastic, per-pixel stratified SSS / light / jitter samples, weighted candidate pick. Sphere at 8 spp: pixel variance 1.03e-2 -> 4.6e-3 (2.25x) at the same cost; mean within 1 % of Cycles BURLEY. Extra exits per event (`sss_exits`) lower per-sample variance but lose to more spp per second. |
| differentiable random walk (`RandomWalkSSS`) | path replay with detached sampling; spectral hero-channel free flights. `mode='cb'` reproduces A exactly in a half-space (.795/.501/.300 vs independent NumPy walk). `mode='cycles_skin'` follows Cycles 5.2 RANDOM_WALK_SKIN (van de Hulst albedo, dipole-adjusted radius, 50 % diffuse / 50 % roughness-1 GGX refractive entry): furnace .806/.515 vs Cycles .816/.519 (A = .8/.5), sphere ΔE 3.4 and mean within .5 %. `mode='cycles'`: .885/.531 vs .897/.567. d(image)/d(radius): single 256-spp replays are heavy-tailed (0.2x-1.8x of the mean), so the test averages eight seeds: .00112 vs finite difference .00103 (round 2 quoted one lucky seed, .00076 vs .00080). About 5-7x the cost of Burley. |
| random-walk ray length | `RandomWalkSSS` traces only the sampled free-flight distance `tfree` each step instead of an infinite ray: a hit within `tfree` is an exit, no hit is a scatter (the same distribution, so the same estimator and gradient replay). Measured 8 % faster on the half-space slab (200k walks x512 steps, best 1338 -> 1235 ms) and 4 % on a dense 2 mm-mfp box (1.305 -> 1.248 s, identical mean weight 0.8108); the gain is limited by per-ray overhead, not ray length, so reducing the step count (fused HIPRTC walk / skip of the deep path) is the larger remaining win. |
| fused random walk (`k_sss_walk`) | `diffrt/native/diffrt_rt.hip` exposes a **fused per-walk kernel**: one thread per walk loops `diffrt_trace_one` (free flight + scatter/exit) entirely on-device, so the walk costs **one host sync per batch instead of one per step**, and writes `logw`/`exited`/the exit hit. Wired into `RandomWalkSSS.teleport` via `rt.Scene.sss_walk_forward`. **Forward** (no-grad): uses the kernel's `logw` directly — 100k walks × 512 steps **1186 → 12 ms (~99×)**, same mean weight (0.7957 torch vs 0.7960 fused, A=0.8); SSS-sphere furnace render (64², 32 spp, depth 12) **2623 → 582 ms (4.5×)**, furnace 0.8033/0.8025 (Cycles ref 0.816). **Gradient**: the kernel also stores per-step `(tts, state)` and a differentiable torch weight replay (`_replay_weight`, which stops after the last active step — one sync, not `max_steps` iterations) rebuilds the log-weight with `sigma_t`/`alpha` live — exact to max\|rel\| 1.1e-5 vs the kernel's own logw; `render_grad` (48², 256 spp, slab+light, pre-replay-opt) **9225 → 2385 ms (~3.9×)**, d/dradius 0.00148 torch vs 0.00129 fused (heavy-tailed, within the test's 35 %). The replay loop is the gradient bottleneck (96² head batch: no-SSS 189 ms, fused walk 561 ms, torch walk 1465 ms; replay 407 ms of the 569 ms gradient — forward 243 / backward 132), so the **kernel now outputs the per-step `log(pdf)`** (it already computes them for its hero-channel sampling) and the replay is just a chunked vectorised log-weight: at hw=192 replay **377 → 232 ms**, gradient **785 → 643 ms**, peak GPU mem 3.6 GiB of 15.9 (no OOM at the real resolution). **Head scale** (22.6k-triangle head, 64², 8 spp, depth 4): **4277 → 131 ms (32.6×)**, mean 0.1886/0.1888. `diffrt_trace_one` is bit-identical to `rt_scene.trace` (200k rays, max\|dt\| 0.0). Regression tests assert the fused path is used (forward + grad) and that `_replay_weight` equals the kernel's `exp(logw)`. **End-to-end fit** (`head_fit --targets diffrt --sss rw`, mh_000100, 25 iterations): wall **383.6 → 45.5 s (8.4×)**, fit loop **115.7 → 13.0 s (8.9×)**; radius 1.0517 mm identical, loss 0.18133 → 0.18134 (kernel `logf` vs torch `log`). `head_fit --no-fused` forces the torch walk for A/B. **Macro-patch fit** (`head_fit --sss rw --macro-zoom 67 --macro-hw 48`, mh_000100): wall **772.4 → 107 s (7.2×)**, fit loop **104.5 → 22.6 s (4.6×)**, fitted radius 1.0807 → 1.0808 mm (identical). Also fixes the pre-existing native-build break (LightRT's `lightrt_c_hip.h` defines `lrt_hip_trace_mode`; removed the duplicate back-fill). |
| fused Burley probe (`k_burley_probe`) | `BurleySSS.teleport` on the **forward** (no-grad) path runs the `max_hits` sequential probe traces in one `k_burley_probe` kernel (reusing `diffrt_trace_one`), so the probe pays one host sync instead of `max_hits`; the candidate pdf/weight/pick stays in torch. Teleport (100k points, slab): **612 → 8.0 ms (76×)**, identical mean weight (0.6010) and valid fraction (0.852); sphere furnace render (64², 32 spp, depth 12) 613 → 585 ms (1.05×, same 0.7964 — the render is dominated by the interior/NEE terms, so the probe is a small fraction there). The gradient with **fixed geometry** (head fit: verts are not fitted) now also uses the fused probe (gate: `no_grad` **or** geometry fixed): `head_fit --sss burley` A/B 43.8 vs 46.0 s wall (1.05×), identical loss (0.0916) and radius (1.12929 vs 1.12931 mm). Geometry-fit **loss render** (160², spp 8) is **5.6× faster in isolation** (cond0 2358→234 ms = 10×, cond1 252→231 ms = 1.1×), but the **full geometry fit is unchanged** (5 it: 38.4 vs 41.0 s) because the backward (interior/edge, `grad_sss=False` is SSS-free — no Burley) and the target renders dominate, and the cropped spp-8 loss render is a small fraction; a fused vertex-differentiable replay would only help the unused `grad_sss=True`. The gradient with geometry fixed keeps vertex-differentiable replay (geometry fit `grad_sss=True`). `BurleySSS(fused=False)` forces torch. |
| head-fit gradient bottleneck | profiled the hw=192 `render_grad`: the autograd **backward dominates** (no-SSS forward 46 ms vs forward+backward 353 ms; fused walk 134 vs 541 ms), and within it `grid_sampler` (texture gather) is **47.7 %** (213 ms / 4 calls). The head binds `base_color` and `subsurface_color` to the same texture, so `MaterialSet.gather` sampled it twice per hit; deduping per gather (reuse the same graph node → the two uses' gradients sum into it exactly as before) cut `render_grad` (hw=192, fused walk) **657 → 541 ms (1.21×)** and the `--sss rw` fit loop **13.0 → 11.5 s** (vs torch 115.7 s = 10.1×); radius/loss identical. The next top op was the tall-skinny `(n,9)@(9,3)` SH-environment GEMM (76 ms / 5 calls, rocBLAS overhead-bound); replacing it with an explicit 9-term elementwise sum (same math) → `render_grad` **541 → 453 ms**, fit loop **11.5 → 10.9 s** (vs torch 115.7 s = 10.6×); the remaining top ops were the 2 per-depth texture gathers and 16 per-param `Fn.embedding` backward sorts (`compute_grad`/`krn_partial`, ~115 ms). Batching those 16 into **one** embedding lookup (one sort, sliced per param) cut `render_grad` **453 → 345 ms** and the `--sss rw` fit loop **10.9 → 9.5 s** (vs torch 115.7 s = **12.2×**), radius/loss identical. Cumulative over the three steps: gradient **657 → 345 ms (1.9×)**, fit loop **13.0 → 9.5 s**. The replay itself is now a closed-form whole-buffer reduction — every step contributes `-σ·t_k`, scattering steps add `log(α·σ)` once and subtract their log-pdf, so `logw = N_sc·log(α·σ) − σ·Σt − Σ_scatter log pdf_sc − Σ_leave log pdf_ex`, with no `(steps,n,3)` temporaries and no host sync to find the last active step (the kernel leaves `t=0, state=0` past an exit): replay **91 → 16 ms** (fwd 54→15, bwd 37→1), `render_grad` **322 → 256 ms (-20 %)**, peak **3.42 → 3.03 GiB**; gradients unchanged (d/dradius 5.46795e-2 vs 5.46797e-2, texture-grad norm to 6e-8) and the 60-iteration fit loop 23.2 → 21.4 s with bit-identical loss/radius. Caveat: the profiler's `grid_sampler_2d_backward` "106 ms" is a **ROCTracer artifact**. The micro (`diffrt/reference/tex_gather_bench.py`) shows `grid_sample` alone is 1.3 ms fwd+bwd, but the **actual `mats.gather`** (stacked embedding + texture gather + wheres) is fwd 0.5 / **fwd+bwd 14.6 ms** at n=294912; for the **uniform-material** head (all `mat_id` equal) broadcasting one stacked row (a `sum` in the backward, not a sort) cut it **14.6 → 8.9 ms**, `render_grad` **345 → 330 ms**, fit **9.5 → 9.4 s** — a modest, not dominant, cost. Per-op `torch.profiler` times are unreliable here; trust wall-clock. At the real resolution (hw=192): fit loop **16.2 → 2.4 s (6.75×)**, wall **284 → 33 s (8.6×)**, radius 1.08714 vs 1.08715 mm. Next: the per-hit shading constants `e_spec` (specular directional albedo), the coat `atten` and the multiscatter `E` are computed once in `lobes()` instead of on every `eval_bsdf` call (it runs once per NEE direction and again per BSDF sample) — CPU-side autograd op counts drop `aten::mul` 1812 → 1672 (-8 %). And the coat lobe is skipped outright when `coat_weight` is exactly zero and nothing is being differentiated (no-grad renders: target / hold-out / eval renders, Mitsuba checks), with `probs[:,2] = 0` so no sample is spent on a zero lobe: forward render (hw=192, spp 8, depth 2) **40 → 33 ms** no-SSS and **80 → 67 ms** fused walk (-16…-18 %), peak 3.55 → 3.42 GiB; `--sss rw` fit wall 40.0 → 37.0 s (its target/hold-out renders are forward-only) with the fit loop unchanged, radius identical to 1e-8, loss 0.181336 → 0.181039. Grad mode keeps the full path: the coat lobe's d/d(coat_weight) is non-zero even at weight 0, so skipping there would silently drop a parameter. Same treatment for the specular lobe (`has_spec`): skipped with `probs[:,1] = 0` (renormalised) when `specular_weight` is exactly 0 and no gradient is needed, and the sampler then reuses the cosine direction — diffuse forward render (192², spp 8, depth 3, sphere furnace) **30 → 22 ms (-27 %)** with `f` bit-identical (max abs diff 0.0 vs the full path). Also the GGX VNDF pdf is now written in its reduced form `D(h)·G1(wo)/(4·nv)` — the sampling 1/(4|wo·h|) makes the |wo·h| factors cancel exactly, so the old `vh/vh.clamp_min` ratio is no longer evaluated (max relative difference vs the old expression **1.9e-7**, fp32 round-off only); it is detached-valued, so no gradient changes. `openpbr.set_compiled()` / `head_fit --compile-shader` additionally fuses `eval_bsdf` with `torch.compile` (opt-in, default off): per batch it is **-11 %** on `render_grad` (324 → 289 ms) and **-12 %** on the forward (66 → 58 ms) at hw=192, and the compiled render matches the eager one to 1.2e-7, but the ~7-15 s first-call compile is only repaid by long fits — measured 170 iterations (hw 96): fit loop 87.7 → 78.1 s (-10.9 %), wall 120.9 → 116.3 s (-3.8 %), radius identical to 1e-8; at 60 iterations the compile cost makes the wall time *worse* (56.4 → 61.0 s) |
| edge sampling (`edges.py`) | silhouette edges (boundary + front/back-facing pairs, incl. interior silhouettes over other geometry), length-proportional sampling, visibility test, one path per side. Translation gradients vs finite differences within 2-5 % on x/y/z (self-emissive scene). Interior term now re-intersects the fixed ray (differentiable Möller-Trumbore) instead of holding barycentrics. Bump recovery (8 % bump, 4 views): vertex RMS .0155 -> .0022 at 90 iterations (interior only .0109, + soft silhouette .0104 at 45). |
| Burley radius convention | Cycles BURLEY uses d = radius x 0.25/pi (`bssrdf_setup_radius`); diffrt had d = l/s(A), a profile ~12x wider. A shadow-edge bleed test on a slab (Cycles 1024 spp vs diffrt 512 spp) matches point for point with the Cycles convention (now the default, `BurleySSS(convention='cycles')`); diffrt's random walk matches Cycles RANDOM_WALK_SKIN equally. Mean brightness had agreed before (same energy), but contrast did not: the head forward ΔE fell from 4.2 to 3.3 at 64 spp, and the residual was what roughness had absorbed in Cycles-target fits. |
| roughness identifiability | Four fixes were needed, each found by isolating one factor. (1) Fresnel: `specular_weight` now scales F0 and converts back to an effective IOR (OpenPBR and Cycles), so Fresnel reaches 1 at grazing; with one key light and true albedo the loss minimum is at roughness .55 (= truth) and roughness-only fits end at .47/.53. (2) Light-stage targets: `--key-light2` renders every fit view under two key lights, one at a time (`Fitter` targets take a per-target lighting callback), so highlights move while albedo does not. (3) Cosine learning-rate decay in `Fitter.run`: with a constant rate Adam leaves each texel jittering by about one step (texture MAE ≈ lr) and roughness absorbed the residual; joint fits sat at .75 in every variant until the decay. (4) `--loss rel_l2`, squared linear error weighted by the target only, unbiased with independent primal/adjoint samples (the Huber-on-tone loss is Jensen-biased with noisy renders). Self-consistent joint fit (albedo 64² + roughness + SSS radius, two lights, 40 + 100 iterations): roughness .571 vs .55, albedo MAE .027, hold-out ΔE 25.3 → 6.2. |
| SSS radius at portrait resolution | not identifiable at 160 px: radius 3 mm instead of 1.84 mm raises the loss by only 4 % of what roughness .75 does, so fits drift to 3-3.5 mm. Fit the radius from close-ups or higher resolution. |
| robustness | `fit.sanitize_grads` zeroes non-finite gradients (one NaN at iteration ~55 had poisoned Adam in a head fit); rendered images are NaN-scrubbed in the loss. |

### Head fits with the key light (mh_000100, 160², fit views yaw 0/±35, hold-out yaw 70, Burley)

Recipe: `python -m diffrt.head_fit --key-light 25 --key-light2 25 --texture 64 --lr-tex .03 --tex-smooth .02
--loss rel_l2 --stage1 40 --iters 100 --lr .15` (albedo + SSS radius first, then roughness joins; ~40 min on the RX 9070 XT).

| targets | roughness (truth .55) | albedo MAE | SSS radius (truth 1.84 mm) | hold-out ΔE before → after |
|---|---|---|---|---|
| diffrt (self-consistent) | **.571** | .027 | 3.4 mm | 25.3 → 6.2 |
| Cycles BURLEY 256 spp | .78 | .091 | 5.1 mm | 25.1 → 6.8 |
| roughness only, true albedo, Cycles targets, one light | .47 / .53 (from .8 / .3) | – | – | – |
| Cycles BURLEY 256 spp, after the round-3 forward fixes (before the sampler / NEE shadow-length fixes) | .785 | .066 | 4.5 mm | 25.1 → 5.6 |
| Cycles BURLEY 256 spp, all round-3 fixes (sampler, NEE shadow length, LightRT refit) | .784 | .063 | 4.7 mm | 25.2 → 5.2 |
| Cycles BURLEY 256 spp, + `sample_bsdf` detached directions | .685 | .063 | 4.8 mm | 25.2 → 5.1 |
| Cycles BURLEY 256 spp, + transparent-film background (`film_transparent`) | **.608** | .036 | 4.6 mm | 25.2 → 4.3 |
| same, started at the truth (diagnostic) | .539 | .017 | 2.5 mm | 3.7 → 4.0 |
| same, SSS radius fixed at the truth | .608 | .036 | (1.84 mm) | 25.2 → 4.3 |
| same, four key-light conditions (`--extra-keys 2`, 12 fit targets) | .605 | .044 | 4.5 mm | 25.1 → 4.5 |
| same as the transparent-film row with a 3x scalar rate (`--lr .15`) | **.534** | .035 | 5.6 mm | 25.2 → 4.3 |
| + two zoom-4 close-ups (`--views 0:0,35:0,-35:0,0:0:4,35:0:4,70:0`) | .535 | .031 | 5.6 mm | 25.2 → 4.05 |
| same, radius prior `--radius-bounds 1e-3,3e-3` | .535 | .031 | 3.0 mm (bound) | 25.2 → 4.03 |
| portraits + zoom-100 macro patch 96² (`--macro-zoom 100`), radius free | .546 | .036 | 5.0 mm (stage 1: 2.0) | 25.1 → 4.29 |
| portraits + zoom-67 macro patch 64², `--freeze-radius-stage2` | **.550** | .035 | **2.0 mm** (truth 1.84) | 25.1 → 4.28 |
| same, `--crop-portraits` (head bounding box only) | **.551** | .035 | **1.91 mm** | 25.1 → 4.26 |
| same + `--targets-per-iter 4` (60 + 150 iterations) | **.554** | **.025** | **1.86 mm** | 25.1 → **4.03** |

The round-3 forward fixes (below) brought the textured head within ±0.25 % of Cycles in every channel, view and
light, and improved albedo, radius and hold-out ΔE, but roughness did not move (also not after the sampler and
NEE shadow-length fixes: .784). So the Cycles-target roughness
bias is not a mean-brightness mismatch. It was two things the forward means did not see: a biased roughness gradient
in `sample_bsdf` and the camera-ray background at silhouette pixels (both under Round 3 below). With both fixed the
truth is a stationary point of the Cycles-target loss (a fit started there stays at .539) and the standard recipe
reaches .608. Fixing the SSS radius at the truth gives the same .608, and so do four key-light conditions (.605):
in every run roughness is still descending at the last iteration (.689 → .651 → … → .606 → .605) at the same rate.
The loss is shallow along roughness, so the remaining .06 is unconverged optimisation (cosine-decayed rate), not a
bias and not a lighting-identifiability limit. With `--lr .15` roughness overshoots to .503 and settles at .534
(truth-start fit: .539): converged. The SSS radius still drifts (5.6 mm), with close-ups too.

SSS radius observability (true albedo and roughness, loss vs radius against Cycles 1024 spp, `tmp/diffrt/radius_sweep*.py`):

| views | 1.0 mm | 1.84 (truth) | 2.5 | 3.5 | 5.6 mm |
|---|---|---|---|---|---|
| portraits (yaw 0/±35) | +0.7 % | 0 | +0.4 % | +0.8 % | +0.4 % (flat within noise) |
| zoom-4 close-ups | +0.4 % | 0 | 0 | +0.8 % | +2.4 % |
| zoom-10 close-ups | +1.0 % | 0 | 0 | +0.6 % | +3.1 % |
| zoom-10, key lights 10x smaller (sharp shadows) | +1.1 % | 0 | 0 | +0.8 % | +4.1 % |

No bias (minimum at the truth), but with the Cycles convention d = r · 0.25/π = 0.15 mm the image changes by about
0.5 % rms between 1.84 and 5.6 mm, less than what the albedo freedom (MAE .03) moves. Close-ups and sharp shadows
raise the curvature 5-10x, still not enough for a joint fit to separate 1.8 from 2.5 mm. Use a radius prior (bounds
or a population value) unless the data are a sharp-shadow macro patch. With the 1-3 mm prior the fit sits on the upper
bound and roughness / albedo / hold-out are unchanged (.535 / .031 / 4.03): the radius pull does not distort them.

Macro patch (`tmp/diffrt/macro_sss.py`): two zoom-60 cameras (0.31 mm/px) aimed at the strongest key-light shadow
edge on the face, key lights 10x smaller, Cycles 1024 spp, 2 lights x 2 views. Loss vs radius: +0.3 % at 1.0 mm,
0 at the truth, +0.7 / +1.7 / +6.8 % at 2.5 / 3.5 / 5.6 mm. Fits from 3.67 mm (60 iterations, 16 spp): radius only
1.64 mm, radius + albedo texture (started 10 % dark) 2.05 mm, i.e. within ~12 % of 1.835 mm. A sharp shadow edge
filling the frame is what makes the radius observable; ~24 min per fit at this zoom.

## Round 3 (2026-11-09): bright-region gap vs Cycles, secondary-visibility edges, sampling fixes

| item | result |
|---|---|
| "bright-region gap" | mostly selection bias: ranking pixels by the Cycles image picks its positive noise. Ranked by the mean of both images, the top 5 % agreed to within the overall offset. Remaining real differences, split by lobe (Lambert only / + specular / + SSS, 4 views × 2 key lights, Cycles 1024 spp): Lambert exact; SSS 4/3/2 % low (red worst); specular layering +0.6 %. |
| Burley probe pdf | the disk → area density used `|N·axis|` with the exit's smooth shading normal; Cycles uses the hit's geometric normal (`hit_Ng`). On smooth-shaded meshes this added spurious tangent-axis pdf (dimmer, worse for wider radii). The flat-shaded slab furnace was exact either way. After the fix the SSS-only head matches Cycles within ±0.2 %. |
| specular layering albedo | the base was attenuated by Karis' Schlick-based fit, ~0.7 % absolute below the albedo of diffrt's own lobe (exact dielectric Fresnel at the effective IOR + Turquin compensation). Now a 32×32×24 table integrated from the lobe itself (`openpbr.spec_albedo`, differentiable trilinear lookup, built in ~5 s per process): layering attenuation .9694 vs Cycles .9688. Full textured head: within ±0.25 % of Cycles in every channel, view and light (was −1.7/−1.0/−0.5 %). |
| open-mesh back faces | the hold-out view sees the inside of the neck cut. SSS exits there were shaded with the authored outward normal; Cycles shades them two-sided. `RenderOptions.sss_two_sided` (default on) orients exits like a back-facing entry: those pixels 0.77/0.81/0.84 → 1.00 of Cycles. |
| per-pixel stratification | the round-2 sampler shifted every dimension by the same per-sample offset, so a pixel's samples lay on one diagonal line in 2-D (light area, pixel jitter): unbiased but ~10x the iid variance on area lights (single-point irradiance at 256 spp: per-pixel spread 70 % → 10 %, seed-to-seed 3 % → 0.1 %). Now Latin hypercube with an independent random permutation per pixel and dimension. |
| NEE shadow-ray length | the shadow ray started at the offset origin but its length was measured from the surface point; for close area lights at grazing light-side angles it reached the emitter and counted as occluded (a plane 0.4 m beside a 0.5 m light rendered 0.001 instead of 0.472). Now the ray length is measured to the emitter plane from the actual origin; irradiance matches numerical integration within 0.3 % everywhere. |
| forward model vs Mitsuba 3 | independent-renderer cross-check (`diffrt/reference/mitsuba_check.py`, Mitsuba 3.9.1): diffuse plane + 0.5 m quad area light at 1 m, box-filtered 64×64 camera (vertical fov 50), black world. diffrt/Mitsuba total radiance ratio **1.0003**, median per-pixel ratio 1.0001, mean \|relative error\| 0.48 % over 4036 plane pixels (shaded renderer vs shaded renderer; the emitter itself is one-sided in Mitsuba and two-sided in diffrt). Two conventions must match or the ratio is off by a constant: diffrt's OpenPBR diffuse albedo is `base_color*base_weight` (0.7×0.8 = 0.56 here — using `base_color` alone reads as a spurious 0.80×), and Mitsuba's `rectangle` spans [-1,1]² so shapes are scaled by size/2. Earlier finite-difference/irradiance checks could not see a global scale factor; this one can. |
| no-SSS sphere vs Mitsuba 3 | second independent cross-check (`diffrt/reference/mitsuba_sphere_check.py`): the OpenPBR sphere scene forced to a uniform Lambertian (albedo 0.7, no SSS, no specular), identical mesh + smooth normals exported to OBJ and rendered by Mitsuba 3.9.1. **Furnace** (constant env radiance 1): diffrt 0.70005 vs Mitsuba 0.69986, ratio 1.0003, mean \|rel\| 0.8 % — the expected albedo exactly, on curved geometry with interpolated normals. **Area light** (1 m quad, radiance 8 at (1.5,2,2) facing the sphere): ratio 1.0002, mean \|rel\| 3.6 % per pixel. Confirms the forward model on curved/high-poly geometry, not just a plane. |
| area-light shadow vs Mitsuba 3 | third cross-check (`diffrt/reference/mitsuba_shadow_check.py`): plane (albedo 0.6) + diffuse sphere (albedo 0.7) above it, 1.5 m quad light at (1,4,1) radiance 20; identical OBJ meshes (sphere carries smooth normals) in both renderers. Surfaces (3056 px): diffrt 0.30440 vs Mitsuba 0.30836, ratio **0.9872**, mean \|rel\| 8.8 %; **penumbra** (top-decile \|dI\|, 306 px): ratio **0.9937**, mean \|rel\| 4.4 %. Confirms the NEE visibility / soft-shadow path with a curved occluder. Watch the `base_weight=0.8` that `plane_quad_light` inherits from the sphere scene: set `base_weight=1.0` or the plane is 0.48 instead of 0.6 (first run showed a spurious 0.84 ratio). |
| indirect (two-bounce) vs Mitsuba 3 | fourth cross-check (`diffrt/reference/mitsuba_corner_check.py`): floor (albedo 0.6) + wall (0.5) corner, quad light radiance 20 above the floor, path depth 8 in both; identical OBJ meshes. Indirect (depth 8 − depth 1) is **6.1 %** of the mean. Bright pixels (Mitsuba > 0.05; 3290 of 4096): ratio **1.0020**, mean \|rel\| 1.45 %; all pixels ratio 1.0169 (the 38 % all-pixel mean \|rel\| is dark-pixel relative-noise dilution). Confirms multi-bounce transport, not just direct/furnace. |
| secondary-visibility edges (`SecondaryEdgeSampler`) | Li et al. 2018 §5 in direction space at primary shading points: edges that are silhouettes as seen from x (occluders, light quads), sampled by arc angle with a three-tier boost -- 0 outside an emitter cone, 1/2 where the arc crosses the cone boundary, 1 when both arc endpoints lie inside it (endpoint inside iff `1 - cos²θ ≤ (lr/dist)²`, i.e. the angular distance to the emitter centre is below the cone half-width); `_vertex_term` also draws the along-edge parameter `t` from a mixture over the in-cone sub-arc (weight divided by the density `q(t)`; unbiased, but variance-neutral here -- the variance is in point/edge choice) -- conservative per-chunk prefilter (chunks sorted by pixel), visibility test and one path per side (rotation 1e-4 rad). Two details mattered: the edge geometry must be taken from the same offset point the renderer's rays start from (nearly edge-on faces of fine meshes otherwise blocked 16 % of the true silhouette); and the shading point follows its surface (camera ray re-intersected) so self-shadowing gets the relative motion. Directions stay fixed in the NEE (solid-angle measure), so light edges are ordinary moving boundaries. Single shading points: within 1–4 % of finite differences for quad, box and sphere occluders and for moving receivers. Full images (shadow-only, 48 seeds x 100k points vs finite differences): ratio 1.010 (x) and 0.983 (z), within
noise (the earlier "4–7 % low" came from two-seed estimates; per-seed spread is ~8 % because the weights have
both signs and cancel; positions are now stratified per pixel, which cut it by up to 30 %); lit sphere-over-plane total (interior + primary + secondary) within 2 % of the term magnitudes (terms −261/+390/−212 vs FD −97). `GeometryFit(shadow_samples=...)`. |
| secondary edges at head scale | `SecondaryEdgeSampler(mode='lights')` samples only edges that can bound an emitter's visible part (silhouettes as seen from some point on an emitter, plus the emitters' edges): unbiased for direct area-light shadows, skips environment / indirect occlusion edges; `mode='all'` stays exact. Edge picking: Morton-ordered chunks (the per-chunk prefilter kept 5.3k / 11.6k of 34k head edges with row-ordered chunks, 1.7k / 3.3k with Morton order), all chunk prefilters as one matrix product with a single host sync, and scoring written as batched dot products (facing tests, arc angle via |d0×d1|² = |d0|²|d1|² − (d0·d1)², light-cone tests via triple products / Binet–Cauchy) in chunk-relative coordinates. Head (22.6k triangles, 2 key lights): 14 s → ~1 s per 20k shading points on a shared GPU; same finite-difference agreement as before. |
| head geometry fit with shadows | self-consistent targets (true head rendered by diffrt, 3 views × 2 key lights, SSS off), start = three 4 mm normal bumps on the face, interior + primary edges, 60 iterations: without the shadow term RMS vertex error 0.918 → 0.599 mm (bump regions 2.16 → 1.07 mm, 562 s); with 20k shadow points per target (`mode='lights'`) 0.918 → 0.617 mm (bumps 2.16 → 1.02 mm, 908 s). Both plateau after ~40 iterations (constant step size); for millimetre bumps the shading change dominates and the shadow term adds little. It matters where occluders move by their own size (the sphere tests: without it, gradients had the wrong sign). Re-run after the transparent-film change (no shadow term): 0.593 / 1.123 mm, unchanged within noise (targets are diffrt renders, so both sides changed together). `GeometryFit` now takes per-target lighting setups, `loss=`, `shadow_mode=` and a `vert_mask` (keep the lights fixed). |
| roughness gradient through the sampler | `sample_bsdf` drew the GGX half vector with the differentiable α, so dI/dα also carried the derivative of the sampled direction, while its pdf was divided out as a constant: biased (head dI/d roughness −539 vs finite difference −95). Sampled directions are now detached (fixed-sample estimator, f/pdf along a fixed direction): −96.5 vs −94.8. |
| camera-ray background | Cycles references use a transparent film (misses → 0, RGB premultiplied by coverage); diffrt added the environment to camera rays that missed. Fully covered pixels agreed to 0.01 %, but silhouette pixels with coverage .5–.9 (inside the alpha > .5 loss mask) were 55 % too bright. Joint fits absorbed it by darkening the albedo near silhouettes and raising roughness to dim grazing highlights: started at the truth, roughness drifted .56 → .78, albedo MAE 0 → .053 and hold-out ΔE got worse (3.7 → 5.2), and with roughness locked at .55 the texture alone reached the same loss. Neither the SSS radius (fixed: .685) nor target noise (1024-spp targets: .774) was the cause. `RenderOptions.film_transparent` (default True) makes camera misses black; rays leaving shading points (secondary edges) still see the environment. Edge pixels now within 0.5 % of Cycles. |
| secondary-edge variance | per-sample decomposition (sphere over plane, 100k points): 96 % of the sample weight sat on the light quad's own edges (always silhouettes, always in the emitter cone) although they cannot move; only 1.1 % of points contributed; cancellation was mild (Σ|c| / |Σc| ≈ 2.6, no heavy tail: top 100 samples 6 %). `SecondaryEdgeSampler.dynamic` (bool per vertex; `GeometryFit` sets it from `vert_mask`) skips static edges seen from points on static triangles: per-seed sd x 19.6 → 6.2 (10x variance), z 11.7 → 11.0, and faster. Antithetic pairs (same pixel and edge, t and 1 − t) were worse (z sd 11.0 → 14.8, x 6.2 → 8.4): the variance is in the choice of point and edge, not along the edge, so they were removed. Two-pass pixel allocation (`SecondaryEdgeSampler.pilot`, default .25): one pilot point per pixel block scores the block by |adjoint| × arc weight of movable edges inside an emitter cone (3×3 max-spread); main points are drawn from 0.2 uniform + 0.8 score by systematic sampling and weighted by area / (n q). At equal cost (80k + 20k pilot vs 100k) per-seed sd z 11.0 → 4.7, x 6.2 → 3.8 (mask + pilot together vs neither: 4–6x lower sd, 16–30x lower variance); means unchanged (1.021 / 1.003 of FD). |
| secondary-edge terms at bounce vertices (`secondary_backward(..., bounces=1)`) | the path vertices of depth 1.. (via `Renderer.vertex_hook`) get their own shadow-edge term: weight = adjoint x pixel density x throughput arriving at the vertex, jump of the incoming radiance across the edge as before, the vertex follows its surface through the ray that produced it. Needed for indirect shadows: a moving occluder changes the light a floor bounces to a wall. Test scene (camera sees only a diffuse wall; sphere shadow on the floor), depth 2, FD h = .05, 4 seeds x 8192 spp; z axis: interior -25.7 + direct shadow 18.5 = -7.2 vs FD +108.6; adding the bounce term (+123.5 ± 3.5, 12 seeds) gives 116.2 (ratio 1.07); x axis -22.8 vs -20.7 (1.10, within the seed noise ±3.8). `test_indirect_shadow` checks the sum within 15 % of the term magnitudes. Costs about as much as the primary term per vertex depth. |
| bounce vertices follow their predecessors | a bounce vertex is the re-intersection of a fixed ray whose origin is the previous vertex, so with a receiver that moves with the occluder (the sphere seen by the camera, its own shadow on the floor changing the bounce light) the vertex position must follow the whole path (`_chain_delta`: zero-valued differentiable displacement through every earlier vertex), and, because the path moves, static edges (the light's outline) move relative to it and must be sampled: a vertex counts as moving when any triangle on its path moves (the `dynamic` mask first only looked at the vertex's own triangle: z axis was off by +233 of -1220 with following, -17 without; fixed: -1212.7 vs FD -1219.6, 0.6 %). x axis (noisier, terms ±2600): sum 290 / 321 / 274 (follow / no follow / follow, all edges) vs FD 238. `test_bounce_receiver_moves`. |
| bounce depth 2 and beyond | `bounces=2` collects the depth-2 vertices (any depth works; vertices stop at max_depth - 1). Closed room (albedo .8, light under the ceiling, sphere out of view moving, camera sees only the back wall), max depth 3, FD h = .1 (6 x 16384 spp), 24 seeds per estimate: x axis FD 22.6: interior + depth 0 -6.5, + depth 1 5.1, + depth 2 18.5 (errors -29, -17.5, -4.1); z axis FD 22.4: 4.6, 17.4, 18.0 (errors -18, -5.1, -4.5). Each added depth moves the sum toward FD (depth-2 term +13.4 on x, +0.6 on z); the residual -4 is about 2 standard errors. An 8-seed run had overshot on x (29.2): noise. |
| compacted shadow-edge sampling | `_pick` only handles points that hit a surface (misses made 92 % of a portrait's samples fill whole chunks around a stand-in point), and `_vertex_term` traces side rays / evaluates lobes only for points with an edge (`edges._take`). 12-seed check of the bounce term after the first change: z sum 107.9 vs FD 108.6, x -16.3 vs -20.7 (±5.7): unbiased. `test_indirect_shadow` now uses 6 seeds (the bounce term varies ±20 per seed; two seeds failed once by chance). |
| SSS geometry gradient | with Burley SSS on, geometry fits diverged (head bumps: RMS error 0.92 -> 1.9 mm, with or without shadow terms; SSS off: 0.59). A translated SSS sphere (camera ray and light fixed, `tmp/diffrt/sss_geom_fd.py`) showed the interior (replay) gradient +8996 ± 3684 (max 32000) against a finite-difference total of 36. Detaching one piece at a time showed that all of it came through the entry-to-exit distance r in the profile weight R(r)/pdf: the exit points were detached while the entry point was not, so the profile derivative (~1/r^2) multiplied the full displacement of the entry point (heavy-tailed). The camera hit slides along its fixed ray under a rigid motion, so attaching the exit point to its triangle was not enough either (no change). Fix: the probe starts at the differentiable entry point (`start = P + ...`), the exit point is the Moller-Trumbore re-intersection of that probe with the moving triangle (differentiable origin and triangle), so |X - P| changes only through the local shape (strain x r), and the exit normals (interpolated authored normal, geometric normal) are taken at that moving point instead of being detached (they carried the -100 'normal at the new entry point' effect that the diffuse path has). The sampling frame stays detached (pdf is a function of the sampled variates). Result x / z axes, sum of interior + primary + secondary vs FD: 42.9 / 36.1 and 89.8 / 74.0 (ratios 1.19 / 1.21, the same residual as SSS off: 1.41 / 1.31; before 253 / 38). `test_sss_geometry_gradient`. |
| head geometry fit with SSS on | same bump setup (targets rendered with Burley SSS at 128 spp, fit at 8 spp, 60 iterations), RMS vertex error all / bumps (start .918 / 2.16 mm): before the SSS gradient fix 1.909 / 2.570 (no shadow term) and 1.750 / 2.395 (direct + first bounce); after: **1.138 / 1.573** and **0.979 / 1.363** (2042 s / 2682 s). The bumps are recovered partly (2.16 -> 1.36), but the overall error ends at the start level: the SSS replay gradient is about 30x noisier than the diffuse one (sphere: ±23 vs ±0.8 on 5 seeds), and with a constant vertex step Adam random-walks. With SSS the shadow terms matter more (-14 % overall, -13 % on the bumps). Next: cosine decay of the vertex rate, more spp. |
| SSS replay variance | geometry gradient of the SSS sphere (x axis, interior term, 64 spp, 16 seeds): per-seed sd 74 with one exit sample. A floor on the entry-exit distance gradient (`BurleySSS(grad_floor=...)`, default .1: no gradient below floor x d, value unchanged) halves it (37, mean -102.7 -> -101.0: the dropped tail is a < 2 % bias); `RenderOptions.sss_exits=4` gives 1.5x less (51 -> 25 with the floor), about 2x the cost; both together 74 -> 25 (9x less variance); floor .3: 22. `GeometryFit.run(lr_final=, sss_exits=)`: cosine decay of the vertex rate. SSS head fit (all / bumps, start .918 / 2.16 mm), constant rate: .979 / 1.363; decay to .1: .856 / 1.517; floor + 2 exits + decay to .3: .924 / 1.409 (3855 s). The variance reductions change nothing measurable here: all three end within ~0.1 mm of each other, bumps at ~1.4 mm, overall error at the start level, against .59 / 1.1 mm with SSS off. With the head-bounding-box crop of the targets (`head_geom_shadow.py ... crop`, ~2.3x cheaper per iteration) and 80 instead of 60 iterations: .914 / 1.293 mm in 2811 s (bumps 8 % better than the 60-iteration run, overall error still at the start level). Longer runs do not help: 140 iterations (same settings, 4826 s) end at 1.183 / 1.330 mm: the bump error plateaus (1.29 at 80 iterations, 1.33 at 140) while the overall error keeps growing (.914 -> 1.183, above the start .918): the noisy SSS gradient random-walks the vertices that were already correct. More iterations need stronger regularisation (larger `lam_pre`, a Laplacian penalty) or iterate averaging, not more steps. Regularisation / averaging do not help either: preconditioner strength 60 instead of 20 (smoother updates) with iterate averaging over the last half of 80 iterations gives 1.139 / 1.522 mm (final iterate) and 1.121 / 1.564 (average), against .914 / 1.293 with strength 20: stronger smoothing is worse and averaging, which removes zero-mean noise, changes nothing, so the drift is systematic, not a random walk around the optimum. The SSS geometry gradient itself is accurate on a plain-colour SSS sphere (`tmp/diffrt/sss_plain.py`, translation, interior + primary + secondary vs FD: x 46.0 vs 52.1 ± .1, z 109.5 vs 111.7). Target noise explains part of it: the SSS-off fit (same recipe, crop, 60 iterations, `TSPP` = target spp) ends at .596 / 1.015 mm with 256-spp targets and .717 / 1.098 with 64-spp targets (~5.8 % per-pixel noise, vs ~4.3 % for the 128-spp SSS targets): a fixed noise realisation in the targets is fitted, which neither fresh render noise nor iterate averaging removes; it does not account for the full SSS gap (.91-1.18). What works: take the replay gradient from the SSS-free (diffuse-mix) surface while the loss still compares SSS renders
(`GeometryFit.run(grad_sss=False)`; `head_geom_shadow.py ... nogradsss`). On the real head the Burley replay gradient is ~50x noisier
than the diffuse one (interior term, 64 spp, 8 seeds: sd 22 per seed vs 0.45 with SSS off, mean -9 ± 8 against ~-2: no clear
bias, just SNR ~0.1; the floor on the distance gradient changes nothing there: floor .1 / 1 / 3 / off give sd 22.5 / 22.6 / 21.6 / 20.8;
4 exits: 16): the noise comes from the exit normals / cosines at random exit points, not from the entry-exit distance. With the
SSS-free replay the cropped 80-iteration fit ends at **.679 / 1.159 mm** in 424 s (all / bumps; SSS-gradient fit: .914 / 1.293 in
2811 s; SSS-off fit: .596 / 1.015; start .918 / 2.16): the bumps are recovered, the overall error is below the start, 6.6x faster.
Stronger vertex regularisation helps the SSS-free replay too: `lam_pre=60` (default 20) + `avg_from=0.5` (iterate averaging of the
last half of 80 iterations) ends at **.523 / 1.097 mm** (461 s); `lam_pre=100` + `avg_from=0.5` gave .531 / 1.166 (over-smoothed);
`avg_from=0.8` alone at `lam_pre=20` gave .705 / 1.250 (worse than baseline); `lam_pre=60` alone gave .564 / 1.186. Averaging helps
only with the smoother preconditioner: the drift is largely systematic, not random noise that averaging would remove.
`GeometryFit(grad_sss=False)` is the default since 2026-11-12 (SSS scenes); `grad_sss=True` still selects the Burley replay gradient. My first reading, that the limit is information (Burley SSS blurring away the 4 mm bumps), is wrong: the noise-corrected image change caused by the bumps (`tmp/diffrt/bump_sensitivity.py`, two unbumped renders give the noise baseline, 192 spp) is 0.35 % / 0.47 % of the mean pixel for 4 / 8 mm bumps with SSS off and 0.54 % / 0.76 % with SSS on, against a per-render noise of 3.4-4.3 % per pixel: SNR per pixel .10 (off) vs .13 (on). Raw rms differences (4.8 % vs 6.1 %) were mostly noise. The bump signal is tiny with or without SSS; the SSS fits are limited by gradient noise (and any remaining bias) at 8 spp and 60 iterations. |
| moving receivers and the lit-sphere residual | a receiver plane moving toward the quad light (no silhouettes in view): light-edge parallax term 2365.6 ± 8.8 vs FD 2372.9 (0.3 %); sideways motions 0 = 0. Lit smooth sphere with uniform albedo (`subsurface_weight` 0), 8x8-pixel blocks: every block's interior + primary + secondary within 1.3 of FD (largest term 46), total 54.5 vs 51.8 (5 %). The earlier 20-40 % excess on the same sphere (50.7 vs 35.9) was a property of the test scene: its subsurface colour is a TEXTURE, so under translation each pixel sees different texels and a finite difference over 3 % of the radius samples texture structure that the local bilinear slope does not: no estimator error. |
| head geometry fit with the bounce term | same setup as above (3 views x 2 key lights, three 4 mm bumps, 60 iterations, 20k shadow points per target, `GeometryFit(shadow_bounces=1)`), RMS vertex error all / bumps: no shadow term .593 / 1.123 mm, direct shadows .592 / 1.049, direct + first bounce **.596 / 1.015** at +3 % time (1449 s vs 1406 s). Bumps 3 % better, overall equal within the run-to-run spread (~±0.03 mm): at millimetre scale the bounce term adds nothing measurable to the head fit (a first run with the incomplete vertex-following gave .536 / 1.017, which was noise). It matters where indirect shadows move by their own size (the wall and moving-receiver tests). |
| not covered | shading discontinuities on flat-shaded meshes (every triangle edge moves an image edge; use smooth normals), shadow edges seen from secondary bounces, horizon cuts when normals rotate (zero jump for cosine-weighted lobes), emitter motion. Cost: ~4 s per 100k shading points on a 5k-triangle occluder. LightRT refit launched a zero-size grid for scenes whose root is a single leaf (≤ ~8 triangles), which poisoned the stream ("invalid configuration argument"); fixed in `~/work/lightrt` (commit fa1655d on `main`, not pushed: `refit_core` skips empty launches, plus tiny-mesh cases in `tests/test_lightrt_c_hip.c`), and `make -C diffrt/native` picks it up. |

### Joint portrait + macro-patch fit (`head_fit --macro-zoom`)

`--macro-zoom Z --macro-hw N` adds two small key lights (`--macro-light-size`, default 0.1 of the main keys, radiance
scaled by 1/size²) and two N² cameras (yaw 0 / 20) aimed by `macro.shadow_edge_views` at the strongest shadow-edge
gradient of the face under the first small light. Portraits are rendered under the main keys, patches under the small
ones (`--macro-cycles-samples`, default 1024). Two details found while validating the forward match against Cycles
(diffrt / Cycles mean ratio per view and light, diffuse-only, 256 spp):
- the aim must be on front-facing skin away from holes (it first landed on the inside of the skull seen through a
  nostril; shading of such interior surfaces differs, and the patch sat on a cavity edge): the probe now erodes the
  mask of back-facing and missed pixels by 8 px;
- a small light at the position of its (switched-off, black) big key quad is coplanar with it and the shadow ray to it
  grazes the big quad: Cycles and diffrt resolve the tie differently (ratios 1.30–1.42). Placing the small lights 3 %
  closer to the head in the same direction gives 0.999–1.005; without the big quads 1.000.

Result (mh_000100, portraits 160² x 3 + hold-out, patches 96² at zoom 100, 40 + 100 iterations, `--lr .15`, wide radius
range, ~31 min): stage 1 (albedo + radius, roughness still wrong at .7): radius **1.996 mm** (truth 1.835, +9 %).
Stage 2 (roughness joins): roughness **.546** (truth .55), albedo MAE .036, hold-out ΔE 25.1 → 4.29, but the radius
drifts to **5.04 mm**: once roughness is free the portraits (6 of 10 targets) pull it up exactly as in the portrait-only
fits, and the patch cannot hold it. The patch information is in the stage-1 value; `--freeze-radius-stage2` keeps it.
Recipe that recovers all four quantities (`--macro-zoom 67 --macro-hw 64 --freeze-radius-stage2 --lr .15 --stage1 40
--iters 100`, 30 min): radius 2.005 mm (+9 %), roughness .5496, albedo MAE .035, hold-out ΔE 4.28. The 64² patch fits
as well as the 96² one but is only 4 % faster (1791 s vs 1874 s). Measured cost of one fit target (render + backward,
8 spp, SSS on): ~0.78 s fixed + 0.082 s per 1000 pixels (portrait 160²: 2.88 s, patch 96²: 1.52 s, 64²: 1.10 s; at 32 spp
16.2 / 6.5 / 3.9 s). The six 160² portraits cost 17 of the ~22 s per iteration although only ~8 % of their pixels hit the
head, so `--crop-portraits` fits them on the head's bounding box (`camera.crop_view`: shifted principal point, same
pixels): stage 2 takes 1164 s instead of 1791 s (1.5x) with the same result (radius 1.91 mm, roughness .551, albedo
MAE .035, hold-out ΔE 4.26). What remains is the fixed ~0.8 s per target: a profile
of one 64² target shows ~70k small ops (GPU busy 0.67 s of ~1.1 s wall, elementwise kernels ~25 µs each, 76 host syncs
inside LightRT's trace calls); a side stream for the LightRT kernels does not help (2.83 s vs 2.77 s per portrait
target). `--targets-per-iter K` renders only K of the targets per iteration, taken in turn from a shuffled order
(same expected gradient): K = 4 of 10 with 60 + 150 iterations costs 4.4 s per iteration (vs ~11.6 s), 662 s for stage 2
(vs 1164 s) and is more accurate (radius 1.86 mm, roughness .554, albedo MAE .025, hold-out ΔE 4.03): more, cheaper
iterations beat fewer exact ones. Recipe: `--crop-portraits --targets-per-iter 4 --macro-zoom 67 --macro-hw 64
--freeze-radius-stage2 --lr .15 --stage1 60 --iters 150`, ~16 min on the RX 9070 XT including the Cycles references.

Sampler cost at head scale (22.6k triangles, 20k points, one light on; portrait view, 8 % of the pixels hit the head),
before / after the two compactions: 0.63 / 0.38 s uniform points, 1.24 / 0.99 s with the pilot, 2.26 / 1.49 s with the
pilot and `bounces=1`. The pilot is not a fixed cost: it moves 80 % of the points onto head pixels (about 16000 hits
instead of 1600), so those calls do ten times the useful work.

### Other candidate heads (the recipe above, 2026-11-11)

Same recipe on four candidates (`compare_v1/mh_*`; truth = the common skin material: roughness .55, SSS radius 1.835 mm).
The macro patch used to be aimed at the strongest shadow-edge gradient, which on mh_000000 / mh_000145 was a soft crease
beside the nose (radius 3.9 / 3.8 mm instead of 1.8); `macro.shadow_edge_views` now takes the ten strongest gradient
locations, renders each candidate patch at radius 1.0 and 3.5 mm and picks the one whose image reacts most (a crisp
shadow edge on skin: on all four heads the chin). With it:

| candidate | radius (mm) | roughness | albedo MAE | hold-out ΔE |
|---|---|---|---|---|
| mh_000100 | 1.92 | .550 | .025 | 4.04 |
| mh_000000 | 1.87 | .551 | .021 | 3.76 |
| mh_000145 | 1.78 | **.794** | .041 | 4.36 |
| mh_000300 | 1.61 | **.812** | .047 | 4.42 |

The radius is within 12 % on all four. Roughness fails on two heads, but not for lack of identifiability or a forward
mismatch: roughness sweeps against Cycles 1024 spp at the true albedo have their minimum at .55 on all of them
(mh_000145: .00056 at .55 vs .0051 at .8; mh_000300: .00048 vs .0075; mh_000000: .00070 vs .0020 at .8), so the joint fit
slides along the roughness-albedo valley from the stage-1 albedo (fitted with roughness held at .7). `--rough-grid` fixes
that: after stage 1 it renders the fit targets at 7 roughness values x 5 global albedo scales (35 cheap evaluations, ~3 min)
and starts stage 2 from the best cell (on all three heads tried: roughness .5, albedo x0.92, i.e. stage 1 leaves the albedo
~8 % too bright). With it:

| candidate | radius (mm) | roughness | albedo MAE | hold-out ΔE |
|---|---|---|---|---|
| mh_000100 | 1.92 | .550 | .022 | 4.01 |
| mh_000145 | 1.78 | .573 | .030 | 3.84 |
| mh_000300 | 1.61 | .605 | .035 | 3.74 |
| mh_000010 | 1.51 | .549 | .021 | 4.02 |
| mh_000085 | 1.94 | .546 | .021 | 4.04 |
| mh_000178 | 1.56 | .547 | .033 | 3.69 |

(mh_000000, run before the grid existed: 1.87 / .551 / .021 / 3.76.) Seven heads: radius within 18 % (mean absolute error
9 %), roughness .546-.605 (truth .55), albedo MAE .021-.035, hold-out ΔE 3.7-4.4 (from 21-41 before the fit).

Truth-free arbitration between restarts (no ground truth needed): on the three heads for which both runs exist (without /
with `--rough-grid`), the final training loss (mean of the last 30 iterations) and the held-out ΔE both rank the grid solution
first where it is the better one (mh_000145: loss .0195 -> .0164, hold-out ΔE 4.36 -> 3.84; mh_000300: .0186 -> .0148,
4.42 -> 3.74) and tie where both found the same roughness (mh_000100: .0208 / .0208, 4.04 / 4.01). `head_fit` now also
reports `final_loss`, a deterministic loss over ALL fit targets at fixed seed (spp 16), comparable across restarts, unlike
the loss logged over 4-target subsets. `--macro-patches N` takes the N best radius-sensitive patches (>= 2 cm apart, two views
each).

Second macro patch (`--macro-patches 2`, the three heads with the largest radius errors, grid restart on): radius 1.51 -> 1.35
(mh_000010), 1.56 -> 1.57 (mh_000178), 1.61 -> 1.53 (mh_000300) against the truth 1.835 mm; roughness .547 / .547 / .635
(single patch: .549 / .547 / .605), hold-out ΔE 4.03 / 3.56 / 3.83 (4.02 / 3.69 / 3.74). No consistent gain: the spread of
the recovered radius over heads and patches (1.35-1.94 mm, about ±15 % around the truth; the zoom-60 radius-only and
radius + albedo fits on mh_000100 gave 1.64 and 2.05) is the resolution of the measurement (the loss changes by only ~0.3 %
between 1.0 and 1.84 mm), not missing data. One patch stays the default.

Sharper patch (zoom 134 at 64², `--macro-light-size 0.05`, 2048-spp Cycles references, same three heads): radius 1.58 / 1.51 /
1.46 mm (zoom 67: 1.51 / 1.56 / 1.61; two patches: 1.35 / 1.57 / 1.53), roughness .546 / .543 / .634, hold-out ΔE 4.05 / 3.68 /
3.86. No gain either, and the numbers change my reading of the ±15 %: on these three heads every variant (7 patch
configurations) gives 1.35-1.61 mm, i.e. a head-dependent underestimate of 12-26 %, consistent within a head, while four
other heads give 1.87-1.94 mm. Scatter from noise or too little data would not be this reproducible: the likely cause is
something local to those heads (the albedo texture under the patch absorbing a different effective radius, patch geometry),
not the patch design; untested.

Albedo-first staging (`--albedo-first 40`: albedo fitted from the portraits only at the start radius, frozen, then the radius alone on
all targets) to test whether the albedo texels under the macro patch absorb part of the radius on the low-radius heads: the
opposite happens: radius 4.58 mm (mh_000010) and 4.55 mm (mh_000178), against 1.51 / 1.56 with the joint stage 1 (truth
1.835); roughness .494 / .515, hold-out ΔE 4.13 / 3.66. A portrait-only albedo fitted at the wrong radius bakes the radius in (as
in the portrait-only fits that drift to ~5 mm), so the hypothesis is not supported; the remaining two heads were not run (stopped
for a reboot, `tmp/diffrt/resume_s1.sh` resumes them). The head-dependent radius offset is still unexplained.

Why three heads were low (`tmp/diffrt/radius_profile.py`, `variant_b.py`): the radius loss profile on each head's own macro patch at the
TRUE albedo and roughness against the saved Cycles references (diffrt at 1024 spp, so its own noise is not the cause) falls
monotonically with radius on all seven heads (e.g. mh_000100: 13.35e-4 at 1.835 mm, 9.04e-4 at 4 mm; minimum at 3-4 mm), while
the earlier zoom-60 cheek/nose patch gave a flat profile with its minimum at the truth (3.19e-4 at 1.835 vs 3.32e-4 at 4 mm).
Alignment is fine (best shift 0-1 px), the means agree to 0.1-1 %, and a scene without the big key quads gives the same
profile. The difference images show it: the chin "shadow edge" the selection kept picking is the mouth slit, a thin dark line,
and Cycles and diffrt differ along that sub-pixel crevice; a larger radius blurs it away and the loss falls, so the fitted
radius depends on the crevice geometry of each head, not on the SSS profile. The fix is in the patch selection:
`macro.step_ratio` (|net gradient along the dominant edge direction| / total gradient: ~1 for a broad step, ~0 for a line;
the mouth-slit candidates score .05-.12, central-face candidates .2-.4) and `--macro-min-step` keeps only broad steps.

That fix does not give a radius measurement, though. With `--macro-min-step .3` (patches in the central face) the four heads tried end
at 2.89 / 2.77 / 5.24 / 2.15 mm (mh_000010 / 178 / 300 / 100; truth 1.835), and the loss profile on those patches at the true
albedo is flat: 2.93e-4 .. 2.96e-4 across 1-4 mm on mh_000010, 1.53e-4 .. 1.55e-4 on mh_000300, 3.80e-4 .. 3.87e-4 on mh_000100: the
radius is not observable from them (the fit just drifts). The earlier near-truth radii (1.5-1.9 mm) were fitted on the mouth-slit
mismatch, so they are not a validated measurement either. What the data support: at 160-px portraits and 0.3 mm/px patches
the Burley radius is practically unidentifiable (profile changes of 1-3 %, below the renderer differences); fit it with a
prior (`--radius-bounds 1e-3,3e-3`) or fix it at a population value, and treat a fitted radius as unvalidated. Default
`--macro-min-step` stays 0 (the behaviour behind the tables above).

## Next steps
- Cycles-target head fit: combine the portrait fit (albedo, roughness) with a sharp-shadow macro patch for the SSS
  radius, or use a prior. `--loss
  rel_l2_smooth` (weight from a blurred target) exists but is untested.
- Secondary edges: within-edge sampling of the part of the arc inside the emitter cone. A three-tier boost
  (0 / 1/2 / 1 for outside / crossing / fully inside) is implemented in `_pick_edges`, and `_vertex_term` now draws
  the edge parameter `t` from a mixture that puts `in_cone_frac` (default 0.5) of the samples uniformly over the
  in-cone sub-arc (located on a 16-point grid, union over emitters) and the rest over its complement, dividing the
  weight by the density `q(t)`. Unbiasedness is verified (`test_shadow_edges` FD agreement, and a deterministic
  `E[1/q] = 1` test), but the seed-to-seed variance of the shadow term is unchanged (shadow-only scene, 8 seeds,
  40k points: per-seed sd x/z 5.90/9.49 -> 5.89/9.48, means identical) -- like the antithetic along-edge pairs, the
  variance lives in the choice of point and edge, not in the along-edge position, so this stays a correctness-
  neutral refinement (set `in_cone_frac = 0` to disable).
- SSS geometry fits: bumps recover to ~1.4 mm vs ~1.0 without SSS and the variance reductions did not move that. It is
  not the SSS blur (noise-corrected bump signal is no smaller with SSS on) and not the iteration count (80 -> 140 makes the
  overall error worse); try stronger vertex regularisation / iterate averaging, higher spp.
- SSS radius: a second patch, a sharper patch (zoom 134, smaller light) and portrait-only frozen albedo did not fix it.
  Head-local diagnostic (2026-11-13, `diffrt/reference/radius_profile.py`): the "three heads 12-26 % low / four within
  6 %" split is NOT a stable head property. Re-scoring the stored fits over the identical (hw 160, key 25/25, burley,
  rel_l2, views 0:35:-35:70) signature, the SAME head spans 0.73-2.49x (mh_000010), 0.79-2.86x (mh_000300) and
  1.01-3.04x (mh_000100) of the authored radius across recipes, so the recipe/optimisation dominates the per-head
  error (the r2 "low" batch took 1029 s/head vs 606 s for k1, i.e. different settings, and the heads do not overlap
  between the two batches). The radius-only rel_l2 loss against the saved Cycles targets varies only ~0.5-1 % over
  0.4-1.8x the truth radius -- 2-5x BELOW the seed-to-seed render noise (1.2e-2 at 32 spp): the portrait views barely
  identify the radius. No head-local feature separates the low heads: texture mean / dark-texel fraction / seam
  gradient, forward rmse and dE, and the measured radius sensitivity all overlap (the three "low" heads trend darker,
  tex_mean 0.05-0.26 vs 0.23-0.37, but mh_000145 is dark and accurate). Controlled (no-model-gap) confirmation:
  with `--targets diffrt` on mh_000010 the fitted radius tracks its start almost exactly (start 1.01 mm -> 1.02 mm;
  start 2.20 mm -> 2.50 mm; truth 1.835 mm), and `--radius-grid` (radius x global albedo, decoupling the albedo
  valley) picked its upper edge (2.57 mm) with stage 2 ending at 2.70 mm. So the portrait objective is flat in radius
  even without the Cycles model gap -- the radius is set by the prior/start, not the data. New tools:
  `head_fit --radius-grid` and `--perturb-radius`. Conclusion: keep the 1-3 mm prior, treat a
  fitted radius as unvalidated, and only test it against a macro patch or much higher spp -- do not design more data
  around the head split.
- Cheaper random walk: the short-ray free-flight optimisation is in (trace only the sampled free-flight distance
  `tfree` instead of an infinite ray; a hit within `tfree` is an exit, no hit is a scatter -- the same estimator, and
  `test_random_walk` still reproduces the furnace and the radius FD exactly). Measured 8 % faster on the half-space
  slab and 4 % on a dense 2 mm-mfp box (identical weights): these small scenes are per-ray-overhead bound, not ray
  length bound. **DONE (2026-11-13): the fused per-walk kernel is in.** The larger win was fewer host round-trips per
  walk, and `k_sss_walk` now runs the whole walk loop on-device (see the "fused random walk" row): 100k walks x512
  1186 -> 12 ms (~99x), furnace render 2623 -> 582 ms (4.5x), same forward means; the gradient path now also uses the
  fused trace plus an exact differentiable weight replay (render_grad 9225 -> 2385 ms, ~3.9x; replay skips trailing inactive steps; max|rel|
  1.1e-5) and the FD tests pass. **Active-set compaction was tried and rejected (2026-11-13):** tracing
  only the still-walking walks is a pessimisation in the dense skin regime -- most walks hit `max_steps`, so the active
  set stays ~n and the gather/scatter overhead dominates (200k walks x512, dense 2 mm-mfp box: 1217 -> 1383 ms when the
  per-step variates are still drawn for all n to keep the seeded realisation bit-identical; without that, ~11 % faster
  but the changed realisation flips the noisy radius-FD test). So the step count itself, not the exited-walk rays, is
  the cost; reducing it needs an approximate deep-path skip, which would break the exact furnace / half-space tests.
- Mitsuba3 (LLVM) cross-check of the no-SSS sphere: DONE (2026-11-13, `diffrt/reference/mitsuba_sphere_check.py`).
  Furnace (uniform env, albedo 0.7): diffrt 0.70005 vs Mitsuba 0.69986 (ratio 1.0003); area light: ratio 1.0002,
  3.6 % per pixel. The plane + quad area light check (`diffrt/reference/mitsuba_check.py`) stays at ratio 1.0003 /
  0.48 %. Mitsuba venv at `tmp/mitsuba-venv` (3.9.1).
