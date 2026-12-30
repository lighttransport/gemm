# Research: hair reconstruction from one image or several views

Research date: 2026-12-19, updated 2026-12-24. Status: mostly a proposal. The
"Update" section says what exists, what was looked at, and which parts of the
December 19 plan it replaces. Licenses were read from the repository LICENSE
file or model card on that date. Cells marked "unverified" still need a check
before use. Publisher GPU figures are not measurements on our AMD hardware.

Scope of phase 1:
- **A.** A Gaussian-splat hair layer: geometry plus view-dependent color.
- **B.** Strand geometry: guide curves and interpolated strands, geometry only.

Hair BSDF estimation (Marschner/Chiang parameters), physics and rig coupling
are deferred.

## Update 2026-12-24

### What exists in this repository

| Part | State |
|---|---|
| `reconstruction/facial_hair.py` | Done: brows, stubble, moustache and beard as a separate texture layer |
| `reconstruction/offline_assets.py` | Placeholder scalp hair: straight 8-point curves, 1.5-3.5 mm (short) or 12-32 mm long, rooted only where the photo shows scalp hair. Used by Cycles and, as cards, by the mobile export |
| `reconstruction/hair_orient.py` | Done: 2D orientation maps, tested. Used by `body/hair_strands.py` |
| `agentic/hair_m0.py` | Bald-edit test. Finished for one of five subjects (mask IoU 0.99, bald PSNR 35 dB); its output folder is gone |
| Body avatars (`body/hair_shell.py`) | H1 is in place for short hair and the GNM body, from the existing whole-body Pixal3D mesh. Outline IoU on the five portraits: see below |
| Strands (`body/hair_strands.py`) | H2 is in place for short hair, over the H1 shell |
| Gaussian hair, Unreal groom export | Not started |

### Pixal3D already gives the shape of the hair

`pixal3d_full.glb`, which every body run makes, was viewed from four sides for
five historical portraits. This was by eye, with no metric:

| Person | Hair in the mesh |
|---|---|
| Taft | Good: parting, hairline and a closed back |
| McClelland | Good: swept volume over the ears, plausible back |
| Unidentified officer | Good: side curls and hairline |
| Coolidge | Shape usable; the side and back are black and the back has skin-coloured patches |
| Harding | Shape usable; his white hair is textured as skin on top and dark behind |

So the hair shape does not need generated views or a separate model first. The
colour does need work. The head is only about 170 pixels tall in the body image,
so a separate Pixal3D run on a head crop was expected to be sharper but
it was not (see the H1 result below).

### New work since the first version

Read at the source on 2026-12-24 unless marked otherwise.

| Work | What it does | Availability |
|---|---|---|
| [LRM + LMM hairstyles](https://arxiv.org/abs/2608.13679) (2608.13679) | One image → mesh from an image-to-3D model → directions lifted onto the mesh → orientation field by diffusion on a graph → strands. **No hair training data.** About 20 min | No code found. Uses Tripo 3D and Nano Banana 2, both replaceable here |
| [HairLRM](https://arxiv.org/abs/2606.15238) (2606.15238) | Same idea with a trained orientation autoencoder; about 15 min and 4 GB | No code found. Trained on 52K styles including DiffLocks |
| [SAFE-Hair](https://github.com/SAFE-Hair/Code) ([2611.12037](https://arxiv.org/abs/2611.12037), NeurIPS 2026) | One portrait → scalp strands from a scalp-space field; about 40 s per photo with refinement | **Code and weights are out** (the first version of this survey said no). Weights CC BY-NC 4.0, no licence file for the code, setup needs USC-HairSalon: opt-in comparison only |
| [HairFlow](https://arxiv.org/abs/2610.17348) (2610.17348) | Coarse mesh + multi-view sketches → strands (abstract only) | Not checked further |
| [HairDeck](https://github.com/hyz317/HairDeck) (2610.40599) | One image → hair cards with spring bones, GLB | Code and weights Apache-2.0. Trained on [CHARM](https://huggingface.co/datasets/hyz317/CHARM) (GPL-3.0) and VRM characters; needs DINOv3 and SAM 3 (own licences). Made for stylized characters; realistic photos untested |
| [HairCS](https://huggingface.co/datasets/HairCS2027/HairCS) (2609.16465) | Hair cards → strands; 50K strand styles | Dataset is CC BY-NC 4.0: opt-in only |
| [Card extraction](https://arxiv.org/abs/2505.18805) (2505.18805) | Strands → few hair cards (abstract only) | No code found |

Published scores are not comparable: DiffLocks gets a mask IoU of 0.85, 0.61
and 0.57 in three of these papers, each on its own test set.

**Correction:** HairGS is not permissive as a whole. Its README says the
Gaussian-Splatting license applies to the combined project, "therefore
**non-commercial**". Read it for ideas only.

There is still no permissive strand dataset or strand prior.

### Facial hair, cards and mesh-2-hair (added later on 2026-12-24)

**No released model makes brows, lashes or a beard from one photo.** What exists:

| Work | What it does | Availability |
|---|---|---|
| [EMS](https://arxiv.org/abs/2309.12787) (2023) | One photo → eyebrow strands, in three parts: roots, direction, where a hair ends | No code or data link found. Trained on 400 artist-made brows |
| [Wispy to Voluminous](https://arxiv.org/abs/2606.08041) (2026) | 13-20 cameras → beard, brow and lash strands, no trained prior | No code link found. Useful rules for telling the root end from the tip |
| [Eyelash model](https://doi.org/10.1111/cgf.15040) (Kerbiriou, 2024) | Statistical model of lashes from 57 people | A dataset is announced; its licence is unverified |
| [HairOrbit](https://arxiv.org/abs/2604.02867) (2026) | One photo → generated video around the head → scalp strands | No code link found |
| [Im2Haircut](https://github.com/Vanessik/Im2Haircut) (ICCV 2025) | One photo → scalp strands, about 10 min on an A100 | CC BY-NC-SA 4.0 in its README: opt-in only |

**Hair cards.** HairDeck is the only permissive image-to-cards model found, and it makes stylized hair. For realistic cards, bake them from our own
strands.

**[mesh-2-hair](https://github.com/vibegameengine/mesh-2-hair): not adopted.** Judged from its source, not run. MIT, TypeScript, hand-written rules, no
trained model. It takes a finished 3D head, not a photo, and is designed for skin painted green. It places facial hair where the mesh has
it, but length, angle and curve come from fixed formulas, so it does not match the person. No lashes were found in it. Worth
borrowing: the Unreal groom attributes it exports, moustache rows that get longer towards the lip, and the rule that keeps
strands out of the mouth. Its viewer `studio-engine` is GPL-3.0 and is fetched when the repository is installed; the conversion files that were
checked do not import it.

### MetaHuman grooms as ground truth

`hair/groom_asset.py` reads the strands straight from the `.uasset` files: no Unreal, no GPU, seconds per style. `hair/transfer.py`
puts them on the GNM head. Each groom is made on one of three head meshes, and the first 24,049 vertices of the two that were checked are the MetaHuman
face in its usual order. The existing registration of GNM onto that face therefore carries over by vertex number, without
another fit. On four styles (brow, lash, beard, buzz cut) the roots lie a median of 0.03-0.04 mm from the GNM skin.

Strand widths in the assets are not usable: similar styles differ fifty-fold. The strands, everything fitted to them and
per-style numbers stay on this PC and out of the repository.

### Eyebrow pilot (2026-12-24, CPU only)

`hair/grow.py` grows brow strands from a coverage map and the photo's line directions. Settings were chosen on 5 MetaHuman styles; the
other 13 were run once. These are averages over the 13, with coverage drawn from the true strands (no photo errors, lighting or matting):

| Measure | Result | Proposed limit |
|---|---|---|
| Direction error | 17.0° (two halves of one true brow differ by 11.2°) | 15° — **not met** |
| Coverage overlap, fitted front view | 0.81 | 0.80 |
| Coverage overlap, 45° and 75° (not fitted) | 0.76 and 0.74 | – |
| Points inside the skin | 0 | 0 |
| Hair length error | 30% | – |

On three photos (2026-12-25) the strands' colour (luminance within 0.002) and coverage (within 0.03, at the photo camera it was fitted to)
match what was read from the photo. An earlier pale result was a preview fault: the skin was shaded and the hair was not.

Cycles close-ups of two people (not an accuracy measure):

- With an opaque shader on the curves, the strands look sharper than the texture layer.
- Blender's Principled Hair BSDF with the same colour comes out pale and orange. The colour is read as that of an opaque surface, so a hair
  shader needs its own colour conversion.
- A misplaced brow on two people was a pilot fault, now fixed: it grew against `observations.json`'s camera, which is the one before the
  fit. The fit turns the camera, not the head (9° of roll on one photo), so use `geometry.fitted_cameras` from `manifest.json` together with
  `full_captured` from `geometry.npz`. With both, the fitted eyelids sit 2.6–3.6 px (about 1 mm) from the photo's landmarks.

**Brow weight** (2026-12-25, mean darkening of the brow zone; photo against its estimated skin, renders against a bare-skin render, three
people, six brows):

| Photo | Texture layer | Strands, 70 µm | Strands, 35 µm |
|---|---|---|---|
| 0.25–0.45 | 0.22–0.38 | 0.47–0.63 | 0.34–0.50 |

The strands are too heavy, 1.1–1.5 times the photo even at half width. A likely cause, not tested: the coverage read from the photo
includes the hairs' shadows, which Cycles then casts again. Calibrate the amount of hair against a render, not against the coverage map.

Calibrated: `grow.brow(..., amount=)` makes only that share of the coverage from hair. Rendering 0.30, 0.50 and 0.75, the amount that
matches the photo is 0.38–0.56 by brow; `grow.PHOTO_AMOUNT = .45` (70 µm) is used for photo mattes, and 1.0 stays for true coverage. At
0.45 the six brows darken 0.25–0.38 against 0.25–0.45 in the photos (within 0.02 on four; one varas brow 0.04 over, one s5 brow 0.07
under). The constant was fitted to these three photos, so this is a fit, not accuracy on new people.

### Eyelash pilot (2026-12-25)

`hair/lash.py` roots 120 upper and 70 lower lashes per eye on the skin mesh's own eye openings. Counts, lengths, curl and colour are
guessed from general anatomy; nothing is read from the photo. In Cycles close-ups with plain eyeballs they read as lashes. Three faults of
earlier versions are fixed: upper lashes crossed the eyeball at the outer corner (their directions followed the sloping lid edge; now
level head directions), 3–6% of points were under the lid skin (such hairs move forwards), and the upper roots made a knotted line (they
started 18° downwards and curled up across each other; now 2°). Open, on the three heads, at most 2% of any lid's points are more than
0.2 mm under the skin and none inside the eyeball mesh.

**Blink** (two shapes: the runtime's `rig/native_lids` eyeBlink, and one fitted with GNM's eye-region expression basis; neutral head pose).
The generic `strands.pose` fails here: each lash takes its turn from a 2 mm piece of lid edge, which tilts unevenly, and lashes turned
anywhere from +5° to −58° next to each other, many vanishing into the other lid. `lash.pose` instead turns each lash by its root's angle
about the eye (upper lashes 1.7 times that, a chosen value) and moves what the other lid covers in front of it, keeping lengths. Shut, the
upper lashes turn about 40° and lie over the lower lid; 4% of lower points at most stay under the skin, none in the eyeball. Half shut,
the upper lash roots still show as a faint ragged fringe below the lid edge. `lash.pose` is Python and takes both heads in one head pose (the offline render
takes the turn out first); a runtime needs it baked as morph targets, which is not done.

### Brows and lashes in the offline render (2026-12-25)

`offline_render.render` now calls `hair/face.py`, which writes `face_hair.npz` (brow strands from the photo when the candidate has the
learned hair coverage, lashes always) and `face_facial_hair.png` (the facial hair layer with the grown brows cleared).
`cycles_scene.py` draws them with an opaque shader and hides the old lash tubes. On by default; `--no-face-hair` or `VHUMAN_FACE_HAIR=0`
gives the old picture. With `motion`, the hair is made for the rendered frame: checked with a two-frame blink and head turn made for the
test, not with a fitted video. In a saved `head.blend` the strands follow the head's turn but keep that frame's lids. Not yet in the
mobile or glTF export.

### Changed plan

Start from the mesh, not from Gaussians. Each step gives a usable avatar.

| Step | Work | Done when |
|---|---|---|
| **H1. Hair shell** (done for short hair) | Measure the hair of the Pixal3D mesh as a height above the GNM scalp, inside a SAM 3 hair mask, and bind it to the head. Colour from the photo where seen, matched hair colour elsewhere | All five avatars have hair from every side; outline IoU against the photo's hair mask is at least 0.85; no scalp shows through; ears stay visible |
| **H2. Strands** (done for short hair, not compared with grooms) | Lift `hair_orient.py` directions onto the shell, spread them over the unseen surface and into the volume with the scalp as root, trace strands. This follows 2608.13679 with our own parts | Strands stay within the shell; orientation error against the photo is reported, and Chamfer distance against MetaHuman grooms (internal use only) |
| **H3. Export** | Strands to USD `BasisCurves` and Unreal grooms; cards for glTF | Loads in Unreal on the MetaHuman-style rig |
| **H4. Curls, braids, updos** | Needs a learned prior: in-house grooms, or opt-in non-commercial models | Later |

This replaces M1 (Gaussian hair) as the next step. The bald edit (M0) is not
needed for H1, because the GNM fit already gives the scalp; it can still help
when long hair hides the head shape. Milestones M0b and M4 below still apply.

H1 result (2026-12-24), outline IoU against the SAM 3 hair mask on five portraits:

| | McClelland | Taft | Harding | Coolidge | Unidentified officer |
|---|---|---|---|---|---|
| First version, on the body image | 0.77 | 0.83 | 0.80 | 0.75 | 0.64 |
| Head crop from the photo | 0.91 | 0.91 | 0.92 | 0.92 | 0.82 |

The 0.85 target is met for all but the officer, whose curls hang over one ear. The first version matched Pixal3D's mesh to
the photo by bounding box, which put the head 4-13 pixels too low; now Pixal3D's own camera is used, the hairline is
read on the scalp, and the outline is fitted to the photo. Because of that fit the second row partly measures the fit
itself; it says nothing about the sides and the back.

A separate Pixal3D run on the head crop was tried on McClelland, the officer and Harding with the same crop and mask:
0.86, 0.83 and 0.95 against 0.86, 0.85 and 0.95 with the whole-body mesh, for 3 to 4 minutes more per person. Only the
unseen back was rounder, so it is not used.

H2 result (2026-12-24): about 8,700 locks of 8 points, 1 mm wide, over the shell. The shell stays below them at 86% of its
height as the dense layer. Rebuilt on the same five portraits:

| | McClelland | Taft | Harding | Coolidge | Unidentified officer |
|---|---|---|---|---|---|
| Outline IoU, shell only | 0.91 | 0.91 | 0.92 | 0.92 | 0.82 |
| Outline IoU, with strands | 0.91 | 0.90 | 0.91 | 0.92 | 0.82 |
| Photographed hair with directions from the photo | 58% | 51% | 70% | 58% | 44% |
| Mean angle between strands and photo there | 9° | 14° | 4° | 5° | 12° |

The angle compares the strands with the lines they were made from, so it measures smoothing and lifting, not truth. A line
in a photo has no root or tip: all signs come from a usual flow (back and to one side on top, down elsewhere), and so does
everything the photo does not show. The planned Chamfer distance against MetaHuman grooms has not been measured.

Known limits of H1: a shell looks solid at the edges and hides no scalp between
strands, the back is invented, and thin or receding hair (Harding, Taft) needs a
soft hairline painted on the scalp. The beard stays a texture.

## Recommendation (2026-12-19)

Build our own pipeline in the style of UniHair. Do not run the UniHair
checkout itself on the default path. It has four stages:

1. **Separate hair from head with i2i.** Qwen-Image-Edit 2511 produces a bald
   version of the portrait. GNM/GMR is fitted to that image to give the scalp.
2. **Generate the missing views.** Qwen with the Multiple-Angles LoRA renders
   the unseen sides. The agent judge rejects views that change the hairstyle.
3. **Fit hair Gaussians.** Start from a shell made by TRELLIS.2 or Pixal3D and
   fit the Gaussians in the volume between that shell and the scalp.
4. **Trace strands.** Follow a 3D orientation field from scalp roots.

Every default-path component listed below is MIT or Apache-2.0. Non-commercial
strand priors (DiffLocks, Perm weights, NeuralHaircut, HAAR, MonoHair,
GaussianHaircut) are opt-in benchmarks and teachers only.

The main gap is the same as for skin: no permissively licensed strand dataset
or prior exists. The long-term fix is a procedural Blender groom generator. It
gives us cleared training data and ground truth.

## UniHair as the starting point

[UniHair](https://unihair24.github.io/) (SIGGRAPH Asia 2024) takes one image
and produces 3D Gaussian hair. It works in three stages:

1. A Zero123-style diffusion model generates multiple views, using the bald
   head as a 3D proxy.
2. 3DGS is fitted in three passes: coarse, then refined, then enhanced.
3. Strand-aligned Gaussians come from orientation supervision.

Its repository ([PAULYZHENG/UniHair](https://github.com/PAULYZHENG/UniHair)) is
MIT. It vendors Zero123 weights, 3DDFA_V2 and diff-gaussian-rasterization,
which each carry their own license. diff-gaussian-rasterization from Inria is
non-commercial. So "UniHair is MIT" is not true end to end.

We reuse the ideas and none of those dependencies:

| UniHair part | Our replacement |
|---|---|
| Bald-head proxy from 3DDFA_V2 | GNM/GMR fit to the Qwen "bald" edit (existing `reconstruction/gnm_fit.py` and GMR path) |
| Zero123 views | Qwen Multiple-Angles LoRA (`reconstruction/mv_qwen.py`, `agentic/stages/gen_angles.py`) |
| Inria rasterizer | Our own splatter (`agentic/uika_splat.c`), or a permissive rasterizer such as gsplat (Apache-2.0, unverified for ROCm) |
| Orientation supervision | In-house Gabor orientation maps |

The original UniHair checkout can run as an opt-in A/B reference, as MARCUS
does for texture.

## What the repository already has (checked 2026-12-19; newer table in the update)

- `reconstruction/offline_assets.py` already places primitive hair strands. It
  takes the parsing hair class (label 17), picks roots by rasterizing the
  visible GNM scalp, and grows up to 5,000 (12,000 for short hair) straight
  8-point curves, stored as `hair_curves` (N, 8, 3).
- `reconstruction/cycles_scene.py` renders those curves in Cycles.
  `mobile/export.py` turns them into hair cards.
- Deliverable B therefore writes the same `hair_curves` format, with more points
  per curve. Cycles and mobile keep working without changes.
- `reconstruction/hair_orient.py` is a quadrature Gabor orientation map with a
  confidence measure. CPU only, covered by `test_hair_orient.py`. It supplies the
  orientation losses for M1 and M2.

## Candidates

### Hair methods

| Method | Input → output | License (declared) | Use |
|---|---|---|---|
| [UniHair](https://github.com/PAULYZHENG/UniHair) SIGGRAPH Asia 2024 | 1 image → Gaussians | MIT code; its dependencies are not all permissive | Design reference; opt-in A/B |
| [HairGS](https://github.com/yimin-pan/hair-gs) 2025 | multiview → 3DGS → strands | MIT parts, but non-commercial as a whole (see the update) | Read for how it turns Gaussians into strands |
| [StrandHead](https://github.com/XiaokunSun/StrandHead) 2025 | text → strand head (SDS) | MIT | Ideas for strand-Gaussian rendering and losses |
| [Perm](https://github.com/c-he/perm) ICLR 2025 | parametric strand model | MIT code; the weights are trained on USC-HairSalon, and Adobe-trained parts need a separate license | Retrain the architecture on our own grooms; released weights are opt-in |
| [DiffLocks](https://github.com/Meshcapade/difflocks) CVPR 2025 | 1 image → about 100K strands | Custom license, non-commercial research only (model, data and code) | Opt-in quality ceiling for single-image strands |
| [MonoHair](https://github.com/KeyuWu-CS/MonoHair) CVPR 2024 | video → strands | CC BY-NC 4.0 | Opt-in; read for its orientation-field lifting design |
| [GaussianHaircut](https://github.com/eth-ait/GaussianHaircut) ECCV 2024 | video → strand-aligned Gaussians | CC BY-NC-SA 4.0 | Opt-in; closest to our target A+B |
| [NeuralHaircut](https://github.com/egorzakharov/NeuralHaircut) ICCV 2023 | multiview/video → strands | CC BY-NC 4.0 | Opt-in |
| [HairStep](https://github.com/GAP-LAB-CUHK-SZ/HairStep) CVPR 2023 | 1 image → strand map + depth → strands | CC BY-NC 4.0; HiSa/HiDa data license unverified | Opt-in; the strand-map representation is worth copying |
| [HAAR](https://github.com/Vanessik/HAAR) CVPR 2024 | text → strands | CC BY-NC 4.0 | Opt-in |

### Data

| Dataset | License | Note |
|---|---|---|
| [DiffLocks set](https://github.com/Meshcapade/difflocks) | Non-commercial | 40K synthetic Blender grooms with renders. Best scale, opt-in only |
| [CT2Hair](https://github.com/facebookresearch/CT2Hair) | CC BY-NC 4.0 | 10 real scanned grooms; opt-in evaluation |
| USC-HairSalon | unverified; believed research-only | 343 grooms; Perm weights depend on it |
| Hair20K, CHUS | not found | Do not plan on them |
| **In-house procedural grooms** | ours | Proposed: Blender geometry nodes / hair curves on GNM scalps × style parameters. Rendering the grooms on MetaHuman-like heads gives ground truth images, masks, orientation maps and strands |
| MetaHuman grooms (`metahuman/`): 38 hairstyles installed locally under `MetaHumanCharacter/Content/Optional/Grooms/GroomAssets/Hair`, including AfroCurly, Coil, Cornrows, braids, bobs and updos | UE EULA | Usable as internal evaluation ground truth only; do not train a distributable prior on it. Check the EULA before using it beyond that |

No permissively licensed (MIT/Apache/BSD/CC-BY/CC0) strand dataset or
trained strand prior was found.

### Building blocks

| Block | Candidate | License | Default? |
|---|---|---|---|
| i2i: bald edit, multiview, hair completion | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) + Multiple-Angles LoRA | Apache-2.0 | Yes |
| Image → 3D shell | [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | MIT repo; its default pipeline pulls DINOv3 (see `agentic/TEXTURE_SOURCES.md`) | Yes, shape stage only after a dependency audit |
| Image → 3D shell | Pixal3D (this repo) | in-house | Yes |
| Image → 3D | [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | Community license, excludes EU, UK and South Korea | No |
| Segmentation | [SAM 3](https://github.com/facebookresearch/sam3) (already in `agentic/sam3_ears.py`) | Custom "SAM License" | Review its terms first. Fallback: BiSeNet face parsing (`face_parsing.py`) plus a matte from the difference between the original and the bald image |
| Normals / depth | [Sapiens](https://github.com/facebookresearch/sapiens) | CC BY-NC 4.0 | Opt-in only |
| 2D orientation | Gabor filter bank (in-house) | ours | Yes |
| Splat rasterizer | `agentic/uika_splat.c`, or gsplat | ours / Apache-2.0 (unverified) | Yes |

## Pipeline

All stages are run as agentic stages (`agentic/loop.py`, `propose.py`,
`judge.py`, `gate.py`, `vlm.py`), as for ears.

**Model flags.** Every stage records which models it used. A run is
default-safe only if every model it used is permissive. Opt-in models need
`--allow-nc-hair`.

1. **Hair/head separation.**
   - Qwen edits the portrait to "same person, bald, same pose and lighting".
   - The existing GNM/GMR fit runs on the bald image to give the scalp and
     skull shell.
   - Hair region = SAM3 or parsing mask of the original image, minus the bald
     head silhouette, refined by the per-pixel difference between the two
     images to get a soft alpha for wisps.
   - Gate: the bald edit keeps identity, measured by the existing identity
     metric, and the skull does not intersect the face fit.
2. **View completion.**
   - With one image, Qwen Multiple-Angles generates ±45°, ±90°, ±135° and 180°
     views of the original haired portrait.
   - The VLM judge rejects views that change hair length, part, color or
     curl class.
   - Generated views are weak evidence. Real views always get full weight. With
     multiview input, only the missing angles are generated.
3. **Coarse volume.** TRELLIS.2 or Pixal3D on the hair-plus-head crop gives an
   outer shell. Register the shell to the GNM head. The hair volume is the
   shell minus the scalp, clamped by the visual hull from the masks.
4. **Gaussian hair (A).**
   - Seed Gaussians in that volume, elongated along an initial direction:
     the gravity and scalp-tangent prior.
   - Optimize position, rotation, anisotropic scale, opacity and low-order
     spherical-harmonic color against masked photometric L1/SSIM.
   - Add a 2D orientation loss: the projected major axis against the Gabor
     orientation.
   - Add an alpha/mask loss, a scalp-penetration penalty and a low weight on
     generated views.
   - The face and skin layer stays fixed. Hair Gaussians composite over the
     existing head render.
   - Export a `.ply` / `.npz` in the uika format.
5. **Strands (B).**
   - Build a 3D orientation field from the Gaussian major axes, fused with the
     multiview 2D orientations (MonoHair-style lifting, reimplemented).
   - Sample roots on the scalp region of the GNM UV.
   - Trace guide strands with RK4 through the field, constrained to stay inside
     the volume.
   - Smooth with a strand prior. Phase 1 uses curvature and length
     regularization. Later, a Perm-style PCA/VAE retrained on in-house grooms.
     DiffLocks or Perm weights are an opt-in initialization.
   - Interpolate guides to a dense groom.
   - Export USD `BasisCurves` (a new exporter is needed: no strand exporter
     exists in rig/USD today) and a glTF line set for preview.
6. **Agentic loop.**
   - The proposer adjusts strengths, prompts and view sets.
   - The gates check mask IoU and orientation error on real views, held-out
     real-view LPIPS when multiview input exists, and penetration.
   - The VLM judge compares hairstyle descriptors between input and render.
7. **Deferred.** Hair BSDF fitting (Chiang model in Cycles/LightRT, see
   diffrt), physics, and rig attachment and skinning of strands.

## Milestones

| ID | Goal | Exit criterion |
|---|---|---|
| M0 | Bald-edit + hair-matte spike on 5 MH subjects (synthetic: Qwen adds hair to the bald renders, `agentic/hair_m0.py`). Real portraits deferred | The scalp fit on bald images stays within the existing head-fit error. Mask IoU against the MH groom render is reported |
| M0b | Render the 5 MH subjects with real local grooms through the UE wardrobe, and export the groom strands. The UE groom API is mainly C++/Blueprint; a scriptable strand export still needs a spike | Hair masks and strand ground truth for at least 5 hairstyles |
| M1 | Gaussian hair from one image (A) | Renders at ±90° and 180° pass the VLM judge. Reports mask IoU, orientation error and LPIPS against the MH ground-truth groom render |
| M2 | Strands (B) | Strand-to-groom Chamfer and orientation error against MH groom curves. USD BasisCurves loads in usdview/Blender |
| M3 | Agent loop + multiview input | Real-view held-out LPIPS improves over M1. The automatic run needs no hand tuning |
| M4 | Procedural groom generator + retrained permissive strand prior | Prior trained only on in-house data. Benchmarked against opt-in DiffLocks |
| later | Hair BSDF | – |

## Evaluation

Primary ground truth comes from MetaHuman subjects rendered with their grooms
(`metahuman/` generation, used internally only). From each subject we get:
- images from known cameras
- groom masks
- strand curves, for orientation and Chamfer metrics

The secondary set is real portraits. They have no 3D ground truth, so they are
scored by VLM judgment and a human review contact sheet. CT2Hair is opt-in.
Report results per hair class: short, long straight, wavy, curly or coily,
and updo.

## Risks

- **Invented backs of the head.** With one image the back is generated.
  Only real-view metrics are trustworthy. Label outputs accordingly.
- **Curly and coily hair.** Gabor orientation and RK4 tracing break down.
  Expect Gaussians to be acceptable while strands fail. This is where an
  opt-in learned prior helps most.
- **Bald edit.** It may shift identity or skull shape. Gate it against the
  haired fit in the visible face region.
- **Inconsistent generated views.** Keep them at low weight and filter them
  with the judge.
- **Memory on RDNA4/ROCm.** Qwen edit and TRELLIS.2 must run sequentially with
  offload (`agentic/vram.py`). Hair splats need far more Gaussians than a face,
  so budget for 200K–500K.
- **License drift.** Recheck the licenses and transitive dependencies
  (rasterizer, DINOv3, SAM 3 terms) before any distribution.

### Moustache and beard strands (2026-12-25)

`hair/beard.py`, used by `hair/face.py`: roots are spread on the face skin from the facial hair layer (UV, unseen side already mirrored); colour per hair from the layer, in four tones; the layer is cleared where strands replace it. Jaw and head motion follow the skin binding.

- **Observed:** where hair is, how much, its colour. **Guessed:** length (moustache 8 mm, beard 6 mm), lift (28°), direction (down; moustache out and down).
- **Stubble stays paint.** Moustache and the rest are judged apart: under 25% of the hairy area denser than 0.5 means stubble. Set on three faces (dense share: stubble 13%, moustache 47%, full beard 87%), so not validated.
- No reconstruction with a full beard and geometry was at hand: that case is another subject's layer (s2) on the s5 head, a test only.
- Fault found in renders: `grow.clear` looked only at skin within 6 cm of the middle of the roots, which threw far beard hairs into long spikes. It now takes a `reach`.
- Not checked: motion with an opening jaw, side and profile views, and how dark the strands are against the photo.
- Curl, locks and uneven length (`beard.curl`, fixed guesses): the outline of the full beard is more ragged; the 8 mm moustache looks almost the same.
- Darkness at the fitted camera (`beauty.exr`, against the bare render), moustache of one photo (hadfield): photo 0.32, painted 0.35, strands at amount 0.4 / 0.8 / 1.6: 0.27 / 0.46 / 0.55. So 0.8 is about 1.4 times too dark; about 0.5 would match by interpolation, but looks thinner than the photo. `AMOUNT` not changed. Painted stubble (varas): 0.13 against 0.16 over the lip, 0.13 against 0.19 on the chin (weak: the skin around reads 0.13 off).
- Hairs now take colours sampled from the photo's own hair pixels (`face._palette`): hadfield 0.46 → 0.43 (photo 0.32), and light hairs still hardly show. Colour alone does not close the gap.
- `AMOUNT` lowered to 0.55 with photo colours: hadfield 0.33 against 0.32 in the photo (painted 0.35). Fitted to this one photo; the full beard is not checked.
- Principled Hair BSDF (Cycles, `COLOR` parametrization, default roughness) on the same moustache at amount 0.8, stored colour x1 / x0.6 / x0.35: darkening 0.20 / 0.27 / 0.33 (photo 0.32), but the zone turns warmer than bare skin (red/green against the skin around: photo 0.91, bare 0.95, opaque 0.55: 0.94, hair BSDF 0.96-0.97) and looks no fuller. Not adopted; the opaque shader stays.

## Scalp hair baseline (2026-12-26)

- MetaHuman scalp grooms sit on the GNM head through the same registration as the face hair: median root distance under
  0.25 mm on the 36 of 38 installed styles that load. The other two were not loaded (no binding names their head mesh).
- The face pipeline's placeholder strands, given the true groom's own front-view hair mask (better than a photo parser),
  overlap the true hair by 0.22 from the front, 0.13 at 45 degrees, 0.09 from the side and 0.03 from behind (mean over
  36 styles; overlap of the pixels with hair, 1 is exact). Straight strands of at most 32 mm rooted only where the front
  view sees hair cannot give the volume, the length or the back.
- Not included in that test: the opaque undercoat the renderer paints on the scalp for short hair, so short styles look
  better in a real render than these numbers say. The body avatars' hair shell was not measured.
- Internal use only: the pictures and per-style numbers stay outside the repository.

### Strands grown inside the true outer shape (2026-12-26)

A ceiling test, not a method on photos: the solid the true groom occupies (3 mm voxels) and its root region are given;
strands are grown through it. Mean overlap over 36 styles at 0 / 45 / 90 / 180 degrees, and the error of line direction.

| Given besides shape and roots | Overlap | Direction error |
|---|---|---|
| nothing (our rule: away from the crown, then down) | .49 / .51 / .57 / .63 | 38 deg |
| the true hair length (90th percentile) | .62 / .61 / .63 / .67 | 38 deg |
| the true directions | .72 / .71 / .71 / .72 | 20 deg |

- 8 cm and longer (15 styles), rule only: .69 / .72 / .77 / .83, 30 deg. Straight long hair and bobs look right.
- Under 2 cm (9 styles): the shape says nothing about length; the rule grows hair about 20 times too long and it trails
  down the neck. With the true length the overlap is still only .34-.45.
- Curls, braids and updos fail with the rule: gravity pulls the hair to the bottom of an afro. No curl is modelled.
- The overlap is flattered, as the shape comes from the answer. Whether Pixal3D gives such a shape is not tested.

## Pixal3D's hair shape against the true hair (2026-12-26)

Four UE portraits of MetaHumans (bust framing), Pixal3D `preview`, mesh placed in the portrait camera with its depth matched
on the bare upper face only (0.8-1.1 mm). Measured one way: distance from the true hair's outer boundary to the nearest mesh
surface, median mm (bare head without hair in brackets).

| Style | Camera side | Far side | Down to about the chin | Below the chin (share of boundary) |
|---|---|---|---|---|
| curly bob | 5.2 (18) | 5.1 (26) | 4.4 | 11 (21%) |
| straight bob | 3.1 (14) | 11 (27) | 6.6 | 21 (1%) |
| long straight | 4.1 (14) | 30 (31) | 11 | 69 (32%) |
| long with bangs | 5.8 (20) | 41 (51) | 4.4 | 72 (57%) |

- At head level the mesh is a usable outer shape for these styles; long hair below the chin is mostly missing.
- The bangs portrait cuts the hair off at its lower edge, so that row does not test what Pixal3D can do with visible length.
- One-way distance: it does not penalise surface that should not be there, and nearby body surface can flatter it.
- Four subjects, synthetic portraits.
- Scripts (scratch): `/mnt/nvme01/tmp/hair/pixprep.py`, `pixrun.py`, `pixcmp.py`, `pixgrow.py`.

### Strands grown inside the two bob meshes (2026-12-26)

Hair surface: mesh points the portrait camera sees take the photo's hair mask; hidden points are classed by texture colour and
position from those. Solid: up to 4 cm inwards from that surface. Roots: the usual scalp area under it. Directions: our rule.
Overlap (IoU) of drawn hair with the true groom at 0 / 90 / 180 deg:

| Style | Old placeholder | Inside the true shape | Inside the Pixal3D shape | Direction error, true / Pixal3D |
|---|---|---|---|---|
| curly bob | .22 / .13 / .04 | .78 / .88 / .90 | .76 / .78 / .84 | 19 / 20 deg |
| straight bob | .26 / .15 / .05 | .81 / .92 / .94 | .65 / .70 / .72 | 15 / 16 deg |

- The hair mask is the render's own, so photo segmentation error is not included.
- Two faults in the labelling were fixed after looking at these same two subjects (position weight; visibility now tested
  against triangles, not sample points; before the fix the back was bald, IoU .42-.52). Expect new faces to do worse.
- Still wrong: a thin patch at the crown, some shirt and neck taken as hair with stray strands there, no curl.
- The true shape arm is given the true root area; the Pixal3D arm is given nothing from the true hair.

#### Check on two new styles (2026-12-26)

Settings frozen after two more changes made on the bobs (pool the narrow direction bins near the crown; hidden hair hangs no
lower than seen hair), which barely moved the bob scores. New styles picked by name before any result; three-quarter portraits.

| Style | Inside the true shape, 0 / 90 / 180 deg | Inside the Pixal3D shape | Direction error, true / Pixal3D |
|---|---|---|---|
| layered | .78 / .86 / .87 | .68 / .67 / .62 | 21 / 25 deg |
| side-swept fringe | .74 / .77 / .85 | .66 / .73 / .79 | 28 / 31 deg |

- The method holds up outside the two bobs, somewhat weaker. Layered has a bald patch at the back of the crown although
  the mesh there is mostly labelled hair, so the fault is in the radial fill or root choice, not the labelling (not diagnosed).
- The grown hair is smooth and sheet-like; layers, flyaways and curl are missing.

#### Bald patch at the crown (2026-12-26)

Cause, measured on two subjects: the Pixal3D surface at the back of the crown is about 5 mm inside the true skull, so scalp
points there got no roots. Fix: where the mesh shows hair in a direction, keep a layer up to 8 mm over the skin (mesh no more
than 15 mm below). Both numbers were chosen from those two subjects. Pixal3D-shape IoU at 180 deg, before -> after:
curly bob .85 -> .84, straight bob .77 -> .85, layered .62 -> .82, side-swept fringe .79 -> .82. Other views moved by .08 or
less. The back views of the straight bob and layered style are covered now; layered still has a thin spot at the parting.

#### First real photo (2026-12-26)

The same method on one real portrait with short hair (scratch `realgrow.py`). No true hair exists; the numbers compare the
drawn strands with the pipeline's predicted hair mask from the same photo, so they are not accuracy.

| Strand length | Mask overlap (IoU) | Mask covered | Drawn outside the mask |
|---|---|---|---|
| As grown (median 14.9 cm) | 0.45 | 0.75 | 0.47 |
| Capped at 3 cm, chosen by eye | 0.51 | 0.58 | 0.19 |

- Pixal3D's mesh is placed with 1.9 mm median face depth error and its hair shape looks plausible.
- Without a length estimate the hair trails down the neck. Length is the first thing needed for short hair.
- With the cap the hair still hangs straight down (the photo's is swept up and to the side), misses a band at the outer
  edge of the hair, and ends in a blunt line at the nape.

#### Estimated length and direction (2026-12-27)

Scratch `lenfeat.py`, `lenfit.py`, `estgrow.py`.

**Length** is fitted on the outer shape: median and 90th percentile height above the skin, and how far the hair hangs.
Leaving each of the 36 scalp styles out in turn, the typical error is a factor of 1.44 (2.86 for one constant length;
the features were picked from six sets by this same score, so it is a little optimistic). Loose short hair is close;
updos, ponytails and curls fail (worst factor 7).

**Direction** takes the strand lines in the photo's hair, laid onto the skin, with the sign from the rule.

Four synthetic portraits (own style left out of the length fit), means:

| Arm | Front | Side | Back | Direction error |
|---|---|---|---|---|
| Rule, no length | 0.69 | 0.76 | 0.83 | 23° |
| Estimated length, rule | 0.71 | 0.77 | 0.85 | 23° |
| Estimated length and photo direction | 0.65 | 0.69 | 0.83 | 24° |

- Estimated / true length in cm: 24.8 / 18.9, 15.9 / 19.6, 17.9 / 13.7, 14.9 / 9.9.
- Real photo (Hadfield): estimate 5.6 cm, true length unknown; overlap with the predicted hair mask 0.45 → 0.58,
  and 0.51 with the photo direction. The neck trails are gone.
- **Verdict:** use the estimated length. Leave the photo direction off: it does not reduce the error and lowers overlap,
  although the fringe of one bob looks more like the true one. Taking the sign from the rule cannot recover swept-up hair.

#### Scalp module (2026-12-27)

The method is now `server/vhuman/hair/scalp.py` (tests: `test_hair_scalp.py`, made-up head only). It uses the estimated
length and the rule for direction, and returns strands bound to the GNM skin.

- `python -m server.vhuman.hair.scalp fit` writes the length model next to the other local MetaHuman-derived files
  (`binding_v1/hair_length.json`, not in the repository).
- `python -m server.vhuman.hair.scalp grow CANDIDATE MESH.glb CUTOUT.png -o strands.npz`; the mesh (Pixal3D) and the
  cut-out (BiRefNet) are made beforehand. It is not part of the pipeline or the offline render.
- Check against the scratch run: Hadfield 5.6 cm and mask overlap 0.58 in both; on the four synthetic portraits every
  view's overlap agrees within 0.01.

## Scalp strands in the offline render (2026-12-27)

`offline_render --scalp-hair strands.npz` (from `hair.scalp grow` on the same candidate) replaces the placeholder scalp
hair. `hair/face.py` draws 8 hairs per grown strand within 3 mm of its root (both chosen by eye) and takes one colour,
the median of the photo's scalp hair pixels with the photo's light left in. The painted short-hair undercoat stays at
half strength (guessed). `cycles_validate.py` checks the strand coordinates in place of the placeholder's.

Hadfield, preview renders at 512 px, yaw 0/40/90, judged by eye, no score: a full head of hair with volume where the
placeholder was a flat painted cap with a bald back. Still wrong: it hangs forward and down where the photo's hair is
short and swept up and to the side, so it looks longer than in the photo; it is paler and greyer than the placeholder;
the painted undercoat shows as a hard-edged patch at the hairline and sideburn; the nape ends bluntly.

## Parted short hair (2026-12-28)

`scalp grow --part left|right --length TOP --side-length SIDES` combs the hair from a parting instead of letting it
hang. These are settings a person gives, not estimates: for Hadfield (left, 4.5 cm, 1.8 cm) they were read off the
photo by eye. In the 512 px render (yaw 0/40/90, by eye) the hair is swept off the forehead with short sides and reads
much closer to the photo. Still wrong: the top stands up in tufts, the parting is a bright gap, the painted undercoat
shows as a flat patch along the hairline, the colour is pale. Without the settings the strands are unchanged.

## Tufts and the painted hairline patch (2026-12-28)

Combed strands now leave the skin lying nearly flat and stay in the lower 60% of the hair shape. Under grown strands
the painted short-hair undercoat is drawn only near their roots (full within 2 mm, gone at 6 mm, half strength; all
chosen by eye) instead of from the photo's coverage. Hadfield, by eye: the flat patch at the hairline and temple is
gone and the top mostly lies down. Worse: with the patch gone the hairline sits higher and the temple and sideburn are
bare, and the top has less volume than in the photo. The parting gap and the blunt nape remain.

## Roots along the photo's hairline (2026-12-28)

`from_photo` now takes roots from the photo's scalp hair mask wherever the camera sees the scalp (facing it by more
than a grazing angle, ears left out), and from the usual scalp area elsewhere; a thin layer joins the hair shape where
the mesh left none under seen hair. Hadfield, by eye: the hairline is lower and the temple and sideburn have hair
again. The sideburn and temple are still thinner than in the photo; parting gap, flat top, blunt nape and pale colour
remain. Only this person was rendered; the four synthetic portraits were not rescored with this change.

## Parting gap and sideburns (2026-12-28)

The photo shows no evidence for skin turned away from the camera, so such skin now takes the hair mask of its mirror
point (a symmetric hairline is assumed). The parting is made uneven (3 mm) so strands of both sides cross it. For
combed hair, side-facing skin by the ears gets 2.5 times the roots, and the paint under grown strands went from half to
three quarters strength (both chosen by eye). Hadfield, by eye: both sideburns are fuller and the bright parting line
is mostly gone. A short pale notch remains at the front of the parting; the top is flat, the nape blunt and the colour
pale. Mirroring and uneven parting alone had changed the parting very little. One person only.

## Flat top and colour (2026-12-28)

For combed hair the shape over the top may reach up to the photo's hair outline (at most 22 mm above the skin) and top
strands leave the skin more steeply and ride higher. Hadfield: the gap between the photo's outline and the strands over
the top went from 7 to 15 mm to within 4 mm. This is fitted to the same photo, so it is not accuracy.

Measured against skin, the old render's top hair was not lighter than the photo's; it read as pale because every hair
had one colour under a sheen. Each strand now takes the photo's colour near it, with less sheen and a small random
brightness change (guessed). Sampling up to the outline gave white patches from the suit behind, so it keeps off the
edge and to the middle brightness (15th to 65th percentile). By eye: brown with some grey. The photo's light is still
in the colour, hidden strands copy seen ones, and one person only was rendered. Parting notch and blunt nape remain.

## Parting notch and blunt nape (2026-12-28)

The notch was strands leaving the parting both ways; top hair within 25 mm of it now runs back. Hadfield: the worst dip
of the outline below the photo's went from 15 to 6 mm (fitted to the same photo).

The blunt nape was the mesh: its hidden hair stops about 3 cm above ear level, so every strand ended on one line. For
short combed hair (`--part` with `--side-length`) the usual scalp area below it now gets hair that thins and shortens
towards its lower edge. **This is a guess**: the photo shows nothing of the back. One person only; by eye.

## Settings checked on the synthetic portraits (2026-12-28)

Four MetaHuman portraits with known strands, 15 to 25 cm estimated length, mean overlap front / side / back:

| Roots | Front | Side | Back |
|---|---|---|---|
| Usual scalp area only (old) | .71 | .77 | .85 |
| Photo hairline, no limit | .69 | .76 | .85 |
| Photo hairline, at most 30 mm beyond the usual area (now) | .71 | .77 | .85 |
| `--part` left or right | .48 | .60 | .69 |

The loss was hair hanging over face, neck and shoulders: the photo's mask made roots there. Margins of 5 to 30 mm all
recover it (differences within .01); 30 mm was picked, keeping nearly all of Hadfield's hairline roots. The margin was
chosen on these four and Hadfield, so these are not held-out numbers. `--part` doubles the direction error on long hair
and is now refused above 7 cm (a chosen value: Hadfield is 4.5 cm, the shortest portrait about 10 cm). No other short
cut has been tried.

## `grow` from the candidate folder alone (2026-12-29)

`scalp grow CANDIDATE -o strands.npz` now makes the cut-out (BiRefNet, CPU) and the Pixal3D mesh (GPU, under the lock)
and keeps them in `strands.work/`, named by the hash of their source, so a second run does not repeat them. Making the
cut-out needs torchvision: use `tmp/vhuman-rocm-venv` with the library path from `server.vhuman.rocm_runtime`. Given
kept files, the CPU environment is enough. Hadfield: 445 s the first time, 101 s again. The new cut-out differs from the
hand-made one in 8 alpha pixels by 1/255, and its mesh is not the one of 2026-12-26 (190k vertices against 236k).

Why, checked 2026-12-29: Pixal3D repeats itself byte for byte. On the hand-made cut-out it reproduced the 12-26 mesh
exactly, twice. The same cut-out with ROCm 10.1 in place of 10.2 gave a third mesh (generation differs from the first
stage). So the output is very sensitive to tiny changes of input or library, and a fixed seed only repeats a run with
both unchanged. Why the cut-outs differ in those 8 pixels was not checked. Strands from the 12-26 and new meshes agree
on the two outline measures by a few mm; not re-rendered. Keep the kept `strands.work/` files to repeat a result.

### Second real photo with short hair (`varas`, 2026-12-29)

`grow` ran from the candidate folder with no hand work (468 s, face depth error 0.9 mm, estimated length 4.9 cm).

- **No settings:** wrong style. The hair falls forward as a fringe, the photo's is brushed up and across, and from the
  side a bare patch shows at the back of the crown.
- **`--part left --length .035 --side-length .012`** (read off the photo by eye): the style is close. The worst dip
  below the photo's top outline is 0.9 mm (1.3 mm without settings), a fit to the same photo. The nape is a guess.
- **Faults, by eye:** the silver top is lost and the hair is a flat dark blue-grey; a dark spot sits on the forehead by
  the hairline (also without settings; cause not checked); the lower back is patchy with skin showing through; a few
  strands stick out past the ear.
- So the length and parting settings carry over to a second short cut, but still need a person to choose them, and the
  colour handling does not carry over. Renders (not in git): `tmp/hair/scalp/varas/render/sheet_part.png`.

### Why the silver was lost, and the fix (`varas`, 2026-12-30)

The strand colour is the median of nearby hair pixels with its brightness capped at the 65th percentile, which removes
the bright hairs: photo hair luminance has a 90th percentile of 0.30, the strands 0.16. The rendered hair was also
about half as bright against the forehead as in the photo (likely because a lit photo colour is shaded again; not
isolated).

Trial on a copy of the code at `ce62507d`: each strand takes one of the 200 nearest hair pixels (hidden strands one of 12
seen neighbours), times a gain. Hair over forehead luminance, same face parser on photo and render (median / 90th pct):

| | `varas` | `hadfield` |
|---|---|---|
| photo | 0.30 / 0.71 | 0.30 / 0.84 |
| committed rule | 0.16 / 0.27 | 0.18 / 0.36 |
| pixel mix, no gain | 0.17 / 0.35 | 0.21 / 0.57 |
| pixel mix, fitted gain | 0.30 / 0.64 (gain 2.1) | 0.29 / 0.83 (gain 1.5) |

The gain is fitted to the same photo, per person, so this is not accuracy. 2.1 on `hadfield` turns brown hair blond: one
fixed gain does not work, and no way to pick it automatically has been tried. Renders (not in git):
`tmp/hair/scalp/colour/sheet_colour.png`.

The pixel mix is now in `hair/face.py`, with a default gain of 1.5 and `VHUMAN_SCALP_HAIR_GAIN` to set it per person
(`varas`: 2.1). Renders with it reproduce the trial numbers for both (`sheet_new.png`). By eye, 1.5 leaves the top
highlights on `hadfield` a little light.

### Dark spot on the forehead (`varas`, fixed 2026-12-30)

Two strands had roots on the forehead, apart from all others; the paint under them (6 mm round each root) showed as a
dark spot. `from_shape` now drops roots in groups of fewer than 8 that are more than 6 mm (or four root spacings) from
the rest: 22 of 6000 strands for `varas`. Render: the spot is gone at yaw 0 and -40 (`spot.png`). `hadfield` was not
re-rendered and the synthetic scores were not re-run.

### Strands hanging past the ears (fixed 2026-12-30)

Roots sat on the ears: the photo's mask kept them off the visible ear, but where the photo shows no skin the usual scalp
area (and the guessed nape) covers the ear too. Ear skin (within 6 mm of an ear vertex) now gets no roots. Roots nearest
an ear vertex: 146 to 0 (`varas`), 147 to 0 (`hadfield`); strands far out beside an ear: 135 to 7 and 125 to 20, the
rest rooted in front of the ears. Renders: the tufts are gone on both (`sheet_ear.png`, `ears.png`). Sideburns look much
as before by eye. The synthetic scores were not re-run.

### Patchy back of the head (`varas`, fixed 2026-12-30)

Two faults seen from behind (yaw 180 and 135):

- **Speckle:** roots are about 100 per cm2 everywhere, but hair is 11 mm long at the lower back against 31 mm on top, so
  the skin showed through. Strands shorter than 25 mm now get up to twice as many hairs (`face.cover`).
- **Bare streak from the crown:** the Pixal3D mesh sinks into the back of the crown, and the guessed fill only started
  2 cm behind the ears. It now also covers unseen scalp that faces backwards. Ending the parting at the back of the head
  (tried first, kept) did not remove the streak.

Renders: the streak is gone and much less skin shows on `varas`; `hadfield` from behind looks filled (no before render at
these angles). Some mottling stays. The front looks unchanged by eye. All of the back is guessed: no photo shows it. The
25 mm and twice-as-many values were chosen by eye; synthetic scores not re-run (`back.png`).

### Synthetic portraits re-scored after the root changes (2026-12-30)

Code at `2d26635c` (before) against `9776ec24` (now: stray and ear roots dropped, crown fill, parting ends at the back),
mean of four subjects, overlap with the true hair (front / 45 / side / back) and direction error:

| Settings | Before | Now |
|---|---|---|
| no parting | .71 / .73 / .77 / .85, 23.0 deg | .71 / .72 / .76 / .85, 22.9 deg |
| left parting | .45 / .50 / .55 / .67, 42.7 deg | .45 / .49 / .56 / .67, 41.9 deg |
| left parting, short sides | .40 / .46 / .53 / .61, 42.2 deg | .39 / .45 / .53 / .60, 40.9 deg |

With no parting nothing moved by more than .01 on any subject. With a parting the largest loss was .03 on one subject.
These are long styles, which `grow --part` refuses; the script lifted that limit, so the parting rows only show that the
method did not move, not that it works. The extra hairs of `face.cover` are added at render time and are not scored.
Nothing here tests short hair.

### Parting and lengths from the photo: tried, not good enough (2026-12-30)

Test: ten MetaHuman short styles (1.5 to 8 cm, not curly), drawn from the front with our preview renderer, which is far
cleaner than a photo.

- **Parting** from the slant of the top hair (Gabor orientation): right on 5 of the 7 styles whose top flows sideways.
  Guessing "left" every time also scores 5 of these 7, and the styles with no side give a slant too. Not usable as is.
- **Lengths** from how far the hair outline stands out from the head (leave one out): top typical factor off 1.42,
  sides 1.35; a constant guess gives 1.22 and 1.15. Worse than not looking: outline height follows the styling more
  than the length.
- On the two photos it gives left parting (matches the by-eye choice) and 5.4 / 2.9 cm (`hadfield`, by eye 4.5 / 1.8)
  and 5.0 / 1.7 cm (`varas`, by eye 3.5 / 1.2). By-eye values are not true lengths.

Nothing was changed in `grow`; `--part`, `--length` and `--side-length` stay hand settings.

### Parting and lengths from a small vision-language model: tried, failed (2026-12-30)

Qwen3-VL-2B-Instruct (Apache-2.0, already on disk), run on the CPU, one wording per question. Same ten MetaHuman short
styles as above, drawn by our preview renderer, each shown as is and mirrored. Seven of them have a clear sweep.

| Question | Right | Guessing | Answer flips with the mirrored picture |
|---|---|---|---|
| Side the top hair is combed to | 6 of 14 | 7 of 14 | 1 of 7 styles |
| Side of the parting | 8 of 14 | 7 of 14 | 3 of 7 styles |

| Length | Typical factor off | Constant guess | Model's answers |
|---|---|---|---|
| Top | 2.57 | 1.22 | 10 to 15 cm (true 2.2 to 9.0 cm) |
| Sides | 6.15 | 1.15 | 12 to 15 cm (true 1.8 to 6.5 cm) |

It answered "left" to the sweep question almost every time, so the "left" it gave for both real photos means nothing.
This says nothing about larger models (Qwen3-VL 4B or 8B are not downloaded), other wordings, or how it does on photos.
`grow` is unchanged.

### Scalp colour gain from the photo (2026-12-30)

The gain was picked by eye per person. `python -m server.vhuman.hair.gain` now renders once at 1.5, compares hair against
forehead brightness with the photo and solves for the gain. It relies on brightness going as gain to the power 0.84, which
came out the same on both heads (renders at 1.5 and 3).

| Head | Picked by eye | Solved | Hair/forehead at 1.5 | At the solved gain | Photo |
|---|---|---|---|---|---|
| varas | 2.1 | 2.0 | .235 | .296 | .299 |
| hadfield | 1.5 | 1.7 | .272 | .301 | .301 |

CPU renders at 512 px and 48 samples, about 4 minutes each on a busy machine. It matches the photo's middle brightness
because it is fitted to it, so this is not accuracy. It does not fix the spread: Hadfield's top highlights still look light
by eye. It does not separate the photo's light from the hair's own colour, so another lighting setup is not covered.
Only two heads, both short hair.
