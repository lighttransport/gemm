# Plan: better body mesh and rig estimation from one or more images

Status: proposed, not started (2026-12-26). Cloth work is closed for now.

## Where it stands

- One image goes to SAM 3D Body (MHR pose and shape), then GNM Body is fitted to that mesh.
- The GNM fit follows the MHR mesh to 2.6-4.5 mm on average (p99 8-18 mm) on two photos. That step is not the
  main error.
- How far SAM 3D Body is from the real person has never been measured. There is no ground truth yet.
- Its 2D keypoints are saved, but the body shape and pose are not refined against the image.

## Steps

1. **Measure.** Render GNM bodies of known shape and pose from known cameras, run SAM 3D Body on b550, fit GNM, and
   report joint error, vertex error, shape error in the rest pose, and height error. Everything below is kept only
   if it improves these numbers. Renders are not photos, so check a few real cases by eye as well.
2. **One image.** Optimise GNM pose, shape and camera against the 2D keypoints and the outline, with the SAM result
   as the prior. With clothes, require the body to lie inside the outline and match it only on bare skin. Accept a
   known height as input: one image does not fix absolute size.
3. **Several images.** One shared identity, one pose and camera per image, starting from SAM 3D Body on each.
   `gnm_runner.py` already shares a shape across frames; reprojection into every image is the new part.
4. **Rig.** Check joint positions against step 1, then hands and fingers (crops at higher resolution), foot contact,
   and twist and corrective joints in the export.

## Known limits of the cloth stage, left as they are

- A coat has a hole where an arm lay across it. A smooth lining shows there.
- Polygon flecks show on coat textures in Unreal. They disappear with a flat colour; the cause is not found
  (padding the texture between its pieces changed nothing).
- Hems, cuffs and collars look torn, and coats stand away from the body at the sides.

## Step 1 results (2026-12-26)

48 rendered GNM bodies (32 standing, 16 posed, 1.52-1.88 m, camera 2.6-8.1 m), SAM 3D Body on b550, then the GNM
fit. Mean over subjects, in mm, with the focal length the pipeline assumes and no posture correction.

| Measure | All | Standing | Posed |
|---|---|---|---|
| Joint, pelvis aligned | 53 | 52 | 55 |
| Joint, best similarity alignment | 27 | 24 | 33 |
| Vertex, pelvis aligned | 75 | 74 | 76 |
| Height | 78 | 82 | 71 |
| Height, always guessing the average | 68 | 69 | 66 |
| Shape in rest pose | 28 | 28 | 28 |
| Shape, always guessing the average body | 26 | 26 | 26 |
| Shape with size removed | 12 | 11 | 15 |

- Size is the main shape error. Standing estimates average 1.76 m for a true 1.69 m, and vary by 3.7 cm where the
  truth varies by 8.4 cm (correlation 0.55).
- Estimates need about 3.5 degrees of turn about x and 3.2 about y on average (largest 15 and 20).
- Posture correction lowers the pelvis-aligned vertex error from 75 to 61 mm and joint error from 53 to 49, but
  slightly raises aligned, shape and height errors.
- Giving the true focal length did not help.
- The MHR to GNM fit itself is 2.5 mm, so it is not the main error.

Limits: renders, not photos (bald, flat colours, tight clothes), and bodies drawn from GNM's own shape space.

Run: `python -m server.vhuman.body.estimation_eval make|render|score DIR` (SAM 3D Body runs separately, from
`DIR/runs.tsv`).

## Step 2 results (2026-12-26)

- SAM 3D Body's 2D keypoints are its 3D keypoints projected (0.001 px apart), so refining against them is useless.
- `body --body-height` scales body and camera distance together. On the 48 renders, shape error falls from 28 to
  14 mm. On one real photo (Harding, 1.83 m) outline overlap and neck seam are unchanged.
- `body --fit-outline` (`gnm_outline.py`, off by default) moves the GNM fit onto the picture's outline. Settings were
  chosen on 16 bodies; the figures below are from the other 32, in mm.

| Measure | Before | Tight clothes | Outline 8 px wider (loose clothes) |
|---|---|---|---|
| Joint, best similarity alignment | 25.6 | 21.7 | 24.8 |
| Vertex, pelvis aligned | 75.8 | 70.6 | 83.9 |
| Shape in rest pose | 31.5 | 32.6 | 42.8 |
| Shape at known height | 13.4 | 10.5 | 18.0 |

  So it is for tight clothes or bare skin only, and helps body shape only together with a known height.
- Matching fully on head and hands only, and elsewhere just keeping the body inside the outline, changed little
  (shape at known height 13.4 -> 13.4, widened 12.7). It is not in the repository.
- A front picture does not show depth. On the one fitted-clothes picture tried, outline overlap rose from 0.92 to
  0.98, and the chest and hips also grew in side view, which nothing confirms.
- Not checked: photos with much hair (it widens the head's outline), and any real person with measured shape.

Neck gap with `--body-model gnm` and a face rig not on the GNM Head topology: fixed. The five face landmarks mean
different points on the GNM body, so the head came out a tenth too small, and GNM's low neck joint put the cut below
where a template neck ends. The head is now fitted to the body's head by its surface, the body is cut at the neck
opening, and the opening's rim follows the body's skin weights. Checked on one pair (head 291dfa911553, body
650ac67354cd). A skin colour step remains, and a nod or a backward tilt of about 20 degrees shows a thin sliver.

## Step 3 results (2026-12-27): separate photos in different poses

32 new rendered bodies with 4 pictures each (one shape; new pose, camera and clothes per picture). "1 photo" is the
mean over using each of the four pictures on its own; "4 photos" uses the same picture for the pose and the shape of
all four. In mm.

| Measure | 1 photo | 4 photos | Change (95% range) |
|---|---|---|---|
| Shape in rest pose | 26.8 | 26.0 | -0.8 (-1.1 to -0.5) |
| Shape at known height | 16.3 | 15.7 | -0.6 (-0.7 to -0.5) |
| Height | 65.4 | 64.1 | -1.2 (-2.3 to -0.3) |
| Joint, best similarity alignment | 27.3 | 27.3 | 0.0 |
| Vertex, pelvis aligned | 78.1 | 77.8 | -0.3 |

- The gain is real but under 1 mm. SAM 3D Body makes the same mistake in every picture: height estimates of one
  person differ by 15 mm between pictures, while the error left after averaging them and removing the mean bias is
  78 mm.
- Averaging SAM's shape and bone scales or the fitted GNM identity gave the same result.
- One shared shape fitted to four outlines was not better than the outline of one picture: shape at known height 9.5
  against 9.7 mm with tight clothes, 22.2 against 22.3 mm with outlines widened by 8 px. That code is not in the repository.
- At a known height, SAM's shape (16.3 mm) is worse than the average body scaled to that height (13.0 mm). Moving the
  estimate three quarters of the way to the average gave 12.7 mm. Not applied: it makes people look alike, and these
  test bodies come from GNM's own shape space, which favours the average.

Limits: renders only, and every picture of a person is drawn the same way. Real photos may disagree more.
