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
