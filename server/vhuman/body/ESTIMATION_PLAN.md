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
