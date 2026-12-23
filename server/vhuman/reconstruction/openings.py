"""Lids and lips continued into the openings of the eyes and the mouth, in the photo, before the skin is baked from it.

The fitted head never opens its eyes and mouth exactly like the photo. Texels of a lid or lip that land on eye white or teeth were
dropped and filled from the average skin: a light patch on the lid, half a lip in skin colour (2026-12-23: varas, hadfield). Here such
pixels take the colour of the lid or lip next to them instead. Meant for the estimated skin colour, which has no shine or shadow that
could be continued with it.
"""
import numpy as np


def unstained(part, lip, hole, px_mm, *, redder=(.28, .45), beside_mm=2.5, reach_mm=9.):
    """part (H, W, 3, sRGB 0..255) with a stained inner edge of the lips in the colour of the lip's own outer third. hole: the open mouth.

    In life the red edge of betel, lipstick remains or food is mostly inside the mouth; the fitted mouth is open less far and shows it across the
    lip (lao, 2026-12-23). Lips get redder inwards by up to .25 in log(red/green), a stain made it .7: only more than `redder` is replaced. On a
    lip with such an edge everything from the mouth to where the stain ends goes with it (specks of food, stain that is only orange)."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    light = np.clip(part/255., 0, 1); light = np.where(light <= .04045, light/12.92, ((light+.055)/1.055)**2.4)
    red = np.log(np.maximum(light[..., 0], 1e-4)/np.maximum(light[..., 1], 1e-4)); out = part.copy(); away = distance_transform_edt(~hole)*px_mm
    to_lip, (iy, ix) = distance_transform_edt(lip == 0, return_indices=True); nearest = lip[iy, ix]; beside = np.clip(2-to_lip*px_mm/beside_mm, 0, 1)
    for k in np.unique(lip[lip > 0]):
        own = (lip == k) & ~hole
        if own.sum()*px_mm**2 < 10.:
            continue
        outer = own & (away >= np.quantile(away[own], .67)); level = np.median(red[outer])
        w = np.clip((red-level-redder[0])/(redder[1]-redder[0]), 0, 1); stained = own & (w > .5)
        if stained.sum() > .15*own.sum():
            w = np.maximum(w, np.clip((np.quantile(away[stained], .9)+3-away)/1.5, 0, 1))
        w = w*beside*np.clip((reach_mm-away)/2., 0, 1)*((nearest == k) & ~hole)
        w = np.clip(1.5*cv2.GaussianBlur(w.astype(np.float32), (0, 0), max(.5/px_mm, .5)), 0, 1)[..., None]*((nearest == k) & ~hole)[..., None]
        out = out*(1-w)+np.median(part[outer & (red < level+redder[0])], 0)*w
    return out.astype(np.float32)


def cover(colour, excluded, lips, openings, px_mm, *, rim_mm=.8, reach_mm=7., smooth_mm=.5, local_mm=(.5, 2.5)):
    """colour (H, W, 3); excluded: bool, pixels the bake must not use; lips: uint8, upper and lower lip (pipeline.lip_mask); openings:
    uint8 (pipeline.face_openings); px_mm: size of a pixel on the face.

    Every pixel of an opening takes the value of the nearest lid pixel (eyes) or lip pixel (mouth), at most reach_mm away, softened over
    smooth_mm. Between local_mm from that pixel it changes to what is typical there: the mean of the lid's edge around it, the median of the
    upper or lower lip (the inner edge of a lip can be stained). rim_mm around an opening is replaced too: there the photo mixes both
    sides. Skin and lips that were left out only because they are close to the open mouth are used again. Without usable lips the mouth
    stays as it is.
    Returns (colour, excluded, lips, covered): covered marks the replaced pixels, which show no relief of their own."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    from .pipeline import EYE_OPENING, MOUTH_OPENING, MOUTH_RIM
    colour = np.array(colour, np.float32); excluded = np.array(excluded, bool); lips = np.array(lips, np.uint8); covered = np.zeros(lips.shape, bool)
    near_mouth = openings == MOUTH_RIM; usable = ~excluded | near_mouth
    for name, value, side in (('eyes', EYE_OPENING, lips == 0), ('mouth', MOUTH_OPENING, lips > 0)):
        hole = openings == value
        if not hole.any():
            continue
        r = int(np.ceil((reach_mm+8.)/px_mm))+2; ys, xs = np.nonzero(hole); h, w = hole.shape                        # only the surroundings: this is slow on a whole photo
        box = slice(max(ys.min()-r, 0), min(ys.max()+r+1, h)), slice(max(xs.min()-r, 0), min(xs.max()+r+1, w))
        hole = distance_transform_edt(~hole[box]) <= rim_mm/px_mm; source = usable[box] & side[box] & ~hole
        if source.sum()*px_mm**2 < 5.:                                                                                 # mm2
            continue
        away, (iy, ix) = distance_transform_edt(~source, return_indices=True); away = away*px_mm; fill = hole & (away <= reach_mm)
        if name == 'mouth':
            colour[box] = unstained(colour[box], lips[box], openings[box] == value, px_mm)
        part, lip = colour[box], lips[box]; extended = np.where(fill[..., None], part[iy, ix], part); weight = (fill | source).astype(np.float32)
        def mean(mm):
            s = (0, 0), max(mm/px_mm, .5)
            return cv2.GaussianBlur(extended*weight[..., None], *s)/np.maximum(cv2.GaussianBlur(weight, *s), 1e-6)[..., None]
        near = mean(smooth_mm)
        if name == 'eyes':
            typical = mean(local_mm[1])
        else:
            typical = near.copy(); nearest = lip[iy, ix]
            for k in np.unique(lip[source]):
                typical[nearest == k] = np.median(part[source & (lip == k)], 0)
            lip[fill] = nearest[fill]; excluded &= ~near_mouth
        t = np.clip((away-local_mm[0])/(local_mm[1]-local_mm[0]), 0, 1)[..., None]; t = t*t*(3-2*t)
        part[fill] = (near*(1-t)+typical*t)[fill]
        excluded[box][fill] = False; covered[box] |= fill
    return colour, excluded, lips, covered
