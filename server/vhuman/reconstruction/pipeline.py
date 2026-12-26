"""Offline worker. Publish candidates only after all requested outputs succeed."""
import argparse
import json
import os
import shutil
import time
import uuid
from dataclasses import replace
from pathlib import Path
import numpy as np
from PIL import Image
from ..rig import face_models
from ..rig.common import load_subject, vertex_normals
from . import fitting, materials, observations
from .reference import Camera, pixal_camera

from . import FILES


def _normal_prior_for(skin_prior):
    """normal_prior_v1.npz next to the skin prior (metahuman.normal_prior_fit), or None."""
    if not skin_prior:
        return None
    path = Path(str(getattr(skin_prior, 'path', skin_prior))).with_name('normal_prior_v1.npz')
    return str(path) if path.is_file() else None


def subject_override(subject, run):
    """Use candidate skin/geometry with accepted analytic eyes, never old soft weights."""
    from ..eye.geometry import compute_tangents
    run = Path(run)
    with np.load(run/'geometry.npz',allow_pickle=False) as z:
        p, t, uv = z['neutral'],z['triangles'],z['triangle_uvs']
    p = p[t].reshape(-1,3)
    t = np.arange(len(p)).reshape(-1,3)
    uv = uv.reshape(-1,2)
    n = vertex_normals(p,t)
    # Smooth normals across UV seams using original welded normals.
    with np.load(run/'geometry.npz',allow_pickle=False) as z:
        n = vertex_normals(z['neutral'],z['triangles'])[z['triangles']].reshape(-1,3)
    tan = compute_tangents(p,n,uv,t)
    return replace(subject,folder=run,positions=p,normals=n,triangles=t,uvs=uv,tangents=tan)


def direct_seed(image, out, model, *, threads=4):
    """GNM surface + existing analytic eye/lid fitting; no generated mesh required."""
    from ..eye.glb import GLBBuilder
    from ..head.camera import PixalCamera
    from ..head.fit import fit_head
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    src = face_models.load(model)
    obs = observations.observe(image,threads=threads)
    view = obs['views'][0]
    er, el = [np.array(view['anchors'][n]['xy']) for n in ('eye_right','eye_left')]
    cam = PixalCamera.from_portrait(image,np.deg2rad(20))
    # Model H frame nominal eye centres at +/-32 mm. Assumed 64 mm IPD.
    pixel_ipd = np.linalg.norm(el-er)
    units = pixel_ipd*cam.distance/(cam.focal/cam.scale*.064)
    center = (er+el)/2
    depth = cam.distance
    origin = np.array([-(center[0]*cam.scale-cam.left-cam.side/2)*depth/cam.focal,
                       -(center[1]*cam.scale-cam.top-cam.side/2)*depth/cam.focal,0.])
    model_scale = .064 / np.linalg.norm(src.eye_centers[1]-src.eye_centers[0])
    p = (src.vertices-src.eye_centers.mean(0))*model_scale*np.array([-1,1,-1])*units+origin
    uv = src.triangle_uvs.reshape(-1,2)
    vertices = p[src.triangles].reshape(-1,3)
    tri = np.arange(len(vertices)).reshape(-1,3)
    n = vertex_normals(p,src.triangles)[src.triangles].reshape(-1,3)
    b = GLBBuilder('vhuman direct portrait seed')
    im = np.asarray(Image.open(image).convert('RGB'))
    tex = b.texture(im,'portrait')
    mat = b.material(dict(name='skin',pbrMetallicRoughness=dict(baseColorTexture=dict(index=tex),metallicFactor=0,roughnessFactor=.55)))
    # Seed UV is source atlas; final image-guided atlas is independently baked.
    attrs = dict(POSITION=b.accessor(vertices),NORMAL=b.accessor(n),TEXCOORD_0=b.accessor(uv))
    b.doc['meshes'].append(dict(name='head',primitives=[dict(attributes=attrs,indices=b.accessor(tri,indices=True),material=mat)]))
    b.node('head',mesh=0)
    b.write(out/'head.glb')
    Image.open(image).convert('RGB').save(out/'portrait.png')
    from .provenance import portrait_record
    (out/'portrait_provenance.json').write_text(json.dumps(portrait_record(image),indent=2))
    from ..head.fit import EyePose
    from ..eye import optics
    centers = (src.eye_centers-src.eye_centers.mean(0))*model_scale*np.array([-1,1,-1])*units+origin
    poses = []
    for side,center in zip(('right','left'),centers):
        gaze = cam.origin-center;gaze /= np.linalg.norm(gaze)
        x = np.cross([0,1,0],gaze);x /= np.linalg.norm(x)
        y = np.cross(gaze,x)
        poses.append(EyePose(side,center+gaze*optics.ANATOMICAL.apex_z*units,center,
                             np.column_stack((x,y,gaze)),units))
    from ..head.landmarks import tracked_eyes
    fit_head(out/'portrait.png',out/'head.glb',out,res=512,anatomical_poses=poses,
             eye_observations=tracked_eyes(out/'portrait.png'))
    return obs


SKIN_PRIOR_BG_GUARD_PX = 3   # parser background/clothes/hair removal plus this guard band, with a texture prior


MASK_FOREIGN_LABELS = (15, 16, 17, 18)   # necklace, clothes, hair, hat (face_parsing.LABELS)
LIP_LABELS = (12, 13)   # upper and lower lip: the bake's colour gate has its own rule for them (materials.gate_skin protect)
LIP_LINE_IPD = .03       # search range for the dark line between closed lips, around the parser's border (1.9 mm)
MASK_PROTECTED_LABELS = (2, 3, 4, 5, 10, 11, 12, 13)   # brows, eyes, nose, mouth, lips: never guarded or colour-tested
MASK_GUARD_IPD = .06    # hard guard around hair/clothing, x IPD (~9 px at IPD 150)
MASK_BAND_IPD = .16     # colour test band around hair/clothing, x IPD (~24 px)
MASK_REF_SIGMA_IPD = .2 # local skin reference: normalised Gaussian over skin beyond the band
MASK_DARK_L = 9.        # band pixel rejected when CIELAB L* is this far below the local skin reference
MASK_CHROMA = 11.       # ... or its a*b* differs from the local reference by more than this
MOUTH_GUARD_IPD = .06   # open-mouth guard: photo pixels within this of the parser's mouth cavity (11), x IPD; VHUMAN_MOUTH_GUARD
EDGE_FOREIGN_IPD = .35  # materials.gate_edge only gates rims projecting within this of hair/hat/clothes/necklace, x IPD


def _view_ipd(view, labels, confidence):
    """Inter-pupil distance in source px from the view's eye anchors, else from the parser skin area."""
    a = view.get('anchors') or {}
    if 'eye_right' in a and 'eye_left' in a:
        return float(np.linalg.norm(np.subtract(a['eye_right']['xy'], a['eye_left']['xy'])))
    return .45*float(np.sqrt((np.isin(labels, [1, 10]) & (confidence >= .5)).sum()))


def foreign_boundary_mask(rgb, labels, confidence, ipd, *, guard_ipd=MASK_GUARD_IPD, band_ipd=MASK_BAND_IPD,
                          ref_sigma_ipd=MASK_REF_SIGMA_IPD, dark_l=MASK_DARK_L, chroma=MASK_CHROMA, strands=True):
    """Hair/clothing bleed exclusion in image space (2026-12-20 in-the-wild test, mh-texsource.md).

    The parser's hair/clothing edge sits on the outermost dark strands, so skin within ~.1 IPD of it is still
    shaded by fine hair and the hair's own shadow (median 10-35 % darker than the face on salda/filippetti),
    and necklace/hoodie/scarf colours spill a few px past their label. Distance-based, scaled by the IPD:
    1. hard guard: everything within guard_ipd of a foreign label (necklace, clothes, hair, hat);
    2. colour band: pixels within band_ipd are kept only when they match the local skin reference
       (normalised Gaussian of skin/neck pixels beyond the band): L* not darker than dark_l and a*b* within
       chroma. Brows, eyes, nose, mouth and lips are never excluded here. Excluded texels get the prior;
    3. strands: loose hair strands on the skin near the hair label (hair_strand_mask; VHUMAN_MASK_STRANDS=0 off).
    Returns (bool mask, report)."""
    import cv2
    from scipy.ndimage import distance_transform_edt, gaussian_filter, binary_opening, binary_dilation
    labels, confidence = np.asarray(labels), np.asarray(confidence)
    foreign = np.isin(labels, MASK_FOREIGN_LABELS) & (confidence >= .5)
    protected = np.isin(labels, MASK_PROTECTED_LABELS) & (confidence >= .5)
    if not foreign.any() or ipd < 8:
        return np.zeros(labels.shape, bool), dict(status='skipped', ipd_px=float(ipd))
    dist = distance_transform_edt(~foreign)
    guard, band = guard_ipd*ipd, band_ipd*ipd
    hard = (dist <= guard) & ~foreign
    lab = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100/255; lab[..., 1:] -= 128
    skin = np.isin(labels, [1, 14]) & (confidence >= .5) & (dist > band)
    # local reference at quarter resolution (smooth by construction)
    s = 4
    w = cv2.resize(skin.astype(np.float32), None, fx=1/s, fy=1/s, interpolation=cv2.INTER_AREA)
    sig = max(ref_sigma_ipd*ipd/s, 1.)
    den = gaussian_filter(w, sig)
    ref = []
    for c in range(3):
        num = gaussian_filter(cv2.resize(lab[..., c]*skin, None, fx=1/s, fy=1/s, interpolation=cv2.INTER_AREA), sig)
        ref.append(cv2.resize(num/np.maximum(den, 1e-6), labels.shape[::-1], interpolation=cv2.INTER_LINEAR))
    ref = np.stack(ref, -1)
    known = cv2.resize(den, labels.shape[::-1], interpolation=cv2.INTER_LINEAR) > .02
    near = (dist > guard) & (dist <= band) & ~foreign & known
    dl = lab[..., 0]-ref[..., 0]
    dc = np.hypot(lab[..., 1]-ref[..., 1], lab[..., 2]-ref[..., 2])
    outlier = near & ((dl < -dark_l) | (dc > chroma))
    # single-pixel noise (pores, freckles) is not bleed; bleed is connected to the foreign edge
    outlier = binary_opening(outlier, iterations=1)
    outlier = binary_dilation(outlier, iterations=1) & near
    excluded = (hard | outlier) & ~protected
    strand_rep = None
    if strands and os.environ.get('VHUMAN_MASK_STRANDS', '1') != '0':
        smask, strand_rep = hair_strand_mask(rgb, labels, confidence, ipd)
        excluded |= smask
    return excluded, dict(strands=strand_rep, status='applied', ipd_px=round(float(ipd), 1), guard_px=round(guard, 1), band_px=round(band, 1),
                          guard_pixels=int((hard & ~protected).sum()), band_pixels=int(near.sum()),
                          colour_rejected=int((outlier & ~protected).sum()),
                          rule=f'foreign labels {list(MASK_FOREIGN_LABELS)} + {guard_ipd} IPD guard; within {band_ipd} IPD keep only '
                               f'L* >= ref-{dark_l:g} and |a*b* - ref| <= {chroma:g} (ref: skin beyond the band, sigma {ref_sigma_ipd} IPD)')


STRAND_NEAR_IPD = .3        # strand candidates only within this of the hair/hat label, x IPD
STRAND_SIGMAS_IPD = (.006, .010, .016)   # Hessian scales, x IPD (~1-2.7 px at IPD 170)
STRAND_CONTRAST = .06       # scale-normalised valley depth in log luminance (~6 %), minus the step-edge gradient
STRAND_MIN_LEN_IPD = .06    # component length (sqrt(12 x major variance)), x IPD
STRAND_MIN_ELONG = 3.5      # major/minor axis ratio
STRAND_HAIR_T = .3          # colour position on the skin->hair Lab axis (0 skin, 1 hair)
STRAND_FLOW_AGREE = 0.      # cos(2 x angle) between strand and local hair flow (0 = within 45 deg)
STRAND_PROTECT_IPD = dict(features=.03, eyes=.12, mouth=.2, nose=.1)   # never-strand zones around parser features


def hair_strand_mask(rgb, labels, confidence, ipd, *, near_ipd=STRAND_NEAR_IPD, sigmas_ipd=STRAND_SIGMAS_IPD,
                     contrast=STRAND_CONTRAST, min_len_ipd=STRAND_MIN_LEN_IPD, min_elong=STRAND_MIN_ELONG,
                     hair_t=STRAND_HAIR_T, min_agree=STRAND_FLOW_AGREE, protect=STRAND_PROTECT_IPD,
                     flow_ipd=.06, attach_ipd=.06, min_coh=.25, lo_frac=.5, debug=False):
    """Loose hair strands on the skin that the parser's hair label misses (2026-12-21, mh-texsource.md).

    1. multi-scale dark-valley filter on log luminance: scale-normalised largest Hessian eigenvalue, minus blobs
       (both eigenvalues > 0) and minus the first-derivative magnitude (shadow terminators/hair outline are steps);
    2. candidates: valley > contrast, parser skin/neck, within near_ipd of hair/hat, colour at least hair_t of the
       way from the skin median to the hair median along the Lab skin->hair axis, outside protected zones
       (brows/eyes/nose/mouth/lips + per-feature margins: eyelid creases, crow's-feet roots, nasolabial/lip lines);
    3. connected components kept when long (>= min_len_ipd) and elongated (>= min_elong) and their direction agrees
       with the hair flow next to them (ridge-orientation tensor of the hair label, normalised convolution; crow's
       feet and forehead wrinkles run across it) -- where the flow is incoherent, only components touching the
       hair label within attach_ipd count;
    4. hysteresis along the strand through half-contrast ridge pixels, dilated by ~1.5 sigma of the strand.
    Returns (bool mask, report)."""
    import cv2
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cclabel, binary_dilation
    labels, conf = np.asarray(labels), np.asarray(confidence)
    hair = np.isin(labels, (17, 18)) & (conf >= .5)
    prot = np.isin(labels, MASK_PROTECTED_LABELS) & (conf >= .5)
    skin = np.isin(labels, [1, 14]) & (conf >= .5)
    onto = np.isin(labels, (1, 7, 8, 14)) & (conf >= .5)   # strands also cross the ears
    H, W = labels.shape
    if hair.sum() < 100 or ipd < 8:
        e = np.zeros((H, W), bool)
        return (e, dict(status='skipped'), dict(resp=e*0., cand=e, protz=e)) if debug else (e, dict(status='skipped'))
    dist = distance_transform_edt(~hair)
    lab = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32); lab[..., 0] *= 100/255; lab[..., 1:] -= 128
    L = np.log(((np.asarray(rgb, np.float32)/255)**2.2) @ np.array([.2126, .7152, .0722], np.float32) + .01)
    resp = np.zeros((H, W), np.float32); ori = np.zeros((H, W), np.float32); sig = np.zeros((H, W), np.float32)
    for sr in sigmas_ipd:
        s = max(sr*ipd, .8)
        Lxx = gaussian_filter(L, s, order=(0, 2)); Lyy = gaussian_filter(L, s, order=(2, 0)); Lxy = gaussian_filter(L, s, order=(1, 1))
        tr = (Lxx+Lyy)/2; dd = np.sqrt(((Lxx-Lyy)/2)**2+Lxy**2); l1, l2 = tr+dd, tr-dd
        r = s*s*np.where(l1 > 0, l1-np.maximum(l2, 0)-.5*np.abs(np.minimum(l2, 0)), 0)
        r = np.maximum(r - s*np.hypot(gaussian_filter(L, s, order=(0, 1)), gaussian_filter(L, s, order=(1, 0))), 0)
        better = r > resp
        resp = np.where(better, r, resp); sig = np.where(better, s, sig)
        ori = np.where(better, .5*np.arctan2(2*Lxy, Lxx-Lyy), ori)
    band = skin & (dist > .16*ipd) & (dist < .6*ipd)
    sref = np.median(lab[band if band.sum() > 200 else skin], 0) if skin.any() else lab.reshape(-1, 3).mean(0)
    core = hair & (distance_transform_edt(hair) > 3)
    hmean = np.median(lab[core if core.sum() > 500 else hair], 0)
    v = hmean-sref
    t = gaussian_filter(((lab-sref) @ v)/max(float(v @ v), 1e-6), max(.004*ipd, .7))
    sf = max(flow_ipd*ipd, 2.)
    hw = hair*resp; den = gaussian_filter(hw, sf)+1e-9
    fx = gaussian_filter(hw*np.cos(2*ori), sf)/den; fy = gaussian_filter(hw*np.sin(2*ori), sf)/den
    coh = np.hypot(fx, fy); fx, fy = fx/np.maximum(coh, 1e-9), fy/np.maximum(coh, 1e-9)
    protz = binary_dilation(prot, iterations=max(int(round(protect['features']*ipd)), 1))
    for ids, key in (((4, 5), 'eyes'), ((11, 12, 13), 'mouth'), ((10,), 'nose')):
        f = np.isin(labels, ids) & (conf >= .5)
        if f.any():
            protz |= distance_transform_edt(~f) <= protect[key]*ipd
    cand_lo = (resp > contrast*lo_frac) & onto & ~hair & (dist <= near_ipd*ipd) & (t > hair_t) & ~protz
    cand = cand_lo & (resp > contrast) & skin   # seeds on skin; ears only extend a strand (helix folds)
    cc, n = cclabel(cand, structure=np.ones((3, 3)))
    strands = np.zeros((H, W), bool); nlong = 0; keep = np.zeros(1, bool)
    if n:
        ys, xs = np.nonzero(cc); ids = cc[ys, xs]
        cnt = np.maximum(np.bincount(ids, minlength=n+1).astype(float), 1)
        mx = np.bincount(ids, xs, n+1)/cnt; my = np.bincount(ids, ys, n+1)/cnt
        dx, dy = xs-mx[ids], ys-my[ids]
        sxx = np.bincount(ids, dx*dx, n+1)/cnt; syy = np.bincount(ids, dy*dy, n+1)/cnt; sxy = np.bincount(ids, dx*dy, n+1)/cnt
        tr = (sxx+syy)/2; dd = np.sqrt(((sxx-syy)/2)**2+sxy**2); e1 = tr+dd; e2 = np.maximum(tr-dd, .08)
        long_ = (np.sqrt(12*e1) >= min_len_ipd*ipd) & (np.sqrt(e1/e2) >= min_elong)
        agree = np.bincount(ids, np.cos(2*ori[ys, xs])*fx[ys, xs]+np.sin(2*ori[ys, xs])*fy[ys, xs], n+1)/cnt
        chh = np.bincount(ids, coh[ys, xs], n+1)/cnt
        dmin = np.full(n+1, np.inf); np.minimum.at(dmin, ids, dist[ys, xs])
        attached = dmin <= attach_ipd*ipd
        keep = long_ & np.where(chh >= min_coh, agree >= min_agree, attached); keep[0] = False
        nlong = int(long_[1:].sum()); strands = keep[cc]
        if strands.any():
            lc, _ = cclabel(cand_lo | strands, structure=np.ones((3, 3)))
            strands = np.isin(lc, np.unique(lc[strands]))
    w = max(int(np.ceil(np.percentile(sig[strands], 75)*1.5)), 1) if strands.any() else 1
    mask = binary_dilation(strands, iterations=w) & ~hair & ~prot
    rep = dict(status='applied', candidates=int(n), long=nlong, strands=int(keep.sum()), pixels=int(mask.sum()), dilate_px=w)
    return (mask, rep, dict(resp=resp, cand=cand, protz=protz)) if debug else (mask, rep)


def foreign_proximity_mask(labels, confidence, ipd, radius_ipd=EDGE_FOREIGN_IPD):
    """Pixels within radius_ipd x IPD of a foreign label (necklace, clothes, hair, hat; incl. the label itself). Saved per
    view as foreign_mask_path; the bake samples it so materials.gate_edge only gates observed-region rims that border
    hair/clothing (grazing rims of bald heads and the bare neck cut keep their photographed skin)."""
    from scipy.ndimage import distance_transform_edt
    foreign = np.isin(np.asarray(labels), MASK_FOREIGN_LABELS) & (np.asarray(confidence) >= .5)
    if not foreign.any():
        return foreign
    return distance_transform_edt(~foreign) <= radius_ipd*max(float(ipd), 8.)


def open_mouth_guard(labels, confidence, ipd, radius_ipd=MOUTH_GUARD_IPD):
    """Pixels within radius_ipd x IPD of the parser's mouth cavity (label 11: teeth, tongue, dark cavity), lips and
    corners included. An open smile is fitted with a reduced expression (fold-safe GMR scale), so the mesh's lip and
    commissure texels land on the photo's inner lip edge and mouth corners; occlusion.mouth_mask only removes the
    cavity plus 1 px. Closed mouths (no label 11) are untouched. 2026-12-21, mh-texsource.md "Open-smile mouth guard"."""
    from scipy.ndimage import distance_transform_edt
    cavity = (np.asarray(labels) == 11) & (np.asarray(confidence) > .5)
    if not cavity.any() or radius_ipd <= 0 or ipd <= 0:
        return np.zeros(cavity.shape, bool)
    return distance_transform_edt(~cavity) <= radius_ipd*ipd


def lip_mask(labels, confidence, rgb=None, ipd=None):
    """uint8 mask of the lips: materials.LIP_UPPER / LIP_LOWER, 0 elsewhere. With rgb and ipd (pixels between the pupils) the border
    between closed lips moves to the dark line in the photo; the parser puts it up to 1.4 mm too high (2026-12-23)."""
    from scipy.ndimage import gaussian_filter, median_filter
    from .materials import LIP_LOWER, LIP_UPPER
    sure = confidence >= .5
    upper, lower = (sure & (labels == k) for k in LIP_LABELS)
    mask = np.where(upper, LIP_UPPER, np.where(lower, LIP_LOWER, 0)).astype(np.uint8)
    cols = np.flatnonzero(upper.any(0) & lower.any(0))
    if rgb is None or not ipd or len(cols) < 8:
        return mask
    h = len(mask); rows = np.arange(h)
    end = h-1-upper[::-1, cols].argmax(0); start = lower[:, cols].argmax(0)        # last upper row, first lower row
    closed = np.abs(start-end-1) <= 2                                             # an open mouth keeps the parser's borders
    if closed.sum() < 8:
        return mask
    cols, start = cols[closed], start[closed]
    dark = gaussian_filter(np.asarray(rgb, np.float32)@np.float32([.2126, .7152, .0722]), max(.004*ipd, .6))
    window = np.arange(-(r := max(int(round(LIP_LINE_IPD*ipd)), 2)), r+1)
    line = start+window[dark[np.clip(start+window[:, None], 0, h-1), cols].argmin(0)]
    line = median_filter(line, size=2*max(int(.03*ipd), 1)+1, mode='nearest')
    side = np.where(rows[:, None] < line, LIP_UPPER, LIP_LOWER)
    mask[:, cols] = np.where(mask[:, cols] > 0, side, 0)
    return mask


CLOTH, HAIR_BAND, EYE_OPENING, MOUTH_OPENING, MOUTH_RIM = 20, 40, 80, 160, 240     # values of face_openings


def face_openings(labels, confidence, rim=None, band=None):
    """uint8 mask of the photo's pixels between the lids (EYE_OPENING), between the lips (MOUTH_OPENING), and of the skin and lips that are
    left out of the bake only because they are close to an open mouth (rim: MOUTH_RIM) or to hair and clothes (band: HAIR_BAND). The last two
    are there because of the shade in such places, which an estimated skin colour does not have (learned_colour.attach, openings.cover).
    CLOTH: clothes and necklaces themselves (facial_hair.off_cloth)."""
    labels, sure = np.asarray(labels), np.asarray(confidence) >= .5
    out = np.where(np.isin(labels, [15, 16]) & sure, CLOTH, 0).astype(np.uint8)
    if band is not None:
        out[band] = HAIR_BAND
    if rim is not None:
        out[rim] = MOUTH_RIM
    out[np.isin(labels, [4, 5]) & sure] = EYE_OPENING; out[(labels == 11) & sure] = MOUTH_OPENING
    return out


def background_exclusions(views, out, guard=SKIN_PRIOR_BG_GUARD_PX, foreign_boundary=True):
    """Remove the photo background (face parser) from the skin bake so backdrop pixels at the head's
    outline are refilled by the texture prior instead of baked in as grey or white patches.
    foreign_boundary: also drop the hair/clothing bleed band (foreign_boundary_mask); VHUMAN_MASK_BOUNDARY=0 off."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    from ..face_parsing import FaceParser, parse_face
    from .occlusion import skin_bake_mask
    foreign_boundary = foreign_boundary and os.environ.get('VHUMAN_MASK_BOUNDARY', '1') != '0'
    result = []
    with FaceParser() as parser:
        for i, view in enumerate(views):
            rgb = np.asarray(Image.open(view['image_path']).convert('RGB'))
            labels, confidence = parse_face(parser, rgb, view.get('anchors'))
            excluded = skin_bake_mask(labels, confidence)
            excluded |= binary_dilation(np.isin(labels, [0, 16, 17, 18]) & (confidence >= .5), iterations=guard)
            if view.get('exclusion_mask_path'):
                excluded |= np.asarray(Image.open(view['exclusion_mask_path']).convert('L')) > 0
            report = band = None
            if foreign_boundary:
                extra, report = foreign_boundary_mask(rgb, labels, confidence, _view_ipd(view, labels, confidence))
                band = extra & ~excluded; excluded |= extra
            mouth_guard = float(os.environ.get('VHUMAN_MOUTH_GUARD', MOUTH_GUARD_IPD)); rim = np.zeros(labels.shape, bool)
            if mouth_guard > 0:
                rim = open_mouth_guard(labels, confidence, _view_ipd(view, labels, confidence), mouth_guard) & ~excluded; excluded |= rim
            opath = Path(out)/f'openings_{i}.png'
            Image.fromarray(face_openings(labels, confidence, rim, band)).save(opath)
            path = Path(out)/f'background_exclusion_{i}.png'
            Image.fromarray(excluded.astype(np.uint8)*255).save(path)
            fpath = Path(out)/f'foreign_near_{i}.png'
            Image.fromarray(foreign_proximity_mask(labels, confidence, _view_ipd(view, labels, confidence)).astype(np.uint8)*255).save(fpath)
            lpath = Path(out)/f'lips_{i}.png'
            Image.fromarray(lip_mask(labels, confidence, rgb, _view_ipd(view, labels, confidence))).save(lpath)
            result.append(dict(view, exclusion_mask_path=str(path), foreign_mask_path=str(fpath), lip_mask_path=str(lpath), openings_mask_path=str(opath),
                               **({'foreign_boundary': report} if report else {})))
    return result


SKIN_PRIOR_MIN_FACING = .25   # 2026-12-18: ±90° LPIPS .174 -> .143 on 5 held-out subjects (mh-texsource.md)


def run(folder, *, observation_file=None, profile='full', face_model='gnm_v3',
        res=512, iterations=400, build_rig=False, rig_iters=80, depth_installation=None,
        gaussian_count=0, run_id=None, roughness=.55, f0=.028, detail_um=0., spatial_materials=False, auto_exclusions=False,
        occlusion_mode='manual', texture_res=None, input_provenance=None, fit_seed=None,
        fixed_pose_views=(), protect_front=False, front_gate=None, threads=16, texture_images=None, head_init='surface', uika_image=None, skin_prior=None, flat_guide=None,
        full_image=None, skin_tone=None, skin_estimator=None):
    """texture_images: optional {requested_yaw_deg(str): image path} of delit copies used ONLY for texture baking;
    landmarks, cameras and geometry keep the original photographs (stage 2a of the quality study).
    flat_guide: lift cast shadows in the front bake view with a torch-free Qwen-Image-Edit-2511 shadow-free relight
    (reconstruction/flat_guide.py); default on with skin_prior, off with VHUMAN_FLAT_GUIDE=0.
    full_image: optional crop of the front photo with the portrait's framing but more pixels (reconstruction/framing.py). Only
    the texture bake samples it, at most texture_res px wide; fitting, parsing and the relight stay at the portrait's size.
    skin_tone: overall atlas brightness, see reconstruction/skin_tone.py (None: soft limit when skin_prior is given).
    skin_estimator: weights of the trained skin-colour model (reconstruction/learned_colour.py); replaces the relight guide, the
    light fit and the shading rules of the bake. Needs skin_prior."""
    folder = Path(folder)
    if occlusion_mode not in ('auto','manual','strict_skin'):
        raise ValueError('occlusion mode must be auto, strict_skin or manual')
    if not 0<=detail_um<=30:raise ValueError('detail must be 0..30 micrometres')
    texture_res=texture_res or res
    if texture_res not in (256,512,1024,2048):raise ValueError('invalid texture resolution')
    run_id = run_id or uuid.uuid4().hex[:16]
    if not run_id.isalnum() or len(run_id)>32:
        raise ValueError('invalid reconstruction run id')
    final = folder/'reconstruction'/run_id
    staging = folder/'reconstruction'/f'.{run_id}.partial'
    if final.exists() or staging.exists():
        raise ValueError('reconstruction run already exists')
    staging.mkdir(parents=True)
    started = time.perf_counter()
    try:
        subject = load_subject(folder)
        src = face_models.load(face_model)
        initial,scale,rotation,coeff = fitting.initialize(src,subject)
        if observation_file:
            doc = observations.load(observation_file)
        else:
            doc = observations.observe(subject.portrait,pixal_camera(subject),dense=face_model=='gnm_v3',threads=threads)
            for v in doc['views']:
                v['image_path'] = v['image']
        cams = []
        for v in doc['views']:
            if input_provenance:
                v['synthetic'] = True
            if 'camera' not in v:
                if len(doc['views'])>1:
                    raise ValueError('additional views require calibrated H-frame cameras')
                v['camera'] = pixal_camera(subject).as_dict()
            cams.append(Camera.from_dict(v['camera']))
        head_prior = None
        if head_init in ('gmr', 'gmr-uika', 'uika-gnm'):
            from .gmr_predict import head_prior as gmr_prior
            view = doc['views'][0]
            head_prior = gmr_prior(view, Path(view['image_path']).resolve(), staging/'gmr')
        if head_init == 'uika-gnm':
            from .uika_gnm import head_prior as map_prior
            head_prior = map_prior(Path(view['image_path']).resolve(), staging/'gmr', staging/'uika_gnm', head_prior)
        elif head_init in ('uika', 'uika-flame', 'gmr-uika'):
            from .uika_prior import head_prior as uika_prior
            head_prior = uika_prior(Path(uika_image or doc['views'][0]['image_path']).resolve(), staging/'uika', head_init, head_prior)
            if head_init != 'gmr-uika':
                # No learned expression to keep: let the portrait fit choose it.
                head_prior['expression_anchor'] = 0.
        elif head_init not in ('surface', 'gmr'):
            raise ValueError('unknown head_init')
        parsing_reports = []
        if occlusion_mode in ('auto','strict_skin'):
            from ..face_parsing import FaceParser
            from .occlusion import parsing_masks
            parser = FaceParser(threads=threads)
            for i, view in enumerate(doc['views']):
                parsing_reports.append(parsing_masks(view, staging/f'parsing_{i}', parser, strict_skin=occlusion_mode=='strict_skin'))
        neutral, captured = initial.astype(np.float32),np.repeat(initial[None].astype(np.float32),len(doc['views']),axis=0)
        report = dict(status='geometry held at surface initialization')
        if profile in ('geometry','full'):
            neutral,captured,cams,report = fitting.fit_staged(src,initial,doc['views'],scale=scale,rotation=rotation,iterations=iterations,threads=threads,
                surface_prior=(subject.positions,subject.normals), seed=fit_seed, fixed_pose_views=fixed_pose_views, head_prior=head_prior)
        if front_gate:
            from .multiview import check_front
            report['front_consistency'] = check_front(captured[0], cams[0], doc['views'][0], front_gate)
        exclusions=[]
        if auto_exclusions:
            from .occlusion import bake_masks
            for i,(view,cam) in enumerate(zip(doc['views'],cams)):
                if view.get('exclusion_mask_path'):
                    exclusions.append(dict(status='existing exclusion mask retained'));continue
                path=staging/f'auto_exclusion_{i}.png'
                try:
                    exclusion=bake_masks(captured[i],src.triangles,view,cam,path)
                    view['exclusion_mask_path']=str(path)
                    view['exclusion_kind']='photo/model-derived heuristic; not independent annotation'
                except ValueError as exc:exclusion=dict(status='skipped',reason=str(exc))
                exclusions.append(exclusion)
        for i,v in enumerate(doc['views']):
            name = f'view_{i}.png'
            v['source_sha256'] = v['sha256']
            v['pixel_sha256'] = observations.pixel_sha256(v['image_path'])
            Image.open(v['image_path']).convert('RGBA').save(staging/name)
            v['image'],v['sha256'] = name,observations.sha256(staging/name)
            if v.get('exclusion_mask_path'):
                mask = f'exclusion_{i}.png'
                shutil.copyfile(v['exclusion_mask_path'],staging/mask)
                v['exclusion_mask'] = mask
                v['exclusion_mask_sha256'] = observations.sha256(staging/mask)
            if v.get('silhouette_mask_path'):
                mask = f'silhouette_{i}.png'
                Image.open(v['silhouette_mask_path']).convert('L').save(staging/mask)
                v['silhouette_mask'] = mask
                v['silhouette_mask_sha256'] = observations.sha256(staging/mask)
        texture_sources=[]
        if texture_images:
            for i,v in enumerate(doc['views']):
                key=str(int(round(v.get('requested_yaw_deg',0))))
                path=texture_images.get(key)
                if path:
                    v['texture_image_path']=str(Path(path).resolve());v['texture_source_sha256']=observations.sha256(path)
                    name=f'texture_{i}.png';Image.open(path).convert('RGBA').save(staging/name);v['texture_image']=name
                    texture_sources.append(dict(view=i,requested_yaw_deg=key,source=v['texture_image_path'],sha256=v['texture_source_sha256']))
        shutil.copyfile(subject.portrait,staging/'portrait.png')
        serial = {k:v for k,v in doc.items()}
        serial['views'] = [{k:v for k,v in view.items() if not k.endswith('_path')} for view in doc['views']]
        (staging/'observations.json').write_text(json.dumps(serial,indent=2))
        # Bake material in observed expression; neutral exported separately.
        depth_report = None
        if depth_installation:
            from . import depth
            from .reference import rasterize
            depth_report = depth.infer(subject.portrait,depth_installation,staging/'depth.npy')
            relative = np.load(staging/'depth.npy',allow_pickle=False)
            # Full resolution alignment is intentionally optional and bounded.
            if relative.size>4_000_000:
                raise ValueError('depth image exceeds 4M pixels')
            tid,_,metric = rasterize(captured[0],src.triangles,cams[0],(relative.shape[1],relative.shape[0]))
            confidence = (tid>=0).astype(float)
            try:
                aligned,gate = depth.align(relative,metric,confidence)
                depth_report['alignment'] = gate
                if profile in ('geometry','full'):
                    anchors = doc['views'][0].get('anchors', {})
                    protected = [(a['xy'], 12.) for name,a in anchors.items() if 'eye' in name or 'lip' in name or 'mouth' in name]
                    refined, correction = depth.refine(captured[0],src.triangles,cams[0],aligned,confidence,protected)
                    delta = refined-captured[0]
                    neutral += delta
                    captured += delta[None]
                    depth_report['correction'] = correction
                    depth_report['applied_to_geometry'] = correction.get('step',0)>0
                else:
                    depth_report['applied_to_geometry'] = False
            except ValueError as exc:
                depth_report.update(rejected=str(exc),applied_to_geometry=False)
            (staging/'depth.json').write_text(json.dumps(depth_report,indent=2))
        anatomy = {}
        ear_points = None
        if face_model == 'gnm_v3':
            from ..rig.gnm_model import GNMModel
            full = GNMModel()
            beta = np.zeros(full.identity_dim)
            fitted_beta = report.get('identity_coefficients',[])
            beta[:len(fitted_beta)] = fitted_beta
            expr = np.zeros((len(doc['views']),full.expression_dim))
            modes = report.get('expression_modes',[])
            for i, coefficients in enumerate(report.get('expression_coefficients',[])):
                expr[i,modes] = coefficients
            offset = initial[0]-scale*(src.vertices[0]@rotation.T)
            rest,joints = full.evaluate(beta)
            full_rest = scale*rest@rotation.T+offset
            native_rot = np.asarray(report.get('gnm_rotations',np.zeros((len(expr),4,3))))
            native_trans = np.asarray(report.get('gnm_translations',np.zeros((len(expr),3))))
            exterior = full.group('skin_exterior')
            # Residual geometry is canonical and follows the same LBS as fitting.
            full_rest[exterior] = neutral
            bind_residual=(full_rest-offset)@rotation/scale-rest
            full_capture = np.stack([scale*full.evaluate(beta,e,r,t,bind_residual=bind_residual)[0]@rotation.T+offset
                                     for e,r,t in zip(expr,native_rot,native_trans)])
            lid_shift=None
            if os.environ.get('VHUMAN_LID_FIT','0')=='1' and len(doc['views'])==1:       # before the bake, so that the lid skin of the texture belongs to the fitted lids
                from . import lid_fit, lid_line
                before=full_capture[0].copy()
                full_capture[0],report['lid_fit']=lid_fit.fit_head(before,full_rest,scale*joints@rotation.T+offset,full.data['triangles'],exterior,cams[0],
                                                                 np.asarray(Image.open(doc['views'][0]['image_path']).convert('RGB')),lid_line.weights_file(),lining=full.group('skin'))
                lid_shift=(full_capture[0]-before).astype(np.float32)
            captured=full_capture[:,exterior].astype(np.float32)
            component_names = full.data['mesh_component_names']
            component = np.full(len(full.data['triangles']),-1,np.int16)
            for i,name in enumerate(component_names):
                component[full.group(name)[full.data['triangles']].all(1)] = i
            if (component<0).any():
                raise ValueError('GNM anatomy triangles lack material component')
            ear_points = full_capture[0][full.group('ears')]
            anatomy = dict(full_neutral=full_rest.astype(np.float32),full_captured=full_capture.astype(np.float32),
                full_triangles=full.data['triangles'],full_triangle_uvs=full.data['triangle_uvs'],
                full_component_ids=component,component_names=component_names,
                gnm_alignment_offset=offset,gnm_bind_residual=bind_residual,gnm_identity=beta,gnm_expressions=expr,gnm_rotations=native_rot,gnm_translations=native_trans,gnm_joint_positions=scale*joints@rotation.T+offset)
            if lid_shift is not None:anatomy['lid_shift']=lid_shift
            report['complete_anatomy'] = dict(vertices=len(rest),identity_dim=full.identity_dim,
                expression_dim=full.expression_dim,unsupported_identity_modes='eye and tooth parameters remain neutral priors')
        np.savez_compressed(staging/'geometry.npz',neutral=neutral,captured=captured,
                            triangles=src.triangles,triangle_uvs=src.triangle_uvs,scale=scale,rotation=rotation,**anatomy)
        bake_views=[dict(v,image_path=v.get('texture_image_path',v['image_path'])) for v in doc['views']]
        if skin_prior:
            bake_views=background_exclusions(bake_views,staging)
        guide_report=learned_report=None
        learned=bool(skin_estimator and skin_prior)
        if flat_guide is None:
            flat_guide=bool(skin_prior) and os.environ.get('VHUMAN_FLAT_GUIDE','1')!='0'
        if flat_guide and not learned:
            from . import flat_guide as fg
            bake_views,guide_report=fg.guide_views(bake_views,staging)
        bake_cams,full_report=list(cams),None
        if full_image and texture_res>=1.1*Image.open(bake_views[0]['image_path']).size[0]:
            from .framing import enlarge_view
            bake_views=list(bake_views)
            bake_views[0],bake_cams[0]=enlarge_view(bake_views[0],cams[0],full_image,doc['views'][0]['image_path'],staging,0,max_side=texture_res)
            full_report=dict(bake_views[0]['full_resolution'],source_sha256=observations.sha256(full_image),use='texture sampling of the front view only')
        if learned:                                                       # after the enlargement: the model reads the photo at the size it is baked from
            from . import learned_colour
            bake_views,learned_report=learned_colour.learned_views(bake_views,staging,skin_estimator,px_mm=learned_colour.pixel_mm(bake_cams[0],captured[0]))
        material = materials.bake_portrait(captured,src.triangles,src.triangle_uvs,bake_views,bake_cams,staging,res=texture_res,roughness=roughness,f0=f0,spatial_materials=spatial_materials,
                                          protect_front=protect_front,skin_prior=skin_prior,
                                          # With a texture prior, grazing front-view texels (highlight and background bleed) are refilled.
                                          min_facing=SKIN_PRIOR_MIN_FACING if skin_prior else 0.,
                                          delight='learned' if learned_report else 'sh9' if skin_prior else 'sh1',
                                          ear_points=ear_points if skin_prior else None,
                                          # plan-tex.md step 2/5 (gated 2026-12-19): MetaHuman normal-prior detail on skin_normal,
                                          # region roughness/F0 (artist prior) modulated by the prior cavity
                                          normal_prior=_normal_prior_for(skin_prior),region_materials=bool(skin_prior),
                                          # 2026-12-19 (mh-texsource.md, shadow removal): whole-surface saturation gate and
                                          # prior-referenced cast-shadow lift; albedo LPIPS front/40/90 .063/.065/.056 -> .045/.047/.041
                                          skin_gate=bool(skin_prior),shadow_lift=bool(skin_prior),skin_tone=skin_tone)
        if guide_report:
            material['flat_guide']=guide_report
            sm=Path(staging)/'skin_material.json'   # bake_portrait wrote it before the guide report was attached
            if sm.is_file():
                doc_sm=json.loads(sm.read_text());doc_sm['flat_guide']=guide_report;sm.write_text(json.dumps(doc_sm,indent=2))
        if learned_report:
            material['skin_estimator']=learned_report
        if full_report:
            material['full_resolution']=full_report
        if texture_sources:
            material['texture_sources']=dict(status='delit copies used for texture baking only; geometry/landmarks from originals',views=texture_sources)
        if detail_um:
            from .detail import atlas
            normal,detail=atlas(neutral,src.triangles,src.triangle_uvs,res,detail_um)
            Image.fromarray(normal).save(staging/'skin_normal.png')
            material['authored_detail']=detail
            (staging/'skin_material.json').write_text(json.dumps(material,indent=2))
        if gaussian_count:
            from . import gaussian
            # Observed skin only; analytic eyes and mouth are never attachment sources.
            binding = gaussian.bind(neutral,src.triangles,count=gaussian_count)
            binding['triangles'] = src.triangles
            binding['normal_offset'][:] = .0003
            gaussian.fit_radiance(binding,captured,src.triangles,doc['views'],cams)
            gaussian.save(binding,staging/'gaussians.json')
        report['fitted_cameras'] = [cam.as_dict() for cam in cams]
        manifest = dict(format='vhuman.reconstruction.v1',id=run_id,profile=profile,face_model=face_model,
                        source=src.provenance,source_loaded_sha256=face_models.fingerprint(src),source_head_sha256=observations.sha256(folder/'head_eyes.glb'),
                        portrait_sha256=observations.sha256(subject.portrait),
                        topology_sha256=fitting.topology_hash(src.triangles),geometry_sha256=observations.sha256(staging/'geometry.npz'),geometry=report,material=material,
                        depth=depth_report,gaussians=gaussian_count,
                        input_provenance=input_provenance,
                        auto_exclusions=exclusions,
                        parsing=parsing_reports,
                        deformation='rest geometry changed: prior compact soft deformer invalid; rebuild required',
                        config=dict(res=res,texture_res=texture_res,occlusion_mode=occlusion_mode,iterations=iterations,roughness=roughness,f0=f0,detail_um=detail_um,spatial_materials=spatial_materials,auto_exclusions=auto_exclusions),seconds=round(time.perf_counter()-started,2))
        (staging/'manifest.json').write_text(json.dumps(manifest,indent=2))
        if build_rig:
            from ..rig.build import assemble
            assemble(folder,staging/'rig',res=max(1024,res),iters=rig_iters,face_model=face_model,
                     reconstruction=staging,deformer_samples=0,preview=True)
        final.parent.mkdir(parents=True,exist_ok=True)
        staging.replace(final)
        return manifest
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder')
    ap.add_argument('--observations')
    ap.add_argument('--profile',choices=['geometry','material','full'],default='full')
    ap.add_argument('--face-model',choices=['gnm_v3','ict_facekit_light'],default='gnm_v3')
    ap.add_argument('--res',type=int,default=512)
    ap.add_argument('--texture-res',type=int,choices=(256,512,1024,2048))
    ap.add_argument('--iterations',type=int,default=400)
    ap.add_argument('--threads',type=int,default=16)
    ap.add_argument('--rig',action='store_true')
    ap.add_argument('--run-id')
    ap.add_argument('--portrait')
    ap.add_argument('--generated-input', type=Path, help='server-created, reviewed synthetic input bundle')
    ap.add_argument('--depth-installation')
    ap.add_argument('--gaussians',type=int,default=0)
    ap.add_argument('--roughness',type=float,default=.55)
    ap.add_argument('--f0',type=float,default=.028)
    ap.add_argument('--detail-um',type=float,default=0.,help='optional authored normal detail, 0..30 micrometres')
    ap.add_argument('--spatial-materials',action='store_true',help='regional reflectance fitting only with calibrated multi-light observations')
    ap.add_argument('--auto-exclusions',action='store_true',help='optional photo/model-derived occlusion heuristic for texture baking')
    ap.add_argument('--occlusion-mode',choices=['auto','manual','strict_skin'],default='auto')
    ap.add_argument('--texture-images',type=Path,help='json {requested_yaw_deg: delit image} used only for texture baking')
    a = ap.parse_args()
    if a.portrait:
        direct_seed(Path(a.portrait),Path(a.folder),a.face_model,threads=a.threads)
    options = dict(observation_file=a.observations,profile=a.profile,face_model=a.face_model,
                 res=a.res,texture_res=a.texture_res,iterations=a.iterations,threads=a.threads,build_rig=a.rig,depth_installation=a.depth_installation,
                 gaussian_count=a.gaussians,run_id=a.run_id,roughness=a.roughness,f0=a.f0,detail_um=a.detail_um,spatial_materials=a.spatial_materials,auto_exclusions=a.auto_exclusions,occlusion_mode=a.occlusion_mode,
                 texture_images=json.loads(a.texture_images.read_text()) if a.texture_images else None)
    if a.generated_input:
        from .multiview import run_generated
        result = run_generated(Path(a.folder), a.generated_input, **options)
    else:
        result = run(a.folder, **options)
    print(json.dumps(result))

if __name__=='__main__':
    main()
