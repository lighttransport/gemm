"""Register a reconstruction into a calibrated fixture frame and score ears on held-out cameras.

Registration uses only photos: MediaPipe landmarks triangulated across near-frontal calibrated views, matched to the
same landmarks attached to the reconstructed GNM surface (dense_landmarks.attachments). Tracked geometry is not used.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..reconstruction.reference import Camera


def _P(cam):
    """3x4 OpenCV-style projection matrix of a vhuman Camera (y down, z forward)."""
    fy = cam.focal if cam.focal_y is None else cam.focal_y
    k = np.array([[cam.focal, cam.skew, cam.cx], [0, fy, cam.cy], [0, 0, 1.]])
    flip = np.diag([1., -1., -1.])
    r = flip@cam.rotation
    return k@np.hstack([r, -(r@cam.origin)[:, None]])


def triangulate(cams, xys):
    """DLT per point. cams: list of Camera, xys: (V,N,2) pixels, NaN = missing."""
    Ps = [_P(c) for c in cams]
    out = np.full((xys.shape[1], 3), np.nan)
    for i in range(xys.shape[1]):
        rows = []
        for P, xy in zip(Ps, xys[:, i]):
            if np.isfinite(xy).all():
                rows += [xy[0]*P[2]-P[0], xy[1]*P[2]-P[1]]
        if len(rows) >= 4:
            out[i] = (v := np.linalg.svd(np.array(rows))[2][-1])[:3]/v[3]
    return out


def detect(images):
    from ..native_landmarks import FaceLandmarker
    from ..face_assets import asset_path
    res = []
    with FaceLandmarker(asset_path('mediapipe')) as tracker:
        for path in images:
            rgb = np.asarray(Image.open(path).convert('RGB'))
            h, w = rgb.shape[:2]
            if h*w > 4_000_000:
                raise ValueError('image too large for landmarker')
            found = tracker.detect(rgb, blendshapes=False)
            res.append(found[0]['landmarks'][:, :2]*[w, h] if len(found) == 1 else np.full((478, 2), np.nan))
    return np.array(res)


def fixture_landmarks(fixture, max_yaw=32.):
    views = [v for v in fixture['views'] if abs(v['yaw']) <= max_yaw and v['role'] != 'holdout']
    cams = [Camera.from_dict(v['camera']) for v in views]
    xys = detect([v['image'] for v in views])
    pts = triangulate(cams, xys)
    err = []
    for c, xy in zip(cams, xys):
        p, _ = c.project(pts)
        err.append(np.linalg.norm(p-xy, axis=1))
    return pts, np.nanmedian(np.array(err), 0), len(views)


def recon_landmarks(geometry):
    from ..reconstruction.dense_landmarks import attachments
    z = np.load(geometry)
    ids, w, conf = attachments()
    surf = z['captured'][0].astype(float)
    return (surf[ids]*w[:, :, None]).sum(1), conf


def register(fixture, geometry, *, reproj_px=12.):
    from ..metahuman.register import umeyama
    target, reproj, nviews = fixture_landmarks(fixture, fixture.get('landmark_max_yaw', 32.))
    target, reproj = target[:468], reproj[:468]  # drop iris points (no GNM attachment)
    source, conf = recon_landmarks(geometry)
    ok = np.isfinite(target).all(1) & (reproj < reproj_px) & (conf > .5)
    for _ in range(3):  # trimmed similarity
        s, r, t = umeyama(source[ok], target[ok])
        res = np.linalg.norm(s*source@r.T+t-target, axis=1)
        keep = ok & (res < max(np.median(res[ok])*3, .003))
        if keep.sum() == ok.sum():
            break
        ok = keep
    return dict(scale=float(s), rotation=r.tolist(), translation=t.tolist(), inliers=int(ok.sum()),
                views=nviews, residual_mm=dict(median=float(np.median(res[ok])*1e3), p90=float(np.percentile(res[ok], 90)*1e3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixture', type=Path, required=True)
    ap.add_argument('--geometry', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    rep = register(json.loads(a.fixture.read_text()), a.geometry)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------- held-out ear scoring
def transform(points, reg):
    return reg['scale']*np.asarray(points, float)@np.asarray(reg['rotation']).T+np.asarray(reg['translation'])


def raster(cam, points, triangles, shape):
    """Triangle-id buffer (-1 = empty), painter's algorithm far-to-near. CPU, no external renderer."""
    import cv2
    xy, z = cam.project(points)
    tri = np.asarray(triangles)
    depth = z[tri].mean(1)
    keep = (z[tri] > 1e-3).all(1)
    order = np.flatnonzero(keep)[np.argsort(-depth[keep])]
    ids = np.full(shape, -1, np.int32)
    pix = np.round(xy[tri]*4).astype(np.int32)  # 2 fractional bits
    for i in order:
        cv2.fillConvexPoly(ids, pix[i], int(i), lineType=cv2.LINE_8, shift=2)
    return ids


class EarMasks:
    """Photo ear candidates: SAM 3 instance masks from sam3_ears.py when present, else face-parser components."""

    def __init__(self, parser, sam_dir=None, min_score=.3):
        self.parser, self.sam_dir, self.min_score = parser, Path(sam_dir) if sam_dir else None, min_score

    def candidates(self, view, rgb):
        import scipy.ndimage as nd
        if self.sam_dir is not None and (f := self.sam_dir/f"{view['camera_id']}.npz").exists():
            z = np.load(f)
            h, w = z['shape'][1:]
            m = np.unpackbits(z['masks'], axis=-1)[..., :w].astype(bool)
            out = []
            for i in np.flatnonzero(z['scores'] >= self.min_score):
                lab, n = nd.label(m[i])
                if n:
                    big = lab == 1+int(np.argmax(nd.sum(m[i], lab, range(1, n+1))))
                    out.append(nd.binary_fill_holes(big))
            return out, 'sam3'
        labels, conf = self.parser.predict(rgb)
        lab, n = nd.label(np.isin(labels, [7, 8]) & (conf > .5))
        return [lab == i for i in range(1, n+1)], 'parser'

    def pick(self, view, rgb, near):
        """Candidate nearest the predicted ear centre (normalised by sqrt area)."""
        cands, source = self.candidates(view, rgb)
        cands = [c for c in cands if c.sum() > 0]
        if not cands:
            return None, source
        score = [np.linalg.norm(np.argwhere(c).mean(0)[::-1]-near)/np.sqrt(c.sum()) for c in cands]
        return cands[int(np.argmin(score))], source


def photo_ear(parser, rgb, near):
    """Parser ear mask (labels 7/8), component nearest to the predicted ear centre; plus head foreground."""
    import scipy.ndimage as nd
    labels, conf = parser.predict(rgb)
    ear = np.isin(labels, [7, 8]) & (conf > .5)
    lab, n = nd.label(ear)
    if n == 0:
        return None, labels != 0
    centres = np.array(nd.center_of_mass(ear, lab, range(1, n+1)))[:, ::-1]
    sizes = nd.sum(ear, lab, range(1, n+1))
    score = np.linalg.norm(centres-near, axis=1)/np.sqrt(sizes)
    return lab == 1+int(np.argmin(score)), labels != 0


def contour_px(a, b):
    import cv2
    def edge(m):
        m = m.astype(np.uint8)
        return np.argwhere(m-cv2.erode(m, np.ones((3, 3), np.uint8)) > 0)
    from scipy.spatial import cKDTree
    ea, eb = edge(a), edge(b)
    if not len(ea) or not len(eb):
        return float('nan')
    return float(np.median(np.r_[cKDTree(eb).query(ea)[0], cKDTree(ea).query(eb)[0]]))


def score_scene(fixture, reg, scene, *, roles=('holdout',), parser=None, masks=None):
    """Ear silhouette IoU / contour distance per side view for one scene_assets.npz."""
    from ..face_parsing import FaceParser
    from ..rig.gnm_model import GNMModel
    with np.load(scene) as z:
        p, t = transform(z['skin_positions'], reg), z['skin_triangles']
        if 'auricle_mask' in z.files:
            ear_v = z['auricle_mask'].astype(bool)
        else:
            native = GNMModel().group('ears')[z['skin_native_ids']]
            ear_v = np.r_[native, np.ones(len(p)-len(native), bool)]
    ear_t = ear_v[t].all(1)
    own = parser is None
    parser = parser or FaceParser()
    rows = []
    try:
        for v in fixture['views']:
            if v['role'] not in roles or abs(v['yaw']) < 35:
                continue
            cam = Camera.from_dict(v['camera'])
            rgb = np.asarray(Image.open(v['image']).convert('RGB'))
            ids = raster(cam, p, t, rgb.shape[:2])
            hit = ids >= 0
            mine = hit & ear_t[np.maximum(ids, 0)]
            if mine.sum() < 50:
                rows.append(dict(camera_id=v['camera_id'], yaw=v['yaw'], error='ear not visible'));continue
            near = np.argwhere(mine).mean(0)[::-1]
            if masks is not None:
                ear, _ = masks.pick(v, rgb, near)
                fg = np.ones(rgb.shape[:2], bool)
            else:
                ear, fg = photo_ear(parser, rgb, near)
            if ear is None:
                rows.append(dict(camera_id=v['camera_id'], yaw=v['yaw'], error='no photo ear'));continue
            ys, xs = np.nonzero(ear | mine)
            pad = int(.5*max(np.ptp(ys), np.ptp(xs)))
            roi = np.s_[max(ys.min()-pad, 0):ys.max()+pad, max(xs.min()-pad, 0):xs.max()+pad]
            a, b = mine[roi], ear[roi]
            rows.append(dict(camera_id=v['camera_id'], yaw=v['yaw'], role=v['role'],
                             ear_iou=float((a & b).sum()/max((a | b).sum(), 1)),
                             ear_contour_px=contour_px(a, b),
                             ear_area_ratio=float(a.sum()/max(b.sum(), 1)),
                             head_iou_roi=float((hit[roi] & fg[roi]).sum()/max((hit[roi] | fg[roi]).sum(), 1)),
                             centroid_px=float(np.linalg.norm(np.argwhere(a).mean(0)-np.argwhere(b).mean(0)))))
    finally:
        if own:
            parser.close()
    return rows


def overlay(fixture, reg, scene, out, roles=('holdout',)):
    import cv2
    with np.load(scene) as z:
        p, t = transform(z['skin_positions'], reg), z['skin_triangles']
    tiles = []
    for v in fixture['views']:
        if v['role'] not in roles or abs(v['yaw']) < 35:
            continue
        cam = Camera.from_dict(v['camera'])
        im = cv2.imread(v['image'])
        ids = raster(cam, p, t, im.shape[:2])
        edge = cv2.morphologyEx((ids >= 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        im[edge] = (0, 0, 255)
        tiles.append(cv2.resize(im, (667, 1024)))
    cv2.imwrite(str(out), np.hstack(tiles))
