"""GMR v4 (google/gmr-v4) head-parameter prediction, run inside tmp/gmr-venv (google-gnm[predict] + LiteRT).

GMR is a ViT-L regressor: a face crop (252x252, expansion 0.2) -> GNM identity (253), expression (383), 4 joint
rotations and a camera-space root translation, in an OpenCV camera (x right, y down, z forward, metres).
GNM v4.0 data is identical to the v3.0 file vhuman pins (only the version string differs), so the parameters apply
to the existing model directly.

    tmp/gmr-venv/bin/python server/vhuman/reconstruction/gmr_predict.py --image front.png --box x0 y0 x1 y1 \
        [--K '[[fx,0,cx],[0,fy,cy],[0,0,1]]'] --out gmr_dir

Writes gmr.json (parameters, crop, intrinsics, model sha) and gmr_vertices.npz (posed GNM vertices, camera frame),
plus overlay.png (projected skin vertices over the image) for a quick check.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

GMR_DIR = Path(os.environ.get('VHUMAN_GMR_DIR', '/mnt/nvme01/models/gmr-v4/v4_0/tflite/gmr_head'))
GNM_FILE = Path(os.environ.get('VHUMAN_GNM_V4', '/mnt/nvme02/models/vhuman-rig-models/gnm-v4/gnm_head.npz'))


GMR_PYTHON = Path(os.environ.get('VHUMAN_GMR_PYTHON', Path(__file__).resolve().parents[3]/'tmp'/'gmr-venv'/'bin'/'python'))


def available():
    """GMR venv and weights present (the default portrait path falls back to the surface init otherwise)."""
    return GMR_PYTHON.exists() and (GMR_DIR/'model.tflite').exists() and GNM_FILE.exists()


def face_box(view):
    """Tight face box from the observation's MediaPipe anchors (xy pixels)."""
    pts = np.array([a['xy'] for k, a in view.get('anchors', {}).items() if k.startswith('mp_')], float)
    if len(pts) < 30: raise ValueError('GMR needs MediaPipe face anchors')
    return [*pts.min(0), *pts.max(0)]


def intrinsics(camera):
    """OpenCV K from a vhuman Camera dict (same pixel convention: x right, y down)."""
    fy = camera.get('focal_y') or camera['focal']
    return [[camera['focal'], camera.get('skew') or 0., camera['cx']], [0., fy, camera['cy']], [0., 0., 1.]]


def head_prior(view, image, out):
    """Run GMR in its own venv and return {'identity', 'expression', ...} (cached in out/gmr.json)."""
    import subprocess
    out = Path(out)
    if not (out/'gmr.json').exists():
        cmd = [str(GMR_PYTHON), str(Path(__file__).resolve()), '--image', str(image), '--out', str(out),
               '--box', *map(str, face_box(view)), '--K', json.dumps(intrinsics(view['camera']))]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(f'GMR failed: {r.stderr[-2000:]}')
    return load_prior(out/'gmr.json')


def load_prior(path):
    doc = json.loads(Path(path).read_text())
    if doc.get('schema') != 'vhuman.gmr.v1': raise ValueError('not a GMR prediction')
    identity, expression = np.asarray(doc['identity'], np.float32), np.asarray(doc['expression'], np.float32)
    if identity.shape != (253,) or expression.shape != (383,) or not (np.isfinite(identity).all() and np.isfinite(expression).all()):
        raise ValueError('GMR prediction has the wrong GNM dimensions')
    return dict(identity=np.clip(identity, -3, 3), expression=np.clip(expression, -3, 3), source=str(path),
                model_sha256=doc['model']['sha256'])


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def predict(image, box, K=None):
    from gnm.prediction.predictors import gmr
    from gnm.prediction.predictors.core import camera, rectangle
    h, w = image.shape[:2]
    model = gmr.GMRModel.from_custom_dir(GMR_DIR, signature='inference_with_camera_to_image')
    x0, y0, x1, y1 = map(float, box)
    roi = model.roi_from_box(rectangle.Rectangle(top_left=[x0, y0], size=[x1-x0, y1-y0]))
    intr = (camera.PinholeIntrinsics(camera_to_image=np.asarray(K, np.float32)[None]) if K is not None
            else camera.PinholeIntrinsics.from_image_sizes([(w, h)]))
    t = time.monotonic()
    p = model.predict_from_rois([image], [roi], camera_to_image=intr.crop([roi]))
    return dict(identity=np.asarray(p.identity[0]), expression=np.asarray(p.expression[0]),
                rotations=np.asarray(p.rotations[0]), translation=np.asarray(p.translation[0]),
                camera_to_image=intr.camera_to_image[0], seconds=time.monotonic()-t)


def main():
    import cv2
    from gnm.shape import gnm_numpy
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--box', type=float, nargs=4, required=True)
    ap.add_argument('--K')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    image = cv2.cvtColor(cv2.imread(str(a.image)), cv2.COLOR_BGR2RGB)
    pred = predict(image, a.box, json.loads(a.K) if a.K else None)
    gnm = gnm_numpy.GNM.from_custom_file(GNM_FILE)
    verts = np.asarray(gnm(identity=pred['identity'], expression=pred['expression'],
                           rotations=pred['rotations'], translation=pred['translation']))
    np.savez_compressed(a.out/'gmr_vertices.npz', vertices=verts.astype(np.float32))
    K = pred['camera_to_image']
    uv = (verts@K.T); uv = uv[:, :2]/uv[:, 2:3]
    over = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for x, y in uv[::7]:
        if 0 <= x < over.shape[1] and 0 <= y < over.shape[0]:
            cv2.circle(over, (int(x), int(y)), 1, (0, 255, 0), -1)
    cv2.imwrite(str(a.out/'overlay.png'), over)
    doc = dict(schema='vhuman.gmr.v1', image=str(a.image.resolve()), box=a.box,
               camera_to_image=K.tolist(), camera='opencv (x right, y down, z forward), metres',
               identity=pred['identity'].tolist(), expression=pred['expression'].tolist(),
               rotations_axis_angle=pred['rotations'].tolist(), translation=pred['translation'].tolist(),
               seconds=pred['seconds'], model=dict(repo='google/gmr-v4', revision='d035e2875e132e7b82924862c5e05974b041364c',
               sha256=sha256(GMR_DIR/'model.tflite'), gnm_sha256=sha256(GNM_FILE)), licence='Apache-2.0')
    (a.out/'gmr.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps(dict(seconds=round(pred['seconds'], 2), translation=doc['translation'],
                          identity_norm=float(np.linalg.norm(pred['identity'])))))


if __name__ == '__main__':
    main()
