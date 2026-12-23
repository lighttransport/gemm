"""Pinned BiSeNet parsing through repository C++/GEMM, without ONNX Runtime."""
import json
from pathlib import Path
import numpy as np
from .face_assets import asset_path, sha256, PARSING_SHA256

LABELS = ('background', 'skin', 'left_brow', 'right_brow', 'left_eye', 'right_eye',
          'glasses', 'left_ear', 'right_ear', 'earring', 'nose', 'mouth', 'upper_lip',
          'lower_lip', 'neck', 'necklace', 'clothes', 'hair', 'hat')


def face_box(anchors, shape, frame=4.):
    """(top, left, side) of a square around the face, `frame` pupil distances wide; None without both eyes or when it is hardly smaller than the photo."""
    point = lambda k: np.asarray(anchors[k]['xy'], float)
    if not anchors or 'eye_right' not in anchors or 'eye_left' not in anchors:
        return None
    eyes = np.stack([point('eye_right'), point('eye_left')]); middle = eyes.mean(0); size = float(np.linalg.norm(eyes[0]-eyes[1])); down = np.float64([0, 1])
    lips = [point(k) for k in ('upper_lip', 'lower_lip') if k in anchors]
    if lips:                                                                            # a turned head: the pupils move together, the mouth stays as far below
        drop = np.mean(lips, 0)-middle; reach = float(np.linalg.norm(drop)); size = max(size, reach/1.1); down = drop/reach if reach > 1 else down
    h, w = shape; side = int(round(frame*size))
    if not np.isfinite(size) or side < 32 or side > .9*min(h, w):
        return None
    x, y = middle+.45*size*down-side/2
    return int(np.clip(round(y), 0, h-side)), int(np.clip(round(x), 0, w-side)), side


class FaceParser:
    def __init__(self, model=None, *, threads=4, assets=None):
        from .native_landmarks import Graph
        from .parsing_assets import export
        model = Path(model or asset_path('parsing'))
        if sha256(model) != PARSING_SHA256:
            raise ValueError('verified face parsing weights required')
        if type(threads) is not int or not 1<=threads<=256: raise ValueError('threads must be 1..256')
        native=Path(assets) if assets is not None else model.with_suffix('.native.bin')
        receipt=native.with_name(native.name+'.json')
        if not receipt.is_file():export(model,native)
        record=json.loads(receipt.read_text())
        if (record.get('format')!='vhuman.native_parsing.v1' or record.get('source_sha256')!=PARSING_SHA256
                or record.get('sha256')!=sha256(native)):
            raise ValueError('native face parsing asset checksum mismatch')
        self.graph=Graph(native,threads)

    def __call__(self, rgb):
        return self.predict(rgb)[0]

    def predict(self, rgb):
        """Return labels and softmax confidence without changing legacy callers."""
        from .native_face import resize
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<2 or rgb.shape[0]*rgb.shape[1]>4000000:
            raise ValueError('expected RGB8 image up to 4M pixels')
        image = resize(rgb,(512,512),quantize=True) / 255
        image = (image - [.485, .456, .406]) / [.229, .224, .225]
        value = self.graph(image.transpose(2,0,1)[None]).reshape(1,19,512,512)
        labels = value[0].argmax(0).astype(np.uint8)
        logits = value[0] - value[0].max(0, keepdims=True)
        probability = np.exp(logits)
        confidence = probability.max(0) / probability.sum(0)
        size = (rgb.shape[1], rgb.shape[0])
        return (resize(labels,size,nearest=True).astype(np.uint8),resize(confidence,size))

    def close(self):self.graph.close()
    def __enter__(self):return self
    def __exit__(self,*unused):self.close()


def parse_face(parser, rgb, anchors, *, frame=4.):
    """parser.predict(), then a second look at the face alone, framed like the pictures the network was trained on.

    The network sees 512 x 512 pixels. In a wide photo it misses small features: with 109 px between the pupils in 1024 it found
    no nose, no lips and one eyebrow; the crop finds them all (2026-12-23). Outside the crop the first answer stays.
    anchors: the view's detected points; without both eyes, or when the face fills the photo, this is parser.predict().
    VHUMAN_PARSE_FACE=0 turns the second look off."""
    import os
    rgb = np.asarray(rgb, dtype=np.uint8); labels, confidence = parser.predict(rgb)
    box = face_box(anchors, rgb.shape[:2], frame) if os.environ.get('VHUMAN_PARSE_FACE', '1') != '0' else None
    if box is None:
        return labels, confidence
    top, left, side = box; near, sure = parser.predict(rgb[top:top+side, left:left+side]); h, w = rgb.shape[:2]; rim = max(side//25, 1)
    a, b = (0 if top == 0 else rim), (side if top+side == h else side-rim)          # the network is unsure along a cut, not along the photo's own border
    c, d = (0 if left == 0 else rim), (side if left+side == w else side-rim)
    labels, confidence = np.array(labels), np.array(confidence)
    labels[top+a:top+b, left+c:left+d] = near[a:b, c:d]; confidence[top+a:top+b, left+c:left+d] = sure[a:b, c:d]
    return labels, confidence
