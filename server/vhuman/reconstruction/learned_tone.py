"""Overall brightness of the estimated skin, corrected against white cloth.

Its training targets leaned on an earlier model that saw everyone too dark, and dark skin most of all: beside a white shirt the darkest faces are
about twice as bright as the estimator says, light ones as it says (259 official portraits, 2026-12-23). A photo cannot show such an error by
itself, so the relation is fitted once per set of weights (TONE beside the weights) and applied to the whole face at once: shades, moles and
patches keep their contrast."""
import json
import os
from pathlib import Path

import numpy as np

TONE = 'tone_fit.json'          # {"slope": s, "offset": o, "range": [lo, hi]}: log(skin luminance) = o + s*log(estimated), estimate held within range
LUM = np.array([.2126, .7152, .0722], np.float32)
REDDER = .26                    # dark skin is redder: R/G ~ luminance^-.26, B/G ~ luminance^.26 (photo_tone.SLOPE, MetaHuman skins)


def curve(weights):
    """The tone correction that belongs to these weights, or None. VHUMAN_LEARNED_TONE: 0 = off, or another folder to take it from."""
    choice = os.environ.get('VHUMAN_LEARNED_TONE', '1')
    if choice in ('', '0'):
        return None
    path = Path(weights) if choice == '1' else Path(choice)
    for folder in (path, path.parent):
        if (folder/TONE).is_file():
            return json.loads((folder/TONE).read_text())
    return None


def corrected(rgb, masks, fit, lips=None):
    """Linear RGB (H, W, 3) with its skin moved to the tone `fit` gives, and a report. masks: the estimator's (H, W, 3) 0..1 (facial hair, scalp
    hair, head); lips: (H, W) bool, moved with the skin. Unchanged when hardly any skin is seen."""
    head = masks[..., 2]; bare = (head > .8) & (masks[..., 0] < .1) & (masks[..., 1] < .1)
    if bare.sum() < 200:
        return rgb, dict(status='no skin seen')
    skin = np.median(rgb[bare], 0); was = max(float(skin @ LUM), 1e-4); lo, hi = fit['range']
    more = float(np.exp(fit['offset']+(fit['slope']-1)*np.log(np.clip(was, lo, hi))))
    gain = more**np.array([1-REDDER, 1., 1+REDDER], np.float32); gain *= more*was/float((skin*gain) @ LUM)
    share = np.clip((head-.5)/.4, 0, 1)
    if lips is not None:
        share = np.maximum(share, lips)
    out = np.clip(rgb*(1+(gain-1)*share[..., None]), 0, 1).astype(np.float32)
    return out, dict(status='applied', estimated=round(was, 4), luminance=round(was*more, 4), factor=round(more, 3))
