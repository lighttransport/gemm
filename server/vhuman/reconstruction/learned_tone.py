"""Overall brightness of the estimated skin, corrected against white cloth.

Its training targets leaned on an earlier model that saw everyone too dark, and dark skin most of all: beside a white shirt the darkest faces are
about twice as bright as the estimator says, light ones as it says (259 official portraits, 2026-12-23). A photo cannot show such an error by
itself, so the relation is fitted once per set of weights (TONE beside the weights) and applied to the whole face at once: shades, moles and
patches keep their contrast. Dark skin is lifted without cooling it: from dark to light MetaHuman skins turn less red, but beside white cloth
the faces that needed the lift are as red as estimated and a little less blue; cooled, a golden brown face became grey-pink (glover)."""
import json
import os
from pathlib import Path

import numpy as np

TONE = 'tone_fit.json'          # {"slope": s, "offset": o, "range": [lo, hi], "hue": [r, b], "least_blue": q}: log(skin luminance) = o + s*log(estimated), estimate held
                                # within range; where that makes skin f times brighter, R/G changes by f**r and B/G by f**b, but B/G not below q
LUM = np.array([.2126, .7152, .0722], np.float32)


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
    r, b = fit.get('hue', (0., 0.)); gain = np.array([more**r, 1., more**b], np.float32)
    if gain[2] < 1:                                             # skin that is warm already must not turn orange (s2_beard)
        gain[2] = np.clip(fit.get('least_blue', 0.)*skin[1]/max(float(skin[2]), 1e-6), gain[2], 1.)
    gain *= more; gain *= more*was/float((skin*gain) @ LUM)
    share = np.clip((head-.5)/.4, 0, 1)
    if lips is not None:
        share = np.maximum(share, lips)
    out = np.clip(rgb*(1+(gain-1)*share[..., None]), 0, 1).astype(np.float32)
    return out, dict(status='applied', estimated=round(was, 4), luminance=round(was*more, 4), factor=round(more, 3))
