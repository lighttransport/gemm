"""Base colour of the eye white: one neutral light grey for everybody. The photo is not asked: lids and lashes shade the eye white, and a colour matched to what the
photo shows there paints that shade into the eye, which then looks like skin. Between the shaded parts the eye white of a photo is far less red than the skin."""
import numpy as np

USUAL = np.array([.46, .40, .36])              # linear; checked by eye against photos (.70 glares, .36 .21 .17, the median of what photos show, looks like skin)


def visible(params):
    """Median colour of the baked eye white where it shows between the lids."""
    from ..eye import params as schema
    from ..eye import sclera
    p = schema.validate(params); edge = p['cornea']['size']; r, phi = np.meshgrid(np.linspace(edge*1.15, edge*2., 24), np.concatenate([np.linspace(-.5, .5, 60), np.pi+np.linspace(-.5, .5, 60)]))
    return np.median(sclera.sampler(sclera.build(p, 512), p)(r, phi).reshape(-1, 3), 0)


def apply(optical, eye_params):
    """Set the eye white of optical/eyes.json. Returns dict(linear, tint)."""
    import json
    from pathlib import Path
    optical = Path(optical); document = json.loads((optical/'eyes.json').read_text()); params = json.loads(json.dumps(eye_params)); overrides = document.setdefault('eye_param_overrides', {})
    for group, values in overrides.items():
        params.setdefault(group, {}).update(values)
    params['sclera'].update(use_custom_tint=True, tint=[1., 1., 1.]); tint = np.clip(USUAL/np.maximum(visible(params), 1e-3), .05, 1.)
    overrides.setdefault('sclera', {}).update(use_custom_tint=True, tint=tint.tolist()); got = dict(linear=USUAL.tolist(), tint=tint.tolist()); document['white_colour'] = got
    (optical/'eyes.json').write_text(json.dumps(document, indent=2)); return got
