"""2D hair orientation maps from a Gabor filter bank (in-house, CPU, no learned model).

Strand direction is undirected, so angles live in [0, pi). Returns per pixel the dominant angle,
a confidence (peak response sharpness, as in Paris et al. 2004 / HairStep's orientation stage) and
the raw max response. Used as supervision for hair Gaussians (M1) and strand tracing (M2);
see HAIR_RECONSTRUCTION_RESEARCH.md.
"""
import numpy as np
from scipy import ndimage


def gabor_kernel(theta, sigma_x=1.8, sigma_y=2.4, lam=4.0, size=None, odd=False):
    """Even (cosine) or odd (sine) Gabor whose stripes run along theta (image x right, y down)."""
    size = size or int(np.ceil(3 * max(sigma_x, sigma_y))) * 2 + 1
    r = np.arange(size) - size // 2
    y, x = np.meshgrid(r, r, indexing='ij')
    c, s = np.cos(theta), np.sin(theta)
    along, across = x * c + y * s, -x * s + y * c
    k = np.exp(-.5 * (across ** 2 / sigma_x ** 2 + along ** 2 / sigma_y ** 2)) * (np.sin if odd else np.cos)(2 * np.pi * across / lam)
    return (k - k.mean()) / np.abs(k).sum()


def orientation(gray, mask=None, n=32, iterations=1, **kw):
    """gray: HxW float in [0,1]. Returns (theta HxW in [0,pi), confidence HxW >= 0, response HxW)."""
    g = np.asarray(gray, np.float32)
    if g.ndim == 3:
        g = g[..., :3] @ np.array([.299, .587, .114], np.float32)
    if g.max() > 1.5:
        g = g / 255.
    thetas = np.arange(n) * np.pi / n
    for it in range(iterations):
        # Quadrature energy: phase-invariant, so stripes on a zero crossing still respond.
        resp = np.stack([np.hypot(ndimage.convolve(g, gabor_kernel(t, **kw), mode='reflect'),
                                  ndimage.convolve(g, gabor_kernel(t, odd=True, **kw), mode='reflect')) for t in thetas])
        best = resp.argmax(0)
        peak = np.take_along_axis(resp, best[None], 0)[0]
        # Confidence: angular spread of the response around the peak (lower spread = sharper).
        d = np.abs(thetas[:, None, None] - thetas[best][None])
        d = np.minimum(d, np.pi - d)
        spread = np.sqrt((d ** 2 * (peak[None] - resp) ** 2).sum(0) / np.maximum((peak ** 2), 1e-12))
        conf = peak / np.maximum(spread, 1e-6) * 1e-2
        if it + 1 < iterations:   # iterate on the confidence map, as in the common 2-pass recipe
            g = conf / max(conf.max(), 1e-12)
    theta = thetas[best]
    if mask is not None:
        m = np.asarray(mask, bool)
        conf = np.where(m, conf, 0.); peak = np.where(m, peak, 0.)
    return theta.astype(np.float32), conf.astype(np.float32), peak.astype(np.float32)


def angular_error(a, b, weight=None):
    """Mean undirected angle difference in degrees between two theta maps."""
    d = np.abs(np.asarray(a) - np.asarray(b)) % np.pi
    d = np.minimum(d, np.pi - d)
    if weight is None:
        return float(np.degrees(d.mean()))
    w = np.asarray(weight, np.float64)
    return float(np.degrees((d * w).sum() / max(w.sum(), 1e-12)))


def visualize(theta, conf, mask=None):
    """HSV-style RGB: hue = 2*theta, value = normalized confidence."""
    import colorsys
    v = conf / max(np.percentile(conf[conf > 0], 99) if (conf > 0).any() else 1., 1e-12)
    v = np.clip(v, 0, 1)
    h = (theta / np.pi) % 1.
    rgb = np.stack(np.vectorize(lambda hh, vv: colorsys.hsv_to_rgb(hh, 1., vv))(h, v), -1)
    if mask is not None:
        rgb = rgb * np.asarray(mask, bool)[..., None]
    return (rgb * 255).astype(np.uint8)
