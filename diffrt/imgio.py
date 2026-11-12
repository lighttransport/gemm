"""EXR/PNG helpers (reuse server/vhuman/metahuman/images.py codecs)."""
from pathlib import Path

import numpy as np

from server.vhuman.metahuman.images import read_exr, write_exr, display_srgb  # noqa: F401


def write_png(path, linear_rgb, ev=0.0):
    """Linear RGB float -> sRGB 8-bit PNG preview (simple exposure, no tone curve)."""
    import imageio.v3 as iio
    x = np.clip(np.asarray(linear_rgb, np.float32) * (2.0 ** ev), 0, 1)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    iio.imwrite(Path(path), (srgb * 255 + 0.5).astype(np.uint8))
