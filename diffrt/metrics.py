"""Image comparison helpers for diffrt vs reference renders (linear RGB float arrays)."""
import numpy as np

from server.vhuman.reconstruction.ab_metrics import lab_delta
from server.vhuman.metahuman.images import display_srgb


def compare(img, ref, mask, ev=0.0):
    """RMSE in linear radiance, mean/p95 CIE76 dE after the Standard display transform at `ev`, means."""
    img, ref = np.asarray(img, np.float32)[..., :3], np.asarray(ref, np.float32)[..., :3]
    d = img[mask] - ref[mask]
    de = lab_delta(display_srgb(img, ev), display_srgb(ref, ev), mask)
    return dict(rmse=float(np.sqrt((d ** 2).mean())), de_mean=de['mean'], de_p95=de['p95'],
                mean_img=img[mask].mean(0).tolist(), mean_ref=ref[mask].mean(0).tolist(), pixels=int(mask.sum()))


def common_mask(alpha_img, alpha_ref, thr=0.99):
    return (np.asarray(alpha_img) > thr) & (np.asarray(alpha_ref) > thr)
