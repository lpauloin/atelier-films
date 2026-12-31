"""The new image arrives by its light: the bright areas first, the shadows last."""

import cv2
import numpy as np

from atelier.core.engine import smooth
from atelier.core.photos import paste


def luma(A, B, e):
    """The light breaks through: the bright areas of B replace A first."""
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(B, (B.shape[1] // 4, B.shape[0] // 4)), cv2.COLOR_BGR2GRAY), (0, 0), 3)
    g = cv2.resize(g, (B.shape[1], B.shape[0])).astype(np.float32) / 255
    m = np.clip((g - (1 - smooth(e) * 1.35) + 0.18) / 0.22, 0, 1)
    return paste(A.copy(), B, (m * 255).astype(np.uint8), 0, 0)


def glow(A, B, e, ease=smooth):
    """B is revealed by its lights first, its shadows next, while A goes out (a soft blend, normalised on B's own range of light)."""
    l = cv2.GaussianBlur(cv2.resize(B, (320, 180), interpolation=cv2.INTER_AREA).max(2).astype(np.float32) / 255, (0, 0), 5)  # noqa: E741
    lo, hi = np.percentile(l, (3, 97))
    l = np.clip((l - lo) / max(0.05, hi - lo), 0, 1)  # noqa: E741
    s = 1.35 * ease(e * 0.92 + 0.04)
    k = np.clip((s - (1 - l) * 0.75) / 0.60, 0, 1)
    k = k * k * (3 - 2 * k)
    if e >= 0.999:
        k[:] = 1
    k = cv2.resize(k, A.shape[1::-1], interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(A * (1 - k) + B * k, 0, 255).astype(np.uint8)
