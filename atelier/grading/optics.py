"""What a lens does to light."""

import math

import cv2
import numpy as np


def lens_blur(a, r):
    """True out-of-focus blur of radius r pixels: each light becomes a disc (computed in linear light, the brightest parts boosted).

    -> float image 0..255 (the image itself, untouched, when r < 2).
    """
    if r < 2:
        return a
    x = (a / 255.0) ** 2.2
    x = x + 1.3 * x * np.clip((a.max(2, keepdims=True) / 255.0 - 0.62) / 0.38, 0, 1) ** 2
    R = int(math.ceil(r))
    y, xx = np.mgrid[-R : R + 1, -R : R + 1]
    k = np.clip(r + 0.5 - np.sqrt(xx * xx + y * y), 0, 1).astype(np.float32)
    return np.clip(cv2.filter2D(x.astype(np.float32), -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE), 0, 1) ** (1 / 2.2) * 255
