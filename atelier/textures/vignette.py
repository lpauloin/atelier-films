"""Vignettes: the frame darkens towards its edges. Each returns a multiplier, kept in memory per frame size.

oval(W, H, f)                         float32 factor (H, W, 1), slightly flattened: for a picture held as floats
multiplier_u8(W, H, strength, …)      uint8 image (H, W, 3) for `cv2.multiply(o, m, scale=1 / 255)`
"""

import functools

import cv2
import numpy as np


@functools.lru_cache(4)
def oval(W, H, f, squash=0.8, reach=1.8, power=1.25):
    """Factor (H, W, 1), float32: 1 in the centre, 1 - f in the corners; `squash` flattens the oval, `power` keeps the centre clear."""
    x = np.linspace(-1, 1, W, dtype=np.float32)[None]
    y = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
    return (1 - f * np.clip((x * x + y * y * squash) / reach, 0, 1) ** power)[..., None]


@functools.lru_cache(8)
def multiplier_u8(W, H, strength, power, grid=None):
    """Round vignette as a 3-channel uint8 image: 255 in the centre, 255 (1 - strength) in the corners.

    grid = (w, h) computes it on a small grid enlarged with a bicubic filter (softer steps, and cheap at 4K); None
    computes every pixel.
    """
    w, h = grid or (W, H)
    x = np.linspace(-1, 1, w)[None]
    y = np.linspace(-1, 1, h)[:, None]
    g = ((1 - strength * np.clip((x**2 + y**2) / 2, 0, 1) ** power) * 255).astype(np.uint8)
    if grid:
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.merge([g] * 3)
