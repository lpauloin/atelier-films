"""Fire transitions: the paper of the image burns from the bottom; the image goes out like an ember and the next one lights up.

    burn(A, B, e)          the image burns: a ragged front of embers climbs from the bottom, the next image is underneath
    ember_fade(A, B, e)    A goes out like an ember (its blue leaves first: it reddens as it dies), then B lights up the same way
    flame_field(W, H, seed)   the field that orders the burning, 0 (burns first) to 1: noise at five scales, rising from the bottom

`ember_fade` never shows the two images together: it suits a passage to a very different image (a map, a title).
"""

import functools

import cv2
import numpy as np

from atelier.core.engine import smooth


@functools.lru_cache(4)
def flame_field(W, H, seed=5):
    """The order in which the frame burns: the fire starts at the bottom and climbs, with a ragged edge."""
    r = np.random.default_rng(seed)
    n = sum(cv2.resize(r.random((max(2, k * 9 // 16), k)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) / k**0.55 for k in (5, 11, 27, 70, 180))
    n = (n - n.min()) / (n.max() - n.min())
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot((xx / W - 0.5) * 1.1, (yy / H - 1.02))
    d /= d.max()
    return (0.55 * n + 0.45 * d).astype(np.float32)


def burn(A, B, e):
    """The paper burns: ahead of the front the image chars, on the front the ember glows, behind it B is already there."""
    H, W = A.shape[:2]
    n = flame_field(W, H)
    x = smooth(e) * 1.16 - 0.08
    q = n - x
    m = np.clip(-q / 0.012 + 0.5, 0, 1)[..., None]  # 1 = already burnt (B shows)
    black = np.clip(1 - q / 0.05, 0, 1)[..., None] * (1 - m)
    a = A.astype(np.float32) * (1 - 0.92 * black)
    g = np.exp(-((q / 0.0065) ** 2))[..., None] * (q > -0.008)[..., None]
    o = a * (1 - m) + B.astype(np.float32) * m + np.float32((20, 90, 235)) * g * 0.95 + np.float32((70, 150, 235)) * g**6 * 0.6
    gl = cv2.GaussianBlur((g[..., 0] * 255).astype(np.uint8), (0, 0), W / 160).astype(np.float32)[..., None] / 255
    return np.clip(o + np.float32((8, 40, 130)) * gl * 0.6, 0, 255).astype(np.uint8)


def ember_fade(A, B, e):
    """A goes out like an ember, B lights up: never a double image."""
    if e < 0.46:
        k = 1 - smooth(e / 0.46)
        return (A.astype(np.float32) * np.float32((k**1.5, k**1.25, k))).astype(np.uint8)  # the blue leaves first: it reddens as it goes out
    k = smooth((e - 0.46) / 0.54)
    return (B.astype(np.float32) * np.float32((k**1.5, k**1.25, k))).astype(np.uint8)
