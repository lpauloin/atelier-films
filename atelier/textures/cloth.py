"""Woven materials: the grain of a printed cloth, a damask silk."""

import functools
import math

import cv2
import numpy as np

from atelier.textures import noise


@functools.lru_cache(8)
def weave_grain(W, H, g=7):
    """Grain of paper or fabric as a factor (H, W, 1) around 1 (0.85 .. 1.1): multiply an image by it."""
    r = np.random.default_rng(g)
    a = r.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    a = (
        cv2.GaussianBlur(a, (0, 0), 0.8) * 1.4
        + cv2.resize(cv2.GaussianBlur(r.normal(0, 1, (H // 16, W // 16)).astype(np.float32), (0, 0), 2), (W // 2, H // 2), interpolation=cv2.INTER_CUBIC) * 1.2
    )
    tr = (np.sin(np.arange(H // 2)[:, None] * 2.2) + np.sin(np.arange(W // 2)[None] * 2.2)) * 0.5  # weave of the fabric
    return cv2.resize(np.clip(1 + 0.022 * a + 0.012 * tr, 0.85, 1.1), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]


def grain_over(o, g=7):
    """The image `o` (uint8) seen through the grain of the cloth."""
    H, W = o.shape[:2]
    return np.clip(o.astype(np.float32) * weave_grain(W, H, g), 0, 255).astype(np.uint8)


@functools.lru_cache(4)
def damask(w, h, H, background, motif, g=5):
    """Damask silk w x h (float32 BGR): stylised clouds and diamonds woven tone on tone in the colour `motif` over `background`, fine weave.

    H = height of the frame the piece belongs to: the pattern keeps its size on screen whatever the size of the piece.
    """
    k = H / 720
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    c = 46 * k
    u = (X / c) % 1 - 0.5
    v = (Y / c + 0.5 * (np.floor(X / c) % 2)) % 1 - 0.5
    r = np.hypot(u, v * 1.15)
    m = (
        np.clip(1 - np.abs(r - 0.30) * c / (1.5 * k), 0, 1)
        + np.clip(1 - np.abs(r - 0.19) * c / (1.3 * k), 0, 1) * (v < 0)
        + np.clip((0.055 - r) * c / k + 0.5, 0, 1)
    )
    tr = 0.5 * np.sin(Y * 2 * math.pi / (2.6 * k)) + 0.5 * np.sin(X * 2 * math.pi / (3.1 * k))
    return (
        np.array(background, np.float32)
        * (0.95 + 0.07 * noise.cells01(w, h, max(3, int(3 * k)), g) + 0.018 * tr)[..., None]
        * (1 - np.clip(m, 0, 1)[..., None] * 0.55)
        + np.array(motif, np.float32) * np.clip(m, 0, 1)[..., None] * 0.55
    ).astype(np.float32)
