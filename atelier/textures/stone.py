"""Stone surfaces drawn once per size: a soft volcanic tuff with its strata, stains and grain."""

import functools

import cv2
import numpy as np

from atelier.textures import noise


@functools.lru_cache(12)
def tuff(h, w, seed=5, q=1.0, colour=(150, 186, 210), strata=(-7, -2, 5)):
    """Soft volcanic stone h x w (float32 BGR, 0..255): horizontal strata tinted by `strata`, stains, grain, small holes.

    q = scale (height of the frame / 720): the grain keeps its size on screen. Note the order (h, w), as its first user had it.
    """
    q = max(0.5, q)
    y = np.arange(h, dtype=np.float32)[:, None] / (90 * q)
    wave = noise.cells(w, h, int(160 * q), seed) * 2.2
    st = np.sin((y + wave) * 2.1 + seed) * 0.5 + np.sin((y + wave * 0.6) * 5.3 + 2 * seed) * 0.25
    o = np.empty((h, w, 3), np.float32)
    o[:] = colour
    o += st[..., None] * np.array(strata, np.float32)
    o *= (
        1
        + 0.16 * noise.cells(w, h, int(70 * q), seed + 1)
        + 0.10 * noise.cells(w, h, int(18 * q), seed + 2)
        + 0.07 * noise.cells(w, h, max(1, int(3 * q)), seed + 3)
    )[..., None]
    g = np.random.default_rng(seed + 4)
    o += cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.6 * q)[..., None] * 5.0
    return np.clip(o, 0, 255)
