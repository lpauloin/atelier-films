"""Light added over a frame: a layer that brightens without ever burning, a glowing point, a soft shade to write on.

add_light(o, x0, y0, g, colour)      the layer g (0..1) of colour `colour` added to the frame, in place (screen blend)
glow_point(r)                        a point of light with its three halos, as a layer for add_light
soft_shade(o, x0, y0, x1, y1, f)     the frame darkened towards `colour` around a rectangle, edges melted
"""

import functools

import cv2
import numpy as np


def add_light(o, x0, y0, g, colour):
    """Adds the layer of light g (float 0..1) of colour `colour` (BGR) at position (x0, y0) of the frame `o`, in place.

    Screen blend: light adds up and never goes beyond white. The part of the layer outside the frame is ignored.
    """
    H, W = o.shape[:2]
    h, w = g.shape[:2]
    a0, b0, a1, b1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if a1 <= a0 or b1 <= b0:
        return
    r = o[b0:b1, a0:a1].astype(np.float32)
    q = g[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0, None] * colour
    o[b0:b1, a0:a1] = np.clip(255 - (255 - r) * (1 - np.clip(q / 255, 0, 1)), 0, 255).astype(np.uint8)


@functools.lru_cache(8)
def glow_point(r):
    """A point of light of radius r pixels: a bright core and two wider halos; layer (2r + 1) x (2r + 1), values 0..1."""
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32) / r
    d = np.sqrt(x * x + y * y)
    return np.clip(np.exp(-((d / 0.06) ** 2)) + 0.42 * np.exp(-((d / 0.20) ** 2)) + 0.16 * np.exp(-((d / 0.42) ** 2)) - 0.003, 0, 1)


def soft_shade(o, x0, y0, x1, y1, f, colour=(34, 14, 4)):
    """The frame darkened towards `colour` (BGR) inside the rectangle (x0, y0, x1, y1) and melting away around it; -> a new frame.

    f = strength (0..1) at the heart of the rectangle. The shade is computed on a 160 x 90 grid: no visible edge.
    """
    H, W = o.shape[:2]
    gx = np.linspace(0, 1, 160)[None] * W
    gy = np.linspace(0, 1, 90)[:, None] * H
    q = lambda v, a, b, e: np.clip(1 - np.maximum(np.maximum(a - v, v - b), 0) / e, 0, 1)  # noqa: E731
    m = q(gx, x0, x1, 0.22 * W) * q(gy, y0, y1, 0.20 * H)
    m = m * m * (3 - 2 * m)
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(o * (1 - f * m) + f * m * np.float32(colour), 0, 255).astype(np.uint8)
