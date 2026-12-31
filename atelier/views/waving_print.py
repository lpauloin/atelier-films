"""A photo that ripples gently inside its frame: for architecture with nobody in it. The edges and the protected areas never move."""

import cv2
import numpy as np


def ripple(a, t, strength=0.010, protect=(), border=0.10):
    """The image `a` rippling, t seconds after it started (it swells during the first 0.8 s).

    strength  amplitude as a fraction of the width
    protect   rectangles (x, y, w, h) as fractions of the image, never moved (a face, a sign)
    border    width of the band, along the edges, where the movement dies out
    """
    H, W = a.shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = x / W, y / H
    m = np.clip(np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)) / border, 0, 1)
    m = m * m * (3 - 2 * m)
    for X, Y, w, h in protect:
        q = np.maximum(np.abs(u - X - w / 2) - w / 2, np.abs(v - Y - h / 2) - h / 2)
        q = np.clip(q / 0.07, 0, 1)
        m = m * q * q * (3 - 2 * q)
    m = m * strength * W * min(1.0, t / 0.8)
    dx = m * (np.sin(5.2 * v + 1.9 * t) + 0.5 * np.sin(9.1 * v - 1.3 * t + 4 * u))
    dy = m * 0.8 * (np.sin(6.0 * u - 1.6 * t) + 0.5 * np.sin(8.3 * u + 1.1 * t + 3 * v))
    return cv2.remap(a, (x + dx).astype(np.float32), (y + dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Rippling:
    """Mixin over a `full_frame.WindowFrame` view: the photo ripples under the slow camera.

    strength, protect: see `ripple`; the other arguments are those of the view. A theme gives `label_at(o, t)`, its place
    name t seconds into the move.
    """

    def __init__(s, n, strength=0.011, protect=(), **k):
        super().__init__(n, **k)
        s.strength, s.protected = strength, protect
        s.form = "rippling"

    def label_at(s, o, t):
        return o

    def image(s, t, d, W, H, under=None):
        t0 = max(0.0, t - 0.25)
        o = ripple(s.bare(t0 / max(0.1, d - 0.5), W, H), t0, s.strength, s.protected)
        return s.label_at(o, t0) if s.place else o
