"""A giant wall of photos: the camera leaves one photo, pulls back to the whole wall, then dives into another."""

import functools

import cv2
import numpy as np

from atelier.core import photos
from atelier.core.engine import smooth


def tile(n, w, h):
    """The photo `n` cropped to w x h around its subject."""
    a = photos.photo(n, int(w * 1.2))
    cx, cy, _ = photos.framing(n, a.shape[1] / a.shape[0])
    return photos.view(a, w, h, cx, cy)


@functools.lru_cache(2)
def wall(names, col, T, h, g, colour=(28, 62, 96)):
    """The wall: the photos `names` (a tuple) as tiles T x h in rows of `col`, g pixels apart, on `colour` (BGR)."""
    nl = len(names) // col
    m = np.empty((nl * (h + g) + g, col * (T + g) + g, 3), np.uint8)
    m[:] = colour
    for i, n in enumerate(names):
        y, x = g + (i // col) * (h + g), g + (i % col) * (T + g)
        m[y : y + h, x : x + T] = tile(n, T, h)
    return m


class ZoomWall:
    """Giant wall of photos: it starts on one full-screen photo, the camera pulls back to the whole wall, then dives into another.

    names = list ordered by rows of `col`; de, towards = indices (from, to).
    """

    tile_size = (640, 360)  # of a thumbnail on the wall, in pixels of the wall
    gap = 14
    colour = (28, 62, 96)

    def __init__(s, names, col, de, towards):
        s.names, s.col, s.de, s.towards = names, col, de, towards

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        T, h = s.tile_size
        g = s.gap
        m = wall(tuple(s.names), s.col, T, h, g, s.colour)
        MW, MH = m.shape[1], m.shape[0]
        u = t / d
        c = lambda i: (g + (i % s.col) * (T + g) + T / 2, g + (i // s.col) * (h + g) + h / 2)  # noqa: E731
        z0 = W / T
        zf = max(W / MW, H / MH) * 1.0
        a, b = smooth(u / 0.46), smooth((u - 0.56) / 0.44)
        (x0, y0), (x1, y1) = c(s.de), c(s.towards)
        X, Y = MW / 2, MH / 2
        if u < 0.51:
            z = z0 * (zf / z0) ** a
            q = (1 / z - 1 / z0) / (1 / zf - 1 / z0)
            x, y = x0 + (X - x0) * q, y0 + (Y - y0) * q
        else:
            z = zf * (z0 / zf) ** b
            q = (1 / z - 1 / zf) / (1 / z0 - 1 / zf)
            x, y = X + (x1 - X) * q, Y + (y1 - Y) * q
        o = cv2.warpAffine(
            m,
            np.float32([[z, 0, W / 2 - x * z], [0, z, H / 2 - y * z]]),
            (W, H),
            flags=cv2.INTER_AREA if z < 0.7 else cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if z > 1.05:  # up close: the original photo, sharp, in place of its thumbnail
            i = s.de if u < 0.51 else s.towards
            cx, cy = c(i)
            p = tile(s.names[i], min(3840, W), min(2160, W * 9 // 16))
            k = z * T / p.shape[1]
            M = np.float32([[k, 0, W / 2 + (cx - T / 2 - x) * z], [0, k, H / 2 + (cy - h / 2 - y) * z]])
            f = cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR)
            ma = cv2.warpAffine(np.full(p.shape[:2], 255, np.uint8), M, (W, H))
            w = (ma / 255.0 * min(1.0, (z - 1.05) / 0.3))[..., None]
            o = (o * (1 - w) + f * w).astype(np.uint8)
        return o
