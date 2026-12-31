"""A panorama crossed slowly at full height.

PanoSweep       a wide photo of the film, read like any photo
whole_photo, glide   a very wide photo of the film read whole, travelled without a jerk like a stitched panorama
StitchedPano    a stitched panorama kept in visuels/ (made with `atelier panorama`), travelled without a jerk
"""

import functools

import cv2
import numpy as np

from atelier.core import engine
from atelier.core.engine import D, smooth
from atelier.core import photos


class PanoSweep:
    """Panorama at full height, crossed from x0 to x1 (fractions of the hidden width); sens < 0 crosses it the other way."""

    def __init__(s, n, sens=1, x0=0.0, x1=1.0):
        s.n, s.sens, s.x0, s.x1 = n, sens, x0, x1

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        a = photos.photo(s.n, int(H * 5))
        h, w = a.shape[:2]
        S = H / h * 1.01
        u = t / d
        u = 0.5 * u + 0.5 * smooth(u)
        u = u if s.sens > 0 else 1 - u
        return cv2.warpAffine(
            a,
            np.float32([[S, 0, -(s.x0 + (s.x1 - s.x0) * u) * (S * w - W)], [0, S, -(S * h - H) / 2]]),
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


@functools.lru_cache(3)
def stitched(f, H, ref=None):
    """The stitched panorama visuels/<f> reduced to H pixels high. `ref` is ignored: the colour is set when stitching."""
    a = cv2.imread(f"{D}/visuels/{f}")
    k = H / a.shape[0]
    return cv2.resize(a, (round(a.shape[1] * k), H), interpolation=cv2.INTER_AREA)


class StitchedPano:
    """Stitched panorama (visuels/<f>): the camera travels along it from one end to the other, over its full height.

    x = (start, end) as fractions of the hidden width. The look: `caption(o, t, d)` (the instance holds lieu, dit, haut).
    """

    def __init__(s, f, x=(0.0, 1.0), lieu=None, dit=None, haut=False, ref=None):
        s.f, s.x, s.lieu, s.dit, s.haut, s.ref = f, x, lieu, dit, haut, ref

    def caption(s, o, t, d):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        a = stitched(s.f, H, s.ref)
        u = engine._va(min(1.0, t / max(d, 0.1)))
        x = (a.shape[1] - W) * (s.x[0] + (s.x[1] - s.x[0]) * u)
        return s.caption(cv2.warpAffine(a, np.float32([[1, 0, -x], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR), t, d)  # sub-pixel displacement: no jerks


@functools.lru_cache(3)
def whole_photo(n, H, read=5000):
    """The very wide photo `n` of the film, read at `read` pixels and brought to H pixels high (bicubic when it must be enlarged)."""
    a = photos.photo(n, read)
    k = H / a.shape[0]
    return cv2.resize(a, (round(a.shape[1] * k), H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def glide(a, t, d, W, H, x=(0.0, 1.0)):
    """The frame W x H of the strip `a` (H pixels high) t seconds into a shot of d seconds: the camera travels from x[0] to x[1]
    (fractions of the hidden width) with a gentle start and stop, by fractions of a pixel."""
    u = engine._va(min(1.0, t / max(d, 0.1)))
    dx = (a.shape[1] - W) * (x[0] + (x[1] - x[0]) * u)
    return cv2.warpAffine(a, np.float32([[1, 0, -dx], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR)
